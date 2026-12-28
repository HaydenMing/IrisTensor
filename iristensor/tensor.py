"""First-order reverse-mode autodiff for FP32 vectors and matrices on Vulkan."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from math import prod
from numbers import Real

import numpy as np

from . import _engine as E, _fused
from ._runtime import batch


_rng = np.random.default_rng()
_record = ContextVar("iristensor_record", default=True)


def manual_seed(seed):
    """Seed host-side initialization of tensors and Linear weights."""
    global _rng
    _rng = np.random.default_rng(seed)


@contextmanager
def no_grad():
    """Run inference without retaining buffers for a backward pass."""
    token = _record.set(False)
    try:
        yield
    finally:
        _record.reset(token)


def _array(data):
    a = np.asarray(data)
    if a.dtype.kind not in "biuf":
        raise TypeError("Tensor data must be real numbers")
    if a.size == 0 or a.ndim > 2:
        raise ValueError("Expected a nonempty scalar, vector, or matrix")
    # A scalar uses a single-element buffer, like the result of sum().
    return np.ascontiguousarray(a, dtype=np.float32)


def _unbroadcast(g, shape):
    """Adjoint of a broadcast: sum over every expanded dimension."""
    if g.shape == shape:
        return g
    if prod(shape) == 1:
        g = E.reduce_sum(g)
    elif prod(shape) < prod(g.shape):
        g = E.reduce_sum(g, axis=1 if shape[-1] == 1 else 0)
    return g if g.shape == shape else E.broadcast(g, shape)


def _constant(value):
    return isinstance(value, Real)


class Tensor:
    """Vulkan tensor. Use .numpy() or .item() for an explicit host read."""

    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False):
        self._init(E.upload(_array(data)), bool(requires_grad))

    def _init(self, buf, requires_grad, parents=(), pullback=None):
        self._buf = buf
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = parents
        self._versions = tuple(p._version for p in parents)
        self._pullback = pullback
        self._version = 0
        self._freed = False
        self._label_max = None

    @classmethod
    def _result(cls, buf, parents=(), pullback=None, *, unit_grad=False):
        out = cls.__new__(cls)
        if _record.get() and any(p.requires_grad for p in parents):
            out._init(buf, True, parents, pullback)
            out._unit_grad = unit_grad
        else:
            out._init(buf, False)
        return out

    @property
    def shape(self):
        return self._buf.shape

    def numel(self):
        return prod(self.shape)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, dtype=float32, device=vulkan, requires_grad={self.requires_grad})"

    def numpy(self):
        return E.download(self._buf)

    def item(self):
        if self.numel() != 1:
            raise ValueError("item() requires exactly one element")
        return self.numpy().item()

    def detach(self):
        return Tensor._result(self._buf)

    def zero_grad(self):
        self.grad = None

    def _graph(self):
        # Iterative postorder handles shared nodes and long chains.
        seen, order, stack = set(), [], [(self, False)]
        while stack:
            node, visited = stack.pop()
            if visited:
                order.append(node)
                continue
            if node in seen or not node.requires_grad:
                continue
            if node._freed:
                raise RuntimeError("Graph already released. Recompute forward or use retain_graph=True.")
            if any(p._version != v for p, v in zip(node._parents, node._versions)):
                raise RuntimeError("A parameter was updated after forward. Recompute forward.")
            seen.add(node)
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents)
        return reversed(order)

    def backward(self, gradient=None, *, retain_graph=False):
        """Accumulate gradients on leaves. Non-scalar outputs require a seed."""
        if not self.requires_grad:
            raise RuntimeError("This tensor does not require gradients")
        with batch():
            self._backward(gradient, retain_graph)

    def _backward(self, gradient, retain_graph):
        order = self._graph()
        if gradient is None:
            if self.numel() != 1:
                raise ValueError("Pass a matching gradient or reduce the output to a scalar")
            # A loss that already computed its gradient needs neither a device
            # scalar filled with one nor a multiply-by-one dispatch.
            seed = None if self._parents and self._unit_grad else E.unary("fill", self._buf, 1.0)
        else:
            gradient = gradient if isinstance(gradient, Tensor) else tensor(gradient)
            if gradient.shape != self.shape:
                raise ValueError("Gradient shape must match the output")
            seed = gradient._buf
        pending = {self: seed}
        for node in order:
            g = pending.pop(node)
            if not node._parents:
                if node.grad is not None:
                    g = E.binary("add", node.grad._buf, g)
                node.grad = Tensor._result(g)
                continue
            for p, d in zip(node._parents, node._pullback(g)):
                if p.requires_grad:
                    pending[p] = E.binary("add", pending[p], d) if p in pending else d
            if not retain_graph:
                node._parents, node._pullback, node._freed = (), None, True

    def _binary(self, op, other):
        if not isinstance(other, Tensor):
            raise TypeError("Use tensor(...) to wrap array inputs")
        shape = np.broadcast_shapes(self.shape, other.shape)
        a, b = self._buf, other._buf
        # The kernel broadcasts its right input. Only expand the left if needed.
        left = a if a.shape == shape else E.broadcast(a, shape)
        out = E.binary(op, left, b)

        def pullback(g):
            da = db = None
            if self.requires_grad:
                da = E.binary(op, g, b) if op in ("mul", "div") else g
                da = _unbroadcast(da, a.shape)
            if other.requires_grad:
                if op == "add":
                    db = g
                elif op == "sub":
                    db = E.unary("scale", g, -1.0)
                elif op == "mul":
                    db = E.binary("mul", g, left)
                else:
                    db = E.unary("scale", E.binary("div", E.binary("mul", g, out), b), -1.0)
                db = _unbroadcast(db, b.shape)
            return da, db

        return Tensor._result(out, (self, other), pullback)

    def _scalar(self, op, value):
        out = E.unary(op, self._buf, float(value))
        return Tensor._result(out, (self,), lambda g: (
            E.unary("scale", g, float(value)) if op == "scale" else g,))

    def __add__(self, other):
        return self._scalar("shift", other) if _constant(other) else self._binary("add", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._scalar("shift", -float(other)) if _constant(other) else self._binary("sub", other)

    def __rsub__(self, other):
        return (-self) + other

    def __neg__(self):
        return self._scalar("scale", -1.0)

    def __mul__(self, other):
        return self._scalar("scale", other) if _constant(other) else self._binary("mul", other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._scalar("scale", 1.0 / float(other)) if _constant(other) else self._binary("div", other)

    def __rtruediv__(self, other):
        return tensor(other)._binary("div", self)

    def __pow__(self, exponent):
        if not _constant(exponent) or exponent != 2:
            raise NotImplementedError("Only squaring (x ** 2) is implemented")
        return self * self

    def __matmul__(self, other):
        return matmul(self, other)

    def _activation(self, name):
        out = E.unary(name, self._buf)

        def pullback(g):
            return (_fused.activation_grad(g, out, name)[0],)

        return Tensor._result(out, (self,), pullback)

    def relu(self):
        return self._activation("relu")

    def tanh(self):
        return self._activation("tanh")

    def sigmoid(self):
        return self._activation("sigmoid")

    def sum(self, axis=None):
        """Sum all elements or keep a reduced matrix axis of size one."""
        if axis is not None and (len(self.shape) != 2 or axis not in (0, 1)):
            raise ValueError("axis must be 0 or 1 on a matrix, or None")
        shape = self.shape
        out = E.reduce_sum(self._buf, axis=axis)
        return Tensor._result(out, (self,), lambda g: (
            g if g.shape == shape else E.broadcast(g, shape),))

    def mean(self, axis=None):
        total = self.sum(axis)
        return total / (self.numel() if axis is None else self.shape[axis])


def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad=requires_grad)


def _shape(args):
    return tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) else args


def randn(*shape, requires_grad=False):
    return tensor(_rng.standard_normal(_shape(shape), dtype=np.float32), requires_grad)


def zeros(*shape, requires_grad=False):
    return tensor(np.zeros(_shape(shape), dtype=np.float32), requires_grad)


def ones(*shape, requires_grad=False):
    return tensor(np.ones(_shape(shape), dtype=np.float32), requires_grad)


def matmul(a, b, *, trans_b=False):
    """Dense matrix product, optionally with a transposed right operand."""
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("matmul requires two tensors")
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[int(trans_b)]:
        raise ValueError(f"Incompatible matrix shapes {a.shape} and {b.shape} (trans_b={trans_b})")
    left, right = a._buf, b._buf
    out = E.mm(left, right, trans_b=trans_b)

    def pullback(g):
        da = db = None
        if a.requires_grad:
            da = E.mm(g, right, trans_b=not trans_b)
        if b.requires_grad:
            db = E.mm(g, left, trans_a=True) if trans_b else E.mm(left, g, trans_a=True)
        return da, db

    return Tensor._result(out, (a, b), pullback)


def _linear(x, weight, bias, activation=None):
    """Fused x @ weight.T, row bias and optional activation, with a single VJP."""
    if not all(isinstance(v, Tensor) for v in (x, weight, bias)):
        raise TypeError("Linear expects tensor input, weight and bias")
    a, w = x._buf, weight._buf
    out = E.mm(a, w, trans_b=True, bias=bias._buf, activation=activation)

    def pullback(g):
        db = None
        if activation:
            g, db = _fused.activation_grad(g, out, activation,
                                           bias.shape if bias.requires_grad else None)
        elif bias.requires_grad:
            db = _unbroadcast(g, bias.shape)
        dx = E.mm(g, w) if x.requires_grad else None
        dw = E.mm(g, a, trans_a=True) if weight.requires_grad else None
        return dx, dw, db

    return Tensor._result(out, (x, weight, bias), pullback)


def relu(x):
    return x.relu()


def sigmoid(x):
    return x.sigmoid()


def tanh(x):
    return x.tanh()


def mse_loss(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError("mse_loss requires equal shapes. Use (batch, 1) for scalar regression.")
    need_grad = _record.get() and (prediction.requires_grad or target.requires_grad)
    with batch():
        out, grad = _fused.mse(prediction._buf, target._buf, need_grad)

    def pullback(g):
        d = grad if g is None else E.binary("mul", grad, g)
        return d, E.unary("scale", d, -1.0) if target.requires_grad else None

    return Tensor._result(out, (prediction, target), pullback, unit_grad=True)


def _check_labels(a):
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Labels must be nonnegative, finite integers")
    if a.dtype.kind == "f" and not np.all(a == np.floor(a)):
        raise ValueError("Labels must be integer class IDs")
    top = int(a.max())
    if top >= 2**24:
        raise ValueError("Class IDs must be below 2**24 in FP32")
    return top


def cross_entropy(logits, labels):
    """Mean softmax cross-entropy over a batch using unnormalized logits."""
    if len(logits.shape) != 2:
        raise ValueError("Expected logits of shape (batch, classes)")
    n, classes = logits.shape
    if not isinstance(labels, Tensor):
        raw = np.asarray(labels)
        if raw.shape not in ((n,), (n, 1)):
            raise ValueError("Expected one class ID per row")
        maximum = _check_labels(raw)
        labels = tensor(raw)
        labels._label_max = maximum
    if labels.requires_grad or labels.shape not in ((n,), (n, 1)):
        raise ValueError("Expected one constant class ID per row")
    # A constant label tensor is immutable. Validate once, even if reused across epochs.
    if labels._label_max is None:
        labels._label_max = _check_labels(labels.numpy())
    if labels._label_max >= classes:
        raise ValueError(f"Class IDs must lie in [0, {classes})")
    with batch():
        loss, grad = E.cross_entropy(logits._buf, labels._buf)

    def pullback(g):
        return (grad if g is None else E.binary("mul", grad, g),)

    return Tensor._result(loss, (logits,), pullback, unit_grad=True)
