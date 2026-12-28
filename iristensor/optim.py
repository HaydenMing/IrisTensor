"""Optimizers operating on device-resident FP32 parameters."""
from math import isfinite

from . import _fused
from ._runtime import batch
from .tensor import Tensor


class _Optimizer:
    def __init__(self, params, lr, weight_decay):
        self.params = list(params)
        if not self.params:
            raise ValueError("Expected at least one parameter")
        if any(not isinstance(p, Tensor) or not p.requires_grad or p._parents or p._freed
               for p in self.params):
            raise ValueError("Expected trainable leaf tensors")
        if len(set(self.params)) != len(self.params):
            raise ValueError("Duplicate parameter")
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        if not all(isfinite(x) and x >= 0 for x in (self.lr, self.weight_decay)):
            raise ValueError("lr and weight_decay must be finite and nonnegative")

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        active = [p for p in self.params if p.grad is not None]
        if not active:
            return
        if any(p.shape != p.grad.shape for p in active):
            raise ValueError("Gradient shape must match the parameter")
        with batch():
            for p in active:
                p._buf = self._update(p)
                p._version += 1
                p._label_max = None


class SGD(_Optimizer):
    """Vanilla SGD with optional momentum and L2 weight decay."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.momentum = float(momentum)
        if not isfinite(self.momentum) or self.momentum < 0:
            raise ValueError("momentum must be finite and nonnegative")
        self._velocity = {}

    def _update(self, p):
        out, velocity = _fused.sgd(p._buf, p.grad._buf, self._velocity.get(p),
                                   self.momentum, self.weight_decay, self.lr)
        if velocity is not None:
            self._velocity[p] = velocity
        return out


class Adam(_Optimizer):
    """Adam with per-parameter bias correction and optional coupled L2 decay."""

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.betas = tuple(map(float, betas))
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ValueError("betas must contain two values in [0, 1)")
        self.eps = float(eps)
        if not isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive")
        self._state = {}

    def _update(self, p):
        out, self._state[p] = _fused.adam(p._buf, p.grad._buf, self._state.get(p),
                                         self.betas, self.weight_decay, self.lr, self.eps)
        return out
