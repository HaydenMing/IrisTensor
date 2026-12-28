"""Small fully-connected network building blocks."""
from math import sqrt
from operator import index

from ._runtime import batch
from .tensor import Tensor, _linear, cross_entropy, matmul, mse_loss, randn, tensor, zeros


class Module:
    """Register trainable tensors and child modules as direct attributes."""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self):
        seen = set()
        for name, obj in vars(self).items():
            if isinstance(obj, Tensor) and obj.requires_grad:
                items = [(name, obj)]
            elif isinstance(obj, Module):
                items = ((name + "." + key, p) for key, p in obj.named_parameters())
            else:
                continue
            for key, p in items:
                if p not in seen:
                    seen.add(p)
                    yield key, p

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self):
        """Copy named arrays to the host, e.g. for np.savez(path, **state)."""
        return {k: p.numpy() for k, p in self.named_parameters()}

    def load_state_dict(self, state):
        """Restore weights in place from named arrays or a NumPy .npz file."""
        params = dict(self.named_parameters())
        if set(state) != set(params):
            raise ValueError("State keys must match named_parameters()")
        inputs = {k: tensor(state[k]) for k in params}
        for k, p in params.items():
            if inputs[k].shape != p.shape:
                raise ValueError(f"Expected {p.shape} for {k}, got {inputs[k].shape}")
        for k, p in params.items():
            p._buf = inputs[k]._buf
            p._version += 1
            p._label_max = None
            p.zero_grad()


class Linear(Module):
    """Compute x @ weight.T + bias. Input shape is (batch, in_features)."""

    def __init__(self, in_features, out_features, bias=True):
        self.in_features = index(in_features)
        self.out_features = index(out_features)
        if self.in_features < 1 or self.out_features < 1:
            raise ValueError("Linear dimensions must be positive")
        # Xavier normal; scale the initial sample before it becomes a trainable leaf.
        self.weight = randn(self.out_features, self.in_features)
        self.weight = self.weight * sqrt(2.0 / (self.in_features + self.out_features))
        self.weight.requires_grad = True
        self.bias = zeros(1, self.out_features, requires_grad=True) if bias else None

    def forward(self, x):
        if self.bias is None:
            return matmul(x, self.weight, trans_b=True)
        return _linear(x, self.weight, self.bias)


class Sequential(Module):
    def __init__(self, *layers):
        self._count = len(layers)
        for i, layer in enumerate(layers):
            if not isinstance(layer, Module):
                raise TypeError("Sequential expects Module instances")
            setattr(self, str(i), layer)

    def __len__(self):
        return self._count

    def __getitem__(self, i):
        return getattr(self, str(range(self._count)[i]))

    def forward(self, x):
        # Only bypass forward for the exact built-in modules. User-defined
        # subclasses and per-instance forward overrides keep their semantics.
        i = 0
        with batch():
            while i < self._count:
                layer = self[i]
                i += 1
                if (type(layer) is Linear and layer.bias is not None
                        and i < self._count and "forward" not in vars(layer)):
                    nxt = self[i]
                    act = _ACTIVATIONS.get(type(nxt))
                    if act and "forward" not in vars(nxt):
                        x = _linear(x, layer.weight, layer.bias, act)
                        i += 1
                        continue
                x = layer(x)
        return x


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


_ACTIVATIONS = {ReLU: "relu", Sigmoid: "sigmoid", Tanh: "tanh"}


class MSELoss(Module):
    forward = staticmethod(mse_loss)


class CrossEntropyLoss(Module):
    forward = staticmethod(cross_entropy)
