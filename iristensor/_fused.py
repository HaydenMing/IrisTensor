"""Vulkan kernels for native training. Only private optimizer state is mutable."""
from math import sqrt
from struct import Struct

from . import _engine as E
from ._runtime import Buffer

_KIND = {"relu": 1, "sigmoid": 2, "tanh": 3}
_FOUR_F = Struct("<4f")
_FOUR_U = Struct("<4I")


def _groups(n):
    return (n + 127) // 128, 1, 1


def activation_grad(g, output, activation, bias_shape=None):
    """Multiply by the local derivative and optionally sum per-column bias grads."""
    dz = Buffer(g.shape)
    kind = _KIND[activation]
    if bias_shape is None:
        g.ctx.run("act_grad", (g, output, dz), (g.size, kind, 0, 0, 0, 0.), _groups(g.size))
        return dz, None
    m, n = g.shape
    db = Buffer(bias_shape)
    g.ctx.run("bias_grad", (g, output, dz, db), (m, n, kind, 0, 0, 0.), ((n+3)//4, 1, 1))
    return dz, db


def mse(pred, target, need_grad):
    # A single group gives the final result for small vectors. Larger inputs use
    # a second reduction over partials. The descriptor must be valid in both modes.
    groups = min(65535, (pred.size + 1023) // 1024)
    loss = Buffer((groups,))
    grad = Buffer(pred.shape) if need_grad else None
    pred.ctx.run("mse", (pred, target, loss, grad if need_grad else loss),
                 (pred.size, int(need_grad), 0, 0, 0, 1. / pred.size), (groups, 1, 1))
    return (E.reduce_sum(loss) if groups > 1 else loss), grad


def _float_words(a, b, c, d):
    # Four float pushes share the same 24-byte layout as the runtime's <5If.
    return _FOUR_U.unpack(_FOUR_F.pack(a, b, c, d))


def sgd(param, grad, velocity, momentum, decay, lr):
    out = Buffer(param.shape)
    initialized = int(velocity is not None)
    if momentum and not initialized:
        velocity = Buffer(param.shape)
    # Momentum disabled: the shader never accesses binding 3.
    state = velocity if velocity is not None else out
    words = _float_words(momentum, decay, 0., 0.)
    param.ctx.run("sgd", (param, grad, out, state),
                  (param.size, initialized, words[0], words[1], 0, lr), _groups(param.size))
    return out, velocity


def _adam_buffers(param):
    # Two FP32 moments per parameter. Split only if the combined descriptor
    # would exceed maxStorageBufferRange. Each binding's length gives its count.
    limit = min(0x7fffffff // 2, param.ctx.info["max_buffer_bytes"] // 8)
    return [(i, Buffer((min(limit, param.size - i), 2))) for i in range(0, param.size, limit)]


def adam(param, grad, state, betas, decay, lr, eps):
    if state is None:
        step, buffers = 0, _adam_buffers(param)
    else:
        step, buffers = state
    step += 1
    b1, b2 = betas
    # Fold bias correction into two scalars, keeping epsilon outside the sqrt.
    root = sqrt(1.0 - b2**step)
    words = _float_words(1.0 - b1, 1.0 - b2, decay, lr * root / (1.0 - b1**step))
    first = 0x80000000 if step == 1 else 0
    out = Buffer(param.shape)
    for offset, moments in buffers:
        param.ctx.run("adam", (param, grad, out, moments),
                      (offset | first, *words, eps * root), _groups(moments.shape[0]))
    return out, (step, buffers)
