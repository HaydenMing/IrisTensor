"""The only host-to-device entry points for IrisTensor FP32 operations."""
import math

import numpy as np

from ._runtime import Buffer

_UNARY = ('relu', 'relu_grad', 'sigmoid', 'sigmoid_grad', 'tanh', 'tanh_grad',
          'scale', 'shift', 'fill', 'sqrt')
_BINARY = ('add', 'sub', 'mul', 'div', 'broadcast')


def upload(data):
    a = np.asarray(data, dtype=np.float32, order="C")
    buf = Buffer(a.shape)
    with buf.ctx.lock:
        buf.block.mapping[:] = memoryview(a).cast("B")
        buf.ctx.uploads += 1
        buf.ctx.uploaded_bytes += buf.block.size
    return buf


def download(buf):
    """Always copy. Never expose a mapping that may later be reused."""
    with buf.ctx.lock:
        buf.ctx.flush()
        buf.ctx.downloads += 1
        buf.ctx.downloaded_bytes += buf.block.size
        return np.frombuffer(buf.block.mapping, dtype=np.float32).reshape(buf.shape).copy()


def mm(a, b, trans_a=False, trans_b=False, bias=None, activation=None):
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError("Expected 2-D buffers")
    m, k = a.shape[::-1] if trans_a else a.shape
    kb, n = b.shape[::-1] if trans_b else b.shape
    if k != kb:
        raise ValueError(f"Matrix inner dimensions differ: {k} vs {kb}")
    flags = int(bool(trans_a)) | (int(bool(trans_b)) << 1)
    out = Buffer((m, n))
    if bias is None:
        if activation is not None:
            raise ValueError("Fused activation requires a bias")
        epilogue = 0
    else:
        if bias.shape not in ((1, n), (n,)):
            raise ValueError("Bias must be one value per output column.")
        epilogue = {None:1, "relu":2, "tanh":3, "sigmoid":4}[activation]
    from ._gemm import dispatch
    dispatch(a, b, out, bias, (m, n, k, epilogue, flags, 0.))
    return out


def unary(op, a, value=0.):
    flag = _UNARY.index(op)
    out = Buffer(a.shape)
    a.ctx.run('unary', (a, None, out), (a.size, 0, 0, 0, flag, float(value)),
              ((a.size+127)//128, 1, 1))
    return out


def _binary(op, a, b, shape):
    flag = _BINARY.index(op)
    col_width = 0
    if math.prod(shape) != b.size and b.size != 1:
        if len(shape) != 2:
            raise ValueError(f"Cannot expand {b.shape} to {shape}")
        m, n = shape
        if b.shape == (m, 1):
            col_width = n
        elif b.shape not in ((n,), (1, n)):
            raise ValueError(f"Cannot expand {b.shape} to {shape}")
    out = Buffer(shape)
    a.ctx.run('binary', (a, b, out), (out.size, b.size, col_width, 0, flag, 0.),
              ((out.size+127)//128, 1, 1))
    return out


def binary(op, a, b):
    return _binary(op, a, b, a.shape)


def broadcast(buf, shape):
    return _binary('broadcast', buf, buf, tuple(shape))


def reduce_sum(a, axis=None):
    if axis is None:
        # Large reductions use multiple workgroups, then reduce the partials.
        # This also bounds the number of serial additions per invocation.
        while a.size > 8192:
            chunk = 1024
            partials = Buffer(((a.size+chunk-1)//chunk,))
            a.ctx.run('sum', (a, None, partials), (a.size, chunk, 0, 0, 3, 0.),
                      (partials.size, 1, 1))
            a = partials
        m, n, flag, shape = 1, a.size, 2, (1,)
    elif axis in (0, 1) and len(a.shape) == 2:
        m, n = a.shape
        flag, shape = int(axis), (1, n) if axis == 0 else (m, 1)
    else:
        raise ValueError("Invalid reduction axis")
    out = Buffer(shape)
    a.ctx.run('sum', (a, None, out), (m, n, 0, 0, flag, 0.), (out.size, 1, 1))
    return out


def cross_entropy(logits, labels):
    """Labels have already been checked by tensor.cross_entropy."""
    m, n = logits.shape
    if labels.size != m:
        raise ValueError("Label count must equal batch size")
    losses = Buffer((m,))
    grad = Buffer(logits.shape)
    logits.ctx.run('ce', (logits, labels, losses, grad), (m, n, 0, 0, 0, 0.), (m, 1, 1))
    return reduce_sum(losses), grad
