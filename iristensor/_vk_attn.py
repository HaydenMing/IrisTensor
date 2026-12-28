"""FP32 causal attention on Vulkan, with packed QKV and 64 features per head.

The score grid contains only causal 32x32 tiles. Products with per-head
features use 16x64 tiles. Workgroup Z indexes (batch, head), in that order.
Projection, residuals and dropout are outside this operator. Only tensor
shapes and strides pass through Python.
"""
from operator import index
from typing import NamedTuple

from ._runtime import Buffer, batch


_HEAD = 64
_SCALE = 0.125  # 1 / sqrt(64)


class _Cache(NamedTuple):
    qkv: Buffer
    probabilities: Buffer
    b: int
    t: int
    h: int


def _check(buf, shape, name):
    if not isinstance(buf, Buffer):
        raise TypeError(f"{name} must be a Vulkan Buffer")
    if buf.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {buf.shape}")


def _lower_grid(tiles, planes):
    # Pair a short tile row with a long one (the longest stands alone
    # for odd tile counts). The product is exactly n*(n+1)//2 per head.
    return tiles + 1 - (tiles & 1), (tiles + 1) // 2, planes


def forward(qkv, b, t, h, prior=None):
    """Map (B*T, 3*D) packed Q|K|V rows to (B*T, D) and a backward cache.

    If supplied, prior is a fixed FP32 Vulkan buffer with T entries. Its
    lag r-c is added after scaling QK^T, shared by every batch and head.
    Gradients are returned only for QKV.
    """
    b, t, h = index(b), index(t), index(h)
    if b < 1 or h < 1 or b * h > 65535:
        raise ValueError("Expected positive batch and head counts with B*H <= 65535")
    if not 32 <= t <= 1024 or t % 32:
        raise ValueError("Attention requires 32 <= T <= 1024, divisible by 32")
    d = h * _HEAD
    _check(qkv, (b * t, 3 * d), "qkv")
    if prior is not None:
        _check(prior, (t,), "prior")
    d4 = d // 4  # Shader strides and column offsets count vec4 units.
    packed = 3 * d4
    z = b * h
    tiles = t // 32
    prob = Buffer((b, h, t, t))
    out = Buffer((b * t, d))
    run = qkv.ctx.run
    with batch():
        # Only the lower triangle is needed. Softmax overwrites the scores
        # in-place and explicitly zeros every masked element.
        run("vka_dot", (qkv, qkv, prob), (t, h, packed, packed, d4, _SCALE),
            _lower_grid(tiles, z))
        # Vulkan requires a bound descriptor even for the inactive branch.
        run("vka_softmax", (prob, prior if prior is not None else qkv),
            (t, h, int(prior is not None), 0, 0, _SCALE), (1, t, z))
        run("vka_rows", (prob, qkv, out), (t, h, packed, d4, 2 * d4, _SCALE),
            (1, 2 * tiles, z))
    return out, _Cache(qkv, prob, b, t, h)


def backward(dout, cache):
    """Differentiate the packed attention operator, returning (B*T, 3*D)."""
    if not isinstance(cache, _Cache):
        raise TypeError("Expected the cache returned by attention forward()")
    qkv, prob, b, t, h = cache
    d = h * _HEAD
    _check(dout, (b * t, d), "dout")
    d4 = d // 4
    packed = 3 * d4
    z = b * h
    tiles = t // 32
    ds = Buffer(prob.shape)
    dqkv = Buffer(qkv.shape)
    run = qkv.ctx.run
    with batch():
        # dP = dO V^T. Replace dP by dS, where S denotes UNscaled Q K^T.
        run("vka_dot", (dout, qkv, ds), (t, h, d4, packed, 2 * d4, _SCALE),
            _lower_grid(tiles, z))
        run("vka_softmax_grad", (prob, ds), (t, h, 0, 0, 0, _SCALE), (1, t, z))
        # The following dispatches write disjoint columns of every packed
        # row. Each reduces across all relevant tokens, no atomics required.
        # dQ = dS K
        run("vka_rows", (ds, qkv, dqkv), (t, h, packed, packed, d4, _SCALE),
            (1, 2 * tiles, z))
        # dK = dS^T Q
        run("vka_cols", (ds, qkv, dqkv), (t, h, packed, packed, d4, _SCALE),
            (1, 2 * tiles, z))
        # dV = P^T dO
        run("vka_cols", (prob, dout, dqkv), (t, h, d4, packed, 2 * d4, _SCALE),
            (1, 2 * tiles, z))
    return dqkv
