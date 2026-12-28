"""GPU-only token lookup, its adjoint and masked next-token metrics.

The caller uploads float32 token IDs once in [num_batches, B, T+1] order.
Inputs use columns 0..T-1; the target for column t is column t+1. All
functions return Vulkan buffers. Only shape metadata is inspected in Python.
"""
from operator import index as _integer

from . import _engine as E
from ._runtime import Buffer


def _layout(data, index):
    if len(data.shape) != 3 or data.shape[2] < 2:
        raise ValueError("Expected token data [num_batches, B, T+1] with T >= 1.")
    batches, batch_size, stride = data.shape
    index = _integer(index)
    if not 0 <= index < batches:
        raise IndexError("Token batch index is out of range.")
    return batch_size * (stride - 1), stride - 1, index * batch_size * stride


def _embed_layout(data, index, weight, pos):
    rows, steps, offset = _layout(data, index)
    if len(weight.shape) != 2 or pos.shape != (steps, weight.shape[1]):
        raise ValueError("Expected embedding weight [V,D] and positions [T,D].")
    vocab, width = weight.shape
    return rows, steps, offset, vocab, width, 0.0


def embed(data, index, weight, pos):
    """Gather token vectors and add the corresponding trainable position."""
    params = _embed_layout(data, index, weight, pos)
    rows, _, _, _, width, _ = params
    x = Buffer((rows, width))
    data.ctx.run("vkt_embed", (data, weight, pos, x), params,
                 ((width + 127) // 128, rows, 1))
    return x


def embed_backward(dx, data, index, weight, pos):
    """Return gradients of [V,D] and [T,D], including repeated token IDs.

    A tile contains 128 consecutive input rows. Each tile stores one head
    per vocabulary entry and a next pointer per row. The temporary uint
    index uses the same four-byte storage units as float32 buffers. For
    B=4, T=512 and V=512 the whole index requires 40 KiB.
    """
    params = _embed_layout(data, index, weight, pos)
    rows, steps, _, vocab, width, _ = params
    if dx.shape != (rows, width):
        raise ValueError("Expected embedding gradient [B*T,D].")
    tiles = (rows + 127) // 128
    links = Buffer((tiles * vocab + rows,))
    dw, dp = Buffer(weight.shape), Buffer(pos.shape)
    data.ctx.run("vkt_index", (data, links), params, (tiles, 1, 1))
    data.ctx.run("vkt_gather_grad", (dx, links, dw, dp), params,
                 ((width + 127) // 128, vocab + steps, 1))
    return dw, dp


def _metric_layout(logits, data, index, period):
    rows, steps, offset = _layout(data, index)
    if len(logits.shape) != 2 or logits.shape[0] != rows:
        raise ValueError("Expected logits [B*T,V].")
    period = _integer(period)
    if not 1 <= period <= steps:
        raise ValueError("period must satisfy 1 <= period <= T.")
    skip = period - 1
    return rows, steps, offset, logits.shape[1], skip, 0.0


def loss(logits, data, index, period):
    """Mean cross-entropy and its gradient, skipping P-1 targets per sequence."""
    params = _metric_layout(logits, data, index, period)
    rows = params[0]
    losses, grad = Buffer((rows,)), Buffer(logits.shape)
    logits.ctx.run("vkt_loss", (logits, data, losses, grad), params, (rows, 1, 1))
    return E.reduce_sum(losses), grad


def accuracy(logits, data, index, period):
    """Number of correct eligible targets, with ties awarded to the first ID."""
    params = _metric_layout(logits, data, index, period)
    rows = params[0]
    hits = Buffer((rows,))
    logits.ctx.run("vkt_accuracy", (logits, data, hits), params, (rows, 1, 1))
    return E.reduce_sum(hits)
