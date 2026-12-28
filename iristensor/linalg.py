"""Matrix-free Vulkan solvers for regular FP32 grids."""
import math
import operator
from time import perf_counter

import numpy as np

from . import _engine as E
from ._runtime import batch, context


def _slabs(h, limit, steps):
    # One iteration propagates information by at most one grid edge.
    # Include a halo on both sides, then return only the valid center.
    if h <= limit:
        yield 0, h, 0, h
        return
    stride = limit - 2*steps
    if stride < 1:
        raise ValueError("Too many steps for this row size and device storage limit")
    for i in range(0, h, stride):
        j = min(h, i+stride)
        yield i, j, max(0, i-steps), min(h, j+steps)


def _iterate(ctx, b, dest, offset, steps, params, name):
    src = E.upload(b)
    x, y = E.Buffer(b.shape), E.Buffer(b.shape)
    np.frombuffer(x.block.mapping, dtype=np.float32).fill(0)
    cols, h = params[:2]
    groups = ((cols+31)//32, (h+3)//4, 1)
    ctx.flush()
    start = perf_counter()
    with batch():
        for _ in range(steps):
            ctx.run(name, (x, src, y), params, groups)
            x, y = y, x
    ctx.flush()  # also synchronize if called inside an existing batch
    seconds = perf_counter() - start
    data = np.frombuffer(x.block.mapping, dtype=np.float32).reshape(b.shape)
    np.copyto(dest, data[offset:offset+len(dest)])
    ctx.downloads += 1
    ctx.downloaded_bytes += dest.nbytes
    return seconds


def jacobi2d(rhs, steps=64, diagonal=5.0, *, profile=False):
    """Solve (diagonal*I - 4-neighbor adjacency) x = rhs from zero.

    Outside values are zero. The result is a float32 NumPy array.
    With profile=True return (result, synchronized iteration seconds).
    Large grids may use independent overlapping horizontal slabs when
    maxStorageBufferRange limits a single Vulkan descriptor.
    """
    steps = operator.index(steps)
    diagonal = float(diagonal)
    if steps < 1 or not math.isfinite(diagonal) or not 4 < diagonal <= 1e37:
        raise ValueError("Use steps >= 1 and 4 < diagonal <= 1e37")
    b = np.asarray(rhs, dtype=np.float32, order="C")
    if b.ndim != 2 or not b.size:
        raise ValueError("Expected a nonempty 2-D right-hand side")
    h, w = b.shape
    ctx = context()
    cols, name = (w//4, "jacobi4") if w % 4 == 0 else (w, "jacobi")
    if cols > 32*65535:
        raise ValueError("Grid width exceeds Vulkan dispatch limit")
    cap = min(4*65535, ctx.info["max_buffer_bytes"]//(4*w))
    if h > cap and cap <= 2*steps:
        raise ValueError("Not enough rows fit in the Vulkan buffer for the requested steps")
    result = np.empty_like(b)
    seconds = 0.
    with ctx.lock:
        ctx.pipeline(name)
        for i, j, a, z in _slabs(h, cap, steps):
            params = (cols, z-a, 0, 0, 0, 1./diagonal)
            seconds += _iterate(ctx, b[a:z], result[i:j], i-a, steps, params, name)
    return (result, seconds) if profile else result
