"""FP32 LayerNorm and private AdamW storage for the Vulkan training loop.

Only tensor shapes and scalar arguments cross this interface. All normalization,
reductions, moment updates and bias corrections run in compute shaders.
"""
from operator import index
from struct import Struct

from ._runtime import Buffer, batch

_F32 = Struct("<f")
_U32 = Struct("<I")


def forward(x, weight, bias):
    """Normalize the last dimension with population variance and epsilon 1e-5."""
    if not x.shape:
        raise ValueError("LayerNorm requires at least one dimension")
    width = x.shape[-1]
    if weight.shape != (width,) or bias.shape != (width,):
        raise ValueError("LayerNorm weight and bias must match the last dimension")
    rows = x.size // width
    out = Buffer(x.shape)
    # Packing the affine vectors leaves bindings for both output and cache.
    # Each cache is a forward snapshot. No division by gamma is ever needed.
    affine = Buffer((2, width))
    # A complete vec4 for each inverse std avoids writes by different workgroups
    # to individual components of a shared word in the vectorized path.
    vector = width == 512
    saved = Buffer((x.size + rows * (4 if vector else 1),))
    with batch():
        x.ctx.run("vkn_pack", (weight, bias, affine), (width, 0, 0, 0, 0, 0.),
                  ((width + 127) // 128, 1, 1))
        x.ctx.run("vkn_norm512" if vector else "vkn_norm", (x, affine, out, saved),
                  (rows, width, 0, 0, 0, 0.), (rows, 1, 1))
    return out, (x.shape, affine, saved)


def backward(dout, cache, residual=None):
    """Return (dx, dweight, dbias). A supplied residual receives residual += dx."""
    shape, affine, saved = cache
    if dout.shape != shape:
        raise ValueError("LayerNorm output gradient must match the forward shape")
    width = shape[-1]
    rows = dout.size // width
    if residual is not None:
        if residual.shape != shape or residual in (dout, affine, saved):
            raise ValueError("LayerNorm residual must be a separate buffer of the input shape")
        dx = residual
    else:
        dx = Buffer(shape)
    dweight, dbias = Buffer((width,)), Buffer((width,))
    params = (rows, width, int(residual is not None), 0, 0, 0.)
    with batch():
        dout.ctx.run("vkn_dx512" if width == 512 else "vkn_dx",
                     (dout, affine, saved, dx), params, (rows, 1, 1))
        kernel = "vkn_param_grad4" if width % 4 == 0 else "vkn_param_grad"
        dout.ctx.run(kernel, (dout, saved, dweight, dbias), params,
                     ((width + 7) // 8, 1, 1))
    return dx, dweight, dbias


def adamw_(param, grad, m, v, step, lr, wd):
    """Update private parameters and moments in place. Pass step=1 to reset."""
    step = index(step)
    if not 1 <= step <= 0xffffffff:
        raise ValueError("AdamW step must be a positive uint32")
    if not (param.shape == grad.shape == m.shape == v.shape):
        raise ValueError("AdamW needs equally shaped parameter, gradient and moments")
    if len({param, grad, m, v}) != 4:
        raise ValueError("AdamW requires four distinct buffers")
    if not (0 <= lr < float("inf") and 0 <= wd < float("inf")):
        raise ValueError("Learning rate and weight decay must be finite and nonnegative")
    # The runtime packs <5If. Reinterpret the scalar decay as its FP32 bits.
    decay_bits, = _U32.unpack(_F32.pack(wd))
    vector = param.size % 4 == 0
    count = param.size // 4 if vector else param.size
    # Each group computes the two correction factors once. Grid-stride loops
    # reuse them across groups of consecutive parameter vectors on large layers.
    groups = min(256, (count + 127) // 128)
    param.ctx.run("vkn_adamw4" if vector else "vkn_adamw", (param, grad, m, v),
                  (count, step, decay_bits, 0, 0, lr), (groups, 1, 1))
