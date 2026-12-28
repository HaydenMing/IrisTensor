"""PyTorch 与 IrisTensor 的可选桥接层。

    from iristensor.torch_bridge import convert
    model = convert(model.cpu().float())

PyTorch 的参数、梯度及输出仍是 CPU float32 张量。仅通过本模块的
matmul、batched_matmul、linear、Linear、Conv2d 的前后向矩阵乘法走 Vulkan。
标准线性层和卷积的偏置在 Vulkan 矩阵乘法内相加。卷积的展开与折叠、
未融合的偏置梯度及其他 PyTorch 算子仍在 CPU 上执行。自动路由的标准
大型 Sequential 全连接网络还可将隐藏层留在 Vulkan 中；其他网络逐层读回，
小矩阵可能比 PyTorch CPU 慢。
适用于 eager 模式，不提供 CUDA 设备、AMP 或编译器后端。
"""
from __future__ import annotations

import warnings
import weakref

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("使用 iristensor.torch_bridge 需要先安装 PyTorch，CPU 版即可。") from exc

from . import _engine as E
from ._runtime import batch

__all__ = ["matmul", "batched_matmul", "linear", "Linear", "Conv2d", "convert", "restore"]


def _check(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} 必须是 torch.Tensor")
    if x.device.type != "cpu" or x.dtype != torch.float32:
        raise TypeError(f"{name} 应为 CPU float32，实际是 {x.device} {x.dtype}，请使用 .cpu().float()")
    if x.layout != torch.strided or x.is_nested or x.numel() == 0:
        raise ValueError(f"{name} 需要非空、稠密的普通张量")


def _upload(x: torch.Tensor):
    # 直接使用着色器的转置标记，避免为常见的 weight.T 复制整个矩阵。
    x = x.detach().resolve_neg()
    transpose = not x.is_contiguous() and x.t().is_contiguous()
    array = (x.t() if transpose else x.contiguous()).numpy()
    return E.upload(array), transpose


def _forward_mm(ctx, a, b, bias, transpose_b, params=None):
    # 普通矩阵乘使用 A @ B。线性层和卷积直接取原权重，执行 A @ W.T，
    # 使得反向可直接生成连续的 dW，无须在 CPU 上再次转置并复制。
    left, ta = _upload(a if params is None else _patches(a, params))
    right, tb = _upload(b)
    offset = _upload(bias)[0] if bias is not None else None
    out = E.mm(left, right, trans_a=ta, trans_b=tb ^ transpose_b, bias=offset)
    if ctx is not None:
        need_a, need_b = ctx.needs_input_grad[:2]
        ctx.params = params
        ctx.transpose_b = transpose_b
        # 让 PyTorch 检测原位修改。只存另一侧梯度需要的原张量。
        ctx.save_for_backward(a if need_b else None, b if need_a else None)
        # 缓存属于本次前向，绝不跨优化器步骤复用。大卷积块按需重建
        # 窗口，避免训练时把整批 im2col 展开矩阵常驻显存。
        cache_left = need_b and (params is None or left.size <= 512 * 1024)
        ctx.cached = ((weakref.ref(a), left, ta) if cache_left else None,
                      (weakref.ref(b), right, tb) if need_a else None)
    return torch.from_numpy(E.download(out))


def _backward_mm(ctx, grad):
    # 必须读取 saved_tensors，不能让 Vulkan 缓存绕过版本检查。若 saved
    # tensor hooks 解包成其他对象，使用解包值；保留图的再次反传也可重传。
    a, b = ctx.saved_tensors
    left, right = ctx.cached
    ctx.cached = (None, None)
    reuse_a = left is not None and left[0]() is a
    reuse_b = right is not None and right[0]() is b
    higher_order = torch.is_grad_enabled()
    if ctx.params is not None and a is not None and (higher_order or not reuse_a):
        a = _patches(a, ctx.params)
    da = db = None
    if higher_order:
        # create_graph=True 时以可微算子构造反向图，保留高阶导数。
        if b is not None:
            da = matmul(grad, b if ctx.transpose_b else b.t())
        if a is not None:
            db = matmul(grad.t(), a) if ctx.transpose_b else matmul(a.t(), grad)
    elif a is not None or b is not None:
        g, tg = _upload(grad)
        if b is not None:
            y, ty = right[1:] if reuse_b else _upload(b)
        if a is not None:
            x, tx = left[1:] if reuse_a else _upload(a)
        # 同一个上游梯度只上传一次，反向的两次矩阵乘合并提交。下载必须在
        # 两次计算记录完毕之后，避免提前等待 GPU。
        with batch():
            if b is not None:
                da = E.mm(g, y, trans_a=tg, trans_b=ty ^ (not ctx.transpose_b))
            if a is not None:
                if ctx.transpose_b:
                    db = E.mm(g, x, trans_a=not tg, trans_b=tx)
                else:
                    db = E.mm(x, g, trans_a=not tx, trans_b=tg)
        if da is not None:
            da = torch.from_numpy(E.download(da))
        if db is not None:
            db = torch.from_numpy(E.download(db))
    dbias = grad.sum(dim=0) if ctx.needs_input_grad[2] else None
    return da, db, dbias


class _Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, bias, transpose_b):
        return _forward_mm(ctx, a, b, bias, transpose_b)

    @staticmethod
    def backward(ctx, grad_output):
        return (*_backward_mm(ctx, grad_output), None)


def _product(a, b, bias=None, transpose_b=False):
    if not torch.is_grad_enabled() or not (
        a.requires_grad or b.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return _forward_mm(None, a, b, bias, transpose_b)
    return _Matmul.apply(a, b, bias, transpose_b)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """用 Vulkan 计算两个非空二维 CPU float32 张量的乘积，支持反向传播。"""
    _check(a, "a")
    _check(b, "b")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul 需要二维矩阵 (m,k) 和 (k,n)，收到 {tuple(a.shape)} 和 {tuple(b.shape)}")
    return _product(a, b)


def _upload_group(x):
    # expand 和 sum 的梯度常沿 batch 共享同一片内存。
    if x.stride(0) == 0:
        return [_upload(x[0])] * x.shape[0]
    return [_upload(item) for item in x.unbind()]


def _record_group(left, right, transpose_a=False, transpose_b=False):
    return [E.mm(a, b, trans_a=ta ^ transpose_a, trans_b=tb ^ transpose_b)
            for (a, ta), (b, tb) in zip(left, right)]


def _read_group(results):
    if results is None:
        return None
    return torch.stack([torch.from_numpy(E.download(out)) for out in results])


class _GroupedMM(torch.autograd.Function):
    """将一组独立二维矩阵乘放入同一批 Vulkan 命令，不在单个乘积后等待。"""

    @staticmethod
    def forward(ctx, a, b, cache):
        left, right = _upload_group(a), _upload_group(b)
        with batch():
            out = _record_group(left, right)
        need_a, need_b = ctx.needs_input_grad[:2]
        ctx.save_for_backward(a if need_b else None, b if need_a else None)
        ctx.cached = ((weakref.ref(a), left) if need_b and cache else None,
                      (weakref.ref(b), right) if need_a and cache else None)
        return _read_group(out)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        left, right = ctx.cached
        ctx.cached = (None, None)
        if torch.is_grad_enabled():
            da = _batch_product(grad, b.transpose(-1, -2)) if b is not None else None
            db = _batch_product(a.transpose(-1, -2), grad) if a is not None else None
            return da, db, None
        g = _upload_group(grad)
        if a is not None:
            left = left[1] if left is not None and left[0]() is a else _upload_group(a)
        if b is not None:
            right = right[1] if right is not None and right[0]() is b else _upload_group(b)
        with batch():
            da = _record_group(g, right, transpose_b=True) if b is not None else None
            db = _record_group(left, g, transpose_a=True) if a is not None else None
        return _read_group(da), _read_group(db), None


def _batch_product(a, b, cache=None):
    # 控制训练时跨前向保留的缓冲区个数及体积。展开后的多维批次不强制
    # contiguous，以免复制整个广播后的输入。
    if cache is None:
        count = a.numel() // (a.shape[-2] * a.shape[-1])
        cache = count <= 256 and a.numel() + b.numel() <= 16 * 1024**2
    if a.ndim > 3:
        return torch.stack([_batch_product(x, y, cache) for x, y in zip(a.unbind(), b.unbind())])
    n, m, k = a.shape
    cols = b.shape[-1]
    # 每组最多 16 对，反向可放进 32 个 dispatch，超大矩阵缩小分组。
    chunk = max(1, min(16, (8 * 1024**2) // (m*k + k*cols + m*cols)))
    if n <= chunk:
        return _GroupedMM.apply(a, b, cache)
    return torch.cat([_GroupedMM.apply(x, y, cache)
                      for x, y in zip(a.split(chunk), b.split(chunk))], dim=0)


def batched_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """按 torch.matmul 的向量和批次广播规则计算非空 CPU float32 张量。

    共享一侧矩阵时尽可能合并为一次 Vulkan 矩阵乘法。两侧都有独立批次
    时将多对二维着色器运算分组提交。自动求导会累加广播维度上的梯度。
    """
    _check(a, "a")
    _check(b, "b")
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("batched_matmul 不支持标量输入")
    left_vec, right_vec = a.ndim == 1, b.ndim == 1
    if left_vec:
        a = a.unsqueeze(0)
    if right_vec:
        b = b.unsqueeze(-1)
    m, k = a.shape[-2:]
    n = b.shape[-1]
    if k != b.shape[-2]:
        raise ValueError(f"矩阵乘法内维不匹配，收到 {k} 和 {b.shape[-2]}")
    if a.ndim == b.ndim == 2:
        result = matmul(a, b)
    else:
        try:
            batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        except RuntimeError as exc:
            raise ValueError(f"批次维无法广播，收到 {tuple(a.shape[:-2])} 和 {tuple(b.shape[:-2])}") from exc
        shape = (*batch, m, n)
        if b.numel() == k * n:
            result = matmul(a.reshape(-1, k), b.reshape(k, n)).reshape(shape)
        elif a.numel() == m * k:
            # (AB)ᵀ = BᵀAᵀ，将共享左矩阵化为共享右矩阵。
            bt = b.transpose(-1, -2).reshape(-1, k)
            out = matmul(bt, a.reshape(m, k).t()).reshape(*batch, n, m)
            result = out.transpose(-1, -2).contiguous()
        else:
            result = _batch_product(a.expand(*batch, m, k), b.expand(*batch, k, n))
    if left_vec:
        result = result.squeeze(-2)
    if right_vec:
        result = result.squeeze(-1)
    return result


def linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """计算 input @ weight.T + bias。支持一维权重向量或二维权重矩阵。"""
    _check(input, "input")
    _check(weight, "weight")
    if weight.ndim not in (1, 2):
        raise ValueError("linear 的 weight 需要一维向量或二维矩阵")
    if input.ndim < 1 or input.shape[-1] != weight.shape[-1]:
        raise ValueError(f"Linear 输入最后一维应为 {weight.shape[-1]}，收到 {tuple(input.shape)}")
    if bias is not None:
        _check(bias, "bias")
        if bias.ndim and (weight.ndim == 1 or bias.ndim != 1 or bias.numel() not in (1, weight.shape[0])):
            raise ValueError("linear 的偏置需要标量或与输出特征维匹配的一维向量")
    if weight.ndim == 2 and (bias is None or bias.shape == (weight.shape[0],)):
        x = input if input.ndim == 2 else input.reshape(-1, weight.shape[1])
        y = _product(x, weight, bias, transpose_b=True)
        return y if input.ndim == 2 else y.reshape(*input.shape[:-1], weight.shape[0])
    # 非标准标量偏置和一维权重仍使用原来的广播规则。
    out = batched_matmul(input, weight.t())
    return out if bias is None else out + bias


class Linear(nn.Linear):
    """形状规则同 nn.Linear，偏置在 Vulkan 矩阵乘法中相加。"""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        route = vars(self).get("_iristensor_route_output")
        if route:
            from ._compat import _plain
            input = _plain(input)
        y = linear(input, self.weight, self.bias)
        return route(y) if route else y


# 限制每块的展开矩阵及输出矩阵各约 32 MiB。大块反向重建 im2col。
_CONV_TILE_ELEMENTS = 8 * 1024**2


def _check_conv(m):
    if m.groups != 1 or m.padding_mode != "zeros" or isinstance(m.padding, str):
        raise ValueError("Vulkan Conv2d 仅支持 groups=1、padding_mode='zeros' 及整数或二元组 padding")
    for name in ("kernel_size", "dilation", "padding", "stride"):
        values = getattr(m, name)
        minimum = 0 if name == "padding" else 1
        if (len(values) != 2 or any(not isinstance(x, int) or x < minimum for x in values)):
            raise ValueError(f"Conv2d 的 {name} 应为不小于 {minimum} 的整数或二元组")


def _patches(x, params):
    # [N, K, L] -> [N*L, K]，K 是一个窗口内的元素数，L 是每张图的窗口数。
    cols = F.unfold(x, *params)
    return cols.transpose(1, 2).reshape(-1, cols.shape[1])


class _ConvChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, params):
        ctx.input_shape = x.shape
        ctx.channels = weight.shape[0]
        out = _forward_mm(ctx, x, weight, bias, True, params)
        return out.reshape(x.shape[0], -1, ctx.channels)

    @staticmethod
    def backward(ctx, grad_output):
        grad = grad_output.reshape(-1, ctx.channels)
        dx, dw, dbias = _backward_mm(ctx, grad)
        if dx is not None:
            # fold 对重叠窗口的梯度求和，还原 NCHW。
            cols = dx.reshape(ctx.input_shape[0], -1, dx.shape[-1])
            dx = F.fold(cols.transpose(1, 2), ctx.input_shape[-2:], *ctx.params)
        return dx, dw, dbias, None


class Conv2d(nn.Conv2d):
    """非分组二维卷积。支持 CHW 或 NCHW、整数或二元组零填充。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _check_conv(self)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        _check_conv(self)
        route = vars(self).get("_iristensor_route_output")
        if route:
            from ._compat import _plain
            input = _plain(input)
        _check(input, "input")
        _check(self.weight, "weight")
        if self.bias is not None:
            _check(self.bias, "bias")
        if input.ndim not in (3, 4) or input.shape[-3] != self.in_channels:
            raise ValueError(f"Conv2d 需要 CHW 或 NCHW 格式，通道数应为 {self.in_channels}")
        x = input.unsqueeze(0) if input.ndim == 3 else input
        n, _, h, w = x.shape
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        kernel_height = dh * (kh - 1) + 1
        oh = (h + 2 * ph - kernel_height) // sh + 1
        ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if min(oh, ow) < 1:
            raise ValueError("Conv2d 有效卷积核大于填充后的图像")
        weight = self.weight.flatten(1)
        rows = max(1, _CONV_TILE_ELEMENTS // (ow * max(weight.shape)))
        params = self.kernel_size, self.dilation, self.padding, self.stride
        if rows >= oh:
            # 一个块可容纳一张或多张图像。
            parts = [_ConvChunk.apply(batch, weight, self.bias, params) for batch in x.split(rows // oh)]
            y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        else:
            # 单图过大时沿输出行切块。每块的输入要包含卷积核覆盖的边缘。
            params = self.kernel_size, self.dilation, (0, pw), self.stride
            images = []
            for image in x.split(1):
                padded = F.pad(image, (0, 0, ph, ph)) if ph else image
                parts = []
                for start in range(0, oh, rows):
                    stop = (min(start + rows, oh) - 1) * sh + kernel_height
                    strip = padded[:, :, start * sh:stop, :]
                    parts.append(_ConvChunk.apply(strip, weight, self.bias, params))
                images.append(torch.cat(parts, dim=1))
            y = torch.cat(images, dim=0)
        y = y.transpose(1, 2).reshape(n, self.out_channels, oh, ow).contiguous()
        y = y.squeeze(0) if input.ndim == 3 else y
        return route(y) if route else y


def convert(model: nn.Module, *, conv2d: bool = False) -> nn.Module:
    """原地转换标准 nn.Linear，传入 conv2d=True 可同时转换标准 nn.Conv2d。

    不改写自定义子类、函数式 F.linear / F.conv2d、直接使用 weight 的路径
    及全局 PyTorch 行为。重复调用安全，已转换的层不会被还原。
    加载模型可使用原来的 state_dict。建议在开始训练前调用，使用 restore 恢复原类型。
    """
    if not isinstance(model, nn.Module):
        raise TypeError("convert 需要 torch.nn.Module 实例")
    types = (nn.Linear, Linear, nn.Conv2d, Conv2d) if conv2d else (nn.Linear, Linear)
    layers = [m for m in model.modules() if type(m) in types]
    if not layers:
        wanted = "nn.Linear 或 nn.Conv2d" if conv2d else "nn.Linear"
        warnings.warn(f"未找到标准 {wanted} 层，模型未修改。", UserWarning, stacklevel=2)
    # 先完整校验，避免遇到不支持的层时模型已被部分转换。
    for m in layers:
        if isinstance(m, nn.Conv2d):
            _check_conv(m)
        _check(m.weight, "weight")
        if m.bias is not None:
            _check(m.bias, "bias")
        if type(m) in (nn.Linear, nn.Conv2d) and (hasattr(m, "_iristensor_original_class") or
                                                 hasattr(m, "_iristensor_route_output")):
            raise ValueError("层已占用 IrisTensor 转换标记，无法安全转换")
        if "forward" in vars(m):
            raise ValueError(f"该 {type(m).__name__} 的 forward 已被自定义，无法直接转换")
    for m in layers:
        # 同一 Python 对象仅换成无额外状态的子类，保留共享引用、参数、
        # 已注册的 hooks、训练状态以及现有优化器对参数的引用。
        if type(m) in (nn.Linear, nn.Conv2d):
            m._iristensor_original_class = type(m)
            m.__class__ = Linear if type(m) is nn.Linear else Conv2d
    return model


def restore(model: nn.Module) -> nn.Module:
    """仅还原 convert 改写的层，保留参数、共享引用和优化器，返回原模型。

    手动创建的桥接层仍将继续使用 Vulkan。重复调用安全。
    """
    if not isinstance(model, nn.Module):
        raise TypeError("restore 需要 torch.nn.Module 实例")
    for m in model.modules():
        original = vars(m).get("_iristensor_original_class")
        if original is nn.Sequential:
            from ._mlp import Sequential
            if type(m) is Sequential:
                m.__class__ = original
                del m._iristensor_original_class
        elif ((type(m) is Linear and original is nn.Linear) or
                (type(m) is Conv2d and original is nn.Conv2d)):
            m.__class__ = original
            del m._iristensor_original_class
            vars(m).pop("_iristensor_route_output", None)
    return model
