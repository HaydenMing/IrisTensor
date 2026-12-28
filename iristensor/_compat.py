"""Routing for a small subset of eager PyTorch device requests.

This module is only imported if torch is installed. Never register a pretend
CUDA device or change torch.cuda.is_available(). All tensor storage stays CPU.
"""
from __future__ import annotations

import atexit
import functools
import os
import sys
import threading
import warnings
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from . import _runtime as runtime
from . import torch_bridge as bridge

_lock = threading.RLock()
_installed = []
_converted = weakref.WeakValueDictionary()
_used_pid = None
_mm_start = 0
_reason = "not enabled"
_factories = (
    "tensor", "as_tensor", "empty", "empty_like", "zeros", "zeros_like",
    "ones", "ones_like", "rand", "rand_like", "randn", "randn_like",
    "randint", "randint_like", "randperm", "arange", "linspace", "logspace",
    "full", "full_like", "eye",
)


def status():
    return {"enabled": bool(_installed), "reason": _reason}


def _report():
    if os.getpid() != _used_pid:
        return
    ctx = runtime.context()
    n = ctx.counts.get("mm", 0) - _mm_start
    print(f"[IrisTensor] {ctx.info['name']} | completed Vulkan matrix multiplies: {n}",
          file=sys.stderr)
    if not n:
        print("[IrisTensor] No matrix multiply reached Vulkan. Check the model, "
              "device branch and supported operators.", file=sys.stderr)


def _ensure():
    global _used_pid, _mm_start
    if _used_pid == os.getpid():
        return
    with _lock:
        if _used_pid == os.getpid():
            return
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("Use .cuda() in the training loop, outside DataLoader workers.")
        info = runtime.device_info()
        print(f"[IrisTensor] .cuda() -> Vulkan: {info['name']} ({info['type']}). "
              "Supported matrix products use Vulkan; PyTorch storage and other ops use CPU.",
              file=sys.stderr)
        _mm_start = runtime.context().counts.get("mm", 0)
        _used_pid = os.getpid()
        atexit.register(_report)


def _kind(target):
    if isinstance(target, int) and not isinstance(target, bool):
        if target == -1:
            return None
        if target != 0:
            raise ValueError("IrisTensor supports only the single logical device cuda:0.")
        return "cuda"
    if isinstance(target, str):
        if target.split(':', 1)[0] not in ("cuda", "cpu"):
            return None
        target = torch.device(target)
    if not isinstance(target, torch.device):
        return None
    if target.type == "cuda" and target.index not in (None, 0):
        raise ValueError("IrisTensor supports only the single logical device cuda:0.")
    return target.type


def _to_target(args, kwargs):
    return kwargs.get("device", kwargs.get("tensor", args[0] if args else None))


def _replace_device(args, kwargs):
    if "device" in kwargs:
        return args, dict(kwargs, device=torch.device("cpu"))
    return (torch.device("cpu"), *args[1:]), kwargs


def _plain(x):
    return x.as_subclass(torch.Tensor) if isinstance(x, _Routed) else x


def _mark(x):
    if isinstance(x, _Routed):
        return x
    if x.device.type != 'cpu' or x.layout != torch.strided or x.is_nested:
        raise TypeError("IrisTensor .cuda() accepts only dense CPU tensors.")
    return x.as_subclass(_Routed)


def _new_tensor(x):
    # A factory's requires_grad=True result must be a leaf. Only detach newly
    # created leaf tensors; .cuda()/.to() and as_tensor() must preserve history.
    if x.requires_grad and x.is_leaf:
        return _mark(x.detach()).requires_grad_(True)
    return _mark(x)


def _args_pair(args, kwargs, rhs):
    left = args[0] if args else kwargs.get("input")
    right = args[1] if len(args) > 1 else kwargs.get(rhs)
    return _plain(left), _plain(right)


class _Routed(torch.Tensor):
    """CPU tensor with explicit dispatch for supported torch functions."""
    def cpu(self, memory_format=torch.preserve_format):
        return _plain(self).clone(memory_format=memory_format)

    def __reduce_ex__(self, protocol):
        # Checkpoints should be readable by stock torch.load(weights_only=True).
        return _plain(self).__reduce_ex__(protocol)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if not _installed:
            return super().__torch_function__(func, types, args, kw)
        if func in (torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__,
                    torch.mm, torch.Tensor.mm, torch.bmm, torch.Tensor.bmm):
            if kw.get("out") is not None or kw.get("out_dtype") is not None:
                raise NotImplementedError("IrisTensor matmul does not support out= or out_dtype=.")
            bmm = func in (torch.bmm, torch.Tensor.bmm)
            mm = func in (torch.mm, torch.Tensor.mm)
            a, b = _args_pair(args, kw, "mat2" if mm or bmm else "other")
            if bmm and (a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0]):
                raise ValueError("bmm expects 3-D tensors with equal batch size.")
            return _mark(bridge.matmul(a, b) if mm else bridge.batched_matmul(a, b))
        if func in (torch.addmm, torch.Tensor.addmm):
            if kw.get("out") is not None or kw.get("out_dtype") is not None:
                raise NotImplementedError("IrisTensor addmm does not support out= or out_dtype=.")
            base = _plain(args[0] if args else kw.get("input"))
            a = _plain(args[1] if len(args) > 1 else kw.get("mat1"))
            b = _plain(args[2] if len(args) > 2 else kw.get("mat2"))
            if base.dtype != torch.float32:
                raise TypeError("IrisTensor addmm requires float32.")
            alpha, beta = kw.get("alpha", 1), kw.get("beta", 1)
            # Standard addmm with a row bias can use the fused Linear path.
            if (alpha == beta == 1 and a.ndim == b.ndim == 2 and
                    base.shape in ((b.shape[1],), (1, b.shape[1]))):
                return _mark(bridge.linear(a, b.t(), base.reshape(-1)))
            product = bridge.matmul(a, b)
            base = base.expand(product.shape)
            if beta == 0:
                # As in torch.addmm, NaN/Inf in input must be ignored at beta=0.
                base = torch.where(torch.zeros_like(base, dtype=torch.bool), base, 0.)
            return _mark(alpha * product + beta * base)
        if func is F.linear:
            x, weight = _args_pair(args, kw, "weight")
            bias = args[2] if len(args) > 2 else kw.get("bias")
            return _mark(bridge.linear(x, weight, _plain(bias)))
        # PyTorch's default subclass implementation preserves routing on views,
        # elementwise math, activations etc. These operations execute on CPU.
        return super().__torch_function__(func, types, args, kw)


def _cuda_tensor(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
    if device is not None and _kind(device) != "cuda":
        raise ValueError("Expected cuda or cuda:0.")
    _ensure()
    if isinstance(self, _Routed) and memory_format == torch.preserve_format:
        return self
    # Transfers are synchronous. A fresh copy avoids mutating the source CPU
    # tensor through in-place updates on the routed value.
    return _mark(_plain(self).clone(memory_format=memory_format))


def _tensor_to(original):
    @functools.wraps(original)
    def call(self, *args, **kwargs):
        target = _to_target(args, kwargs)
        if isinstance(target, torch.Tensor):
            if isinstance(target, _Routed):
                _ensure()
                kw = dict(kwargs)
                kw.pop("tensor", None)
                out = original(_plain(self), _plain(target), *args[1:], **kw)
                return _mark(out)
            if isinstance(self, _Routed):
                return original(_plain(self), *args, **kwargs)
        kind = _kind(target)
        if kind == "cuda":
            _ensure()
            args, kwargs = _replace_device(args, kwargs)
            raw = _plain(self)
            out = original(raw, *args, **kwargs)
            if out is raw:
                if isinstance(self, _Routed):
                    return self
                out = out.clone()
            return _mark(out)
        if kind is not None and isinstance(self, _Routed):
            plain = _plain(self)
            out = original(plain, *args, **kwargs)
            return out.clone() if out is plain else out
        return original(self, *args, **kwargs)
    return call


def _route_module(model):
    _ensure()
    targets = [m for m in model.modules()
               if type(m) in (nn.Linear, nn.Conv2d, bridge.Linear, bridge.Conv2d)]
    if targets:
        bridge.convert(model, conv2d=True)
        for layer in targets:
            if "_iristensor_original_class" in vars(layer):
                layer._iristensor_route_output = _mark
                _converted[id(layer)] = layer
        if type(model) is nn.Sequential:
            from . import _mlp
            if _mlp.install(model):
                _converted[id(model)] = model
    elif any(True for _ in model.parameters()):
        warnings.warn("No standard Linear or Conv2d found. Only supported operations "
                      "on routed tensors can use Vulkan in this model.", RuntimeWarning,
                      stacklevel=3)
    return model


def _cuda_module(self, device=None):
    if device is not None and _kind(device) != "cuda":
        raise ValueError("Expected cuda or cuda:0.")
    return _route_module(self)


def _module_to(original):
    @functools.wraps(original)
    def call(self, *args, **kwargs):
        target = _to_target(args, kwargs)
        kind = _kind(target)
        if kind == "cuda":
            _ensure()
            dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
            if dtype is not None and dtype != torch.float32:
                raise TypeError("IrisTensor modules require float32.")
            args, kwargs = _replace_device(args, kwargs)
            return _route_module(original(self, *args, **kwargs))
        if isinstance(target, _Routed):
            kw = dict(kwargs)
            kw.pop("tensor", None)
            return _route_module(original(self, _plain(target), *args[1:], **kw))
        if kind == "cpu" or (isinstance(target, torch.Tensor) and target.device.type == "cpu"):
            bridge.restore(self)
        return original(self, *args, **kwargs)
    return call


def _module_cpu(original):
    @functools.wraps(original)
    def call(self):
        return original(bridge.restore(self))
    return call


def _factory(original):
    @functools.wraps(original)
    def call(*args, **kwargs):
        requested = _kind(kwargs.get("device"))
        if requested != "cuda":
            out = original(*args, **kwargs)
            return _plain(out) if requested == "cpu" else out
        _ensure()
        if kwargs.get("out") is not None:
            raise NotImplementedError("IrisTensor factories do not support out=.")
        value = original(*args, **dict(kwargs, device=torch.device("cpu")))
        if original.__name__ == "as_tensor" and args and isinstance(args[0], torch.Tensor):
            return _mark(value.clone() if value is args[0] else value)
        return _new_tensor(value)
    return call


def _patch(owner, name, wrapper):
    original = getattr(owner, name)
    updated = wrapper(original)
    setattr(owner, name, updated)
    _installed.append((owner, name, original, updated))


def enable():
    """Install process-local overrides once, only on a compatible host."""
    global _reason
    with _lock:
        if _installed:
            return True
        if torch.cuda.is_available():
            _reason = "native CUDA available, left unchanged"
            return False
        try:
            devices = runtime.list_devices()
            index = os.environ.get("IRISTENSOR_DEVICE", "intel").strip().lower()
            eligible = any(d["compute"] and (
                (d['type'] == 'integrated' and d["vendor_id"] == 0x8086)
                if index in ("", "intel") else d['index'] == int(index)
            ) for d in devices)
        except Exception as e:
            _reason = f"Vulkan probe failed: {type(e).__name__}: {e}"
            return False
        if not eligible:
            _reason = "no matching Vulkan device (Intel integrated GPU by default)"
            return False
        try:
            _patch(torch.Tensor, "cuda", lambda orig: functools.wraps(orig)(_cuda_tensor))
            _patch(torch.Tensor, "to", _tensor_to)
            _patch(nn.Module, "cuda", lambda orig: functools.wraps(orig)(_cuda_module))
            _patch(nn.Module, "to", _module_to)
            _patch(nn.Module, "cpu", _module_cpu)
            for name in _factories:
                _patch(torch, name, _factory)
        except BaseException:
            disable()
            raise
        _reason = "Vulkan routing for explicit cuda and cuda:0 requests"
        return True


def disable():
    """Remove only our own wrappers, respecting patches later placed by others."""
    global _reason
    with _lock:
        for owner, name, original, current in reversed(_installed):
            if getattr(owner, name) is current:
                setattr(owner, name, original)
        _installed.clear()
        for layer in list(_converted.values()):
            bridge.restore(layer)
        _converted.clear()
        _reason = "disabled"
