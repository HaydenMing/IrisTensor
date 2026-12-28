"""IrisTensor: a small FP32 neural-network library on Vulkan Compute."""
from ._runtime import batch, synchronize, empty_cache, VulkanError, device_info, device_name, is_available, list_devices, stats
from .tensor import (Tensor, tensor, zeros, ones, randn, manual_seed, matmul,
                     mse_loss, cross_entropy, relu, sigmoid, tanh, no_grad)
from . import nn, optim
from .linalg import jacobi2d
from ._gemm import tune, tuning_info

__version__ = "0.5.0"
__all__ = [
    "jacobi2d", "tune", "tuning_info", "batch", "synchronize", "empty_cache", "convert", "VulkanError", "device_info", "device_name", "is_available", "list_devices", "stats",
    "Tensor", "tensor", "zeros", "ones", "randn", "manual_seed", "matmul",
    "mse_loss", "cross_entropy", "relu", "sigmoid", "tanh", "no_grad", "nn", "optim",
]


def convert(model, *, conv2d=False):
    """Opt into Vulkan matmuls for standard PyTorch Linear and optionally Conv2d.

    This modifies the supplied model in place.
    See iristensor.torch_bridge.convert for details and limitations.
    """
    from .torch_bridge import convert as _convert
    return _convert(model, conv2d=conv2d)


def cuda_compat_status():
    """Whether the optional eager PyTorch import-time routing is installed."""
    return _compat_module.status() if _compat_module else {"enabled": False, "reason": _compat_reason}


def enable_cuda_compat():
    """Enable supported PyTorch CUDA-call redirects, without overriding real CUDA."""
    global _compat_module, _compat_reason
    if _compat_module is None:
        try:
            from . import _compat as compat
        except ModuleNotFoundError as e:
            if e.name != 'torch':
                raise
            _compat_reason = "PyTorch is not installed"
            return False
        _compat_module = compat
    return _compat_module.enable()


def disable_cuda_compat():
    """Restore the original PyTorch Python entry points in this process."""
    if _compat_module:
        _compat_module.disable()


__all__ += ['cuda_compat_status', 'enable_cuda_compat', 'disable_cuda_compat']
_compat_module = None
_compat_reason = "disabled by IRISTENSOR_CUDA_COMPAT"
import os as _os
if _os.environ.get("IRISTENSOR_CUDA_COMPAT", "1").lower() not in ("0", "off", "false", "no"):
    enable_cuda_compat()
