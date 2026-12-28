"""Fused eager PyTorch MLP for explicitly routed, standard Sequential models."""
from __future__ import annotations

import os
import weakref

import torch
from torch import nn
from torch.nn.modules import module as module_hooks

from . import _engine as E
from . import _fused
from . import torch_bridge as bridge
from ._runtime import batch

_ACT = {nn.ReLU: "relu", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid"}
_HOOKS = ("forward_hooks", "forward_pre_hooks", "backward_hooks", "backward_pre_hooks")
_MIN_ELEMENTS = 65536


def _plan(model, x=None):
    # Recheck on each call. A hook, in-place ReLU, replaced layer or shared
    # weight added after .cuda() must still follow normal PyTorch semantics.
    layers = list(model._modules.values())
    if len(layers) < 3 or len(layers) % 2 == 0:
        return None
    if any(getattr(module_hooks, "_global_" + name, None) for name in _HOOKS):
        return None
    if x is not None:
        if (type(x) is not torch.Tensor or x.device.type != "cpu" or
                x.dtype != torch.float32 or x.layout != torch.strided or
                x.is_nested or x.ndim != 2 or x.numel() < _MIN_ELEMENTS):
            return None
        width = x.shape[1]
    else:
        width = None
    acts, params = [], []
    for i, layer in enumerate([*layers, model]):
        if (layer is None or "forward" in vars(layer) or
                getattr(layer, "_compiled_call_impl", None) is not None or
                any(getattr(layer, "_" + name, None) for name in _HOOKS)):
            return None
        if layer is model:
            continue
        if i % 2:
            if type(layer) not in _ACT or getattr(layer, "inplace", False):
                return None
            acts.append(_ACT[type(layer)])
            continue
        if (type(layer) is not bridge.Linear or
                vars(layer).get("_iristensor_original_class") is not nn.Linear or
                not vars(layer).get("_iristensor_route_output")):
            return None
        w, b = layer.weight, layer.bias
        if any(type(v) is not nn.Parameter or v.device.type != "cpu" or
               v.dtype != torch.float32 or v.layout != torch.strided or
               v.is_nested or not v.numel() or v._backward_hooks for v in (w, b)):
            return None
        if (w.ndim != 2 or b.shape != (w.shape[0],) or
                (width is not None and width != w.shape[1])):
            return None
        width = w.shape[0]
        if x is not None and x.shape[0] * width < _MIN_ELEMENTS:
            return None
        params.extend((w, b))
    if len(set(map(id, params))) != len(params):
        return None
    return (*acts, None), params


def _upload(t):
    return E.upload(t.detach().resolve_neg().contiguous().numpy())


def _forward(acts, values, need):
    inputs, weights = [], []
    out = _upload(values[0])
    with batch():
        for i, act in enumerate(acts):
            j = 2 * i + 1
            w, b = _upload(values[j]), _upload(values[j+1])
            inputs.append(out)
            weights.append(w if any(need[:j]) else None)
            out = E.mm(out, w, trans_b=True, bias=b, activation=act)
    return out, (inputs, weights)


def _higher_order(acts, values, need, grad):
    # Recompute a differentiable graph on PyTorch tensors. Separate aliases
    # keep the local Jacobian well-defined if an input depends on a parameter.
    with torch.enable_grad():
        args = [v.view_as(v) for v in values]
        out = args[0]
        for i, act in enumerate(acts):
            out = bridge.linear(out, args[2*i+1], args[2*i+2])
            if act is not None:
                out = getattr(torch, act)(out)
        grads = iter(torch.autograd.grad(out, [v for v, n in zip(args, need) if n],
                                         grad_outputs=grad, create_graph=True))
        return tuple(next(grads) if n else None for n in need)


class _Network(torch.autograd.Function):
    @staticmethod
    def forward(ctx, acts, *values):
        ctx.acts = acts
        ctx.save_for_backward(*values)
        ctx.refs = tuple(weakref.ref(t) for t in values)
        out, ctx.cache = _forward(acts, values, ctx.needs_input_grad[1:])
        return torch.from_numpy(E.download(out))

    @staticmethod
    def backward(ctx, grad):
        values = ctx.saved_tensors  # Enforce PyTorch's input version checks.
        need = ctx.needs_input_grad[1:]
        cache, ctx.cache = ctx.cache, None
        if torch.is_grad_enabled():
            return (None, *_higher_order(ctx.acts, values, need, grad))
        # Retained graph: rebuild after the first backward released the buffers.
        # If a saved tensor hook unpacked other values, use those, not the cache.
        if cache is None or any(ref() is not v for ref, v in zip(ctx.refs, values)):
            _, cache = _forward(ctx.acts, values, need)
        inputs, weights = cache
        g = _upload(grad)
        results = [None] * len(values)
        with batch():
            for i in reversed(range(len(ctx.acts))):
                j = 2 * i + 1
                act = ctx.acts[i]
                if act is not None:
                    shape = (1, g.shape[1]) if need[j+1] else None
                    g, results[j+1] = _fused.activation_grad(g, inputs[i+1], act, shape)
                elif need[j+1]:
                    results[j+1] = E.reduce_sum(g, axis=0)
                if need[j]:
                    results[j] = E.mm(g, inputs[i], trans_a=True)
                if weights[i] is None:
                    break
                g = E.mm(g, weights[i])
                if i == 0:
                    results[0] = g
        return (None, *(None if buf is None else torch.from_numpy(E.download(buf)).reshape(v.shape)
                        for buf, v in zip(results, values)))


class Sequential(nn.Sequential):
    def forward(self, input):
        from ._compat import _mark, _plain
        if (type(self) is Sequential and vars(self).get("_iristensor_original_class") is nn.Sequential
                and os.getenv("IRISTENSOR_FUSE_MLP", "1").lower() not in ("0", "false", "no", "off")):
            x = _plain(input)
            plan = _plan(self, x)
            if plan is not None:
                acts, params = plan
                return _mark(_Network.apply(acts, x, *params))
        return super().forward(input)


def install(model):
    """Class swap only an eligible, explicitly routed model. No global patch."""
    if (type(model) is nn.Sequential and not hasattr(model, "_iristensor_original_class")
            and _plan(model) is not None):
        model._iristensor_original_class = nn.Sequential
        model.__class__ = Sequential
        return True
    return False
