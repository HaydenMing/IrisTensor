"""Validated device-side SGEMM selection. Never persist operands or results."""
from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import median
import tempfile
import time
import warnings
import numpy as np

from ._runtime import context

_TILES = {"r4": (32, 32, 4), "r8": (64, 32, 4),
          "s4": (32, 32, 16), "r88": (64, 64, 4),
          "xe16": (64, 64, 16), "xe32": (64, 64, 32)}
_SHADERS = Path(__file__).with_name("shaders")
_policy = os.getenv("IRISTENSOR_GEMM", "auto").lower()
_tune = os.getenv("IRISTENSOR_TUNE", "auto").lower()
_winners = {}
_results = {}
_disk = None


def _choices(m, n, k, flag):
    choices = {"ref": ("mm", ((n+7)//8, (m+7)//8, 1))}
    for variant, (tm, tn, tk) in _TILES.items():
        if m % tm or n % tn or k % tk or m//tm > 65535 or n//tn > 65535:
            continue
        name = f"mm_{variant}_{flag}"
        if (_SHADERS / (name + ".spv")).is_file():
            choices[variant] = name, (n//tn, m//tm, 1)
    return choices


def _cache_path(ctx):
    custom = os.environ.get("IRISTENSOR_CACHE_DIR")
    if custom == "off":
        return None
    if custom:
        root = Path(custom)
    else:
        root = Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or
                    Path.home() / ".cache") / "IrisTensor"
    info = ctx.info
    dev = f"{info['vendor_id']:x}-{info['device_id']:x}-{info['driver_version']:x}"
    return root / f"gemm-v050-{dev}.json"


def _load(ctx):
    global _disk
    if _disk is not None:
        return
    _disk = {}
    try:
        path = _cache_path(ctx)
        if path and path.is_file() and path.stat().st_size < 1024**2:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _disk = {k:v for k,v in data.items() if isinstance(k,str)
                         and isinstance(v,str) and (v=="ref" or v in _TILES)}
    except (ValueError, OSError, RuntimeError):
        pass


def _save(ctx):
    tmp = None
    try:
        dest = _cache_path(ctx)
        if dest is None:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False,
                                         encoding="utf-8") as f:
            tmp = Path(f.name)
            json.dump(_disk, f, sort_keys=True)
        os.replace(tmp, dest)
    except (OSError, RuntimeError):
        if tmp:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _view(b):
    return np.frombuffer(b.block.mapping, dtype=np.float32).reshape(b.shape)


def _checkpoints(buffers, params):
    """Compare sparse samples including tile boundaries against FP64 dot products."""
    m, n, k, ep, flag, _ = params
    a, b, out, bias = map(_view, buffers)
    if flag & 1:
        a = a.T
    if flag & 2:
        b = b.T
    rng = np.random.default_rng(903)
    edge = [0, 1, 3, 4, 7, 8, 15, 16, 30, 31]
    if min(m, n) >= 64:
        edge += [32, 33, 47, 48, 62, 63]
    if min(m, n) >= 66:
        edge += [64, 65]
    i = np.r_[edge, m-1, m-2, rng.integers(0,m,20)]
    j = np.r_[edge[::-1], n-1, n-2, rng.integers(0,n,20)]
    sample = np.zeros(i.size, np.float64)
    for pos in range(0,k,4096):
        u = a[i,pos:pos+4096].astype(np.float64)
        v = b[pos:pos+4096,j].T.astype(np.float64)
        sample += np.einsum("ij,ij->i", u, v)
    if ep:
        sample += bias.reshape(-1)[j]
    if ep == 2:
        sample = np.maximum(sample, 0)
    elif ep == 3:
        sample = np.tanh(sample)
    elif ep == 4:
        sample = 1/(1+np.exp(np.clip(-sample,-700,700)))
    def validate():
        return (np.isfinite(sample).all() and
                np.allclose(out[i,j], sample, rtol=4e-4, atol=2e-4))
    def invalidate():
        out[i,j] = np.nan
    return validate, invalidate


def _race(ctx, params, buffers, candidates, repeats=3):
    # A probe's output never escapes. The winning kernel is dispatched normally
    # afterwards, preserving logical stats even when a layer is first used.
    ctx.flush()
    verify, invalidate = _checkpoints(buffers, params)
    timings = {}
    def once(key):
        name, groups = candidates[key]
        start = time.perf_counter_ns()
        ctx.run(name, buffers, params, groups, probe=True)
        ctx.flush()
        return (time.perf_counter_ns() - start) * 1e-6
    for key in candidates:
        # Only skip driver failures at optional pipeline creation time.
        # Submission, synchronization, memory and device-loss errors propagate.
        try:
            ctx.pipeline(candidates[key][0])
        except Exception as exc:
            if key == "ref" or type(exc).__name__ not in (
                    "VkErrorUnknown", "VkErrorFeatureNotPresent", "VkErrorInvalidShaderNv"):
                raise
            warnings.warn(f"Cannot create {key} pipeline: {exc}. Skipping it.", RuntimeWarning)
            continue
        invalidate()
        once(key)  # include compilation in warmup only
        if verify():
            timings[key] = []
        else:
            warnings.warn(f"IrisTensor: {key} failed sampled GEMM accuracy check for "
                          f"{params[:5]}. Skipping candidate.", RuntimeWarning)
    if not timings:
        # E.g., nonfinite/extreme user inputs. Never persist a decision here.
        return 'ref', {}
    order = list(timings)
    for i in range(repeats):
        for key in order[i:] + order[:i]:
            timings[key].append(once(key))
    latency = {k:median(ts) for k,ts in timings.items()}
    return min(latency, key=latency.get), latency


def _select(ctx, params, buffers, force=False, repeats=3):
    m,n,k,ep,flag,_ = params
    key = f"{m}x{n}x{k}-t{flag}-e{ep}"
    if not force and key in _winners:
        return _winners[key]
    choices = _choices(m,n,k,flag)
    answer = "ref"
    if _policy not in ("auto", "ref", *_TILES):
        raise ValueError("IRISTENSOR_GEMM must be one of: " + ", ".join(("auto", "ref", *_TILES)))
    intel = ctx.info["type"] == "integrated" and ctx.info["vendor_id"] == 0x8086
    auto = (_tune in ("on","1","true")) or (_tune == "auto" and intel)
    if len(choices) > 1:
        if _policy != "auto" and not force:
            answer = _policy if _policy in choices else "ref"
        elif force or (auto and 2**21 <= m*n*k <= 2**34):
            _load(ctx)
            if not force and _disk.get(key) in choices:
                answer = _disk[key]
            else:
                answer, times = _race(ctx, params, buffers, choices, repeats)
                if times:
                    _disk[key] = answer
                    _results[key] = dict(times)
                    _save(ctx)
                else:
                    return ("ref", *choices["ref"])
        else:
            answer = next((k for k in ("r8", "r4", "r88", "s4") if k in choices), "ref")
    _winners[key] = (answer, *choices[answer])
    return _winners[key]


def dispatch(a, b, out, bias, params):
    ctx = a.ctx
    buffers = (a, b, out, a if bias is None else bias)
    with ctx.lock:
        _, name, groups = _select(ctx, params, buffers)
        ctx.run(name, buffers, params, groups)


def tuning_info():
    ctx = context()
    with ctx.lock:
        return {k: {"kernel":v[0], "median_ms":dict(_results.get(k, {}))}
                for k, v in _winners.items()}


def tune(*, repeats=3, quick=False):
    """Calibrate frequent (M,N,K,flags,epilogue) cases for batch 512, FP32."""
    from . import _engine as E
    if not isinstance(repeats,int) or not 1 <= repeats <= 20:
        raise ValueError("Choose 1..20 repeats")
    cases = []
    for k,n in [(2048,2048), (2048,1024), (1024,128)]:
        cases.append((512,n,k,2,1))
        if n != 128:
            cases.append((512,n,k,2,3))
        if k != n:
            cases.append((512,k,n,0,0))
        cases.append((n,k,512,1,0))
    cases.extend((n,n,n,0,0) for n in (512,1024,1536,2048))
    if quick:
        cases = [(128,128,128,t,0) for t in range(4)]
    rng = np.random.default_rng(42)
    ctx = context()
    for m,n,k,flag,ep in cases:
        a = E.upload(rng.standard_normal((k,m) if flag & 1 else (m,k),
                                         dtype=np.float32) * np.float32(k**-.5))
        b = E.upload(rng.standard_normal((n,k) if flag & 2 else (k,n), dtype=np.float32))
        bias = E.upload(rng.standard_normal(n, dtype=np.float32)) if ep else a
        out = E.Buffer((m,n))
        with ctx.lock:
            winner, _, _ = _select(ctx, (m,n,k,ep,flag,0.), (a,b,out,bias), True, repeats)
            key = f"{m}x{n}x{k}-t{flag}-e{ep}"
            print(key, "->", winner, {j:round(v,3) for j,v in _results.get(key,{}).items()},
                  "ms", flush=True)
        del a,b,out,bias
    return tuning_info()
