"""FP32 native Vulkan Transformer. No host-side training tensor operations.

Set IRISTENSOR_CUDA_COMPAT=0 before importing iristensor to avoid importing
PyTorch. The optional CPU reference runs in a separate example process.
"""
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

from . import _engine as E
from ._runtime import context, device_info, empty_cache, stats, VulkanError
from ._vk_graph import StepGraph
from ._vk_model import Config, Decoder
from ._vk_plan import plan

__all__ = ['Config','train_vulkan']


def _read_scalar(buf):
    if buf.size != 1:
        raise RuntimeError('Non-scalar host read attempted')
    return float(E.download(buf).item())


def _validation(w):
    acc,loss = map(_read_scalar,w.validate())
    if not (math.isfinite(acc) and 0<=acc<=1.000001 and math.isfinite(loss)):
        raise FloatingPointError('Invalid validation metrics')
    return acc,loss


def _audit(c,w,replay,counts,steps):
    per_step = {
        'mm': 3*(4*c.layers+1), 'vkn_pack': 2*c.layers+1,
        'vkt_embed': 1, 'vkt_index': 1, 'vkt_gather_grad': 1, 'vkt_loss': 1,
        'vka_dot': 2*c.layers, 'vka_rows': 2*c.layers, 'vka_cols': 2*c.layers,
        'vka_softmax': c.layers, 'vka_softmax_grad': c.layers,
        'binary': 2*c.layers, 'bias_grad': c.layers, 'vk_progress': int(replay),
        'vkn_norm512' if c.width==512 else 'vkn_norm': 2*c.layers+1,
        'vkn_dx512' if c.width==512 else 'vkn_dx': 2*c.layers+1,
        'vkn_param_grad4': 2*c.layers+1,
        'vkn_adamw4': len(w.p),  # width and every parameter size are multiples of 64
    }
    for key,count in per_step.items():
        if counts[key]!=steps*count:
            raise RuntimeError(f'{key}: expected {steps*count} dispatches, got {counts[key]}')


def _train(c,output,initial):
    import numpy as np
    start_setup = perf_counter()
    dev = device_info()
    if dev['vendor_id']!=0x8086 or dev['type']!='integrated':
        raise VulkanError('Intel integrated GPU required. Refusing software or CPU execution.')
    print(f"Vulkan  {dev['name']} | {dev['type']} | API {dev['api_version']}",flush=True)
    ctx = context()
    w = Decoder(c,initial)
    params = sum(a.size for a in w.p.values())
    print(f'FP32 | {params:,} parameters | {c.layers} layers | {c.heads} heads | '
          f'{c.batch_size} x {c.seq_len} tokens/step',flush=True)
    t = perf_counter()
    ctx.native_plan,choices = plan(c)
    tuning = perf_counter()-t
    print(f'GEMM selection {tuning:.2f}s | '
          f'{dict(Counter(x["kernel"] for x in choices.values()))}',flush=True)
    update_loss = None
    if c.warmup:
        print(f'Warming up {c.warmup} steps before resetting weights and moments',flush=True)
        for i in range(c.warmup):
            warm_loss = w.train_step(i%c.steps)
            if i==1:
                update_loss = _read_scalar(warm_loss)
                if not math.isfinite(update_loss):
                    raise FloatingPointError('Warmup loss after one update is non-finite')
        w.reset()
    initial_accuracy,initial_loss = _validation(w)
    print(f'Initial validation | loss {initial_loss:.5f} | accuracy {initial_accuracy:.3%}',
          flush=True)
    replay = c.replay and ctx.bindings>=5
    if c.replay and not replay:
        print('Device has fewer than 5 compute SSBOs. Using direct Vulkan dispatch.',flush=True)
    elapsed,history = 0.,[]
    with StepGraph() as graph:
        if replay:
            graph.capture_step(w)
        step = graph.run if replay else w.train_step
        base = stats()
        setup = perf_counter()-start_setup
        print(f'Setup {setup:.2f}s | command replay {replay} | starting training',flush=True)
        for lo in range(0,c.steps,c.log_every):
            hi = min(lo+c.log_every,c.steps)
            before = stats()
            start = perf_counter()
            for i in range(lo,hi):
                loss = step(i)  # includes waiting for actual device completion
            dt = perf_counter()-start
            after = stats()
            for k in ('uploads','downloads','tuning_dispatches'):
                if after[k] != before[k]:
                    raise RuntimeError(f'Unexpected host transfer or tuning in training: {k}')
            _audit(c,w,replay,Counter(after['kernels'])-Counter(before['kernels']),hi-lo)
            value = _read_scalar(loss)
            if not math.isfinite(value):
                raise FloatingPointError(f'Non-finite loss at step {hi}')
            elapsed += dt
            rate = c.batch_size*c.seq_len*(hi-lo)/dt
            latency = 1000*dt/(hi-lo)
            history.append(dict(step=hi,loss=value,ms=latency,tokens_s=rate))
            print(f'{hi:5d}/{c.steps} | loss {value:.5f} | {latency:9.2f} ms/step | '
                  f'{rate:,.1f} input tokens/s | {elapsed:.2f} s',flush=True)
        end = stats()
        if replay:
            # Outside measured training. Verify that the replay clock on the
            # device actually visited the intended final batch/AdamW step.
            clock = E.download(graph.clock).view(np.uint32).tolist()
            if clock != [c.steps,(c.steps-1)*c.batch_size*(c.seq_len+1)]:
                raise RuntimeError(f'Incorrect replay clock {clock}. Retry with --no-replay')
    kernels = dict(Counter(end['kernels'])-Counter(base['kernels']))
    uploads = end['uploaded_bytes']-base['uploaded_bytes']
    reads = end['downloaded_bytes']-base['downloaded_bytes']
    if uploads or reads!=len(history)*4:
        raise RuntimeError('Unexpected training transfer counts')
    acc,val_loss = _validation(w)
    report = dict(device=dev,config=asdict(c),parameters=params,seconds=elapsed,
                  ms=1000*elapsed/c.steps,rate=c.batch_size*c.seq_len*c.steps/elapsed,
                  initial_accuracy=initial_accuracy,initial_loss=initial_loss,
                  after_one_update_loss=update_loss,
                  validation_loss=val_loss,accuracy=acc,history=history,kernels=kernels,
                  tuning_seconds=tuning,setup_seconds=setup,gemm=choices,replay=replay,
                  allocated_at_start_bytes=base['allocated_bytes'],
                  submits=end['submits']-base['submits'],
                  training_upload_bytes=uploads,training_log_read_bytes=reads,
                  training_nonlog_read_bytes=reads-4*len(history))
    print(f'Training uploads {uploads} B | loss logs {reads} B | '
          f'validation loss {val_loss:.5f} | accuracy {acc:.3%}',flush=True)
    output = Path(output) if output is not None else Path(tempfile.mkdtemp(prefix='iris_vk_',dir='.'))
    output.mkdir(parents=True,exist_ok=True)
    weights = dict(w.p)
    if w.prior is not None:
        weights['lag_prior'] = w.prior
    with (output/'vulkan.npz').open('xb') as f:
        np.savez(f,**{k:E.download(v) for k,v in weights.items()})
    with (output/'vulkan.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('Saved weights and metrics in',output.resolve())
    return report


def train_vulkan(config=None, *, output=None, initial=None):
    """Train on Intel integrated graphics. The optional initial NPZ is the
    pre-training CPU comparison snapshot. Use a fresh output directory.
    """
    c = Config() if config is None else config
    if not isinstance(c,Config):
        raise TypeError('Expected vk_transformer.Config')
    if output is not None:
        folder = Path(output)
        if any((folder/name).exists() for name in ('vulkan.npz','vulkan.json')):
            raise FileExistsError('Choose a fresh output directory')
    ctx = context()
    with ctx.lock:
        if ctx.depth:
            raise RuntimeError('Call train_vulkan outside an active batch')
        old = ctx.cache_limit,ctx.cache_count_limit,ctx.native_plan
        ctx.cache_limit,ctx.cache_count_limit = 896*1024**2,384
        try:
            return _train(c,output,initial)
        finally:
            ctx.cache_limit,ctx.cache_count_limit,ctx.native_plan = old
            empty_cache()
