"""FP32 decoder training with explicit vector-Jacobian products on Vulkan only.

The Python side schedules kernels and owns buffer lifetimes. No torch, no
native-to-PyTorch transitions, no CPU reference probes from the GEMM tuner.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import _engine as E
from . import _fused, _vk_plan
from . import _vk_attn as attn
from . import _vk_norm as norm
from . import _vk_tokens as tokens
from ._runtime import Buffer, batch, context, VulkanError


@dataclass(frozen=True)
class Config:
    batch_size: int = 4
    seq_len: int = 512
    vocab_size: int = 512
    heads: int = 8
    layers: int = 6
    period: int = 64
    steps: int = 500
    val_batches: int = 8
    log_every: int = 10
    warmup: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.01
    seed: int = 42
    classic: bool = False
    tune: str = 'auto'
    replay: bool = True

    @property
    def width(self):
        return self.heads * 64

    @property
    def data_shape(self):
        return (self.steps+self.val_batches, self.batch_size, self.seq_len+1)

    def __post_init__(self):
        for key in ('batch_size','seq_len','vocab_size','heads','layers','period',
                    'steps','val_batches','log_every','warmup','seed'):
            x = getattr(self,key)
            if type(x) is not int or x < (0 if key in ('warmup','seed') else 1):
                raise ValueError(f"Invalid value of {key}")
        if self.tune not in ('off','auto','refresh'):
            raise ValueError('tune must be off, auto or refresh')
        if type(self.classic) is not bool or type(self.replay) is not bool:
            raise ValueError('classic and replay must be boolean')
        if self.seq_len % 32 or self.seq_len > 1024:
            raise ValueError("Use a sequence length from 32 to 1024 in multiples of 32")
        if self.period > self.seq_len or not 2 <= self.vocab_size <= 65535:
            raise ValueError("Invalid period or vocabulary size")
        if self.batch_size*self.seq_len > 65535 or self.heads*self.batch_size > 65535:
            raise ValueError("Grid too large for this attention implementation")
        if self.seed > 0xffffffff or self.steps >= 0x7fffffff:
            raise ValueError("Seed or step number out of range")
        if not 0.0 < self.lr <= 1.0 or not 0.0 <= self.weight_decay <= 1.0:
            raise ValueError("Invalid learning rate or weight decay")


def _layout(c):
    # name, storage shape, distribution, fan_in or fill value
    d, v = c.width, c.vocab_size
    yield 'emb.weight', (v,d), 1, 0
    yield 'pos', (c.seq_len,d), 1, 0
    for i in range(c.layers):
        k = f'blocks.{i}.'
        for ln in ('n1.', 'n2.'):
            yield k+ln+'weight', (d,), 0, 1
            yield k+ln+'bias', (d,), 0, 0
        yield k+'qkv.weight', (3*d,d), 2, d
        for layer, inp, out in (('proj.',d,d),('ff.0.',d,4*d),('ff.2.',4*d,d)):
            yield k+layer+'weight', (out,inp), 2, inp
            yield k+layer+'bias', (out,), 2, inp
    yield 'norm.weight', (d,), 0, 1
    yield 'norm.bias', (d,), 0, 0
    yield 'head.weight', (v,d), 2, d


def _mm(a,b,*,ta=False,tb=False,bias=None,relu=False):
    m,k = a.shape[::-1] if ta else a.shape
    k2,n = b.shape[::-1] if tb else b.shape
    if k != k2 or (bias is not None and bias.shape != (n,)):
        raise ValueError(f"SGEMM shape mismatch {a.shape}, {b.shape}")
    if relu and bias is None:
        raise ValueError("ReLU epilogue needs a bias")
    flags = int(ta) | (int(tb)<<1)
    ep = 2 if relu else int(bias is not None)
    case = (m,n,k,flags,ep)
    y = Buffer((m,n))
    _vk_plan.dispatch(a.ctx.native_plan[case],case,a,b,y,bias)
    return y


def _linear(p,key,x,relu=False):
    return _mm(x,p[key+'.weight'],tb=True,bias=p.get(key+'.bias'),relu=relu)


def _linear_vjp(p,g,key,inp,dy,activation=None):
    weight, bias = key+'.weight', key+'.bias'
    if activation is not None:
        dy,g[bias] = _fused.activation_grad(dy,activation,'relu',p[bias].shape)
    elif bias in p:
        db = E.reduce_sum(dy,axis=0)
        # Only change the metadata of a fresh buffer, no storage access.
        db.shape = p[bias].shape
        g[bias] = db
    g[weight] = _mm(dy,inp,ta=True)
    return _mm(dy,p[weight])


def _ln(p,key,x):
    return norm.forward(x,p[key+'.weight'],p[key+'.bias'])


def _ln_vjp(g,key,dy,cache,residual=None):
    dx,g[key+'.weight'],g[key+'.bias'] = norm.backward(dy,cache,residual=residual)
    return dx


def _block(p,k,x,c,prior=None):
    a,ln1 = _ln(p,k+'n1',x)
    qkv = _linear(p,k+'qkv',a)
    joined,ac = attn.forward(qkv,c.batch_size,c.seq_len,c.heads,prior=prior)
    skip = E.binary('add',x,_linear(p,k+'proj',joined))
    z,ln2 = _ln(p,k+'n2',skip)
    h = _linear(p,k+'ff.0',z,relu=True)
    out = E.binary('add',skip,_linear(p,k+'ff.2',h))
    return out,(a,ln1,joined,ac,z,ln2,h)


def _block_vjp(p,g,k,dy,saved):
    a,ln1,joined,ac,z,ln2,h = saved
    dh = _linear_vjp(p,g,k+'ff.2',h,dy)
    dz = _linear_vjp(p,g,k+'ff.0',z,dh,activation=h)
    ds = _ln_vjp(g,k+'n2',dz,ln2,residual=dy)
    dj = _linear_vjp(p,g,k+'proj',joined,ds)
    dqkv = attn.backward(dj,ac)
    da = _linear_vjp(p,g,k+'qkv',a,dqkv)
    return _ln_vjp(g,k+'n1',da,ln1,residual=ds)


class Decoder:
    """One process, one Vulkan context. Parameters and optimizer buffers are private."""
    def __init__(self,c,initial=None):
        ctx = context()
        if ctx.info['vendor_id'] != 0x8086 or ctx.info['type'] != 'integrated':
            raise VulkanError('This trainer requires a physical Intel integrated GPU')
        self.c,self.initial = c,initial
        self.spec = tuple(_layout(c))
        limit = ctx.info['max_buffer_bytes']
        b,t,h,d = c.batch_size,c.seq_len,c.heads,c.width
        largest = max(b*h*t*t,4*b*t*d,4*d*d,c.vocab_size*d,b*t*c.vocab_size,
                      (c.steps+c.val_batches)*b*(t+1))
        if largest*4 > limit:
            raise ValueError(f"One buffer requires {largest*4} bytes, limit {limit}. Reduce sizes.")
        self.p = {name:Buffer(shape) for name,shape,_,_ in self.spec}
        self.data = Buffer(c.data_shape)
        self.states = {k:(Buffer(v.shape),Buffer(v.shape)) for k,v in self.p.items()}
        self.reset()
        self.prior = None
        if not c.classic:
            # Frozen empirical relative-position bias, independent of period.
            # Only complete INPUT windows of early training batches contribute.
            self.prior = Buffer((t,))
            ctx.run('vk_prior',(self.data,self.prior),
                    (t,b*min(8,c.steps),c.vocab_size,0,0,12.0),(t,1,1))

    def reset(self):
        # At step 1 the AdamW shader overwrites uninitialized/old moments.
        self.step_number = 0
        c = self.c
        if self.initial is not None:
            # Optional serial comparison imports the CPU baseline's starting snapshot.
            import numpy as np
            with np.load(self.initial,allow_pickle=False) as snapshot:
                for name,buf in [*self.p.items(),('tokens',self.data)]:
                    arr = snapshot[name]
                    if arr.shape != buf.shape or arr.dtype != np.float32:
                        raise ValueError(f"Invalid starting snapshot for {name}")
                    if name == 'tokens' and not ((arr>=0)&(arr<c.vocab_size)&(arr==np.floor(arr))).all():
                        raise ValueError("Invalid token IDs in starting snapshot")
                    with buf.ctx.lock:
                        buf.ctx.flush()
                        buf.block.mapping[:] = memoryview(np.ascontiguousarray(arr)).cast('B')
                        buf.ctx.uploads += 1
                        buf.ctx.uploaded_bytes += buf.block.size
            return
        with batch():
            _vk_plan.seed(self.data,3,c.seq_len+1,c.period,c.seed,c.vocab_size)
            for i,(name,shape,kind,v) in enumerate(self.spec,1):
                stream = (c.seed + i*0x9e3779b9) & 0xffffffff
                scale = 0.1 if name=='pos' and not c.classic else 1.
                _vk_plan.seed(self.p[name],kind,v if kind==2 else 1,0,stream,
                              v if kind==0 else scale)

    def _forward(self,index,training):
        c,p = self.c,self.p
        if not 0 <= index < c.data_shape[0]:
            raise IndexError("Batch outside resident dataset")
        x = tokens.embed(self.data,index,p['emb.weight'],p['pos'])
        tape = []
        for i in range(c.layers):
            x,cache = _block(p,f'blocks.{i}.',x,c,self.prior if i==0 else None)
            if training:
                tape.append(cache)
            del cache
        final,ln = _ln(p,'norm',x)
        return _linear(p,'head',final),final,ln,tape

    def train_step(self,index):
        c,p = self.c,self.p
        with batch():
            logits,final,ln,tape = self._forward(index,True)
            loss,dlogits = tokens.loss(logits,self.data,index,c.period)
            g = {}
            dy = _linear_vjp(p,g,'head',final,dlogits)
            dx = _ln_vjp(g,'norm',dy,ln)
            for i in reversed(range(c.layers)):
                dx = _block_vjp(p,g,f'blocks.{i}.',dx,tape.pop())
            g['emb.weight'],g['pos'] = tokens.embed_backward(
                dx,self.data,index,p['emb.weight'],p['pos'])
            if p.keys()!=g.keys() or any(g[k].shape!=p[k].shape for k in p):
                raise RuntimeError('Missing or mismatched parameter gradient')
            self.step_number += 1
            for name,param in p.items():
                norm.adamw_(param,g[name],*self.states[name],self.step_number,c.lr,c.weight_decay)
        return loss

    def validate(self):
        c=self.c
        total=loss_sum=None
        with batch():
            for index in range(c.steps,c.steps+c.val_batches):
                logits = self._forward(index,False)[0]
                hits = tokens.accuracy(logits,self.data,index,c.period)
                mean_loss,_ = tokens.loss(logits,self.data,index,c.period)
                loss_sum = mean_loss if loss_sum is None else E.binary('add',loss_sum,mean_loss)
                total = hits if total is None else E.binary('add',total,hits)
            samples = c.batch_size*c.val_batches*(c.seq_len-c.period+1)
            out = Buffer((1,))
            total.ctx.run('vk_ratio',(total,out),(samples,0,0,0,0,0.),(1,1,1))
            loss = Buffer((1,))
            total.ctx.run('vk_ratio',(loss_sum,loss),(c.val_batches,0,0,0,0,0.),(1,1,1))
            return out,loss
