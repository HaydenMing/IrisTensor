"""Intel Iris Xe 原生 Vulkan 多轮训练，适用于 IrisTensor 0.5.0。

python train_transformer_epochs.py                             核显训练 200 轮
python train_transformer_epochs.py --compare --epochs 200      先 CPU 全部轮次，后 Vulkan 全部轮次
python train_transformer_epochs.py --epochs 2 --steps 10       每轮 10 个固定批次
python train_transformer_epochs.py --no-replay                 逐步提交，仍使用 Vulkan

--steps 与 --steps-per-epoch 是同一选项。训练集只生成一次，每轮按相同顺序重用。
每轮记录验证指标并保存最新权重，未保存可断点续训的完整优化器状态。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from types import SimpleNamespace


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="额外运行独立的 PyTorch CPU 基准")
    parser.add_argument("--classic", action="store_true",
                        help="关闭首层滞后先验，位置编码初始标准差恢复为 1")
    parser.add_argument("--no-replay", action="store_false", dest="replay",
                        help="关闭 Vulkan 命令重放")
    parser.add_argument("--tune", choices=("off", "auto", "refresh"), default="auto",
                        help="Vulkan 调优策略，依次为关闭、自动、重新调优")
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数，默认 200")
    parser.add_argument("--steps", "--steps-per-epoch", dest="steps", type=int, default=500,
                        help="每轮的训练批次数，默认 500，所有轮次复用同一训练集")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512, help="32 的倍数，上限 1024")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8, help="每头固定 64 维")
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--period", type=int, default=64, help="合成序列周期，不超过序列长度")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10, help="每隔多少个批次输出训练损失")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="输出父目录，每次自动新建独立子目录")
    return parser.parse_args()


def cpu_reference(options, folder, snapshot):
    """仅 --compare 启动的独立子进程会加载 PyTorch。"""
    import copy
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F

    setup_start = perf_counter()
    c = SimpleNamespace(**options)
    torch.set_num_interop_threads(1)
    torch.manual_seed(c.seed)
    d = c.heads * 64

    # 非持久 mask 不进入初始快照，参数名和形状与 Vulkan 完全一致。
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(d)
            self.n2 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False)
            self.proj = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.ReLU(), nn.Linear(4*d, d))
            self.register_buffer("mask", None, persistent=False)

        def forward(self, x):
            b, t, _ = x.shape
            qkv = self.qkv(self.n1(x)).reshape(b, t, 3, c.heads, 64)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            if self.mask is None:
                h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                # 首层的浮点加性掩码已将未来位置设为负无穷。
                h = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
            x = x + self.proj(h.transpose(1, 2).reshape(b, t, d))
            return x + self.ff(self.n2(x))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(c.vocab_size, d)
            self.pos = nn.Parameter(torch.randn(c.seq_len, d))
            if not c.classic:
                with torch.no_grad():
                    self.pos.mul_(0.1)
            self.blocks = nn.Sequential(*(Block() for _ in range(c.layers)))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, c.vocab_size, bias=False)

        def forward(self, x):
            y = self.blocks(self.emb(x) + self.pos)
            return self.head(self.norm(y)).flatten(0, 1)

    model = Transformer()
    initial = copy.deepcopy(model.state_dict())
    seeds = torch.randint(c.vocab_size, (c.steps+c.val_batches, c.batch_size, c.period))
    data = seeds.repeat(1, 1, c.seq_len//c.period+1)[:, :, :c.seq_len+1].contiguous()

    # 保存训练前的参数和完整批次，Vulkan 从同一起点训练。
    np.savez(snapshot, tokens=data.float().numpy(),
             **{name: value.numpy() for name, value in initial.items()})
    x = data[:, :, :-1].contiguous()
    lag_prior = None
    if not c.classic:
        # 与 vk_prior.comp 一致。只观察前至多 8 个训练输入批次，排除最后
        # 一列目标和全部验证数据。周期参数不参与先验估计。
        sample = x[:min(8, c.steps)]
        t = c.seq_len
        matches = torch.stack([
            (sample[..., :t-lag] == sample[..., lag:]).sum(dtype=torch.int32)
            for lag in range(1, t+1)
        ]).float()
        count = torch.arange(t-1, -1, -1, dtype=torch.float32)
        count.mul_(sample.shape[0] * sample.shape[1])
        strength = ((matches - count / c.vocab_size) / (count + 32.0)).clamp_min_(0.0)
        lag_prior = 12.0 * strength * strength
        # 查询 i 对键 j 的下一词预测间隔为 i-j+1，先验下标为 i-j。
        pos = torch.arange(t)
        offset = pos[:, None] - pos[None, :]
        model.blocks[0].mask = lag_prior[offset.clamp_min(0)].masked_fill_(
            offset < 0, -torch.inf).contiguous()
    y = data[:, :, 1:].clone()
    y[:, :, :c.period-1] = -100
    y = y.flatten(1)

    def reset():
        model.load_state_dict(initial)
        model.train()
        return torch.optim.AdamW(model.parameters(), lr=c.lr,
                                 weight_decay=c.weight_decay, foreach=True)

    def step(i, opt):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[i]), y[i])
        loss.backward()
        opt.step()
        return loss.detach()

    @torch.inference_mode()
    def validate():
        model.eval()
        correct = 0
        loss_sum = 0.
        total = c.val_batches * c.batch_size * (c.seq_len - c.period + 1)
        for i in range(c.steps, c.steps + c.val_batches):
            logits = model(x[i])
            loss_sum += F.cross_entropy(logits, y[i], ignore_index=-100, reduction="sum").item()
            # 被掩码的目标为 -100，不可能与合法词表下标相等。
            correct += (logits.argmax(-1) == y[i]).sum().item()
        if not math.isfinite(loss_sum):
            raise FloatingPointError("CPU 验证损失异常")
        return loss_sum / total, correct / total

    n = os.cpu_count() or 1
    timings, update_checks = {}, {}
    tuning_start = perf_counter()
    if c.warmup:
        for threads in sorted({max(1, n//2), max(1, 3*n//4), n, torch.get_num_threads()}):
            torch.set_num_threads(threads)
            opt = reset()
            step(0, opt)
            samples = []
            for i in range(c.warmup):
                start = perf_counter()
                warm_loss = step((i+1) % c.steps, opt)
                samples.append(perf_counter() - start)
                if i == 0:
                    update_checks[threads] = warm_loss.item()
            timings[threads] = median(samples)
            del opt
    tuning_seconds = perf_counter() - tuning_start if timings else 0.
    best = min(timings, key=timings.get) if timings else n
    torch.set_num_threads(best)
    opt = reset()
    initial_loss, initial_accuracy = validate()
    model.train()
    setup_seconds = perf_counter() - setup_start
    print(f"CPU 使用 {best} 个线程，初始验证损失 {initial_loss:.6f}，"
          f"准确率 {initial_accuracy:.3%}，开始正式训练", flush=True)
    # 正式训练只初始化一次。每轮重复同一批次顺序，延续权重和 AdamW 动量。
    total_steps = c.epochs * c.steps
    elapsed, history, epochs_history = 0., [], []
    for epoch in range(1, c.epochs + 1):
        epoch_seconds = 0.
        for lo in range(0, c.steps, c.log_every):
            hi = min(lo + c.log_every, c.steps)
            start = perf_counter()
            for i in range(lo, hi):
                loss = step(i, opt)
            dt = perf_counter() - start
            epoch_seconds += dt
            global_step = (epoch - 1) * c.steps + hi
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"CPU 第 {epoch} 轮第 {hi} 步损失异常")
            rate = (hi-lo)*c.batch_size*c.seq_len/dt
            ms = 1000*dt/(hi-lo)
            history.append(dict(step=global_step, epoch=epoch, step_in_epoch=hi,
                                loss=value, ms=ms, tokens_s=rate))
            print(f"CPU epoch {epoch}/{c.epochs} | {hi}/{c.steps} | "
                  f"总步数 {global_step}/{total_steps} | loss {value:.5f} | "
                  f"{ms:.2f} ms/步 | {rate:,.1f} tokens/s", flush=True)

        elapsed += epoch_seconds
        validation_loss, accuracy = validate()
        model.train()
        record = dict(epoch=epoch, step=epoch*c.steps, seconds=epoch_seconds,
                      validation_loss=validation_loss, accuracy=accuracy)
        epochs_history.append(record)
        # 同目录内先完整写出再替换，避免中断时损坏上一轮保存的权重。
        checkpoint = model.state_dict()
        if lag_prior is not None:
            checkpoint["lag_prior"] = lag_prior
        pending = folder / "cpu.pt.tmp"
        try:
            torch.save(checkpoint, pending)
            pending.replace(folder / "cpu.pt")
        finally:
            pending.unlink(missing_ok=True)
        with (folder / "cpu_epochs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"CPU epoch {epoch}/{c.epochs} | 本轮训练 {epoch_seconds:.2f} s | "
              f"验证损失 {validation_loss:.6f} | 准确率 {accuracy:.3%}", flush=True)

    result = dict(threads=best, config=options, accuracy=accuracy, seconds=elapsed,
                  after_one_update_loss=update_checks.get(best) if c.warmup>=2 else None,
                  parameters=sum(p.numel() for p in model.parameters()),
                  initial_loss=initial_loss, initial_accuracy=initial_accuracy,
                  validation_loss=validation_loss, setup_seconds=setup_seconds,
                  tuning_seconds=tuning_seconds, thread_median_seconds=timings,
                  ms=1000*elapsed/total_steps, rate=total_steps*c.batch_size*c.seq_len/elapsed,
                  total_steps=total_steps, epochs_history=epochs_history, history=history)
    (folder / "cpu.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                     encoding="utf-8")


def train_vulkan(c, *, epochs, output, initial=None):
    """IrisTensor 0.5.0. Keep a single decoder, optimizer and fixed training set."""
    from iristensor._runtime import context, empty_cache
    ctx = context()
    with ctx.lock:
        if ctx.depth:
            raise RuntimeError("请在 Vulkan batch 外启动训练")
        old = ctx.cache_limit, ctx.cache_count_limit, ctx.native_plan
        ctx.cache_limit, ctx.cache_count_limit = 896 * 1024**2, 384
        try:
            return _vulkan_epochs(ctx, c, epochs, output, initial)
        finally:
            ctx.cache_limit, ctx.cache_count_limit, ctx.native_plan = old
            empty_cache()


def _vulkan_epochs(ctx, c, epochs, output, initial):
    from collections import Counter
    import numpy as np
    from iristensor import _engine as E
    from iristensor._runtime import Buffer, device_info, stats
    from iristensor._vk_graph import StepGraph
    from iristensor._vk_model import Decoder
    from iristensor._vk_plan import plan, seed
    from iristensor.vk_transformer import _read_scalar, _validation, _audit

    class EpochGraph(StepGraph):
        """Separate a resettable token offset from the global AdamW iteration."""
        def capture_step(self, model):
            self.adam_clock = Buffer((2,))
            seed(self.adam_clock, 0, 1, 0, 0, 0.)
            super().capture_step(model)
            self.steps = epochs * c.steps

        def record(self, entries):
            # 0.5.0 originally uses the same clock for token positions and
            # AdamW bias correction. Reuse vk_progress with a zero stride for
            # the optimizer, leaving the original clock on all token kernels.
            super().record(entries)
            segment = self.segments[-1]
            patched = []
            for pipe, blocks, push, grid, name in segment:
                if name in ("vkn_adamw", "vkn_adamw4"):
                    if len(blocks) != 5 or blocks[-1] is not self.clock.block:
                        raise RuntimeError("重放布局不匹配，请添加 --no-replay")
                    blocks = (*blocks[:4], self.adam_clock.block)
                patched.append((pipe, blocks, push, grid, name))
                if name == "vk_progress":
                    patched.append((pipe, (self.adam_clock.block,), bytes(len(push)),
                                    grid, "adam_progress"))
                    self.counts["adam_progress"] += 1
            self.segments[-1] = patched

        def begin_epoch(self, epoch):
            if self.next_step != (epoch-1)*c.steps:
                raise RuntimeError("重放的全局步数不一致")
            # The dataset is unchanged. Reset only its offset, on the device.
            if epoch > 1:
                seed(self.clock, 0, 1, 0, 0, 0.)

        def check_epoch(self, epoch):
            pos = E.download(self.clock).view(np.uint32).tolist()
            opt = E.download(self.adam_clock).view(np.uint32).tolist()
            expected = [c.steps, (c.steps-1)*c.batch_size*(c.seq_len+1)]
            if pos != expected or opt != [epoch*c.steps, 0]:
                raise RuntimeError(f"重放时钟异常 {pos}，{opt}。请添加 --no-replay")

    start_setup = perf_counter()
    device = device_info()
    print(f"Vulkan  {device['name']} | API {device['api_version']}", flush=True)
    model = Decoder(c, initial)
    params = sum(buf.size for buf in model.p.values())
    print(f"FP32 | {params:,} 个参数 | 每步 {c.batch_size*c.seq_len:,} 个词元", flush=True)
    start = perf_counter()
    ctx.native_plan, choices = plan(c)
    tuning = perf_counter()-start
    update_loss = None
    if c.warmup:
        for i in range(c.warmup):
            warm_loss = model.train_step(i % c.steps)
            if i == 1:
                update_loss = _read_scalar(warm_loss)
                if not math.isfinite(update_loss):
                    raise FloatingPointError("Vulkan 预热时损失异常")
        model.reset()
    initial_accuracy, initial_loss = _validation(model)
    print(f"Vulkan 初始验证损失 {initial_loss:.6f}，准确率 {initial_accuracy:.3%}", flush=True)
    replay = c.replay and ctx.bindings >= 5
    total_steps = c.steps * epochs
    history, epochs_history = [], []
    kernels = Counter()
    uploads = reads = submits = 0
    elapsed = 0.
    with EpochGraph() as graph:
        if replay:
            graph.capture_step(model)
        setup = perf_counter()-start_setup
        allocated = stats()["allocated_bytes"]
        print(f"Vulkan 准备 {setup:.2f} 秒，命令重放 {replay}", flush=True)
        for epoch in range(1, epochs+1):
            if replay:
                graph.begin_epoch(epoch)
            offset = (epoch-1)*c.steps
            epoch_seconds = 0.
            base = stats()
            for lo in range(0, c.steps, c.log_every):
                hi = min(lo+c.log_every, c.steps)
                before = stats()
                start = perf_counter()
                if replay:
                    for i in range(lo, hi):
                        loss = graph.run(offset+i)
                else:
                    for i in range(lo, hi):
                        loss = model.train_step(i)
                dt = perf_counter()-start
                after = stats()
                for key in ("uploads", "downloads", "tuning_dispatches"):
                    if after[key] != before[key]:
                        raise RuntimeError(f"训练区间内发生意外传输或调优 {key}")
                counts = Counter(after["kernels"])-Counter(before["kernels"])
                _audit(c, model, replay, counts, hi-lo)
                if replay and counts["adam_progress"] != hi-lo:
                    raise RuntimeError("AdamW 重放步数异常")
                kernels.update(counts)
                value = _read_scalar(loss)
                if not math.isfinite(value):
                    raise FloatingPointError(f"Vulkan 第 {epoch} 轮第 {hi} 步损失异常")
                epoch_seconds += dt
                rate = (hi-lo)*c.batch_size*c.seq_len/dt
                ms = 1000*dt/(hi-lo)
                history.append(dict(step=offset+hi, epoch=epoch, step_in_epoch=hi,
                                    loss=value, ms=ms, tokens_s=rate))
                print(f"Vulkan epoch {epoch}/{epochs} | {hi}/{c.steps} | "
                      f"总步数 {offset+hi}/{total_steps} | loss {value:.5f} | "
                      f"{ms:.2f} ms/步 | {rate:,.1f} tokens/s", flush=True)
            end = stats()
            uploads += end["uploaded_bytes"] - base["uploaded_bytes"]
            reads += end["downloaded_bytes"] - base["downloaded_bytes"]
            submits += end["submits"] - base["submits"]
            if uploads or reads != 4*len(history):
                raise RuntimeError("正式训练传输统计异常")
            if model.step_number != epoch*c.steps:
                raise RuntimeError("优化器的全局步数不一致")
            # Validation, clock checks and disk persistence are outside timing.
            elapsed += epoch_seconds
            if replay:
                graph.check_epoch(epoch)
            accuracy, validation_loss = _validation(model)
            record = dict(epoch=epoch, step=epoch*c.steps, seconds=epoch_seconds,
                          validation_loss=validation_loss, accuracy=accuracy)
            epochs_history.append(record)
            weights = dict(model.p)
            if model.prior is not None:
                weights["lag_prior"] = model.prior
            pending = output / "vulkan.npz.tmp"
            try:
                with pending.open("wb") as f:
                    np.savez(f, **{k: E.download(v) for k, v in weights.items()})
                pending.replace(output / "vulkan.npz")
            finally:
                pending.unlink(missing_ok=True)
            with (output / "vulkan_epochs.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"Vulkan epoch {epoch}/{epochs} | 本轮训练 {epoch_seconds:.2f} s | "
                  f"验证损失 {validation_loss:.6f} | 准确率 {accuracy:.3%}", flush=True)
    result = dict(device=device, config=dict(asdict(c), epochs=epochs),
                  parameters=params, seconds=elapsed, total_steps=total_steps,
                  ms=1000*elapsed/total_steps, rate=c.batch_size*c.seq_len*total_steps/elapsed,
                  initial_accuracy=initial_accuracy, initial_loss=initial_loss,
                  after_one_update_loss=update_loss, validation_loss=validation_loss,
                  accuracy=accuracy, history=history, epochs_history=epochs_history,
                  kernels=dict(kernels), tuning_seconds=tuning, setup_seconds=setup,
                  gemm=choices, replay=replay, allocated_at_start_bytes=allocated, submits=submits,
                  training_upload_bytes=uploads, training_log_read_bytes=reads,
                  training_nonlog_read_bytes=reads-4*len(history))
    (output / "vulkan.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return result


def report(config, folder, cpu, gpu):
    """Compare timed training only, keeping setup and validation separate."""
    print("\n加速比仅按正式训练耗时计算，吞吐量按输入词元计算。")
    print("设备         训练秒数      ms/步       tokens/s    准备秒数    调优秒数")
    runs = [("Vulkan", gpu)] if cpu is None else [("CPU", cpu), ("Vulkan", gpu)]
    for name, r in runs:
        print(f"{name:9} {r['seconds']:10.2f} {r['ms']:10.2f} {r['rate']:14,.1f} "
              f"{r['setup_seconds']:10.2f} {r['tuning_seconds']:10.2f}")
    print("Vulkan 命令重放已" + ("开启" if gpu["replay"] else "关闭"))
    chance = 1.0 / config.vocab_size
    print(f"\n验证集每条序列计入 {config.seq_len-config.period+1} 个目标，"
          f"均匀随机猜测准确率为 {chance:.3%}。")
    for name, r in runs:
        print(f"{name:9} 验证损失 {r['initial_loss']:.6f} → {r['validation_loss']:.6f}，"
              f"准确率 {r['initial_accuracy']:.3%} → {r['accuracy']:.3%}")
        if r["accuracy"] <= min(3 * chance, 0.5):
            print(f"{name} 准确率仍偏低，请同时检查验证损失和训练日志。")
    if cpu is not None:
        if cpu["total_steps"] != gpu["total_steps"]:
            raise RuntimeError("两端的总更新次数不一致")
        gap = abs(cpu["initial_loss"] - gpu["initial_loss"])
        close = math.isclose(cpu["initial_loss"], gpu["initial_loss"],
                             rel_tol=5e-4, abs_tol=5e-5)
        same_count = cpu["parameters"] == gpu["parameters"]
        speedup = cpu["seconds"] / gpu["seconds"]
        print(f"初始验证损失绝对差 {gap:.6g}，"
              f"CPU 参数量 {cpu['parameters']:,}，Vulkan 参数量 {gpu['parameters']:,}。")
        one_gap = None
        update_close = None
        if cpu["after_one_update_loss"] is not None and gpu["after_one_update_loss"] is not None:
            a, b = cpu["after_one_update_loss"], gpu["after_one_update_loss"]
            one_gap = abs(a-b)
            update_close = math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-4)
            print(f"预热时更新一次后的下批损失 CPU {a:.6f}，Vulkan {b:.6f}，差 {one_gap:.6g}。")
        checked = close and same_count and update_close is not False
        if not checked:
            print("起点一致性检查未通过，请先核查快照、掩码和计算结果，再解释加速比。")
        target = 3.0
        verdict = ("达到" if speedup >= target else "未达到") if checked else "一致性存疑，暂不判定"
        print(f"本轮 CPU 基准对应的 3 倍目标为 {cpu['ms']/target:.2f} ms/步。")
        print(f"Vulkan 训练加速比 {speedup:.3f}x，{verdict} 3x 目标。")
        summary = dict(speedup=speedup, target_speedup=target, met_target=(speedup >= target if checked else None),
                       after_one_update_loss_abs_diff=one_gap, after_one_update_close=update_close,
                       target_ms=cpu["ms"]/target, accuracy_gap=abs(cpu["accuracy"]-gpu["accuracy"]),
                       initial_loss_abs_diff=gap, initial_loss_close=close,
                       same_parameter_count=same_count, chance_accuracy=chance)
        (folder / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                                encoding="utf-8")
    print("正式训练区间内上传", gpu["training_upload_bytes"], "字节，非日志读回",
          gpu["training_nonlog_read_bytes"], "字节")


def main():
    args = vars(parse_args())
    compare = args.pop("compare")
    epochs = args.pop("epochs")
    if epochs < 1 or epochs * args["steps"] >= 2**31:
        raise SystemExit("轮数必须为正整数，且总更新次数必须小于 2^31。")
    parent = args.pop("output_dir").expanduser().resolve()

    # 禁用 .cuda() 兼容层，直接使用原生 Vulkan 训练图。
    os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"
    os.environ["IRISTENSOR_DEVICE"] = "intel"
    try:
        import iristensor
        if iristensor.__version__ != "0.5.0":
            raise SystemExit("多轮训练脚本使用 IrisTensor 0.5.0 的内部接口，请安装该版本。")
        from iristensor.vk_transformer import Config
    except ModuleNotFoundError as exc:
        if exc.name not in ("iristensor", "iristensor.vk_transformer"):
            raise
        raise SystemExit("请在当前 Python 环境安装 IrisTensor 0.5.0 的 wheel。") from exc

    try:
        config = Config(**args)
    except TypeError as exc:
        raise SystemExit(f"请核对 IrisTensor 0.5.0 是否已安装。{exc}") from exc
    except ValueError as exc:
        raise SystemExit(f"训练参数错误：{exc}") from exc
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="iris_compare_" if compare else "iris_vk_",
                                   dir=parent))
    print("输出目录", folder, flush=True)
    print(f"每端 {epochs} 轮 × 每轮 {config.steps} 步，共 {epochs*config.steps:,} 次更新。"
          f"固定训练集 {config.steps*config.batch_size:,} 条序列，每轮结束验证并保存最新权重。", flush=True)
    if config.classic:
        print("经典模型，关闭首层滞后先验，位置编码初始标准差为 1。", flush=True)
    else:
        print(f"首层使用前 {min(config.steps, 8)} 个训练输入批次估计的固定滞后先验，"
              "位置编码初始标准差为 0.1。", flush=True)
    cpu = None
    if not compare:
        # 不启动 CPU 训练进程，初始参数和合成序列也由着色器生成。
        gpu = train_vulkan(config, epochs=epochs, output=folder)
    else:
        print("1/2  独立 CPU 训练", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            snapshot = Path(tmp) / "initial.npz"
            proc = mp.get_context("spawn").Process(
                target=cpu_reference, args=(dict(asdict(config), epochs=epochs), folder, snapshot))
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                raise SystemExit("CPU 进程失败，已停止对比。请检查上面的报错和 PyTorch 安装。")
            cpu = json.loads((folder / "cpu.json").read_text(encoding="utf-8"))
            print("2/2  CPU 进程已退出，开始原生 Vulkan 训练", flush=True)
            gpu = train_vulkan(config, epochs=epochs, output=folder, initial=snapshot)

    report(config, folder, cpu, gpu)
    print("各轮验证指标已写入 *_epochs.jsonl，权重文件保留最后一轮。")
    print("输出目录", folder)


if __name__ == "__main__":
    mp.freeze_support()
    main()
