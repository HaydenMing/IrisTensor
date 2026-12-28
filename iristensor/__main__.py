"""Diagnostics and offline examples. Run python -m iristensor --help."""
import argparse
import platform
import statistics
import sys
import time
import traceback

import numpy as np
import iristensor as it


def _device():
    d = it.device_info()
    print(f"Selected [{d['index']}] {d['name']} | {d['type']} | Vulkan {d['api_version']}")
    print(f"Vendor 0x{d['vendor_id']:04X} | storage buffer limit {d['max_buffer_bytes']/2**20:.1f} MiB")
    if d['type'] == 'cpu':
        print("WARNING: software Vulkan running on CPU. This does NOT verify a hardware GPU.")
    elif d['type'] == 'integrated' and d['vendor_id'] == 0x8086:
        print("Intel integrated GPU selected.")


def list_all():
    print(f"IrisTensor {it.__version__} | Python {platform.python_version()} | "
          f"NumPy {np.__version__} | {platform.system()} {platform.machine()}")
    for d in it.list_devices():
        print(f"  [{d['index']}] {d['name']} | {d['type']} | vendor=0x{d['vendor_id']:04X} | "
              f"Vulkan {d['api_version']} | compute={d['compute']}")


def check():
    list_all()
    _device()
    rng = np.random.default_rng(9)
    a = rng.standard_normal((23, 17), dtype=np.float32)
    b = rng.standard_normal((17, 11), dtype=np.float32)
    x, w = it.tensor(a, True), it.tensor(b, True)
    out = x @ w
    y = a @ b
    np.testing.assert_allclose(out.numpy(), y, rtol=5e-5, atol=2e-5)
    loss = (out**2).mean()
    loss.backward()
    grad = 2*y/y.size
    np.testing.assert_allclose(x.grad.numpy(), grad @ b.T, rtol=5e-5, atol=2e-5)
    np.testing.assert_allclose(w.grad.numpy(), a.T @ grad, rtol=5e-5, atol=2e-5)
    print("PASS  matrix multiply and both gradients vs NumPy")
    labels = rng.integers(0, 11, len(a))
    scores = it.tensor(y, True)
    ce = it.cross_entropy(scores, labels)
    ce.backward()
    probs = np.exp(y-y.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    ref_loss = -np.log(probs[np.arange(len(a)), labels]).mean()
    np.testing.assert_allclose(ce.item(), ref_loss, rtol=5e-5, atol=2e-5)
    probs[np.arange(len(a)), labels] -= 1
    np.testing.assert_allclose(scores.grad.numpy(), probs/len(a), rtol=5e-5, atol=2e-5)
    print("PASS  cross entropy and gradient vs NumPy")
    print("PASS  Vulkan compute dispatches:", it.stats()["dispatches"])


def cuda_check():
    """Compare a real .cuda() training step with an unpatched CPU execution."""
    result = it.cuda_compat_status()
    print("PyTorch compatibility:", result["reason"])
    if not result["enabled"]:
        raise RuntimeError("The IrisTensor compatibility layer is inactive. "
                           "Check your PyTorch installation, GPU and driver.")
    import copy
    import torch
    from torch import nn
    print("PyTorch", torch.__version__, "| native CUDA available:", torch.cuda.is_available())
    _device()
    torch.manual_seed(31)
    reference = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    net = copy.deepcopy(reference).cuda()
    x = torch.randn(16, 8)
    y = torch.arange(16) % 3
    ref_opt = torch.optim.Adam(reference.parameters(), lr=1e-3)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    expected = nn.CrossEntropyLoss()(reference(x), y)
    expected.backward()
    ref_opt.step()

    def count():
        return it.stats()["kernels"].get("mm", 0)

    optimizer.zero_grad()
    start = count()
    loss = nn.CrossEntropyLoss().cuda()(net(x.cuda()), y.cuda())
    midpoint = count()
    loss.backward()
    end = count()
    optimizer.step()
    if midpoint - start < 2 or end - midpoint < 3:
        raise RuntimeError("Missing Vulkan dispatches in the PyTorch training step")
    torch.testing.assert_close(loss.detach().cpu(), expected.detach(), rtol=2e-4, atol=3e-5)
    for p, q in zip(net.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=3e-5)
        torch.testing.assert_close(p, q, rtol=2e-4, atol=3e-5)
    print("PASS  .cuda() and Adam vs CPU: loss, gradients and parameters")
    print(f"PASS  Vulkan matrix multiplies: forward={midpoint-start}, backward={end-midpoint}")


def demo(steps=60):
    """Two-layer classification on a reproducible three-class synthetic dataset."""
    _device()
    rng = np.random.default_rng(2026)
    it.manual_seed(12)
    centers = np.array([[-1.5, -1], [1.5, -1], [0, 1.5]], dtype=np.float32)

    def samples(count):
        labels = rng.integers(0, len(centers), count)
        features = centers[labels] + rng.standard_normal((count, 2), dtype=np.float32) * 0.62
        return it.tensor(features), labels

    x, train = samples(384)
    test_x, test_y = samples(192)
    y = it.tensor(train)
    net = it.nn.Sequential(it.nn.Linear(2, 16), it.nn.Tanh(), it.nn.Linear(16, 3))
    opt = it.optim.SGD(net.parameters(), lr=0.1, momentum=0.8)
    print("Synthetic classification | train=384 test=192 | 2 -> 16 -> 3")
    for step in range(steps):
        opt.zero_grad()
        loss = it.cross_entropy(net(x), y)
        if step % 10 == 0:
            print(f"step {step:3d}    train loss {loss.item():.6f}")
        loss.backward()
        opt.step()
    with it.no_grad():
        final = it.cross_entropy(net(x), y).item()
        pred = net(test_x).numpy().argmax(axis=1)
    print(f"step {steps:3d}    train loss {final:.6f}   test accuracy {(pred==test_y).mean():.2%}")
    print("Completed Vulkan dispatches:", it.stats()["kernels"])


def bench(n, repeats):
    _device()
    rng = np.random.default_rng(12)
    a = rng.standard_normal((n, n), dtype=np.float32)/np.sqrt(np.float32(n))
    b = rng.standard_normal((n, n), dtype=np.float32)
    x, y = it.tensor(a), it.tensor(b)
    ref = a @ b
    got = (x @ y).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
    print(f"FP32 {n} x {n} matmul, median of {repeats}, max abs error {np.max(np.abs(ref-got)):.3g}")

    def timing(fn):
        fn()  # warm up before sampling
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter()-start) * 1000)
        return statistics.median(samples)

    cpu = timing(lambda: a @ b)
    resident = timing(lambda: x @ y)
    full = timing(lambda: (it.tensor(a) @ it.tensor(b)).numpy())
    print(f"NumPy CPU                         {cpu:9.3f} ms")
    print(f"Vulkan, inputs already on device  {resident:9.3f} ms")
    print(f"Vulkan, with uploads and readback {full:9.3f} ms")
    print("Vulkan timings include Python dispatch and waiting for completion.")
    print("Results describe this matrix size and local BLAS / driver configuration only.")


def main():
    parser = argparse.ArgumentParser(description="IrisTensor Vulkan diagnostics and offline examples")
    parser.add_argument("mode", nargs="?", default="check", choices=["list", "check", "cuda-check", "demo", "bench", "tune"])
    parser.add_argument("--size", type=int, default=512, help="bench: square matrix width (1 to 4096)")
    parser.add_argument("--repeats", type=int, default=5, help="bench: number of measured repeats")
    parser.add_argument("--quick", action="store_true", help="tune only four 128x128 cases")
    parser.add_argument("--debug", action="store_true", help="print Python traceback on failure")
    args = parser.parse_args()
    if not (1 <= args.size <= 4096 and 1 <= args.repeats <= 100):
        parser.error("--size must be 1..4096 and --repeats must be 1..100")
    try:
        if args.mode == 'tune':
            _device()
            it.tune(repeats=min(args.repeats, 20), quick=args.quick)
        elif args.mode == 'bench':
            bench(args.size, args.repeats)
        else:
            {"list": list_all, "check": check, "demo": demo, "cuda-check": cuda_check}[args.mode]()
    except Exception as e:
        print(f"FAIL  {type(e).__name__}: {e}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        print("Run 'python -m iristensor list' to inspect the driver. "
              "No automatic CPU fallback is performed.", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
