# IrisTensor

**Use Intel integrated graphics to accelerate Python workloads without an NVIDIA GPU.**

[简体中文](README.zh-CN.md) · **[User guide](docs/README.md)** · [Download v0.5.0](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0) · [Release notes](RELEASE.md)

> **New to IrisTensor?** [Download the source ZIP with examples and documentation](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip), extract it and open `START_HERE.html`. The [online guide](docs/README.md) takes you from installation and GPU checks through training on a CSV file and loading saved weights.

Many PyTorch examples put a model on the GPU with one call to `.cuda()`. On a laptop with only integrated graphics, those programs often run on the CPU or stop with a CUDA error. IrisTensor gives you a way to use the GPU already in your laptop while keeping familiar Python code.

IrisTensor runs FP32 computations through **Vulkan Compute**, with a focus on **Intel Iris Xe**. There are two ways to use it.

| Starting point | What to do | What runs on the GPU |
| --- | --- | --- |
| A PyTorch program that calls `.cuda()` | Add `import iristensor` at the top | Supported matrix products, including those in the forward and backward passes of linear layers |
| A numerical problem or a new training loop | Use the native `iris.tensor`, `iris.nn` and `iris.optim` APIs | Tensor operations, gradients and parameter updates can share Vulkan buffers across steps |

## Install and check your GPU

On Windows, use 64-bit Python 3.10 or newer and an Intel graphics driver with Vulkan support. Run the following commands in PowerShell. The wheel includes precompiled shaders. Pip installs NumPy and the Vulkan bindings. You can leave CUDA and the Vulkan SDK uninstalled.

```powershell
python -m pip install "https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl"
python -m iristensor list
python -m iristensor check
```

Look for an Intel device with `integrated` and `compute=True` in the list. Then check the `Selected` line in the self-test to confirm which device is doing the work. The test checks matrix multiplication, cross-entropy and gradients against NumPy. By default, IrisTensor reports an error if it cannot find a suitable Intel integrated GPU. It never silently selects a software Vulkan device.

The native API works on its own. For the PyTorch example, a CPU build of PyTorch is sufficient. If you need PyTorch, run `python -m pip install "torch>=2.0"`.

## Keep your PyTorch `.cuda()` calls

The task for this two-layer classifier is to tell whether the top half of a 16×16 grayscale image is brighter than the bottom half. Each row holds one flattened image. A single training step on 512 synthetic images illustrates where the computation runs.

```python
import torch
import iristensor  # The only line added to this PyTorch example

model = torch.nn.Sequential(
    torch.nn.Linear(256, 128),
    torch.nn.ReLU(),
    torch.nn.Linear(128, 2),
).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x = torch.rand(512, 256)
y = (x[:, :128].sum(1) > x[:, 128:].sum(1)).long()
x, y = x.cuda(), y.cuda()

optimizer.zero_grad()
loss = torch.nn.functional.cross_entropy(model(x), y)
loss.backward()
optimizer.step()
print(loss.item())
```

**Did the GPU do any work?** Append these lines to print the selected device and the number of Vulkan matrix products completed in this process.

```python
print(iristensor.device_name())
print(iristensor.stats()["kernels"].get("mm", 0))
```

In a fresh process, the example should report a positive count. For a numerical check, run `python -m iristensor cuda-check`. It counts forward and backward Vulkan calls separately and compares the loss, gradients and parameters after an Adam update with a PyTorch CPU reference.

### When is one import enough?

- The bridge handles **explicit device requests** such as `.cuda()`, `.to("cuda")` and selected `device="cuda"` calls in eager mode for one logical device, `cuda:0`. Supported operations include `@`, `torch.mm`, `torch.bmm`, `torch.matmul`, standard `nn.Linear` and a subset of `nn.Conv2d`. Matrix inputs must be nonempty, dense FP32 tensors.
- For **automatic device selection**, IrisTensor preserves the value of `torch.cuda.is_available()`. Code that checks it and chooses `"cpu"` will skip the bridge. Inspect `iristensor.cuda_compat_status()` to see whether routing is active and why. Native CUDA takes precedence when available.
- PyTorch keeps **tensor storage on the CPU**, so `x.device` can still read `cpu`. In this example, Vulkan handles linear-layer matrix products while the CPU computes the loss and the Adam update. IrisTensor provides no CUDA runtime. CUDA extensions, AMP and multi-GPU communication need separate support.

If your script selects a device automatically, use this check before calling `model.to(device)` and `x.to(device)`.

```python
import torch
import iristensor

use_gpu = torch.cuda.is_available() or iristensor.cuda_compat_status()["enabled"]
device = torch.device("cuda" if use_gpu else "cpu")
```

Importing IrisTensor can change PyTorch entry points throughout the current process. Set `IRISTENSOR_CUDA_COMPAT=0` before importing to opt out. To restore the original entry points later, call `iristensor.disable_cuda_compat()`.

## Work directly with Vulkan

The native tensor API accepts nonempty real scalars, vectors and matrices and stores them in FP32. Use `a @ b` for a matrix product or `iris.matmul(a, b, trans_b=True)` to multiply by the transpose of the right matrix.

### Fit a linear model

Given samples from `y = 2x₁ − x₂ + 0.5`, learn the two coefficients and the intercept. Inputs, parameters and intermediate results stay in Vulkan buffers during training. Only the final parameters need to come back to Python.

```python
import iristensor as iris

iris.manual_seed(42)
x = iris.randn(1024, 2)
y = x @ iris.tensor([[2.0], [-1.0]]) + 0.5
model = iris.nn.Linear(2, 1)
opt = iris.optim.SGD(model.parameters(), lr=0.1)

for step in range(50):
    with iris.batch():
        opt.zero_grad()
        loss = iris.mse_loss(model(x), y)
        loss.backward()
        opt.step()

print(model.weight.numpy(), model.bias.item())
```

Expect weights near `[2, -1]` and a bias near `0.5`. The `iris.batch()` context groups operations and waits for completion when the outermost block exits. Use `.numpy()` to read back an array or `.item()` for a single value. For a classification example, run `python -m iristensor demo`.

### Solve a grid of equations with Jacobi iteration

At each point on a 1024×1024 grid, five times the current value minus the sum of its four neighbors must equal one. Values outside the grid are zero. The solver updates all 1,048,576 unknowns without building a coefficient matrix.

```python
import numpy as np
import iristensor as iris

rhs = np.ones((1024, 1024), dtype=np.float32)
x = iris.jacobi2d(rhs, diagonal=5.0, steps=64)
print(x.shape, x[512, 512])
```

`jacobi2d` starts from zero, runs a fixed number of iterations and returns a NumPy array with the same shape. It supports this two-dimensional five-point stencil with `diagonal > 4`. Check the residual separately if you need a specific tolerance.

## Measure performance on your machine

```powershell
python -m iristensor bench --size 1024 --repeats 5
```

This command checks the FP32 matrix product against NumPy and reports three median timings.

| Output | What it measures |
| --- | --- |
| `NumPy CPU` | One matrix product on the CPU using your local NumPy build |
| `Vulkan, inputs already on device` | The product with inputs in Vulkan buffers and the result ready for another operation |
| `Vulkan, with uploads and readback` | The full round trip from NumPy inputs to a NumPy result |

For a one-off operation on NumPy arrays, compare the first and third rows. If only the second row beats the CPU, try keeping intermediate results on the GPU across several operations. Small matrices and frequent synchronization can favor the CPU. For a training workload, time the whole training step.

### Case study · Transformer training

One Intel Iris Xe user reported **2.915×** the training throughput of a PyTorch CPU baseline on a synthetic sequence task. That run used a specialized Vulkan trainer with the `.cuda()` bridge disabled. It runs the forward pass, gradients and AdamW updates on the GPU. The full configuration and raw logs were unavailable, and the result has yet to be independently reproduced.

The [benchmark guide](docs/transformer.md) covers running CPU and Vulkan sequentially, training for 200 epochs, interpreting validation accuracy and understanding what the timer includes.

## Runnable examples

Run these from the extracted source directory using the Python environment where you installed IrisTensor. Only the third example needs PyTorch.

| Command | What to check |
| --- | --- |
| [`python examples/first_vulkan.py`](examples/first_vulkan.py) | Verify the Intel GPU, the matrix product and a new Vulkan dispatch |
| [`python examples/native_regression.py`](examples/native_regression.py) | Train, validate, save and reload weights, then verify a prediction |
| [`python examples/torch_cuda.py`](examples/torch_cuda.py) | Train a binary classifier and count forward and backward matrix products |
| [`python examples/solve_grid.py`](examples/solve_grid.py) | Solve a 2-D grid iteratively and check the maximum absolute residual with NumPy |

## Source and development

To install from source, [download the repository](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip), extract it and run `python -m pip install .` in the directory containing `pyproject.toml`.

[Tensors and autograd](iristensor/tensor.py) · [Neural networks](iristensor/nn.py) · [Optimizers](iristensor/optim.py) · [Numerical solver](iristensor/linalg.py) · [PyTorch routing](iristensor/_compat.py) · [PyTorch matrix operations](iristensor/torch_bridge.py) · [Vulkan runtime](iristensor/_runtime.py) · [Shaders](iristensor/shaders)
