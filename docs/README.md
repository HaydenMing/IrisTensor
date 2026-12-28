# IrisTensor 0.5.0 user guide

[简体中文](README.zh-CN.md) · [Project home](../README.md) · [Download the source ZIP with examples](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip) · [Download just the wheel](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl)

If your PC has only Intel integrated graphics, start with a small matrix multiplication you can check by hand. Before you connect your own program, verify the GPU name, the result and the number of Vulkan operations.

**Start with sections 1–3 if you're new to IrisTensor.** Continue to section 4 to try an existing PyTorch program. For regression, classification or equation solving directly on Vulkan, start with section 5. Section 9 is the API quick reference. Section 10 covers common errors.

[1 Download](#1-choose-a-download) · [2 Install](#2-install-into-the-right-python-environment) · [3 GPU checks](#3-verify-that-the-integrated-gpu-is-doing-the-work) · [4 PyTorch](#4-use-iristensor-with-an-existing-pytorch-program) · [5 Training and CSV](#5-train-on-vulkan-with-your-own-data) · [6 Numerics](#6-numerical-computing-and-iterative-solvers) · [7 Transformer](#7-run-the-transformer-examples) · [8 Timing](#8-measure-performance-and-reduce-data-transfers) · [9 API](#9-api-quick-reference) · [10 Troubleshooting](#10-troubleshooting)

## 1. Choose a download

| What you have | What to do next |
| --- | --- |
| Nothing yet | We recommend the [main branch source ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip). Extract the entire archive and open the folder containing `pyproject.toml` and `examples`. Double-click `START_HERE.html` to read this guide offline. |
| `iristensor-0.5.0-py3-none-any.whl` | This is the Python installation package. Put it in a new folder, keep the original filename and install it directly with pip. Leave the wheel intact. |
| `Source code (zip)` from the GitHub release | This is a snapshot of v0.5.0 at release. Extract it to install from source. The main branch ZIP above also includes the guide and `examples` folder added after release. |
| Only `train_transformer.py` or `train_transformer_epochs.py` | These are optional benchmarking scripts. Install the library first. You can skip both scripts for everyday numerical work. |

The examples assume **Windows, 64-bit Python 3.10 or later and an Intel integrated graphics driver with Vulkan compute support**. They primarily target Intel Iris Xe. The shaders come precompiled, so you can skip CUDA, the Vulkan SDK and a C++ compiler. The first installation usually needs internet access to download dependencies. Matrix operations, native regression, the grid solver and the built-in classification demo all work without PyTorch.

## 2. Install into the right Python environment

### Open a terminal

In File Explorer, open the folder from section 1. Click the address bar, type `powershell` and press Enter. Run the following commands one line at a time in the new window. Run blocks marked `powershell` in the terminal. Save complete programs marked `python` as `.py` files before running them. If you see a `>>>` prompt, you're in the Python interpreter. Switch back to PowerShell for terminal commands.

```powershell
Get-Location
Get-ChildItem -Name
python -c "import sys, platform; print(sys.executable, sys.version.split()[0], platform.architecture()[0])"
```

The first command shows your current folder. The second should list `pyproject.toml` or the downloaded `.whl` file. The third should show your Python path, version and `64bit`. If the `python` command is unavailable and you have the Python launcher, use `py -3` in place of `python` when creating the environment below. If neither command works, install 64-bit Python and reopen the terminal.

### Choose an environment for a new or existing project

**For a new project**, we recommend a separate virtual environment. Run this command once in the current folder. The rest of the guide calls the environment's interpreter directly, so you can skip activation and leave the PowerShell execution policy unchanged.

```powershell
python -m venv .venv
```

**For an existing PyTorch project**, you can install IrisTensor with the interpreter you already use. Run `python -c "import sys; print(sys.executable)"` in your project's environment to confirm the path. If the environment is active, replace every occurrence of `.\.venv\Scripts\python.exe` below with `python`. Select the same interpreter in VS Code. You can reuse your existing environment.

### Choose one installation method

**A · Install from the extracted source folder**. Check that the current folder contains `pyproject.toml`. The final dot tells pip to use the current folder.

```powershell
.\.venv\Scripts\python.exe -m pip install .
```

**B · Install a downloaded wheel**. Run this command in the folder containing the wheel.

```powershell
.\.venv\Scripts\python.exe -m pip install .\iristensor-0.5.0-py3-none-any.whl
```

**C · Install the release directly**. If you haven't downloaded any files, pip can fetch the wheel from GitHub.

```powershell
.\.venv\Scripts\python.exe -m pip install "https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl"
```

After installation, check that `Version` is `0.5.0` and that `Location` points to the environment you intend to use. Pip installs NumPy and the Python Vulkan bindings. The graphics driver comes from your operating system.

```powershell
.\.venv\Scripts\python.exe -m pip show iristensor
```

## 3. Verify that the integrated GPU is doing the work

### Run three checks before writing code

```powershell
.\.venv\Scripts\python.exe -m iristensor list
.\.venv\Scripts\python.exe -m iristensor check
.\.venv\Scripts\python.exe -m iristensor demo
```

| Command | What to look for | What it tells you |
| --- | --- | --- |
| `list` | An Intel GPU name, `integrated`, `vendor=0x8086` and `compute=True` | The driver reports an Intel integrated GPU with a compute queue. Run `check` to verify that computations succeed. |
| `check` | `Selected` names the integrated GPU, followed by three `PASS` lines | The check compares matrix multiplication, cross-entropy and their gradients with NumPy reference values and reports the Vulkan dispatch count. |
| `demo` | Training loss every 10 steps, `test accuracy` at step 60 and a final `Completed Vulkan dispatches` line | The demo has completed a synthetic three-class classification task using 384 training samples and 192 separate test samples. |

If the selected device type is `cpu`, you're using a software Vulkan driver. Check the device selection in section 10. Resolve any errors from `check` before starting a long training run.

### Your first program with a result you can verify by hand

If you downloaded the main branch source, run [first_vulkan.py](../examples/first_vulkan.py) from the project root. All `examples` commands below assume you start in that folder. If you installed from the wheel alone, download the main branch ZIP and copy its `examples` folder into your current working directory. You can keep your existing installation.

```powershell
.\.venv\Scripts\python.exe .\examples\first_vulkan.py
```

The program checks the device, prints the matrix and verifies how many Vulkan matrix multiplications it performed. You can also save this complete example as `hello_iris.py`. Avoid naming your file `iristensor.py`, `torch.py`, `numpy.py` or `vulkan.py`, since Python may then import your file in place of the library.

```python
import iristensor as iris

print(iris.device_name())
a = iris.tensor([[1, 2], [3, 4]])
b = iris.tensor([[5, 6], [7, 8]])
before = iris.stats()["kernels"].get("mm", 0)
c = a @ b
print(c.numpy())
print("Vulkan matmuls:", iris.stats()["kernels"].get("mm", 0) - before)
```

```powershell
.\.venv\Scripts\python.exe .\hello_iris.py
```

The expected result is `[[19, 22], [43, 50]]`. The top-left entry, 19, comes from `1×5 + 2×7`. NumPy usually displays the values with decimal points. Check that the device name matches your Intel integrated GPU and that the matrix multiplication count increased. This example verifies the execution path. The matrices are too small for a meaningful speed test.

## 4. Use IrisTensor with an existing PyTorch program

### Check the compatibility layer first

This is the first section that requires PyTorch. If you already have a working CPU build, keep it and run the second command. Otherwise, run both commands in order.

```powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.0"
.\.venv\Scripts\python.exe -m iristensor cuda-check
```

The check starts from the same model weights and runs one training step on the CPU and one through the compatibility layer. It compares the losses, gradients and parameters after the Adam update. Look for `PASS  .cuda() and Adam vs CPU` and `PASS  Vulkan matrix multiplies`. Both the forward and backward passes should report matrix multiplications.

### If your program already calls .cuda() directly

If your model uses supported operations, try adding `import iristensor` at the top of your program, before the first device selection or `.cuda()` call. You can save this complete example as `my_torch.py`.

```python
import torch
import iristensor

layer = torch.nn.Linear(128, 32).cuda()
x = torch.randn(64, 128).cuda()
before = iristensor.stats()["kernels"].get("mm", 0)
loss = layer(x).square().mean()
loss.backward()
after = iristensor.stats()["kernels"].get("mm", 0)
print(iristensor.device_name(), "Vulkan matmuls:", after - before)
```

```powershell
.\.venv\Scripts\python.exe .\my_torch.py
```

On a machine without native CUDA where `cuda-check` passed, the difference should be positive. This example stops after computing gradients. For a full training loop with parameter updates, run [torch_cuda.py](../examples/torch_cuda.py).

```powershell
.\.venv\Scripts\python.exe .\examples\torch_cuda.py
```

The example uses two fully connected layers to predict whether the top half of each of 512 synthetic grayscale images is brighter than the bottom half. It runs 20 full-batch updates and logs the matrix multiplication count separately for the forward and backward passes. The final number is **training accuracy** on those same images. You need an independent test set to measure performance on unseen images.

### If your program chooses a device based on CUDA availability

On a PC without an NVIDIA GPU, `torch.cuda.is_available()` usually stays `False`. If that causes your program to choose the CPU, importing IrisTensor alone will leave the `.cuda()` path unused. Replace your device selection logic with the following snippet, then keep using `model.to(device)` and `x.to(device)`.

```python
import torch
import iristensor as iris

status = iris.cuda_compat_status()
print(status)
use_gpu = torch.cuda.is_available() or status["enabled"]
device = torch.device("cuda" if use_gpu else "cpu")
```

`enabled` tells you whether the compatibility layer is active in the current process. The `reason` field explains why. Native CUDA takes precedence when available. If you want the program to stop when the integrated GPU is unavailable, check `status` and `iris.device_info()` before continuing. Verify which device ran the computation before reporting any figures as integrated GPU results.

### Which operations can use the integrated GPU?

| Common usage | Behavior in 0.5.0 |
| --- | --- |
| `tensor.cuda()`, `model.cuda()`, `.to("cuda")` | The compatibility layer handles explicit requests in eager mode and supports a single logical device, `cuda:0`. Some tensor creation functions also accept `device="cuda"`. |
| `@`, `mm`, `matmul`, `bmm`, `addmm` | Supported matrix products on tensors routed through the compatibility layer use Vulkan. Inputs must be nonempty, dense FP32 tensors. Products between ordinary CPU tensors stay on the CPU. |
| Standard `nn.Linear` | Forward and backward matrix multiplications run on Vulkan. Some large, fully connected `Sequential` models can keep hidden-layer outputs on the device. |
| Standard `nn.Conv2d` | Requires `groups=1`, zero padding mode and a padding value given as an integer or a pair of integers. Matrix multiplication uses Vulkan. Unfold and fold run on the CPU. |
| `x.device`, `x.is_cuda` | PyTorch stores the tensors on the CPU, so `cpu` and `False` can be expected. Check the selected device name and the change in the matrix multiplication count to verify where the computation ran. |
| Other operations | Many operations still run on the CPU. Some unsupported calls raise errors. The compatibility layer cannot run arbitrary CUDA extensions, CUDA streams, AMP or multi-GPU communication. |

In the classification example above, cross-entropy, ReLU and Adam updates run on the CPU. Each layer also incurs transfer and synchronization costs. To keep parameter updates in Vulkan buffers, use the native training API in the next section.

### Convert only selected layers

Automatic compatibility changes some PyTorch methods throughout the current Python process. To limit the changes to a particular model, start a fresh process and convert it explicitly as shown below. `convert` modifies standard layers in place. You can skip `.cuda()`.

```python
import os
os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"

import torch
import iristensor as iris

model = torch.nn.Sequential(torch.nn.Linear(16, 8), torch.nn.ReLU())
iris.convert(model)
print(model(torch.randn(4, 16)).shape)
```

The expected shape is `torch.Size([4, 8])`. Pass `conv2d=True` to include supported convolutional layers. Call `iris.disable_cuda_compat()` to restore the original PyTorch entry points after automatic routing. For an explicitly converted model, use `from iristensor.torch_bridge import restore` and then call `restore(model)`. In a notebook, the simplest way to switch modes is to restart the kernel and rerun the imports in the new order.

Keep device requests in the training loop. With a multiprocessing `DataLoader`, prepare CPU batches in the workers and call `.cuda()` in the main process after receiving each batch.

## 5. Train on Vulkan with your own data

### Start with a regression problem you can solve by hand

The [native regression example](../examples/native_regression.py) fits `y = 2x₁ − 3x₂ + 1` on 8 rows and checks the result on 4 held-out rows. You can run it without PyTorch. Open PowerShell in the project root and make sure you have permission to write there.

```powershell
.\.venv\Scripts\python.exe .\examples\native_regression.py
```

| Output | How to read it |
| --- | --- |
| `training MSE before update` | Mean squared error on the training set before the current parameter update. The script performs 40 updates. |
| `Validation MSE` | Error on the 4 held-out rows after training. Lower is better. |
| `Weights` and `Bias` | The equation tells us to expect weights near `[2, -3]` and a bias near `1`. |
| `Saved` | Full path to `iris_vk_regression_…\weights.npz`. Each run creates a new directory. |
| `Reloaded model prediction for [3, 1]` | Expect a value close to `4` because `2×3 − 3×1 + 1 = 4`. The script also checks that reloading the weights preserves the prediction. |

These are the expected values from the equation. Floating-point arithmetic can cause small differences. The dataset is deliberately small so you can check the calculations by hand. For throughput measurements, see Section 8.

### What happens in one training step

In the regression script, `x` has shape `(samples, 2)` and `y` has shape `(samples, 1)`. The layer `iris.nn.Linear(2, 1)` takes the two features in each row and predicts one number.

1. `optimizer.zero_grad()` clears old gradients so they do not accumulate across steps.
2. `prediction = model(x)` computes predictions using the current parameters.
3. `loss = iris.mse_loss(prediction, y)` calculates the average squared prediction error.
4. `loss.backward()` computes the gradients of the loss with respect to the weights and bias.
5. `optimizer.step()` updates the parameters using those gradients. By default, the backward pass uses the computation graph once. Call the model again at the next step to build a new graph.

Use `with iris.batch():` to group Vulkan commands. You can keep predictions in Vulkan buffers between steps. Calling `.numpy()`, `.item()` or `iris.stats()` waits for pending work to finish, so save these calls for logging, validation or saving results.

### Load your own CSV files

Copy `examples\native_regression.py` to the project root and name the copy `my_regression.py`. Place `train.csv` and `valid.csv` in the same directory. Each file needs a header row followed by two features and one target per row, separated by commas. Try the sample files below first to check the format.

`train.csv`

```csv
x1,x2,y
-1,-1,2
-1,1,-4
1,-1,6
1,1,0
-1,0,-1
1,0,3
0,-1,4
0,1,-2
```

`valid.csv`

```csv
x1,x2,y
0,0,1
2,1,2
-1,2,-7
0.5,0.5,0.5
```

In `main()`, replace both `x, y = dataset([...])` and `x_val, y_val = dataset([...])`, including the original data, with the following lines. Keep the same indentation as `model = ...`. The script already imports NumPy.

```python
    x, y = dataset(np.loadtxt("train.csv", delimiter=",", skiprows=1, ndmin=2))
    x_val, y_val = dataset(np.loadtxt("valid.csv", delimiter=",", skiprows=1, ndmin=2))
```

```powershell
.\.venv\Scripts\python.exe .\my_regression.py
```

When you switch to real data, set aside some samples for validation and keep them out of training. Handle missing cells, nonnumeric columns and infinite values first. If features vary widely in scale, standardize each using its training mean and standard deviation. Reuse those values for validation and prediction. Handle columns with zero standard deviation separately. If the loss increases or becomes `NaN`, check your data and try reducing the learning rate from `0.2` to `0.01`.

**For more than two features**, change the two column slices in `dataset` to `table[:, :-1]` and `table[:, -1:]`. Replace `iris.nn.Linear(2, 1)` with `iris.nn.Linear(x.shape[1], 1)` when creating both the training model and the model that reloads the weights. Give `query` one row with the same number of features and update the final print label. If you standardized the features, save the preprocessing parameters for future predictions.

### Predict with saved weights

Save the following program as `predict.py`. It loads the two-feature model from the example above. For your own model, recreate the exact network architecture you used for training before loading the weights.

```python
import sys
import numpy as np
import iristensor as iris

model = iris.nn.Linear(2, 1)
with np.load(sys.argv[1], allow_pickle=False) as state:
    model.load_state_dict(state)
with iris.no_grad():
    print(model(iris.tensor([[3, 1], [0, 0]])).numpy())
```

The PowerShell commands below select the latest regression run in the current directory. If you have trained different model architectures, replace the final `$weights` argument with the path to the correct file in quotes.

```powershell
$run = Get-ChildItem -Directory -Filter 'iris_vk_regression_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$weights = Join-Path $run.FullName 'weights.npz'
.\.venv\Scripts\python.exe .\predict.py $weights
```

For the original example, the predictions should be close to `4` and `1`, respectively. `state_dict()` exports only the model parameters. After reloading, you can make predictions or continue training with a new optimizer. The previous optimizer's momentum and step count are not saved.

### Train a classifier

Suppose each sample has two features and belongs to class `0`, `1` or `2`. The last layer needs three output columns, one per class. Save this complete training loop as `classify.py`. The six samples illustrate the API and output format.

```python
import iristensor as iris

iris.manual_seed(42)
x = iris.tensor([[-2, 0], [-1, 0], [1, 0], [2, 0], [0, 1], [0, 2]])
labels = iris.tensor([0, 0, 1, 1, 2, 2])
model = iris.nn.Sequential(
    iris.nn.Linear(2, 16), iris.nn.ReLU(), iris.nn.Linear(16, 3)
)
opt = iris.optim.Adam(model.parameters(), lr=0.02)
for step in range(50):
    opt.zero_grad()
    loss = iris.cross_entropy(model(x), labels)
    loss.backward()
    opt.step()

with iris.no_grad():
    scores = model(iris.tensor([[-1.5, 0], [1.5, 0], [0, 1.5]]))
    print(scores.numpy().argmax(axis=1))
```

```powershell
.\.venv\Scripts\python.exe .\classify.py
```

The three integers are the predicted classes for the three new samples, in order. `cross_entropy` expects raw scores and one zero-based integer class ID per row. Pass the scores and labels directly, without applying softmax or converting labels to one-hot vectors.

## 6. Numerical computing and iterative solvers

### Matrices, broadcasting and gradients

Use `*` for elementwise multiplication and `@` for matrix multiplication on two-dimensional inputs. This example subtracts each column's mean, then computes the pairwise dot products of the centered rows. Save it as `matrix.py`.

```python
import iristensor as iris

x = iris.tensor([[1, 2], [3, 4], [5, 6]], requires_grad=True)
with iris.batch():
    z = x - x.mean(axis=0)
    gram = iris.matmul(z, z, trans_b=True)
    loss = (z ** 2).mean()
    loss.backward()
print(gram.numpy())
print(x.grad.numpy())
```

```powershell
.\.venv\Scripts\python.exe .\matrix.py
```

`x.mean(axis=0)` keeps the shape `(1, 2)`, so subtraction broadcasts the two means across all three rows. After centering, the first row is `[-2, -2]` and the last is `[2, 2]`. The Gram matrix should therefore have `8` in its upper-left corner and `-8` in its upper-right corner. The final print statement shows the gradient of the scalar loss with respect to the original input.

### Jacobi iteration

[solve_grid.py](../examples/solve_grid.py) solves 262,144 simultaneous equations on a 512×512 grid. Each point satisfies `5x[i,j] − up − down − left − right = 1`, with values outside the grid set to zero. The solver starts from all zeros and performs 64 iterations without constructing a dense coefficient matrix.

```powershell
.\.venv\Scripts\python.exe .\examples\solve_grid.py
```

`Iterations` measures the time to submit the Vulkan commands and wait for the iterations to finish. `full call` also includes input preparation, buffer setup and reading back the result. The example then uses NumPy on the CPU to independently compute the maximum absolute residual and check that it is at most `1e-4`. Both timings exclude this check.

Pass a nonempty two-dimensional array as `rhs` to `iris.jacobi2d(rhs, steps=64, diagonal=5.0)`. The function returns an FP32 NumPy array of the same shape. With `profile=True`, it returns `(solution, iteration_seconds)`. The solver requires `steps >= 1` and `4 < diagonal <= 1e37` and supports only the two-dimensional five-point stencil above. Recheck the residual whenever you change the right-hand side, grid or diagonal coefficient. A fixed iteration count does not guarantee the same accuracy for every problem.

## 7. Run the Transformer examples

Both scripts call the Vulkan trainer for a fixed Transformer architecture and disable the PyTorch compatibility layer in their own process. Start with a short run to check your setup. If you installed only the wheel, download the scripts you need from the [v0.5.0 release page](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0) and place them in the current directory.

```powershell
.\.venv\Scripts\python.exe .\train_transformer.py --steps 10 --log-every 2
```

Install PyTorch before running the multi-epoch comparison. This command runs two complete epochs on the CPU, then trains on the integrated GPU for two epochs using the same starting weights and data.

```powershell
.\.venv\Scripts\python.exe .\train_transformer_epochs.py --compare --epochs 2 --steps-per-epoch 10
```

Using `--epochs 200 --steps-per-epoch 500` performs 100,000 parameter updates per device. Allow enough time and disk space. The scripts train on synthetic repeating sequences, so validation accuracy measures performance on this specific task. See the [guide to options, output files and timing](transformer.md) for details.

## 8. Measure performance and reduce data transfers

### Benchmark matrix multiplication first

```powershell
.\.venv\Scripts\python.exe -m iristensor bench --size 1024 --repeats 5
```

This command compares the Vulkan result with NumPy, warms up each of the three methods once and reports the median of five timed runs for each. Use `--size` to set the width of the square matrices (1 to 4096) and `--repeats` to set the number of timed runs (1 to 100).

| Output | What the timer includes | When to use it |
| --- | --- | --- |
| `NumPy CPU` | NumPy matrix multiplication on the CPU | Your local CPU baseline. The BLAS library and thread count affect this result. |
| `Vulkan, inputs already on device` | Multiplication with inputs in Vulkan buffers and a wait for completion. The result stays on the GPU. | You reuse inputs and pass the result to another GPU operation. |
| `Vulkan, with uploads and readback` | Uploading NumPy inputs, multiplying, waiting for completion and reading the result back into NumPy | You want to accelerate one NumPy operation or need the result on the CPU immediately. |

Divide the CPU time by the Vulkan time for the same work to get the speedup. For example, suppose the three rows show 12, 4 and 15 milliseconds. You get 3× when the inputs stay on the GPU and 0.8× when you include transfers. If your program needs the result back immediately, use the second figure. These times are hypothetical.

### Measure your own program

- Match input sizes, initial values and precision, then check that the results agree. For training, also compare loss and validation metrics. Warm up each configuration, repeat the measurements and keep the same power mode throughout.
- Upload reusable data once. Keep intermediate results in Vulkan buffers until you need them on the CPU. Limit calls to `.numpy()`, `.item()` and `stats()` inside loops, and avoid printing every step.
- When timing native operations with `time.perf_counter()`, call `iris.synchronize()` just before taking each timestamp. To measure the full program, include data preparation and readback. State whether you included the initial kernel selection.
- `python -m iristensor tune --quick` calibrates four small matrix configurations. The full `tune` command covers more shapes. The training scripts have a separate `--tune` option for their fixed network.

### Why the integrated GPU can be slower

For small matrices, small batches or frequent transfers, submitting commands and waiting for completion can cost more time than parallel execution saves. Even though the integrated GPU and CPU share system memory, both still need buffer management and synchronization. The `iris.stats()["uploaded_bytes"]` and `downloaded_bytes` counters cover explicit copies the library tracks in this process. The driver may move additional data internally. To measure one operation, subtract the counts before it from the counts after it.

## 9. API quick reference

The tables assume `import iristensor as iris`. Native `iris.Tensor` and PyTorch `torch.Tensor` are different types. Use `iris.tensor(t.detach().cpu().numpy())` to copy from PyTorch into IrisTensor or `torch.from_numpy(x.numpy())` to copy in the other direction. Both conversions break the gradient chain. To backpropagate through PyTorch, use the compatibility layer in section 4.

### Tensors and models

| Call | Inputs, results and limits |
| --- | --- |
| `iris.tensor(data, requires_grad=False)` | Converts a nonempty real scalar, vector or matrix to FP32. A scalar occupies a one-element buffer. |
| `iris.manual_seed(42)`, `iris.randn(32, 8)`, `iris.zeros(32, 8)`, `iris.ones(32, 8)` | Seed the native random generator or create tensors. The host prepares the initial data. |
| `x.shape`, `x.numel()` | Return the shape and element count. |
| `a + b`, `a - b`, `a * b`, `a / b`, `x ** 2` | Elementwise operations with broadcasting for compatible shapes. The only supported power is two. |
| `a @ b`, `iris.matmul(a, b, trans_b=True)` | The first takes `(M,K) @ (K,N)`. The second takes `(M,K)` and `(N,K)`. Both return `(M,N)`. |
| `x.sum()`, `x.mean(axis=1)` | Omit the axis to reduce all elements. Reducing a matrix along axis 0 or 1 keeps that dimension with length 1. |
| `loss.backward()`, `x.grad`, `x.zero_grad()` | Call backward directly on a scalar loss. For a nonscalar output, pass a gradient of the same shape. Gradients accumulate on leaf tensors until cleared. |
| `iris.no_grad()`, `x.detach()` | The context manager disables gradient recording. Detaching returns a tensor that shares the current buffer without tracking gradients. |
| `iris.nn.Linear(in_features, out_features)` | Takes `(N, in_features)` and returns `(N, out_features)`. Includes a bias by default. |
| `iris.nn.Sequential(...)` | Chains layers in order. Common activation layers include `ReLU()`, `Tanh()` and `Sigmoid()`. |
| `iris.mse_loss(pred, target)`, `iris.cross_entropy(logits, labels)` | Regression predictions and targets must have the same shape. Classification takes logits of shape `(N,C)` and labels of shape `(N,)` or `(N,1)` with integer IDs from 0 to C−1. |
| `iris.optim.SGD(params, lr=0.01)`, `iris.optim.Adam(params, lr=0.001)` | Pass `model.parameters()`. SGD accepts `momentum`. Both support `weight_decay`. |
| `model.state_dict()`, `model.load_state_dict(state)` | Export named NumPy arrays or restore parameters in place. Parameter names and shapes must match. |

### Devices and execution

| Call | Purpose |
| --- | --- |
| `iris.list_devices()`, `iris.is_available()` | List devices or check whether the selected Vulkan device can initialize. |
| `iris.device_info()`, `iris.device_name()` | Read the device name or details such as type, vendor ID, driver version and `max_buffer_bytes`. The single-buffer limit differs from total available memory. |
| `iris.batch()`, `iris.synchronize()` | Group commands or wait for completion. Leaving the outermost `batch` waits for completion. Reading data back can trigger an earlier wait. |
| `iris.stats()` | Inspect cumulative `kernels`, `dispatches`, `submits` and copy byte counts, plus memory usage such as `allocated_bytes` and `cached_bytes`. |
| `iris.empty_cache()` | Release unused cached buffers. Memory held by live tensors stays allocated. |
| `iris.tune(quick=True)`, `iris.tuning_info()` | Calibrate matrix kernels or inspect kernel choices and available timings in the current process. |
| `iris.cuda_compat_status()`, `iris.enable_cuda_compat()`, `iris.disable_cuda_compat()` | Check, try to enable or disable PyTorch compatibility. Once enabled, it still needs an explicit device request. |
| `iris.convert(model, conv2d=False)` | Convert standard linear layers in place and optionally convert supported convolution layers. Custom computations remain unchanged. |

## 10. Troubleshooting

| Symptom | What to try first |
| --- | --- |
| `No module named iristensor` | Run `-m pip show iristensor` with the interpreter that raised the error. Check that your IDE uses the interpreter you installed into. Imports can work in the source directory even when the package is missing elsewhere. |
| `can't open file` or missing `examples` | Run `Get-Location` and `Get-ChildItem -Name`. The wheel omits the examples directory, and the release source snapshot predates these examples. Download the main branch ZIP. |
| `No module named torch` | Only section 4 and CPU training comparisons require PyTorch. Install it in the same environment and restart Python. |
| Missing Vulkan loader or no integrated GPU found | Run `list`. Check that the graphics driver provides Vulkan and the device shows `compute=True`. Installing the Python bindings alone leaves the graphics driver unchanged. |
| `Torch not compiled with CUDA enabled` | Import IrisTensor before the first `.cuda()` call and check `cuda_compat_status()`. The bridge cannot handle native CUDA extensions, streams or other CUDA-specific APIs. |
| Zero matrix products | Run `cuda-check` first. Check that your device selection, model and inputs reach supported operations. Moving a tensor alone leaves the matrix product count unchanged. |
| Input type or shape error | Check for FP32 inputs, empty tensors, matching inner matrix dimensions and the correct number of target columns for regression. Keep PyTorch class labels as `torch.long`. Native tensor inputs can have at most two dimensions. |
| Out of memory or single-buffer limit exceeded | Reduce the batch size, matrix dimensions or sequence length. Avoid retaining computation graphs. Drop unused references before trying `iris.empty_cache()`. |
| Slow first run | Device initialization and kernel selection can take time. Start with a small example, then measure startup and steady-state performance separately. For driver issues with the fixed network, try `--no-replay --tune off`. |

### Select a device or restore the defaults

Automatic selection usually works. If you have several GPUs, check the indices in `list` first. For example, run the following commands in a new PowerShell window only if device 1 is the Intel integrated GPU you want. Vulkan device indices are independent of the bridge's logical device name `cuda:0`.

```powershell
$env:IRISTENSOR_DEVICE = "1"
.\.venv\Scripts\python.exe -m iristensor check
```

These commands clear temporary settings only in the current PowerShell session. Recheck the device and compatibility status in a new Python process.

```powershell
Remove-Item Env:IRISTENSOR_DEVICE -ErrorAction SilentlyContinue
Remove-Item Env:IRISTENSOR_CUDA_COMPAT -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m iristensor check --debug
```

### Collect diagnostics and uninstall

```powershell
.\.venv\Scripts\python.exe -m iristensor --help
.\.venv\Scripts\python.exe -m pip show iristensor numpy vulkan
.\.venv\Scripts\python.exe -m iristensor list
.\.venv\Scripts\python.exe -m iristensor check --debug
```

When reporting a problem, include a minimal code sample that reproduces it, the full command, GPU model and driver version, Python version, actual output and expected output. For PyTorch issues, add the PyTorch version and the output of `cuda-check --debug`. Remove personal paths and private data before posting logs.

To stop redirecting PyTorch calls, follow section 4. To remove IrisTensor from the current environment, run the command below. Your saved models and data stay in place. Python may still import the local copy from the source directory, so switch to another directory before checking that the uninstall worked.

```powershell
.\.venv\Scripts\python.exe -m pip uninstall iristensor
```
