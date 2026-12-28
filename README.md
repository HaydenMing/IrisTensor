# IrisTensor

**FP32 Transformer training on Intel Iris Xe with Vulkan Compute.**
**[简体中文](README.zh-CN.md)** · [Download v0.5.0](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0) · [Release notes](RELEASE.md) · [Training script](train_transformer.py) · [Multi-epoch script](train_transformer_epochs.py)

IrisTensor trains a small causal Transformer on an Intel integrated GPU. The native trainer implements the forward pass, explicit gradients and AdamW updates in compute shaders. Python schedules the work, waits for the device, logs metrics and saves weights.

The project also includes a limited compatibility layer for existing PyTorch programs that call `.cuda()`. The two paths have different operator coverage.

| Goal | Entry point | Requires PyTorch |
| --- | --- | --- |
| Check the graphics driver | `python -m iristensor list` after installing | No |
| Train on Intel graphics | `python train_transformer.py` | No |
| Compare CPU and Vulkan | `python train_transformer.py --compare` | Yes |
| Repeat a fixed dataset | `python train_transformer_epochs.py --epochs 2` | Only with `--compare` |
| Try the optional PyTorch bridge | `python -m iristensor cuda-check` | Yes |

## Run it on Windows

Use a 64-bit Python 3.10+ environment and an Intel graphics driver with Vulkan support. Choose one installation path in PowerShell. The package depends on NumPy and the Python Vulkan bindings. Both are installed by pip.

**From source** [download the tagged ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/tags/v0.5.0.zip), extract it, and open the directory containing `pyproject.toml`. Alternatively, clone the repository.

```powershell
git clone --branch v0.5.0 https://github.com/HaydenMing/IrisTensor.git
cd IrisTensor
```

Install and run a short training job from that directory.

```powershell
python -m pip install .
python -m iristensor list
python .\train_transformer.py --steps 10 --log-every 2
```

The repository includes the GLSL sources and 66 precompiled SPIR-V modules. The native example requires neither PyTorch nor the Vulkan SDK. It checks for an Intel integrated GPU and stops if one is unavailable.

**From a wheel** download the [wheel](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl), [single-pass script](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/train_transformer.py) and [multi-epoch script](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/train_transformer_epochs.py) into one directory. Run the following commands there.

```powershell
python -m pip install .\iristensor-0.5.0-py3-none-any.whl
python -m iristensor list
python .\train_transformer.py --steps 10 --log-every 2
```

**What to expect**  Look for the selected Intel GPU and the initial validation loss. The first run may spend time selecting kernels. The ten-step job checks the execution path and reports timing. Use a longer run to judge convergence.

### Compare CPU and Vulkan

Install a PyTorch build with CPU support and scaled dot-product attention in the same environment.

```powershell
python -m pip install "torch>=2.0"
python .\train_transformer.py --compare
```

The CPU run selects a thread count, trains and exits. The Vulkan run then loads the same initial parameters and token batches. Each run starts with fresh optimizer state. The report compares initial validation losses, parameter counts and, with the default warm-up, loss on the next batch after one update. These scalar checks cannot verify every gradient.

### Reuse a fixed training set

```powershell
python .\train_transformer_epochs.py --epochs 2 --steps-per-epoch 10
python .\train_transformer_epochs.py --compare --epochs 200 --steps-per-epoch 500
```

The second command performs **100,000 updates per device**. The multi-epoch script defaults to 200 epochs and 500 batches per epoch. Each epoch reuses the same training examples in the same order, retaining parameters and optimizer moments. The validation set stays separate. At each epoch boundary, the script appends metrics to a JSONL file and replaces the last weights file. These files do not include optimizer state for exact training resumption. The script uses IrisTensor 0.5.0 internal APIs.

## What the benchmark measures

One **user-reported** run on Intel Iris Xe reached **2.915×** the training throughput of its PyTorch CPU baseline. The exact CPU, driver, run flags, elapsed times, validation scores and repeat count were not supplied. The number is a single observation on this synthetic workload. It has not been independently reproduced.

| Default configuration | Value |
| --- | --- |
| Model | 6 decoder blocks, 8 heads, width 512, FFN width 2048 |
| Parameters | 19,692,544 in FP32 |
| Batch | 4 sequences × 512 input tokens |
| Task | Predict the next token of a repeating random sequence |
| Vocabulary and period | 512 tokens, 64-token period |
| Scored targets | 1,796 per batch, after ignoring the first 63 targets per sequence |
| Optimizer | AdamW, learning rate 0.0003, weight decay 0.01 |

Speedup is CPU training seconds divided by Vulkan training seconds for equal work. The timer covers forward and backward passes, updates, dispatch and completion waits. It excludes tuning, warm-up, validation, checks, logging and saving. Throughput counts input tokens. A standalone GPU run uses a different random generator from comparison mode. For comparisons, use the two results from a single `--compare` invocation.

The first layer uses a fixed relative-position bias inferred from token matches in up to eight **training input** batches. It does not read validation examples or the target-only final column. Trainable absolute position embeddings start at a reduced scale. The task specifically rewards finding repetitions. Its accuracy is not a measure of natural-language quality. Use `--classic` to remove the bias and restore the 0.4 initialization while keeping the new execution path.

### Inspect your run

Each invocation creates a fresh `iris_vk_*` or `iris_compare_*` directory. Use `--output-dir` to choose its parent. In PowerShell, inspect the latest comparison in the current directory with the following commands.

```powershell
$run = Get-ChildItem -Directory -Filter 'iris_compare_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $run.FullName 'comparison.json') -Raw | ConvertFrom-Json
```

Read `speedup` together with `initial_loss_close`, `same_parameter_count` and `after_one_update_close`. An inconclusive consistency check can leave `met_target` null. The per-device `accuracy` is a fraction. Compare it with `initial_accuracy` and check whether `validation_loss` decreased. An interval's printed training loss is its last step's loss.

- `vulkan.json` records the device, configuration, shape-specific GEMM choices, timing, losses and explicit transfers. `cpu.json` and `comparison.json` accompany a comparison run.
- `vulkan.npz` and `cpu.pt` contain final parameters, including the fixed `lag_prior` when enabled.
- For reproducible reports, include your command, CPU model, GPU and driver, Python and PyTorch versions, power mode and timing across multiple runs. Review device metadata before sharing logs.

## Execution paths

| Entry point | Placement |
| --- | --- |
| Native Transformer scripts | Vulkan training kernels for this fixed model, with host scheduling and I/O |
| `import iristensor` in a supported PyTorch process | Selected matrix products use Vulkan. Tensor storage and other operations remain on CPU |

On eligible systems without real CUDA, importing IrisTensor can patch PyTorch functions and methods process-wide. Set `IRISTENSOR_CUDA_COMPAT=0` **before import** to disable this behavior, or call `iristensor.disable_cuda_compat()` to restore the original entry points. Both example scripts already disable it. The compatibility layer does not implement CUDA or arbitrary CUDA extensions.

### Try a PyTorch layer

In a fresh Python process with PyTorch installed, the following example routes a supported FP32 linear layer on a compatible host. Native CUDA takes precedence when available. The bridge leaves `torch.cuda.is_available()` unchanged.

```python
import torch
import iristensor as iris

status = iris.cuda_compat_status()
if not status["enabled"]:
    raise RuntimeError(status)

layer = torch.nn.Linear(512, 512).cuda()
x = torch.randn(256, 512).cuda()
loss = layer(x).square().mean()
loss.backward()
print(iris.device_name(), iris.stats()["kernels"].get("mm", 0))
```

For the full Vulkan Transformer path, use the scripts above. The following native Python API also works without PyTorch.

```python
import os
os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"
from iristensor.vk_transformer import Config, train_vulkan

metrics = train_vulkan(Config(steps=10, log_every=2))
print(metrics["ms"], metrics["accuracy"])
```

## Tuning and development

The trainer chooses FP32 matrix kernels per shape and transpose layout on the GPU. It checks the candidate output against a reference Vulkan computation and caches choices per device and driver. Causal attention dispatches only the lower triangle of score tiles. LayerNorm, residual gradients and AdamW use vectorized paths. Recorded commands can be replayed across steps.

| Option | Use |
| --- | --- |
| `--tune refresh` | Reselect kernels after changing power mode or driver |
| `--tune off` | Skip selection and prefer the original r8 kernel |
| `--no-replay` | Record commands on each step for driver troubleshooting |
| `--classic` | Compare the original position initialization and attention |
| `--help` | List model dimensions, optimizer settings and reporting options |

### Troubleshooting

| Symptom | First check |
| --- | --- |
| No suitable GPU or missing Vulkan loader | Run `python -m iristensor list`. Confirm that the Intel integrated device has a compute queue and the graphics driver exposes Vulkan. |
| Driver error during replay | Retry the same command with `--no-replay --tune off`. These options keep training on Vulkan. |
| Memory pressure | Start with `--batch-size 1 --seq-len 128 --period 64`. Attention storage grows quadratically with sequence length. |
| Multi-epoch version mismatch | Run `python -m pip show iristensor` and verify version 0.5.0 in the same environment. |
| Initial losses disagree | Compare settings and snapshots. Disable replay and tuning for diagnosis before interpreting a speedup. |

### Source map

The [decoder](iristensor/_vk_model.py) defines the training step and explicit gradients. The [kernel planner](iristensor/_vk_plan.py) and [recorded graph](iristensor/_vk_graph.py) control execution. Each [shader source](iristensor/shaders) is distributed alongside the compiled variants.

After editing shaders, rebuild with `glslangValidator` and `spirv-val` on PATH. The second command checks source syntax and the packaged shader inventory without initializing Vulkan.

```powershell
python .\tools\compile_shaders.py
python .\tools\check_release.py
```

See [the Chinese guide](README.zh-CN.md) for the positional-bias formula and further troubleshooting.
