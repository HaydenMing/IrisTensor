# IrisTensor v0.5.0

IrisTensor brings FP32 computation to Intel integrated graphics through Vulkan. The PyTorch bridge supports selected `.cuda()` calls. The native API supports tensor operations, training and a two-dimensional Jacobi solver.

**[User guide](docs/README.md) · [中文操作手册](docs/README.zh-CN.md) · [Download the source ZIP with examples](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip)**

The guides and examples were added to `main` after v0.5.0 was tagged. Extract the linked ZIP and open `START_HERE.html` to read the guide offline. To check an installed wheel without downloading scripts, run `python -m iristensor check`, then `python -m iristensor demo`.

## What's included

- Two Xe-oriented GEMM kernels, shape-specific kernel selection and a local cache.
- Causal attention tiles, vectorized LayerNorm and AdamW, fused residual gradients and command-buffer replay.
- A single-pass training example and a multi-epoch example that reuses a fixed training set and preserves optimizer state across epochs.
- A serial CPU comparison using matched starting weights and token batches. Use `--classic` to turn off the task-specific relative-position prior and restore the previous initialization.

## Try the Transformer benchmark

Download the wheel and the desired example into one directory. In PowerShell, use 64-bit Python 3.10 or newer and an Intel graphics driver with Vulkan support.

```powershell
python -m pip install .\iristensor-0.5.0-py3-none-any.whl
python .\train_transformer.py --steps 10 --log-every 2
```

For a CPU comparison, install PyTorch with scaled dot-product attention and run `python .\train_transformer.py --compare`. For a short multi-epoch run, use `python .\train_transformer_epochs.py --epochs 2 --steps-per-epoch 10`. The full multi-epoch default performs 100,000 updates per device.

## Performance and scope

One user reported **2.915×** speedup on Intel Iris Xe relative to PyTorch CPU for this synthetic Transformer workload. Detailed logs and system settings were not supplied, and this observation has not been independently reproduced. Setup, autotuning and validation are excluded from the training timer. The example uses a training-data-derived position bias specifically for repeating sequences.

The native trainer runs its tensor operations on Vulkan. The optional PyTorch compatibility layer redirects a subset of operations and retains CPU tensor storage. Importing the library can modify PyTorch methods in the current process. Set `IRISTENSOR_CUDA_COMPAT=0` before import to opt out.

The release assets include a SHA-256 manifest for the wheel and both example scripts. The source tree includes shader sources and compiled SPIR-V.
