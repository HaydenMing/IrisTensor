# IrisTensor

**没有 NVIDIA 显卡，也能用笔记本里的 Intel 核显加速 Python 计算。**

[English](README.md) · **[操作手册](docs/README.zh-CN.md)** · [下载 v0.5.0](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0) · [版本说明](RELEASE.md)

> **第一次使用？** [下载带示例和手册的源码 ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip)，全部解压后双击 `START_HERE.html`。也可以在线阅读[中文操作手册](docs/README.zh-CN.md)，从安装、核显自检一直学到用自己的 CSV 训练和加载模型。

许多 PyTorch 示例用一行 `.cuda()` 把计算交给显卡。在只有核显的电脑上，这些程序往往会改走 CPU，或者直接报错。IrisTensor 的目标是让你用熟悉的 Python 写法，把适合并行处理的计算交给核显。

底层计算使用 **Vulkan Compute**，目前主要针对 **Intel Iris Xe** 优化，支持单精度浮点数（FP32）运算。

| 你的场景 | 怎么用 | 哪些计算交给核显 |
| --- | --- | --- |
| 已有 PyTorch 程序，里面写了 `.cuda()` | 在开头加 `import iristensor` | 支持的矩阵乘法，包括全连接层前向和反向中的矩阵乘法 |
| 想直接用核显做数值计算或训练 | 使用 `iris.tensor`、`iris.nn`、`iris.optim` 等原生接口 | 让多步计算共用 Vulkan 缓冲区，包括张量运算、梯度计算和参数更新 |

## 安装与自检

在 Windows 上准备 64 位 Python 3.10 或更高版本，以及支持 Vulkan 的 Intel 显卡驱动。在 PowerShell 中执行以下命令。安装包自带预编译着色器，pip 会安装 NumPy 和 Vulkan 绑定。无需安装 CUDA 或 Vulkan SDK。

```powershell
python -m pip install "https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl"
python -m iristensor list
python -m iristensor check
```

在 `list` 的输出中找到标记为 `integrated` 且 `compute=True` 的 Intel 显卡。再看 `check` 输出的 `Selected` 行，确认实际选中了它。自检会用 NumPy 核对矩阵乘法、交叉熵和梯度。默认找不到合适的 Intel 核显时会报错，不会悄悄切换到软件 Vulkan。

原生接口可以独立使用。要运行下面的 PyTorch 示例，已有 CPU 版 PyTorch 即可。尚未安装时，可运行 `python -m pip install "torch>=2.0"`。

## 沿用 PyTorch 的 `.cuda()` 写法

下面用一个两层网络判断一张 16×16 灰度图的上半部分是否更亮。每行包含一张按行展开的图，每批 512 张。示例只做一次训练更新，用于检查计算路径。

```python
import torch
import iristensor  # 只需新增这一行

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

**怎样确认核显真的参与了计算？** 在上面代码末尾加两行，查看设备名和本进程已完成的 Vulkan 矩阵乘法次数。

```python
print(iristensor.device_name())
print(iristensor.stats()["kernels"].get("mm", 0))
```

在新进程中运行这个示例，计数应大于 0。还可以运行 `python -m iristensor cuda-check`，分别检查前向和反向的 Vulkan 调用次数，并与 PyTorch CPU 对照损失、梯度及 Adam 更新后的参数。

### 哪些代码只加一行就够了？

- **显式调用**时，兼容层支持 eager 模式下的 `.cuda()`、`.to("cuda")` 和部分 `device="cuda"` 写法，仅支持一个逻辑设备 `cuda:0`。常见入口包括 `@`、`torch.mm`、`torch.bmm`、`torch.matmul`、`nn.Linear` 和部分 `nn.Conv2d`。参与矩阵乘法的输入须为非空、稠密的 FP32 张量。
- **自动选设备**时要注意，IrisTensor 保留 `torch.cuda.is_available()` 的真实返回值。如果程序据此选择了 `"cpu"`，就不会触发重定向。可用 `iristensor.cuda_compat_status()` 检查兼容层状态及原因。原生 CUDA 可用时优先使用原生 CUDA。
- **张量存储**仍由 PyTorch 在 CPU 上管理，因此 `x.device` 显示 `cpu` 是正常的。上例中全连接层的矩阵乘法交给 Vulkan，损失和 Adam 更新由 CPU 执行。IrisTensor 不提供 CUDA 运行时，依赖 CUDA 扩展、AMP 或多卡通信的程序需要另行适配。

如果程序原先根据 `torch.cuda.is_available()` 选设备，可以把判断条件改成下面这样，再沿用 `model.to(device)` 和 `x.to(device)`。

```python
import torch
import iristensor

use_gpu = torch.cuda.is_available() or iristensor.cuda_compat_status()["enabled"]
device = torch.device("cuda" if use_gpu else "cpu")
```

导入时的重定向会影响当前 Python 进程。若只想用原生接口，可在导入前设置环境变量 `IRISTENSOR_CUDA_COMPAT=0`。导入后也可用 `iristensor.disable_cuda_compat()` 恢复原有 PyTorch 入口。

## 直接使用 Vulkan

原生接口接受非空的实数标量、向量和二维矩阵，统一按 FP32 存储。矩阵乘法使用 `a @ b`，需要将右侧矩阵转置时可写 `iris.matmul(a, b, trans_b=True)`。

### 拟合一个线性模型

让模型从样本中学出 `y = 2x₁ − x₂ + 0.5` 的两个系数和截距。训练时输入、权重和中间结果保留在 Vulkan 缓冲区里，最后才把学到的参数读回来。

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

学到的权重应接近 `[2, -1]`，偏置应接近 `0.5`。`iris.batch()` 将一组运算一起提交，退出最外层时等待完成。`.numpy()` 读回数组，`.item()` 读回单个数。想试试分类任务，可以直接运行 `python -m iristensor demo`。

### 用 Jacobi 迭代解方程

对于 1024×1024 的网格，每个格点满足“自身的 5 倍减去上下左右四个邻点之和等于 1”，网格外取零。下面直接更新 1,048,576 个未知量，无需构造系数矩阵。

```python
import numpy as np
import iristensor as iris

rhs = np.ones((1024, 1024), dtype=np.float32)
x = iris.jacobi2d(rhs, diagonal=5.0, steps=64)
print(x.shape, x[512, 512])
```

`jacobi2d` 从零开始，按指定步数迭代，返回同形状的 NumPy 数组。它适用于这种二维五点格式，要求 `diagonal > 4`。迭代步数固定，精度要求较高时请另行检查残差。

## 在自己的电脑上测一次

```powershell
python -m iristensor bench --size 1024 --repeats 5
```

这条命令先用 NumPy 核对结果，再报告三组 FP32 方阵乘法耗时的中位数。

| 输出 | 适合回答的问题 |
| --- | --- |
| `NumPy CPU` | 本机 CPU 算一次需要多久？ |
| `Vulkan, inputs already on device` | 输入已在核显上、结果留给下一步使用时，需要多久？ |
| `Vulkan, with uploads and readback` | 从 NumPy 数组出发，算完再取回数组，总共需要多久？ |

如果只做一次矩阵乘法，请比较第一行和第三行。如果第二行比 CPU 快、第三行却比 CPU 慢，可以尝试把连续运算留在核显上，减少中途读回。矩阵较小或频繁同步时，CPU 可能更快。判断训练是否提速，还要看完整训练步骤的用时。

### 性能案例 · Transformer 训练

一次 Intel Iris Xe 本机测试报告的训练加速比为 **2.915×**，对照为 PyTorch CPU。这次测试使用合成序列数据和专用 Vulkan 训练程序。程序关闭了 `.cuda()` 兼容层，直接在核显上执行前向、反向和 AdamW 更新。原始日志和完整配置未提供，结果尚未独立复现。

[训练指南](docs/transformer.zh-CN.md)介绍了如何先跑完 CPU 再跑核显、设置 200 个 epoch，以及如何解读验证准确率和计时范围。

## 下载后可以直接运行的示例

在解压后的源码根目录安装 IrisTensor 后，用同一 Python 环境运行。只有第三个示例需要 PyTorch。

| 命令 | 可以核对的结果 |
| --- | --- |
| [`python examples/first_vulkan.py`](examples/first_vulkan.py) | 检查 Intel 核显、矩阵结果和新增 Vulkan 矩阵乘法次数 |
| [`python examples/native_regression.py`](examples/native_regression.py) | 训练、验证、保存权重，再加载并检查预测 |
| [`python examples/torch_cuda.py`](examples/torch_cuda.py) | 训练二分类器，分别观察前向和反向的 Vulkan 计数 |
| [`python examples/solve_grid.py`](examples/solve_grid.py) | 迭代求解二维网格方程，用 NumPy 检查最大绝对残差 |

## 源码与开发

也可以[下载源码](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip)，解压后在包含 `pyproject.toml` 的目录执行 `python -m pip install .`。

[张量与自动求导](iristensor/tensor.py) · [神经网络](iristensor/nn.py) · [优化器](iristensor/optim.py) · [数值求解](iristensor/linalg.py) · [PyTorch 兼容层](iristensor/_compat.py) · [矩阵运算](iristensor/torch_bridge.py) · [Vulkan 运行时](iristensor/_runtime.py) · [着色器](iristensor/shaders)
