# IrisTensor 0.5.0 操作手册

[English](README.md) · [项目首页](../README.zh-CN.md) · [下载带示例的源码 ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip) · [单独下载 wheel](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl)

如果你的电脑只有 Intel 核显，先让它算出一个能手算验证的小矩阵。确认显卡名称、计算结果和 Vulkan 调用记录都对，再把自己的程序接进来。

**第一次使用建议读第 1 到 3 节。** 只想试用现成的 PyTorch 程序，接着看第 4 节。想直接使用 Vulkan 做回归、分类或解方程，从第 5 节开始。第 9 节是接口速查，第 10 节按报错排查。

[1 下载](#1-下载哪个文件) · [2 安装](#2-安装到正确的-python-环境) · [3 核显自检](#3-验证核显是否真的在算) · [4 PyTorch](#4-把已有-pytorch-程序接进来) · [5 训练与 CSV](#5-原生-vulkan-训练与自己的数据) · [6 数值计算](#6-数值计算与迭代求解) · [7 Transformer](#7-运行-transformer-专项示例) · [8 测速](#8-测量速度并减少数据搬运) · [9 API](#9-常用-api-速查) · [10 排错](#10-按现象排查)

## 1. 下载哪个文件

| 你拿到的文件 | 下一步 |
| --- | --- |
| 第一次使用，尚未下载 | 推荐[下载 main 源码 ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/heads/main.zip)。全部解压，进入能看到 `pyproject.toml` 和 `examples` 的那层目录。双击 `START_HERE.html` 可离线阅读本手册 |
| `iristensor-0.5.0-py3-none-any.whl` | 这是 Python 安装包。把它放进一个新文件夹，保持文件名不变，直接用 pip 安装，不用解压 |
| GitHub Release 下的 `Source code (zip)` | 这是 v0.5.0 发布时的快照。解压后可以从源码安装。后补的手册和 `examples` 目录在上面的 main 源码 ZIP 里 |
| 只有 `train_transformer.py` 或 `train_transformer_epochs.py` | 这是可选的性能测试脚本。先安装库，日常数值计算不需要这两个文件 |

示例以 **Windows、64 位 Python 3.10 或更高版本、支持 Vulkan 计算的 Intel 核显驱动** 为前提，主要面向 Intel Iris Xe。着色器已预编译，无需安装 CUDA、Vulkan SDK 或 C++ 编译器。首次安装通常需要联网下载依赖。矩阵运算、原生回归、网格求解和内置分类演示都可以不装 PyTorch。

## 2. 安装到正确的 Python 环境

### 打开终端

用文件资源管理器打开上一步的文件夹。点击地址栏，输入 `powershell` 并回车。在新窗口中逐行运行下列命令。标为 `powershell` 的代码在终端执行，标为 `python` 的完整程序保存成 `.py` 文件再执行。不要把终端命令粘到带 `>>>` 的 Python 交互窗口里。

```powershell
Get-Location
Get-ChildItem -Name
python -c "import sys, platform; print(sys.executable, sys.version.split()[0], platform.architecture()[0])"
```

第一行显示当前位置。第二行应列出 `pyproject.toml` 或下载的 `.whl` 文件。第三行应显示 Python 路径、版本和 `64bit`。若 `python` 命令不可用但装了 Python 启动器，可用 `py -3` 代替下面创建环境时的 `python`。如果两个命令都找不到，先安装 64 位 Python 并重新打开终端。

### 新项目和已有项目怎么选

**新项目**建议创建独立环境。在当前目录执行一次下面的命令即可。后文直接调用环境里的解释器，不需要激活环境，也不需要更改 PowerShell 执行策略。

```powershell
python -m venv .venv
```

**已有 PyTorch 项目**可以直接用原来的解释器安装。在原项目的环境中运行 `python -c "import sys; print(sys.executable)"` 确认路径。若使用已激活的环境，将下文所有 `.\.venv\Scripts\python.exe` 替换成 `python`。在 VS Code 里也要选同一个解释器，已有环境无需再建一次。

### 只选一种安装方式

**A · 解压的源码目录**。确认当前目录有 `pyproject.toml`，最后的点代表当前文件夹。

```powershell
.\.venv\Scripts\python.exe -m pip install .
```

**B · 已下载 wheel**。在放有安装包的文件夹中运行。

```powershell
.\.venv\Scripts\python.exe -m pip install .\iristensor-0.5.0-py3-none-any.whl
```

**C · 没下载文件，直接安装发布版**。也可以让 pip 直接读取 GitHub 上的 wheel。

```powershell
.\.venv\Scripts\python.exe -m pip install "https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl"
```

安装结束后检查版本。`Version` 应为 `0.5.0`，`Location` 应属于准备使用的环境。pip 同时安装 NumPy 和 Python Vulkan 绑定，显卡驱动由操作系统提供。

```powershell
.\.venv\Scripts\python.exe -m pip show iristensor
```

## 3. 验证核显是否真的在算

### 不写代码，先做三个检查

```powershell
.\.venv\Scripts\python.exe -m iristensor list
.\.venv\Scripts\python.exe -m iristensor check
.\.venv\Scripts\python.exe -m iristensor demo
```

| 命令 | 应该看到什么 | 能说明什么 |
| --- | --- | --- |
| `list` | Intel 显卡名、`integrated`、`vendor=0x8086`、`compute=True` | 驱动列出了具有计算队列的 Intel 核显。仅列出设备还不能证明计算成功 |
| `check` | `Selected` 指向该核显，随后出现三行 `PASS` | 已将矩阵乘法、交叉熵及梯度与 NumPy 参考值进行核对，并报告 Vulkan 调度次数 |
| `demo` | 每 10 步打印训练损失，第 60 步显示 `test accuracy`，最后显示 `Completed Vulkan dispatches` | 已完成一个合成三分类任务，使用 384 个训练样本和 192 个独立测试样本 |

如果选中设备显示 `cpu`，对应的是软件 Vulkan。请先按第 10 节检查设备选择。若 `check` 报错，先排查这一项，再开始长时间训练。

### 第一个能自己核对的程序

下载了 main 源码便可在根目录直接运行 [first_vulkan.py](../examples/first_vulkan.py)。以下所有 `examples` 命令都以该目录为起点。只有 wheel 的读者可以下载 main 源码，把其中的 `examples` 文件夹复制到当前工作目录，无需重新安装。

```powershell
.\.venv\Scripts\python.exe .\examples\first_vulkan.py
```

程序会检查设备、输出矩阵并核对本次新增的 Vulkan 矩阵乘法次数。也可以直接新建 `hello_iris.py`，保存以下完整代码。文件名请避开 `iristensor.py`、`torch.py`、`numpy.py` 和 `vulkan.py`，以免挡住同名库。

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

正确结果是 `[[19, 22], [43, 50]]`，左上角的 19 来自 `1×5 + 2×7`。NumPy 通常会显示小数点。设备名应对应 Intel 核显，新增次数应大于零。这个例子只验证路径，极小矩阵不适合测速。

## 4. 把已有 PyTorch 程序接进来

### 先检查兼容层

本节才需要 PyTorch。已有可用的 CPU 版可以保留。没有安装时先执行第一行，然后执行第二行。

```powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.0"
.\.venv\Scripts\python.exe -m iristensor cuda-check
```

该检查用同一份初始模型各做一次 CPU 和兼容层训练，比较损失、梯度和 Adam 更新后的参数。成功时会出现 `PASS  .cuda() and Adam vs CPU` 和 `PASS  Vulkan matrix multiplies`。前向和反向都应有矩阵乘法记录。

### 原程序已经直接使用 .cuda()

如果模型只用到兼容的操作，先在原程序开头加上一行 `import iristensor`，放在第一次设备选择或 `.cuda()` 调用之前。下面的完整示例可以另存为 `my_torch.py`。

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

在没有原生 CUDA 且 `cuda-check` 成功的环境中，差值应大于零。示例只计算梯度。想看带参数更新的完整训练循环，运行 [torch_cuda.py](../examples/torch_cuda.py)。

```powershell
.\.venv\Scripts\python.exe .\examples\torch_cuda.py
```

示例用两层全连接网络判断 512 张合成灰度图的上半部分是否更亮，做 20 次全批量更新。日志显示前向和反向各自新增的矩阵乘法次数。最后是同一批图像上的**训练准确率**，不能代替独立测试成绩。

### 原程序根据 CUDA 可用性自动选设备

在没有 NVIDIA 显卡的电脑上，`torch.cuda.is_available()` 通常仍为 `False`。如果原程序因此直接选择 CPU，导入库后也不会触发 `.cuda()`。可用下面的判断替换原来的设备选择代码，后续继续写 `model.to(device)` 和 `x.to(device)`。

```python
import torch
import iristensor as iris

status = iris.cuda_compat_status()
print(status)
use_gpu = torch.cuda.is_available() or status["enabled"]
device = torch.device("cuda" if use_gpu else "cpu")
```

`enabled` 表示当前进程是否安装了兼容层，`reason` 解释原因。原生 CUDA 可用时优先保留原生行为。如果希望在缺少核显时直接停止，请检查 `status` 和 `iris.device_info()`，不要把自动选出的 CPU 成绩当作核显结果。

### 哪些操作能用核显

| 常见写法 | 0.5.0 的行为 |
| --- | --- |
| `tensor.cuda()`、`model.cuda()`、`.to("cuda")` | 兼容层支持 eager 模式下的显式请求，仅有逻辑设备 `cuda:0`。部分创建函数也支持 `device="cuda"` |
| `@`、`mm`、`matmul`、`bmm`、`addmm` | 对通过兼容层的张量执行支持的矩阵乘法。矩阵输入须非空、稠密、FP32。普通 CPU 张量之间的乘法不会自动转到核显 |
| 标准 `nn.Linear` | 前向及反向矩阵乘法走 Vulkan。部分大型 `Sequential` 全连接网络可把隐藏层结果留在设备上 |
| 标准 `nn.Conv2d` | 只支持 `groups=1`、零填充模式、整数或整数对形式的 padding。矩阵乘法走 Vulkan，展开和折叠仍使用 CPU |
| `x.device`、`x.is_cuda` | PyTorch 张量仍保存在 CPU，看到 `cpu` 和 `False` 可以是正常现象。用设备名和前后计数差判断矩阵计算位置 |
| 其他操作 | 很多操作仍由 CPU 执行，也有不支持的调用会报错。不能直接运行任意 CUDA 扩展、CUDA 流、AMP 或多卡通信 |

上面的分类示例中，交叉熵、ReLU 和 Adam 更新在 CPU 上。每层传输和同步也需要时间。如果你希望参数更新留在 Vulkan 缓冲区中，可以使用下一节的原生训练接口。

### 只转换指定的层

自动兼容会改变当前 Python 进程中的部分 PyTorch 方法。只想改一个模型时，在新进程里用下面的方式显式转换。`convert` 原地修改标准层，不需要再调用 `.cuda()`。

```python
import os
os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"

import torch
import iristensor as iris

model = torch.nn.Sequential(torch.nn.Linear(16, 8), torch.nn.ReLU())
iris.convert(model)
print(model(torch.randn(4, 16)).shape)
```

预期形状为 `torch.Size([4, 8])`。需要同时转换符合条件的卷积层时传入 `conv2d=True`。恢复自动重定向前的 PyTorch 入口可调用 `iris.disable_cuda_compat()`。显式转换的模型可用 `from iristensor.torch_bridge import restore` 后调用 `restore(model)`。在 Notebook 中切换模式时，重启内核再按新顺序导入最简单。

在已有项目中，请把设备请求放在训练循环中。若使用多进程 `DataLoader`，让工作进程只负责准备 CPU 数据，主进程拿到每个批次之后再调用 `.cuda()`。

## 5. 原生 Vulkan 训练与自己的数据

### 先跑一个知道正确答案的回归问题

[原生回归示例](../examples/native_regression.py) 用 8 行训练数据和 4 行留出数据拟合 `y = 2x₁ − 3x₂ + 1`。无需 PyTorch。请在可写的项目根目录运行。

```powershell
.\.venv\Scripts\python.exe .\examples\native_regression.py
```

| 输出 | 怎么看 |
| --- | --- |
| `training MSE before update` | 当前步骤更新参数前的训练均方误差。脚本共更新 40 次 |
| `Validation MSE` | 更新完成后在另外 4 行数据上的误差，越小越好 |
| `Weights` 和 `Bias` | 根据方程，权重应接近 `[2, -3]`，偏置应接近 `1` |
| `Saved` | 本次新建的 `iris_vk_regression_…\weights.npz` 的完整路径。每次运行都会生成新目录 |
| `Reloaded model prediction for [3, 1]` | 重载后应接近 `4`，因为 `2×3 − 3×1 + 1 = 4`。程序还会核对重载前后的结果是否一致 |

以上是数学预期，具体误差会受浮点运算影响。这里的数字很小，便于学习和核对流程。测试吞吐量请用第 8 节。

### 看懂一次更新

在回归脚本里，`x` 的形状是 `(样本数, 2)`，`y` 是 `(样本数, 1)`。`iris.nn.Linear(2, 1)` 对每一行做一次线性变换，预测一个数。

1. `optimizer.zero_grad()` 清除旧梯度，避免和新一轮的梯度累加。
2. `prediction = model(x)` 计算当前预测值。
3. `loss = iris.mse_loss(prediction, y)` 把所有预测误差的平方求平均。
4. `loss.backward()` 计算权重和偏置的梯度。
5. `optimizer.step()` 根据梯度更新参数。一轮前向计算产生的图默认只反向使用一次，下一轮重新调用模型。

`with iris.batch():` 可以合并一批 Vulkan 命令。进入下一个训练步骤前无需把预测值变成 NumPy 数组。`.numpy()`、`.item()` 和 `iris.stats()` 都会等待相关计算完成，通常只在记录日志、验证或保存时使用。

### 换成自己的 CSV

先复制一份 `examples\native_regression.py` 作为 `my_regression.py`，放在项目根目录。准备 `train.csv` 和 `valid.csv` 两个文件放在同一目录。每行两个输入特征加一个目标值，逗号分隔，第一行是列名。先用下面的数据验证文件格式。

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

在 `main()` 中，把原来的 `x, y = dataset([...])` 和 `x_val, y_val = dataset([...])` 两段连同原始数据替换成以下代码，保持和 `model = ...` 同一级缩进。原脚本已导入 NumPy。

```python
    x, y = dataset(np.loadtxt("train.csv", delimiter=",", skiprows=1, ndmin=2))
    x_val, y_val = dataset(np.loadtxt("valid.csv", delimiter=",", skiprows=1, ndmin=2))
```

```powershell
.\.venv\Scripts\python.exe .\my_regression.py
```

换成真实数据时，留出没有参与训练的样本做验证。请先处理空单元格、非数值列和无穷值。若特征量级差异很大，先用训练集的均值和标准差做标准化，验证和预测沿用相同参数，标准差为零的列要单独处理。损失变大或出现 `NaN` 时，先检查数据并尝试把示例中的学习率从 `0.2` 降到 `0.01`。

**有更多特征时**，把 `dataset` 函数中两处列切片改为 `table[:, :-1]` 和 `table[:, -1:]`。创建模型和重载模型时，都将 `iris.nn.Linear(2, 1)` 改成 `iris.nn.Linear(x.shape[1], 1)`。同时把 `query` 换成同样列数的一行，并修改最后的输出标签。若用了标准化，还要保存预处理参数供以后预测使用。

### 只加载权重做预测

把下面的程序保存为 `predict.py`。它读取上面示例产生的两特征模型。若使用自己的模型，先建立与训练时完全相同的网络结构。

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

下面的 PowerShell 命令选择当前目录最近生成的一组回归权重。若训练过不同结构的模型，也可以把最后的 `$weights` 换成需要的文件路径并用引号括起来。

```powershell
$run = Get-ChildItem -Directory -Filter 'iris_vk_regression_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$weights = Join-Path $run.FullName 'weights.npz'
.\.venv\Scripts\python.exe .\predict.py $weights
```

对原始示例，应分别接近 `4` 和 `1`。`state_dict()` 只导出模型参数。重新加载后可以预测或创建新的优化器继续训练，不能恢复上次的动量和步数。

### 如果目标是分类

假设每个样本有两个特征，标签为 `0`、`1`、`2` 三类，最后一层输出就要改成 3 列。以下是完整的小型训练循环，保存为 `classify.py`。它演示接口和输出格式，6 行数据只用于教学。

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

输出的三个整数依次对应三个新样本的预测类别。`cross_entropy` 接收原始得分，每行一个从零开始的整数类别编号。训练前无需自己做 softmax，也不需要把标签展开成独热向量。

## 6. 数值计算与迭代求解

### 矩阵、广播和梯度

`*` 是逐元素乘法，`@` 是二维矩阵乘法。下面把每列减去本列平均数，再计算各行之间的内积。保存为 `matrix.py`。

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

`x.mean(axis=0)` 保留形状 `(1, 2)`，减法会把它广播到三行。居中后首行为 `[-2, -2]`，最后一行为 `[2, 2]`，所以内积矩阵的左上角应为 `8`，右上角应为 `-8`。最后一行输出的是标量损失对原始输入的梯度。

### Jacobi 迭代

[solve_grid.py](../examples/solve_grid.py) 在 512×512 网格上解 262,144 个联立方程。每个格点满足 `5x[i,j] − 上 − 下 − 左 − 右 = 1`，网格外取零。初值全零，执行 64 步。整个过程无需显式构造稠密系数矩阵。

```powershell
.\.venv\Scripts\python.exe .\examples\solve_grid.py
```

`Iterations` 是 Vulkan 提交及等待迭代完成的时间。`full call` 还包括函数内的输入准备、缓冲区和结果读回。示例随后在 CPU 上用 NumPy 独立计算最大绝对残差，检查它是否小于等于 `1e-4`。残差检查不计入这两个时间。

调用 `iris.jacobi2d(rhs, steps=64, diagonal=5.0)` 时，`rhs` 是非空二维数组，返回同形状的 FP32 NumPy 数组。指定 `profile=True` 后返回 `(解数组, 迭代秒数)`。要求 `steps >= 1` 且 `4 < diagonal <= 1e37`。只适用于上述二维五点格式。换右端项、网格或对角系数后，请重新检查残差，固定步数无法保证任意问题都收敛到同一精度。

## 7. 运行 Transformer 专项示例

这两个脚本直接调用固定结构的 Vulkan 训练程序，会在进程内关闭 PyTorch 兼容层。先用小规模命令检查流程。只装了 wheel 时，请从 [v0.5.0 下载页](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0)另行下载相应脚本，放在当前目录。

```powershell
.\.venv\Scripts\python.exe .\train_transformer.py --steps 10 --log-every 2
```

多轮对照要先安装 PyTorch。下例会先让 CPU 跑完两轮，再让核显从相同初值和数据开始跑两轮。

```powershell
.\.venv\Scripts\python.exe .\train_transformer_epochs.py --compare --epochs 2 --steps-per-epoch 10
```

若改为 `--epochs 200 --steps-per-epoch 500`，每端会执行 100,000 次参数更新。请预留足够时间和存储空间。训练脚本使用合成的重复序列，验证准确率反映这项任务上的表现。详见[参数、输出文件和计时说明](transformer.zh-CN.md)。

## 8. 测量速度并减少数据搬运

### 先测矩阵乘法

```powershell
.\.venv\Scripts\python.exe -m iristensor bench --size 1024 --repeats 5
```

这条命令先把 Vulkan 结果和 NumPy 结果对照，再对三种方式各预热一次，报告五次测量的中位数。`--size` 是方阵边长，范围 1 到 4096。`--repeats` 是测量次数，范围 1 到 100。

| 结果行 | 包含的工作 | 适合比较的场景 |
| --- | --- | --- |
| `NumPy CPU` | CPU 上的 NumPy 矩阵乘法 | 本机 CPU 参考值，受 BLAS 库和线程数影响 |
| `Vulkan, inputs already on device` | 已有 Vulkan 输入，乘法后等待完成，结果留在核显缓冲区 | 反复使用同一组数据，输出还要参与后续计算 |
| `Vulkan, with uploads and readback` | 从 NumPy 准备输入、计算、等待、取回 NumPy 结果 | 一次性提速某个 NumPy 操作，或需要立即读取结果 |

加速比等于 CPU 耗时除以同等工作的 Vulkan 耗时。仅作算例，若三行分别为 12、4、15 毫秒，则输入常驻时为 3 倍，含传输时只有 0.8 倍。若你的工作需要立即读回，就应使用后一个数字。这三个数是计算示例，不是硬件实测值。

### 测自己的程序

- 先确认输入规模、初值、精度和结果相当。训练任务还要检查损失和验证指标。每组运行前做预热，重复测量，在相同电源模式下比较。
- 上传可复用的数据一次。把不需要立刻查看的中间量留在 Vulkan 缓冲区中。少在循环内调用 `.numpy()`、`.item()`、`stats()` 或逐步打印。
- 用 `time.perf_counter()` 测一段原生计算时，在开始计时前和结束计时前各调用一次 `iris.synchronize()`。如需衡量整个程序，把数据准备和读回也计入，并说明是否包含首次选型。
- `python -m iristensor tune --quick` 只校准四个小规模矩阵配置。完整 `tune` 会测试更多形状。训练脚本的 `--tune` 是另一套针对固定网络的选型选项。

### 为什么有核显仍然可能比较慢

矩阵很小、批次太小或数据频繁往返时，提交命令和等待的开销可能超过并行计算省下的时间。核显与 CPU 共享系统内存，仍然需要管理缓冲区和同步。`iris.stats()["uploaded_bytes"]` 和 `downloaded_bytes` 统计当前进程中库显式记录的复制量，无法覆盖驱动内部全部流量。观察一次操作的开销时，用操作后与操作前的差值。

## 9. 常用 API 速查

下表约定使用 `import iristensor as iris`。原生 `iris.Tensor` 与 `torch.Tensor` 是不同类型。需要在二者之间转换时，可以用 `iris.tensor(t.detach().cpu().numpy())` 和 `torch.from_numpy(x.numpy())` 复制数据。这样的转换会切断原有梯度链。需要 PyTorch 反向传播时，请用第 4 节介绍的兼容层。

### 张量和模型

| 调用 | 输入、结果和限制 |
| --- | --- |
| `iris.tensor(data, requires_grad=False)` | 非空实数标量、向量或二维矩阵，转换为 FP32。输入标量按单元素缓冲区保存 |
| `iris.manual_seed(42)`、`iris.randn(32, 8)`、`iris.zeros(32, 8)`、`iris.ones(32, 8)` | 设置原生随机生成器种子或创建张量。初始数据由主机准备 |
| `x.shape`、`x.numel()` | 返回形状与元素个数 |
| `a + b`、`a - b`、`a * b`、`a / b`、`x ** 2` | 逐元素运算，允许兼容的广播。幂运算只实现平方 |
| `a @ b`、`iris.matmul(a, b, trans_b=True)` | 前者要求 `(M,K) @ (K,N)`，后者接收 `(M,K)` 和 `(N,K)`，输出都是 `(M,N)` |
| `x.sum()`、`x.mean(axis=1)` | 不指定轴时归约全部元素，矩阵按轴 0 或 1 归约时保留该维度，长度变为 1 |
| `loss.backward()`、`x.grad`、`x.zero_grad()` | 标量损失可直接反向传播。非标量要传入同形梯度。叶张量上的梯度会累计 |
| `iris.no_grad()`、`x.detach()` | 前者用于不记录梯度的上下文，后者返回共享当前缓冲区的无梯度张量 |
| `iris.nn.Linear(in_features, out_features)` | 输入 `(N, in_features)`，输出 `(N, out_features)`。默认包含偏置 |
| `iris.nn.Sequential(...)` | 顺序组合层。常用激活层有 `ReLU()`、`Tanh()`、`Sigmoid()` |
| `iris.mse_loss(pred, target)`、`iris.cross_entropy(logits, labels)` | 回归要求同形状。分类得分形状 `(N,C)`，标签形状 `(N,)` 或 `(N,1)`，取值从 0 到 C−1 |
| `iris.optim.SGD(params, lr=0.01)`、`iris.optim.Adam(params, lr=0.001)` | 传入 `model.parameters()`。SGD 可用 `momentum`，两者均支持 `weight_decay` |
| `model.state_dict()`、`model.load_state_dict(state)` | 导出按名称索引的 NumPy 数组，或原地恢复。参数名称和形状均须一致 |

### 设备与执行

| 调用 | 用途 |
| --- | --- |
| `iris.list_devices()`、`iris.is_available()` | 枚举设备，或检查当前选择的 Vulkan 设备能否初始化 |
| `iris.device_info()`、`iris.device_name()` | 查看当前设备、类型、厂商号、驱动信息和 `max_buffer_bytes` 等。单缓冲区上限不等于可用总内存 |
| `iris.batch()`、`iris.synchronize()` | 合并命令或等待完成。退出最外层 `batch` 时会等待，读回数据也会提前触发同步 |
| `iris.stats()` | 返回累计 `kernels`、`dispatches`、`submits`、复制字节数、`allocated_bytes` 和 `cached_bytes` 等 |
| `iris.empty_cache()` | 归还未被使用的缓存缓冲区。仍由张量持有的内存不会释放 |
| `iris.tune(quick=True)`、`iris.tuning_info()` | 执行矩阵内核校准，或查看当前进程内已选择的内核及可用的时间记录 |
| `iris.cuda_compat_status()`、`iris.enable_cuda_compat()`、`iris.disable_cuda_compat()` | 查询、尝试启用或关闭 PyTorch 兼容。启用后仍需显式请求设备 |
| `iris.convert(model, conv2d=False)` | 原地转换标准全连接层，可选转换部分卷积层。不会遍历替换任意自定义计算 |

## 10. 按现象排查

| 现象 | 先做什么 |
| --- | --- |
| `No module named iristensor` | 在报错的解释器下运行 `-m pip show iristensor`。检查 IDE 的解释器和安装时是否一致。源码根目录能导入，并不代表其他目录也已安装 |
| `can't open file`、找不到 `examples` | 查看 `Get-Location` 和 `Get-ChildItem -Name`。wheel 不含示例目录，发布时的源码快照也没有后来补充的示例。请使用 main 源码 ZIP |
| `No module named torch` | 仅第 4 节和 CPU 对照需要 PyTorch。在同一环境中安装，重启 Python 进程 |
| Vulkan 加载器缺失或找不到核显 | 运行 `list`。检查显卡驱动是否提供 Vulkan，设备是否有 `compute=True`。安装 Python 绑定本身不会安装显卡驱动 |
| 出现 `Torch not compiled with CUDA enabled` | 在第一次调用 `.cuda()` 前导入 IrisTensor，检查 `cuda_compat_status()`。若调用的是原生 CUDA 扩展、流等专用接口，兼容层无法处理 |
| 计数为零 | 先跑 `cuda-check`，确认实际进入了支持的运算。检查自动设备判断、模型和输入是否都按预期接入。只移动张量不会增加矩阵乘法次数 |
| 报输入类型或形状错误 | 核对 FP32、空张量、矩阵内维、回归目标列数。PyTorch 的分类标签保持 `torch.long`。原生接口的输入维度最多为二 |
| 内存不足或单缓冲区超限 | 缩小批量、矩阵或序列长度，避免长期保留计算图。显式删除已不用的引用后再考虑 `iris.empty_cache()` |
| 初次运行较慢 | 可能在初始化设备和选择计算内核。先跑小例子，再分别测首次启动和稳定运行。固定网络的驱动问题可尝试 `--no-replay --tune off` |

### 单独指定设备或恢复默认值

通常无需手动选择。若有多块显卡，先看 `list` 的实际编号。例如，仅当编号 1 是目标 Intel 核显时，才在新 PowerShell 窗口中运行下面两行。设备编号与兼容层的逻辑名称 `cuda:0` 是两套编号。

```powershell
$env:IRISTENSOR_DEVICE = "1"
.\.venv\Scripts\python.exe -m iristensor check
```

下面只清除当前 PowerShell 会话里的临时设置。请在新的 Python 进程中重新检查设备及兼容状态。

```powershell
Remove-Item Env:IRISTENSOR_DEVICE -ErrorAction SilentlyContinue
Remove-Item Env:IRISTENSOR_CUDA_COMPAT -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m iristensor check --debug
```

### 收集诊断信息和卸载

```powershell
.\.venv\Scripts\python.exe -m iristensor --help
.\.venv\Scripts\python.exe -m pip show iristensor numpy vulkan
.\.venv\Scripts\python.exe -m iristensor list
.\.venv\Scripts\python.exe -m iristensor check --debug
```

反馈问题时请附上触发错误的最小代码、完整命令、显卡与驱动版本、Python 版本、实际输出和预期输出。涉及 PyTorch 时附上 PyTorch 版本及 `cuda-check --debug` 的输出。公开日志前请移除个人路径和私有数据。

只想取消 PyTorch 重定向，按第 4 节关闭即可。确实要从当前环境卸载时，运行下面的命令。它不会删除自己保存的模型和数据。从源码目录仍可能导入本地副本，验证卸载时请切换到其他目录。

```powershell
.\.venv\Scripts\python.exe -m pip uninstall iristensor
```
