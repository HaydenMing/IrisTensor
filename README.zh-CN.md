# IrisTensor 0.5.0

[English](README.md) · [下载 v0.5.0](https://github.com/HaydenMing/IrisTensor/releases/tag/v0.5.0) · [发布说明](RELEASE.md)

IrisTensor 在 Intel Iris Xe 核显上使用 Vulkan Compute 训练 FP32 因果 Transformer。原生训练程序把前向传播、梯度计算和 AdamW 更新放在核显上，主机负责调度、同步、记录和保存。

一次 Intel Iris Xe 本机测试报告的训练加速比为 **2.915×**，基准为 PyTorch CPU。该次测试未附 CPU 型号、驱动版本、完整参数、原始耗时、验证成绩与重复次数，也未独立复现。结果仅供参考。下表和命令描述程序默认设置，具体实测条件尚待补充。

## 第一次使用

| 想做什么 | 安装后执行的命令 | 需要 PyTorch |
| --- | --- | --- |
| 检查驱动和可用设备 | `python -m iristensor list` | 否 |
| 只用核显训练 | `python train_transformer.py` | 否 |
| 先训练 CPU，再训练 Vulkan | `python train_transformer.py --compare` | 是 |
| 重复使用同一训练集 | `python train_transformer_epochs.py --epochs 2` | 仅对照时需要 |
| 检查 PyTorch 兼容层 | `python -m iristensor cuda-check` | 是 |

需要 64 位 Python 3.10 或更新版本，并安装支持 Vulkan 的 Intel 显卡驱动。下面两种安装方式任选其一。pip 会安装 NumPy 和 Python Vulkan 绑定。原生训练程序使用 66 个预编译 SPIR-V 模块，无需 CUDA、PyTorch 或 Vulkan SDK。

### 方式一 · 下载现成的安装包

把 [wheel](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/iristensor-0.5.0-py3-none-any.whl)、[单轮训练脚本](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/train_transformer.py) 和 [多轮训练脚本](https://github.com/HaydenMing/IrisTensor/releases/download/v0.5.0/train_transformer_epochs.py) 放在同一个目录，在该目录打开 PowerShell。

```powershell
python -m pip install .\iristensor-0.5.0-py3-none-any.whl
python -m iristensor list
python .\train_transformer.py --steps 10 --log-every 2
```

### 方式二 · 从源码安装

```powershell
git clone --branch v0.5.0 https://github.com/HaydenMing/IrisTensor.git
cd IrisTensor
python -m pip install .
python -m iristensor list
python .\train_transformer.py --steps 10 --log-every 2
```

没有 Git 时，可直接[下载源码 ZIP](https://github.com/HaydenMing/IrisTensor/archive/refs/tags/v0.5.0.zip)，解压后在包含 `pyproject.toml` 的目录执行上面最后三行。

首次运行时，确认程序显示了 Intel 核显名称。选型完成后会显示初始验证损失，接下来每两步输出一次耗时和吞吐量。10 步适合检查执行流程。判断模型是否学会规律时，请增加训练步数，并观察验证集上的表现。

### 先 CPU 后 Vulkan

对照模式需要同一环境中有支持缩放点积注意力的 PyTorch。

```powershell
python -m pip install "torch>=2.0"
python .\train_transformer.py --compare
```

CPU 在独立进程中完成线程选择、预热、正式训练、验证和保存，退出后才初始化核显。Vulkan 加载相同的训练前参数和全部批次，独立计算位置偏置，重新开始训练。不同的浮点归约次序可能带来差异。主要比较同次执行的两端结果。

只训练核显时运行下面这条命令。此入口关闭 PyTorch 兼容层，使用 Vulkan 生成参数和数据，只接受 Intel 集成 GPU。单独运行与对照模式使用不同的随机生成器，相同种子不保证这两种模式的数据逐项一致。

```powershell
python .\train_transformer.py
```

若需隔离性能优化对旧版的影响，使用下列命令。两端都恢复 0.4 的位置初始化与原始注意力结构，并保留新版执行优化。

```powershell
python .\train_transformer.py --compare --classic
```

### 多轮训练

```powershell
python .\train_transformer_epochs.py --epochs 2 --steps-per-epoch 10
python .\train_transformer_epochs.py --compare --epochs 200 --steps-per-epoch 500
```

多轮脚本依赖 IrisTensor 0.5.0 的内部接口。第二条命令会让 CPU 和 Vulkan 各自更新 100,000 次参数。默认 200 轮，每轮 500 个批次。训练集只生成一次，每轮按相同次序使用，轮间保留权重、AdamW 动量和全局步数。每轮都在同一份独立验证集上评估，将结果追加到 `cpu_epochs.jsonl` 或 `vulkan_epochs.jsonl`。权重文件只保留最新一轮，不能完整恢复优化器状态。

## 训练内容和准确率

默认模型有 19,692,544 个可训练参数，6 层、8 头、每头 64 维、隐藏维 512、FFN 宽 2048。每步 4 条长度 512 的序列，正式训练 500 步，共 1,024,000 个输入词元。ReLU、Pre-LayerNorm、因果自注意力、AdamW、学习率 0.0003、权重衰减 0.01。默认预热 2 步，再从相同初值重置训练，AdamW 第一步覆盖两阶动量。

合成数据中的每条序列都是独立随机片段的重复。词表 512，默认周期 64。预测目标是下一词元，不能注意未来。前 63 个目标没有可供复制的历史，和旧版一样排除在损失与准确率之外。每步计入 1,796 个目标。验证使用独立的 8 批数据，共 14,368 个计分位置。同一片段内部的重复目标相关，不能把它们都视为独立抽样。均匀随机猜测准确率约为 0.195%，均匀分布的交叉熵约为 6.2383。

默认启用针对重复序列的两项改动。

- 从训练集前至多 8 个批次的输入估算不同间距的词元相等频率。统计只访问每条序列的前 T 个输入，排除最后一个目标专用词元和所有验证样本。对间距 L，有效配对数为 N，匹配数为 M，词表大小为 V。令 s = max(0, (M − N/V)/(N + 32))，首层注意力在缩放后的 QK 分数上加 12s²。查询位置 i 关注历史位置 j 时使用 L = i − j + 1，因为预测的是位置 i + 1。没有配对时偏置为零。训练全过程冻结这张表。计算时不传入周期参数，也不改动分类输出。
- 可训练绝对位置向量的初始标准差从 1 降为 0.1，减少随机位置向量对相同词元的干扰。其余各层维持原有因果注意力。

这是为这种合成任务提供的归纳偏置，模型可以利用训练输入中的重复规律。验证集来自相同周期分布。高分也不能用来推断自然语言建模效果、跨周期迁移能力，或证明旧模型在没有帮助时可以学会周期。若周期等于序列长度，输入内没有完整的周期配对，这种方法就得不到对应的信号。

## 性能实现

- 预编译的 xe16、xe32 矩阵乘法分别沿 K 维使用 16 和 32 深的分块。每组 128 线程，64×64 输出块，8×4 寄存器微块，16 KiB 共享内存，FP32 累积。保留 r8 等已有方案。
- 程序在正式训练前为各类矩阵形状、转置和融合操作单独选型。用 GPU 生成合成矩阵，检查候选输出与原有 Vulkan 基准内核的每个元素，主机只读回检查标量。候选的中位耗时包含可选的转置操作与同步。该检查只能发现与参考实现的差异。设备、驱动、形状和版本对应的选型结果缓存在本机，默认 Windows 目录为 %LOCALAPPDATA%\IrisTensor。
- 因果注意力将 QK 和 dO·V 的工作组映射到下三角。长度 512 时每个头只调度 136 个 32×32 分块。概率矩阵仍保留完整存储。其余注意力矩阵乘按有效行列范围收缩，softmax 和反向归约采用四路归并。
- 宽度 512 的 LayerNorm 及其梯度、AdamW 更新使用 vec4。残差梯度原地累加，默认每步省去 12 次单独的逐元素加法。参数更新之间只在有数据依赖或分段结束时同步。
- 训练图重用命令缓冲区、描述符和临时存储。设备上的计数器推进批次偏移与 AdamW 迭代号，正式训练后核对终点。设备每阶段支持的存储缓冲区少于 5 个时自动改用逐步 Vulkan 提交。CPU 负责 Python 控制流、驱动、计时、同步、日志和保存。
- 通用 PyTorch 用法仍保留 import iristensor 和受支持的 .cuda() 重定向。兼容层只把支持的部分交给 Vulkan，其余算子可能使用 CPU。这个脚本直接使用 iristensor.vk_transformer 训练整套固定网络的前向、梯度和参数更新，不依赖通用兼容层。

## 看懂输出

输出目录以 `iris_vk_` 或 `iris_compare_` 开头，每次运行都会新建目录。可用 `--output-dir` 指定父目录。查看本目录中最新一次对照结果时，可以运行下面的 PowerShell 命令。

```powershell
$run = Get-ChildItem -Directory -Filter 'iris_compare_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $run.FullName 'comparison.json') -Raw | ConvertFrom-Json
```

先看两端参数量、初始损失以及预热更新一次后的损失是否接近。检查异常时，程序保留原始耗时，`met_target` 为 `null`。再比较 `speedup` 和两端各自的验证指标。JSON 中的准确率用小数表示，例如 0.25 代表 25%。每次打印的训练损失是该区间最后一步的值。

| 项目 | 含义 |
| --- | --- |
| seconds、ms、rate | 正式训练含前向、反向、优化器、调度及设备等待。吞吐量按全部输入词元计 |
| setup_seconds、tuning_seconds | 准备时间包含选型、预热和初始验证。调优时间是其中一部分，两者不相加 |
| initial_loss、validation_loss | 相同留出集的初始与最终交叉熵，另有对应准确率 |
| after_one_update_loss | 默认预热下更新一次后的下一批训练损失，便于发现明显的反向或更新差异 |
| comparison.json | 加速比、3 倍目标对应的延迟、核对结果和最终准确率差。仅比较模式生成 |
| vulkan.json | 模型配置、内核选择、各区间耗时、末步损失、显式传输统计及内核调度次数 |
| vulkan.npz、cpu.pt | 最终参数，默认另含 lag_prior。权重文件不包含优化器状态。cpu.pt 只在比较时生成 |

每次创建独立输出目录。正式训练每个日志区间结束时只读回一个 FP32 损失，默认单轮 50 次共 200 字节。核验计数器、初始和最终验证、预热、调优与保存均在计时区间之外。传输统计仅涵盖库的显式复制，无法计量驱动内部流量。训练加速比按 CPU 正式训练秒数除以 Vulkan 正式训练秒数计算。脚本根据本次 CPU 实测值计算 3 倍目标对应的延迟。

## 参数与排查

| 选项 | 用途 |
| --- | --- |
| --tune auto | 默认，复用本机候选缓存，缺少时在核显选型 |
| --tune refresh | 强制重新选型 |
| --tune off | 跳过选型，优先使用原有 r8 内核 |
| --no-replay | 逐步录制与提交 Vulkan 命令，便于排查驱动兼容性 |
| --classic | 关闭训练输入统计偏置，恢复原始位置向量初始化 |
| --steps、--warmup、--log-every、--val-batches | 正式步数、预热步数、日志间隔、验证批数 |
| --batch-size、--seq-len、--period | 批量、序列长度、重复片段长度。序列长度须为 32 的倍数且不超过 1024 |
| --vocab-size、--heads、--layers | 词表大小、注意力头数、层数 |
| --lr、--weight-decay、--seed、--output-dir | 优化器选项、随机种子、输出父目录 |

若以前手动设置了 IRISTENSOR_GEMM，会覆盖自动选型。PowerShell 可使用 `Remove-Item Env:IRISTENSOR_GEMM -ErrorAction SilentlyContinue` 清除当前会话中的设置。若出现重放或驱动报错，可先加 `--no-replay --tune off`。内存压力过高时可减小 batch。建议在相同的接电状态与电源模式下对比，先检查两端损失是否一致。初始损失与一次更新的标量核对属于诊断，不能证明所有梯度正确。


### 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到 Intel 核显或 Vulkan 加载器 | 执行 `python -m iristensor list`。确认驱动提供 Vulkan，并且 Intel 集显有可用的计算队列 |
| 命令重放出现驱动错误 | 加上 `--no-replay --tune off` 重新运行，训练仍然使用 Vulkan |
| 内存不足 | 先尝试 `--batch-size 1 --seq-len 128 --period 64`。注意力矩阵的存储量与序列长度的平方成正比 |
| 多轮训练提示版本不符 | 运行 `python -m pip show iristensor`，检查当前 Python 环境是否安装 0.5.0 |
| 两端初始损失相差较大 | 核对设置、初始权重和掩码，关闭调优与重放排查后再解读速度 |

## 在自己的 Python 程序中使用

以下示例均在新的 Python 进程中运行。原生入口用于本项目定义的固定架构，训练时可以直接读取返回字典中的耗时和验证准确率。

```python
import os
os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"
from iristensor.vk_transformer import Config, train_vulkan

metrics = train_vulkan(Config(steps=10, log_every=2))
print(metrics["ms"], metrics["accuracy"])
```

### PyTorch 兼容层

下面演示支持的 FP32 全连接层。真实 CUDA 可用时优先保留 CUDA 行为。兼容层保持 `torch.cuda.is_available()` 的原值，示例最后一行输出设备名称和已完成的 Vulkan 矩阵乘法次数。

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


在适用的环境中，导入 `iristensor` 可能为整个 Python 进程重定向部分 PyTorch 方法和工厂函数。张量仍存放在 CPU 上，支持的矩阵乘法转交给 Vulkan。通用 CUDA 扩展无法直接运行。需要关闭自动重定向时，可在导入前设置 `IRISTENSOR_CUDA_COMPAT=0`，或在导入后执行 `iristensor.disable_cuda_compat()`。两个原生训练程序已经关闭自动重定向。

## 阅读源码与修改着色器

[模型与反向传播](iristensor/_vk_model.py) 定义训练步骤，[矩阵内核选型](iristensor/_vk_plan.py) 和 [命令重放](iristensor/_vk_graph.py) 管理执行过程。[着色器目录](iristensor/shaders) 同时包含 GLSL 源码与编译好的 SPIR-V 文件。

修改 GLSL 后，将 Vulkan SDK 的 glslangValidator 和 spirv-val 加入 PATH。在仓库根目录执行以下命令。第二条命令只检查语法和文件清单，不会启动训练。

```powershell
python .\tools\compile_shaders.py
python .\tools\check_release.py
```

提交测试结果时请附上实际命令、CPU 型号、GPU 与驱动版本、Python 与 PyTorch 版本、电源模式、验证准确率和多次运行的耗时。分享日志前先确认设备信息可以公开。
