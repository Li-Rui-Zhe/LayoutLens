# 微调 LayoutLens

[English](TRAINING.md) · 简体中文 · [快速开始](README.zh-CN.md#快速开始)

请使用 Python 3.11 或更高版本，在虚拟环境中从仓库根目录运行以下命令。

## 全参数训练

先下载 [LayoutLens.onnx](README.zh-CN.md#快速开始)，再准备[一一对应的 PNG 图像和标注文件](#准备标注并训练)。Intel Mac 请使用 Python 3.11。建议在独立的虚拟环境中安装训练所需的可选依赖。

```sh
python -m pip install -e ".[full]"
python -m layoutlens.train models/LayoutLens.onnx data runs/mixed --full --epochs 5
python -m layoutlens.evaluate runs/mixed/best.onnx data --baseline models/LayoutLens.onnx --split val
```

训练使用 PyTorch，按 CUDA、MPS、CPU 的顺序选择设备。也可以用 `--device cpu`、`--device mps` 或 `--device cuda` 指定设备。每轮训练都会遍历全部训练图像一次。默认参数为 `--seed 73 --crop-fraction 0.7 --learning-rate 3e-5`。

训练程序用验证样本比对 PyTorch 和 ONNX 输出的原始分数（logits），再用 CPU 推理器评估每个导出的模型。

若训练中断，在原命令中加上 `--resume`，即可从上一个完整轮次结束时的状态继续训练。`--epochs` 指定目标总轮数，中断的那一轮会重新运行。

```sh
python -m layoutlens.train models/LayoutLens.onnx data runs/mixed --full --resume --epochs 5
```

- `recipe.json` 记录输入文件和数据集划分的哈希值、训练设置、设备及 PyTorch 版本。恢复训练时，程序会核对这些信息。
- `epoch-N/` 保存第 N 轮的单输出 ONNX 权重、优化器状态和验证指标。
- `best.onnx` 保存验证集上表现最好的候选模型。程序对比初始模型，分别计算漏检门、漏检窗、误检门和误检窗四项的增加量，选择增加量总和最小的模型。若结果相同，则依次优先选择门窗全部识别正确的图纸更多、门窗错误总数更少、平均交并比（IoU）更高的模型。
- `validation.json` 列出基线结果、每轮的验证结果和最佳轮次的门窗检查结果。部署候选模型前，请逐项核对完整的发布条件。

## 输出层微调

默认训练命令只调整最后一层的 580 个参数，其余网络参数保持不变。

## 导出基础模型

创建 `models/` 目录，从 [OpenBIM-FloorPlan-AI v1.0.0](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) 下载 [M2_DA_FT_v2_best.pt](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt) 并放入该目录。以下命令将原始 M2-DA 导出为 `structure.onnx`，并用它生成示例掩膜。

`M2_DA_FT_v2_best.pt` 的 SHA-256 如下。

```text
cd7f41460ca1d3cc99bca9c61db8ac83d0381ddec385d55257e3ccb99967ffd7
```

```sh
python -m pip install ".[export]"
python -m layoutlens.export models/M2_DA_FT_v2_best.pt models/structure.onnx
python -m layoutlens.inference models/structure.onnx examples/plan.png outputs/mask.png
```

导出需要相互兼容的 PyTorch 和 torchvision。如果 pip 找不到适合本机的版本，可以在支持的机器上执行前两条命令，再将导出的 `structure.onnx` 复制回本机的 `models/` 目录。

## 准备标注并训练

按户型划分训练集、验证集和测试集，同一户型的不同版本放入同一组。每张 PNG 图对应一个同名的 TXT 标注文件。

```text
data/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
```

每行标注由类别编号和归一化多边形坐标组成，格式为 `class x1 y1 x2 y2 x3 y3 ...`。训练标签使用 **0 墙、1 门、2 窗**，程序自动映射到[掩膜索引](README.zh-CN.md#掩膜格式)。

```sh
python -m pip install ".[train]"
python -m layoutlens.train models/structure.onnx data runs/first
python -m layoutlens.evaluate models/structure.onnx data
```

每次启动新的训练任务时，请使用新的输出目录。程序按文件摘要去重，并检查训练集和验证集是否重叠。

验证通过后，程序将单输出模型保存到 `runs/first/LayoutLens.onnx`。若 `runs/first/validation.json` 中的 `selected` 为 `null`，表示所有候选都未通过。

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx examples/plan.png outputs/refined.png
```

## 导出条件

输出层微调程序在写入 `LayoutLens.onnx` 前会执行以下检查。

- 平均交并比（IoU）须同时超过原版和原版镜像融合结果。
- 各类 IoU、精确率和召回率均须达到原版水平。
- 任一验证图中门或窗的命中数减少、误报数增加，都会淘汰该候选。

在通过检查的模型中，优先选择单图平均 IoU 下降张数最少的模型，若持平则选整体平均 IoU 最高的模型。

## 评测方法

用同一批验证图纸对比候选模型和当前部署的模型。

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data --baseline models/LayoutLens.onnx --split val --device cpu
```

输出最外层的指标对应候选模型，`baseline` 包含参考模型的指标。`opening_changes` 根据门窗命中数和误报数的变化，将图纸 ID 分组。同一张图上既有改善又有退步时，程序会将它归入 `mixed`。请检查 `mixed` 和 `worsened` 两组，找出识别效果退步的情况。选定候选模型后，使用默认的 `--split test` 在测试集上评测。

训练验证和独立评测均输出 `plan_openings`。门窗按类别逐扇一对一匹配，中心容差为原图长边的 1.5%。所有标注门窗都命中且没有误报时，计入整图门窗全对数 `exact`。全对比例 `exact_rate` 取值为 0 到 1。漏检图数 `with_misses` 和误报图数 `with_extras` 可以包含同一张图。

### CubiCasa5K

我们用 1,093 张户型图的 CPU 推理缓存对比了两种处理方式。两版使用相同的微调权重，v0.1.0 还用原始分割层复核门窗。三类平均 IoU 是墙、窗、门各自的交并比的平均值。

| 指标 | v0.1.0（双输出复核） | v0.2.0（单输出） |
|---|---:|---:|
| 三类平均 IoU | 79.70% | 80.08% |
| 门命中 / 9,776 | 9,196 | 9,225 |
| 门误报 | 355 | 329 |
| 窗命中 / 7,427 | 6,398 | 6,419 |
| 窗误报 | 575 | 529 |

按门窗命中和误报逐图比较，132 张改善，94 张退步，18 张有得有失，849 张持平。这组图用于回归检查，预训练可能接触过同源样本。

### ResPlan-FP

在 256 张 ResPlan-FP 图上，补窗将窗召回率从 **50.34% 提升至 56.45%**，误报均为 342 次。

ResPlan-FP 评测使用 `test.jsonl` 第 377 至 632 行（从 1 开始计数）。按图片文件摘要检查，与调参集没有重复。下方命令使用 Core ML，其他平台可改用 `--device cpu`，不同设备的结果可能略有差异。

评测使用[快速开始](README.zh-CN.md#快速开始)中的 v0.2.0 模型，其微调层取自 v0.1.0。

安装 `.[train]` 依赖后，把 ResPlan-FP 的 `test.jsonl` 和 `images_test.tar` 一起放入 `data/resplan-fp/`。使用实际的 `LayoutLens.onnx` 路径运行下方命令，可复测整个区间。结果会随权重变化。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256 --device coreml
```

检查器对同一张图复用一次双视角推理，按图片摘要去重。若任一张图中门或窗命中减少或误报增加，报告会在 `regressions` 中列出图纸 ID，命令以状态码 1 退出。

示意图取自 v0.1.0 的 ResPlan-FP 第 378 行 `resplan/16653`。当前版本使用 Core ML 复测，11 扇窗中，补窗前命中 5 扇，补窗后命中 6 扇，误报均为 4 扇。15 扇门中两次都命中 12 扇，误报均为 1 扇。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1 --device coreml
```

## 转换 v0.1.0 旧模型

v0.1.0 下载文件可以直接使用。要从文件中移除原始分割层，执行以下命令，再将示例模型路径换成 `models/LayoutLens-single.onnx`。

```sh
python -m pip install "onnx>=1.18,<2"
python -m layoutlens.export --single-output models/LayoutLens.onnx models/LayoutLens-single.onnx
```

## 开发

代码、命令行提示、提交记录、发布说明和文档原文统一使用英文。简体中文译文放在 `*.zh-CN.md` 文件中。

在仓库根目录安装开发依赖并运行测试。

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```
