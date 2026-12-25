# 微调 LayoutLens

简体中文译文 · [English](TRAINING.md) · [快速开始](README.zh-CN.md#快速开始)

在仓库根目录激活 Python 3.11 或更高版本的虚拟环境。使用 `--full` 可从正式版 ONNX 开始[全参数训练和断点续训](TRAINING.md#full-network-training)。下文介绍默认的最后一层微调，共更新 580 个参数。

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

每轮使用新的输出目录。程序按文件摘要去重，并检查训练集和验证集是否重叠。

验证通过后，程序将单输出模型保存到 `runs/first/LayoutLens.onnx`。若 `runs/first/validation.json` 中的 `selected` 为 `null`，表示所有候选都未通过。

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx examples/plan.png outputs/refined.png
```

## 导出条件

- 平均交并比（IoU）须同时超过原版和原版镜像融合结果。
- 各类 IoU、精确率和召回率均须达到原版水平。
- 任一验证图中门或窗的命中数减少、误报数增加，都会淘汰该候选。

在通过检查的模型中，优先选择单图平均 IoU 下降张数最少的模型，若持平则选整体平均 IoU 最高的模型。

## 评测方法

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
