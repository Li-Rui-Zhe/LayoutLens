# LayoutLens

[English](README.md) · **简体中文**

**用本地 CPU 识别户型图中的墙、窗和门。** LayoutLens 生成带透明背景的 PNG 掩膜，可以叠加到原图上，也可以在应用中逐像素读取类别。

![两居室原图与 CPU 分割结果对照。绿色为墙，蓝色为窗，紫色为门。](examples/comparison.png)

LayoutLens 在这张[合成的两居室户型图](examples/plan.png)上识别出了全部 **4 扇门和 8 扇窗**。右侧掩膜已还原到原图尺寸。

[快速开始](#快速开始) · [掩膜格式](#掩膜格式) · [门窗修复](#门窗修复) · [微调](#微调) · [评测记录](#评测记录)

## 快速开始

推理只需一个模型文件。**[下载 LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.1.0/LayoutLens.onnx)**（[v0.1.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.1.0)，93.2 MiB），在仓库根目录创建 `models/` 文件夹，将文件放入其中。

<details>
<summary>校验 LayoutLens.onnx 的 SHA-256</summary>

```text
5d7a80943f1d63af53c0c637b73d64624c36a885f535890da20d0c09f512d22b
```

</details>

### 1. 安装

使用 Python 3.11 或更高版本，在仓库根目录执行以下命令。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

在 Windows PowerShell 中，将激活环境的命令换成 `.\.venv\Scripts\Activate.ps1`。

### 2. 运行示例

```sh
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

程序会自动创建输出目录。看到 `{"provider": "CPUExecutionProvider"}` 后，打开 `outputs/mask.png` 查看结果。处理自己的户型图时，替换 `examples/plan.png` 即可。

## 掩膜格式

示例输出一张 512 × 512 的索引 PNG，每个像素存储一个类别编号。掩膜尺寸由模型的输入尺寸决定。

| 掩膜索引 | 含义 | 显示颜色 |
|---|---|---|
| 0 | 背景或低置信度区域 | 透明 |
| 1 | 墙 | 绿色 |
| 2 | 窗 | 蓝色 |
| 3 | 门 | 紫色 |

用最近邻插值缩放可以保留类别索引。以下 Python 代码将掩膜还原到原图尺寸，并保存叠加效果。

```python
from PIL import Image

plan = Image.open("examples/plan.png").convert("RGBA")
mask = Image.open("outputs/mask.png").resize(plan.size, Image.Resampling.NEAREST)
Image.alpha_composite(plan, mask.convert("RGBA")).save("outputs/overlay.png")
```

**无门通道**需要结合平面几何判断。透明像素也可能表示识别置信度低，判断能否通行时还要检查墙体是否连续、开口是否足够宽。

## 门窗修复

LayoutLens 用同一个模型处理原图和水平镜像。将镜像结果翻回原方向后，程序按原图 70%、镜像 30% 融合预测，再参照原始分割层的结果复核门窗位置，最后根据同一张图上的窗户符号补回漏检的窗。

![补窗前后的同一区域。橙框中的绿色墙段被修正为蓝色窗户。](examples/window-recovery.png)

左图橙框里的双线起初被识别为墙，右图显示补回的窗。在 [256 张低分辨率户型图](#resplan-fp-低分辨率户型图补窗)上，补窗让窗召回率从 **48.59% 提升到 54.75%**，两次评测的窗误报数均为 372。

<details>
<summary>在应用中接入门窗修复</summary>

在 Python 中调用 [`layoutlens.inference.predict`](layoutlens/inference.py) 即可得到修复后的类别掩膜。

```python
import onnxruntime as ort
from layoutlens.inference import predict, read_image

mask = predict(ort, "models/LayoutLens.onnx", read_image("examples/plan.png"))
```

`LayoutLens.onnx` 的两个输出分别来自微调后的分割层和原始分割层。推理代码用第二个输出 `layoutsculpt_reference_logits` 检查门窗偏移、粘连、缺失和新增碎片。仅读取第一个 ONNX 输出会跳过镜像融合、门窗复核和补窗。

</details>

<details>
<summary>复测图中的案例</summary>

两张局部图使用同一份双输出模型权重，样本来自 ResPlan-FP 第 378 行 `resplan/16653`。整张图共标注 11 扇窗，补窗后命中从 4 扇增加到 5 扇，误报均为 5 扇。15 扇门中两次都命中 12 扇，误报均为 2 扇。

按[评测说明](#resplan-fp-低分辨率户型图补窗)准备好数据和模型后，运行以下命令对比命中和误报数。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1
```

</details>

## 微调

### 用上游权重运行示例

创建 `models/` 目录，从 [OpenBIM-FloorPlan-AI v1.0.0](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) 下载 [M2_DA_FT_v2_best.pt](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt) 并放入该目录。以下命令将原始 M2-DA 导出为 `structure.onnx`，并用它生成示例掩膜。

```sh
python -m pip install ".[export]"
python -m layoutlens.export models/M2_DA_FT_v2_best.pt models/structure.onnx
python -m layoutlens.inference models/structure.onnx examples/plan.png outputs/mask.png
```

基础模型只对原图做一次分割。打开 `outputs/mask.png` 查看结果，或继续用自己的标注数据微调，生成支持[门窗修复](#门窗修复)的 `LayoutLens.onnx`。

<details>
<summary>导出环境与上游权重校验</summary>

导出需要相互兼容的 PyTorch 和 torchvision。如果 pip 找不到适合本机的版本，可以在支持的机器上执行前两条命令，再将导出的 `structure.onnx` 复制回本机的 `models/` 目录。

`M2_DA_FT_v2_best.pt` 的 SHA-256 如下。

```text
cd7f41460ca1d3cc99bca9c61db8ac83d0381ddec385d55257e3ccb99967ffd7
```

</details>

### 准备标注并训练

按户型划分训练集、验证集和测试集，同一户型的不同版本放入同一组。每张 PNG 图对应一个同名的 TXT 标注文件。

```text
data/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
```

每行标注由类别编号和归一化多边形坐标组成，格式为 `class x1 y1 x2 y2 x3 y3 ...`。训练标签使用 **0 墙、1 门、2 窗**，程序自动映射到上表的输出索引。

```sh
python -m pip install ".[train]"
python -m layoutlens.train models/structure.onnx data runs/first
python -m layoutlens.evaluate models/structure.onnx data
```

每轮使用新的输出目录。训练冻结特征提取网络，仅更新末层卷积的 580 个参数。程序按文件摘要去重，检查训练集和验证集之间的重复。

查看 `runs/first/validation.json` 中的 `selected.filename`。验证通过后，程序会导出 `runs/first/LayoutLens.onnx`，可直接将这个路径用于[快速开始](#快速开始)和评测命令。`selected` 为 `null` 表示本轮没有模型通过全部检查。

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx examples/plan.png outputs/refined.png
```

<details>
<summary>模型通过哪些检查才能导出？</summary>

- 平均交并比（IoU）须同时超过原版和原版镜像融合结果。
- 各类 IoU、精确率和召回率均须达到原版水平。
- 任一验证图中门或窗的命中数减少、误报数增加，都会淘汰该候选。

在通过检查的模型中，优先选择单图平均 IoU 下降张数最少的模型，若持平则选整体平均 IoU 最高的模型。

</details>

## 评测记录

### CubiCasa5K

在 1,093 张 CubiCasa5K 图纸上回放 CPU 推理缓存，对比原始 M2-DA 与经过微调和轮廓修复的 LayoutLens。两版都统计所有符合尺寸条件的门窗，取消了按面积只取前 40 个的限制。三类平均 IoU 先汇总各类交并像素数，再对墙、窗、门等权平均。

| 指标 | 原始 M2-DA | LayoutLens |
|---|---:|---:|
| 三类平均 IoU | 78.91% | 79.70% |
| 门命中 / 9,776 | 9,180 | 9,196 |
| 门误报 | 355 | 355 |
| 窗命中 / 7,427 | 6,398 | 6,398 |
| 窗误报 | 575 | 575 |
| 整图门窗全对 / 1,093 | 496 | 497 |
| 有漏检的图 | 505 | 504 |
| 有误报的图 | 432 | 432 |

单图平均 IoU 有 892 张提升、2 张持平、199 张下降。原始模型可能接触过同源样本。用其中门窗标注超过 40 个的 26 张图重新执行完整 CPU 推理，两版各有 1 张门窗全对。根据其中一张误报图加入了补门时核对两端墙体的规则，因此这组数据用于回归检查。

### ResPlan-FP 低分辨率户型图补窗

对双输出模型，程序在门窗位置复核后检查原图中的水平或垂直双线。两端要有实墙，同图还须有厚度相近的已识别窗。若候选区域与门重叠，至少要有两处参照，且门须独立、覆盖候选区域的一半以上。补回的窗不会用作新的参照。斜窗、单线窗和缺少参照的图仍可能漏检。

用 ResPlan-FP 的 224 条记录调参，另取 256 张分辨率为 256 × 256 的户型图评测。两组使用相同的双输出模型权重，只切换补窗规则。

| 指标 | 补窗前 | 补窗后 |
|---|---:|---:|
| 窗命中 / 1,768 | 859 | 968 |
| 窗召回率 | 48.59% | 54.75% |
| 窗误报 | 372 | 372 |
| 门命中 / 1,868 | 1,562 | 1,562 |
| 门误报 | 508 | 501 |
| 整图门窗全对 / 256 | 2 | 2 |

88 张图的门窗命中或误报有改善。逐图、逐类比较，未发现命中减少或误报增加。另在上述 1,093 张 CubiCasa5K 图纸上检查补窗规则，未触发修改。这里的指标仅衡量门窗中心的匹配情况。

<details>
<summary>评测口径与复测方法</summary>

训练验证和独立评测均输出 `plan_openings`。门窗按类别逐扇一对一匹配，中心容差为原图长边的 1.5%。所有标注门窗都命中且没有误报时，计入整图门窗全对数 `exact`。全对比例 `exact_rate` 取值为 0 到 1。漏检图数 `with_misses` 和误报图数 `with_extras` 可以包含同一张图。

ResPlan-FP 评测使用 `test.jsonl` 第 377 至 632 行（从 1 开始计数）。按图片文件摘要检查，与调参集没有重复。前 128 张使用 CPU 推理缓存回放，后 128 张通过下方命令直接评测。

本次评测使用[快速开始](#快速开始)中提供的 v0.1.0 模型，文件摘要见该节。

安装 `.[train]` 依赖后，把 ResPlan-FP 的 `test.jsonl` 和 `images_test.tar` 一起放入 `data/resplan-fp/`。使用实际的 `LayoutLens.onnx` 路径运行下方命令，可复测整个区间。结果会随权重变化。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256
```

检查器对同一张图复用一次双视角推理，按图片摘要去重。若任一张图中门或窗命中减少或误报增加，报告会在 `regressions` 中列出图纸 ID，命令以状态码 1 退出。

</details>

## 开发

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```

## 项目来源

- 代码从 [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt) 的户型分割模块整理而来，沿用 [Apache License 2.0](LICENSE)。
- 基础模型来自 [Chunling1/OpenBIM-FloorPlan-AI](https://github.com/Chunling1/OpenBIM-FloorPlan-AI)，保留[上游 MIT 许可](LICENSE-OpenBIM)。
- 实验数据来自 [CubiCasa5K YOLO](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo) 与 [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp)。使用和分发权重、图片及标注时，请分别核对来源许可。
