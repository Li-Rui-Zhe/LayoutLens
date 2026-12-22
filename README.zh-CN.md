# LayoutLens

[English](README.md) · **简体中文**

**用本地 CPU 或 GPU 识别户型图中的墙、窗和门。** LayoutLens 生成带透明背景的 PNG 掩膜，可以叠加到原图上，也可以在应用中逐像素读取类别。

![两居室原图与 CPU 分割结果对照。绿色为墙，蓝色为窗，紫色为门。](examples/comparison.png)

LayoutLens 在这张[合成的两居室户型图](examples/plan.png)上识别出了全部 **4 扇门和 8 扇窗**。右侧掩膜已还原到原图尺寸。

[快速开始](#快速开始) · [掩膜格式](#掩膜格式) · [门窗修复](#门窗修复) · [微调](#微调) · [评测记录](#评测记录)

## 快速开始

推理只需一个模型文件。**[下载 LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.2.0/LayoutLens.onnx)**（[v0.2.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.2.0)，93.2 MiB），在仓库根目录创建 `models/` 文件夹，将文件放入其中。

<details>
<summary>校验 LayoutLens.onnx (v0.2.0) 的 SHA-256</summary>

```text
377f3bbbb1006da8682826688d0b569e9f1fbcaab422a961282faf4c54486884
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

标准安装支持 CPU，兼容的 Mac 还可以直接使用 Core ML。

<details>
<summary>在 Linux 或 Windows 上使用 NVIDIA CUDA</summary>

准备好兼容的 NVIDIA 驱动和全新的虚拟环境。将上面的 `pip install .` 一步换成以下命令，之后在仓库根目录运行 LayoutLens。

```sh
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group cuda
```

这个依赖组会安装 `onnxruntime-gpu` 以及 CUDA 和 cuDNN 运行库。每个环境只安装一种 ONNX Runtime 发行包。在 CUDA 环境中运行 `evaluate` 或 `check_windows` 时，还需执行 `python -m pip install "onnx>=1.18,<2" "scipy>=1.14,<2"`。

</details>

<details>
<summary>可选：转换 v0.1.0 旧模型</summary>

v0.1.0 下载文件可以直接使用。要从文件中移除原始分割层，执行以下命令，再将示例模型路径换成 `models/LayoutLens-single.onnx`。

```sh
python -m pip install "onnx>=1.18,<2"
python -m layoutlens.export --single-output models/LayoutLens.onnx models/LayoutLens-single.onnx
```

</details>

### 2. 运行示例

```sh
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

程序会自动创建输出目录，并打印选用的 ONNX Runtime 执行后端，例如 `{"provider": "CoreMLExecutionProvider"}`。打开 `outputs/mask.png` 查看结果。处理自己的户型图时，替换 `examples/plan.png` 即可。

### 选择推理设备

推理默认使用 `--device auto`，依次尝试 CUDA、Core ML 和 CPU。若 GPU 执行失败，自动模式会在 CPU 上重新处理整张图。也可以在命令末尾加上 `--device cuda`、`--device coreml` 或 `--device cpu` 来指定后端。指定的后端不可用时，命令会报错并说明原因。

Core ML 可以同时使用 GPU 和 CPU。ONNX Runtime 可以把部分算子分配给 CPU，门窗修复也在 CPU 上运行。`evaluate` 和 `check_windows` 支持相同的设备选项，默认使用 CPU，方便复现评测结果。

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

同一个微调模型分别处理原图和水平镜像。程序将镜像结果翻回原方向，按原图 70%、镜像 30% 融合分类分数（logits），再应用置信度阈值，最后根据图中已有的窗户符号补窗。

![补窗前后的同一区域。橙框中的绿色墙段被修正为蓝色窗户。](examples/window-recovery.png)

左图橙框里的双线起初被识别为墙，右图显示补回的窗。在 [256 张低分辨率户型图](#resplan-fp-低分辨率户型图补窗)上，补窗让窗召回率从 **50.34% 提升到 56.45%**，两次评测的窗误报数均为 342。

<details>
<summary>在应用中接入门窗修复</summary>

在 Python 中调用 [`layoutlens.inference.predict`](layoutlens/inference.py) 即可得到修复后的类别掩膜。

```python
import onnxruntime as ort
from layoutlens.inference import predict, read_image

mask = predict(ort, "models/LayoutLens.onnx", read_image("examples/plan.png"), device="auto")
```

Core ML 在创建推理会话时需要编译模型。连续处理多张图时，可以复用同一个 `Predictor`，只需初始化一次。

```python
from pathlib import Path
import onnxruntime as ort
from layoutlens.inference import Predictor, read_image

predictor = Predictor(ort, "models/LayoutLens.onnx", device="auto")
for path in Path("examples").glob("plan*.png"):
    mask = predictor.predict(read_image(path))
    print(path, predictor.provider, mask.shape)
```

新导出的模型只有一个输出 `logits`。读取 v0.1.0 文件时，推理程序也只请求微调层的输出。镜像融合和补窗由 Python 代码完成。

</details>

<details>
<summary>复测图中的案例</summary>

示意图取自 v0.1.0 的 ResPlan-FP 第 378 行 `resplan/16653`。当前版本使用 Core ML 复测，11 扇窗中，补窗前命中 5 扇，补窗后命中 6 扇，误报均为 4 扇。15 扇门中两次都命中 12 扇，误报均为 1 扇。

按[评测说明](#resplan-fp-低分辨率户型图补窗)准备好数据和模型后，运行以下命令对比命中和误报数。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1 --device coreml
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

推理程序对 `structure.onnx` 也使用镜像融合和补窗。打开 `outputs/mask.png` 查看结果，或继续用自己的标注数据微调分割层。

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

每轮使用新的输出目录。训练冻结特征提取网络，仅更新末层卷积的 580 个参数。程序按文件摘要去重，检查训练集和验证集之间的重复。原始分割层只在验证时参与对照，导出的模型只保留微调层。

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

在 1,093 张图纸上回放 CPU 推理缓存。两版使用相同的微调权重，旧版用原始分割层复核门窗，当前版只使用微调层。三类平均 IoU 先汇总各类交并像素数，再对墙、窗、门等权平均。

| 指标 | 双输出复核 | 单输出 |
|---|---:|---:|
| 三类平均 IoU | 79.70% | 80.08% |
| 门命中 / 9,776 | 9,196 | 9,225 |
| 门误报 | 355 | 329 |
| 窗命中 / 7,427 | 6,398 | 6,419 |
| 窗误报 | 575 | 529 |
| 整图门窗全对 / 1,093 | 497 | 511 |
| 有漏检的图 | 504 | 501 |
| 有误报的图 | 432 | 416 |

按门窗命中和误报逐图比较，132 张改善，94 张退步，18 张有得有失，849 张持平。这组图用于回归检查，预训练可能接触过同源样本。

### ResPlan-FP 低分辨率户型图补窗

程序检查原图中的水平或垂直双线。两端要有实墙，同图还须有厚度相近的已识别窗。若候选区域与门重叠，至少要有两处参照，且门须独立、覆盖候选区域的一半以上。补回的窗不会用作新的参照。斜窗、单线窗和缺少参照的图仍可能漏检。

用 224 条记录调参，另取 256 张分辨率为 256 × 256 的户型图评测。两组均使用单输出模型，在 Core ML 上进行镜像融合。

| 指标 | 补窗前 | 补窗后 |
|---|---:|---:|
| 窗命中 / 1,768 | 890 | 998 |
| 窗召回率 | 50.34% | 56.45% |
| 窗误报 | 342 | 342 |
| 门命中 / 1,868 | 1,578 | 1,578 |
| 门误报 | 468 | 467 |
| 整图门窗全对 / 256 | 0 | 1 |

89 张图的门窗命中或误报有改善。逐图、逐类比较，未发现命中减少或误报增加。另在上述 1,093 张 CubiCasa5K 图纸上检查补窗规则，未触发修改。这里的指标仅衡量门窗中心的匹配情况。

<details>
<summary>评测口径与复测方法</summary>

训练验证和独立评测均输出 `plan_openings`。门窗按类别逐扇一对一匹配，中心容差为原图长边的 1.5%。所有标注门窗都命中且没有误报时，计入整图门窗全对数 `exact`。全对比例 `exact_rate` 取值为 0 到 1。漏检图数 `with_misses` 和误报图数 `with_extras` 可以包含同一张图。

ResPlan-FP 评测使用 `test.jsonl` 第 377 至 632 行（从 1 开始计数）。按图片文件摘要检查，与调参集没有重复。下方命令使用 Core ML，其他平台可改用 `--device cpu`，不同设备的结果可能略有差异。

评测使用[快速开始](#快速开始)中的 v0.2.0 模型，其微调层取自 v0.1.0。

安装 `.[train]` 依赖后，把 ResPlan-FP 的 `test.jsonl` 和 `images_test.tar` 一起放入 `data/resplan-fp/`。使用实际的 `LayoutLens.onnx` 路径运行下方命令，可复测整个区间。结果会随权重变化。

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256 --device coreml
```

检查器对同一张图复用一次双视角推理，按图片摘要去重。若任一张图中门或窗命中减少或误报增加，报告会在 `regressions` 中列出图纸 ID，命令以状态码 1 退出。

</details>

## 开发

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```

## 来源与许可

- 代码从 [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt) 的户型分割模块整理而来，沿用 [Apache License 2.0](LICENSE)。
- **模型权重**。v0.1.0 的 `LayoutLens.onnx` 基于 Chunling1 发布的 [M2-DA 检查点](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0)，微调了最后一个卷积层，保留原始分割层用于门窗复核。上游将 [MIT 许可](LICENSE-OpenBIM)用于项目源码。分发模型前，请另行核实权重授权范围。[上游模型卡](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/main/MODEL_CARD.md)
- **微调与评测数据**。v0.1.0 使用 318 张图微调、48 张图验证。原始数据来自 Ahti Kalervo 等人的 [CubiCasa5K](https://doi.org/10.5281/zenodo.2613548)（[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。图片和多边形标注取自 v1nz 的 [YOLO 版本](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo/tree/ecb65e025d2aa2691c81aa4cd31364b422bce74b)（[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)）。
- **补窗示例与评测**。补窗对比图展示了 [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp) 样本 `resplan/16653` 的预测掩膜，经过裁剪、着色和标注。He Zhang 基于 Mohamed Abouagour 和 Eleftherios Garyfallidis 的 [ResPlan](https://arxiv.org/abs/2508.14006) 制作了 ResPlan-FP，两份数据集均采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
