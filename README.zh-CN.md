# LayoutLens

[English](README.md) · **简体中文**

**用本地 CPU 或 GPU 识别户型图中的墙、窗和门，生成透明 PNG 掩膜。**

![两居室原图与 CPU 分割结果对照。绿色为墙，蓝色为窗，紫色为门。](examples/comparison.png)

[示例户型图](examples/plan.png)中的 **4 扇门和 8 扇窗**均已识别。

[快速开始](#快速开始) · [掩膜格式](#掩膜格式) · [评测记录](#评测记录) · [微调指南](TRAINING.zh-CN.md)

## 快速开始

推理只需一个模型文件。**[下载 LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.2.0/LayoutLens.onnx)**（[v0.2.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.2.0)，93.2 MiB），在仓库根目录创建 `models/` 文件夹，将文件放入其中。

<details>
<summary>校验 LayoutLens.onnx (v0.2.0) 的 SHA-256</summary>

```text
377f3bbbb1006da8682826688d0b569e9f1fbcaab422a961282faf4c54486884
```

</details>

使用 Python 3.11 或更高版本，在仓库根目录执行以下命令。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

在 Windows PowerShell 中，将激活环境的命令换成 `.\.venv\Scripts\Activate.ps1`。

将 `examples/plan.png` 换成自己的户型图，打开 `outputs/mask.png` 查看结果。

默认按 CUDA、Core ML、CPU 的顺序选择设备，GPU 推理失败时自动切回 CPU。可在命令末尾指定 `--device cpu`、`--device coreml`（macOS）或 `--device cuda`（安装方法见下方）。

<details>
<summary>在 Linux 或 Windows 上使用 NVIDIA CUDA</summary>

准备好兼容的 NVIDIA 驱动和全新的虚拟环境。将上面的 `pip install .` 一步换成以下命令，之后在仓库根目录运行 LayoutLens。

```sh
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group cuda
```

这个依赖组会安装 `onnxruntime-gpu` 以及 CUDA 和 cuDNN 运行库。每个环境只安装一种 ONNX Runtime 发行包。在 CUDA 环境中运行 `evaluate` 或 `check_windows` 时，还需执行 `python -m pip install "onnx>=1.18,<2" "scipy>=1.14,<2"`。

</details>

## 掩膜格式

示例输出一张 512 × 512 的索引 PNG，每个像素存储一个类别编号。掩膜尺寸由模型的输入尺寸决定。

| 掩膜索引 | 含义 | 显示颜色 |
|---|---|---|
| 0 | 背景或低置信度区域 | 透明 |
| 1 | 墙 | 绿色 |
| 2 | 窗 | 蓝色 |
| 3 | 门 | 紫色 |

<details>
<summary>将掩膜叠加到原图</summary>

用最近邻插值缩放可以保留类别索引。以下 Python 代码将掩膜还原到原图尺寸，并保存叠加效果。

```python
from PIL import Image

plan = Image.open("examples/plan.png").convert("RGBA")
mask = Image.open("outputs/mask.png").resize(plan.size, Image.Resampling.NEAREST)
Image.alpha_composite(plan, mask.convert("RGBA")).save("outputs/overlay.png")
```

</details>

<details>
<summary>用 Python 批量推理</summary>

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

</details>

## 门窗修复

同一模型分别识别原图和水平镜像，按 70% 和 30% 融合结果，再根据图中已有的窗户符号补回漏检的窗。

![补窗前后的同一区域。橙框中的绿色墙段被修正为蓝色窗户。](examples/window-recovery.png)

## 评测记录

在 1,093 张 CubiCasa5K 图上，使用相同的微调权重回放 CPU 推理缓存。

| 指标 | 双输出复核 | 单输出 |
|---|---:|---:|
| 三类平均 IoU | 79.70% | 80.08% |
| 门命中 / 9,776 | 9,196 | 9,225 |
| 门误报 | 355 | 329 |
| 窗命中 / 7,427 | 6,398 | 6,419 |
| 窗误报 | 575 | 529 |

按门窗命中和误报逐图比较，132 张改善，94 张退步，18 张有得有失，849 张持平。这组图用于回归检查，预训练可能接触过同源样本。

在 256 张 ResPlan-FP 图上，补窗将窗召回率从 **50.34% 提升至 56.45%**，误报均为 342 次。[评测方法](TRAINING.zh-CN.md#评测方法)

## 来源与许可

- 代码从 [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt) 的户型分割模块整理而来，沿用 [Apache License 2.0](LICENSE)。
- **模型权重**。v0.1.0 的 `LayoutLens.onnx` 基于 Chunling1 发布的 [M2-DA 检查点](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0)，微调了最后一个卷积层，保留原始分割层用于门窗复核。v0.2.0 仅保留微调后的分割层。上游将 [MIT 许可](LICENSE-OpenBIM)用于项目源码。分发模型前，请另行核实权重授权范围。[上游模型卡](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/main/MODEL_CARD.md)
- **微调与评测数据**。v0.1.0 使用 318 张图微调、48 张图验证。原始数据来自 Ahti Kalervo 等人的 [CubiCasa5K](https://doi.org/10.5281/zenodo.2613548)（[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。图片和多边形标注取自 v1nz 的 [YOLO 版本](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo/tree/ecb65e025d2aa2691c81aa4cd31364b422bce74b)（[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)）。
- **补窗示例与评测**。补窗对比图展示了 [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp) 样本 `resplan/16653` 的预测掩膜，经过裁剪、着色和标注。He Zhang 基于 Mohamed Abouagour 和 Eleftherios Garyfallidis 的 [ResPlan](https://arxiv.org/abs/2508.14006) 制作了 ResPlan-FP，两份数据集均采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
