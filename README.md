# LayoutLens

轻量级户型图结构识别工具。从户型图中分割墙、窗和门，输出带透明背景的 PNG 掩膜。推理使用 ONNX Runtime 的 CPU 后端，支持原始 M2-DA 和带参考分割层的微调模型。

## 快速开始

使用 Python 3.11 或更高版本。以下命令在仓库根目录执行。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m layoutlens.inference models/structure.onnx plan.png outputs/mask.png
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。将 `plan.png` 换成自己的户型图。使用已有的兼容 ONNX 时，将它放在 `models/structure.onnx`。

| 掩膜索引 | 含义 | 显示颜色 |
|---|---|---|
| 0 | 背景或低置信度区域 | 透明 |
| 1 | 墙 | 绿色 |
| 2 | 窗 | 蓝色 |
| 3 | 门 | 紫色 |

掩膜尺寸与模型输入一致，M2-DA 为 512 × 512。叠加到原图时使用最近邻插值。无门通道需要结合平面几何判断。背景像素本身无法证明空间可通行。

## 获取基础模型

权重由使用者单独提供。从 [OpenBIM-FloorPlan-AI v1.0.0](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) 下载 `M2_DA_FT_v2_best.pt` 至 `models/`。原始文件 SHA-256 为 `cd7f41460ca1d3cc99bca9c61db8ac83d0381ddec385d55257e3ccb99967ffd7`。

```sh
python -m pip install ".[export]"
python -m layoutlens.export models/M2_DA_FT_v2_best.pt models/structure.onnx
```

导出环境需要 PyTorch 与对应版本的 torchvision。推理环境只需基础依赖。

## 微调与评测

数据按户型分组。同一户型的不同版本放入同一组。图片与标注使用相同的文件名主体。每行标注由类别编号和归一化多边形坐标组成，格式为 `class x1 y1 x2 y2 x3 y3 ...`。训练标签使用 **0 墙、1 门、2 窗**，程序自动映射到上表的输出索引。

```text
data/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
```

```sh
python -m pip install ".[train]"
python -m layoutlens.train models/structure.onnx data runs/first
python -m layoutlens.evaluate models/structure.onnx data
```

每轮使用新的输出目录。训练从单输出模型开始，冻结特征提取网络，仅更新末层的 580 个参数。程序按文件摘要去重，检查训练集和验证集之间的重复，输出 `validation.json`。

候选平均 IoU 须超过原版和原版镜像融合结果。各类 IoU、精确率和召回率均须达到原版水平。任一验证图中门或窗命中减少、误报增加，都会淘汰该候选。通过筛选时在本轮目录生成 **`LayoutLens.onnx`**，文件名记录在 `validation.json` 的 `selected.filename`。已有模型可直接使用原文件名加载。

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx plan.png outputs/refined.png
```

双输出模型保留原始分割层，第二个输出名沿用 `layoutsculpt_reference_logits`。推理将原图和镜像按 7 比 3 融合，并检查开口位置、粘连、缺失和新增碎片。直接取第一个输出会跳过这些检查。

## 评测记录

训练验证和独立评测均输出 `plan_openings`。门窗按类别逐扇一对一匹配，中心容差为原图长边的 1.5%。所有标注门窗都命中且没有误报时，计入整图门窗全对数 `exact`。全对比例 `exact_rate` 取值为 0 到 1。漏检图数 `with_misses` 和误报图数 `with_extras` 可以包含同一张图。

在 1,093 张 CubiCasa5K 图纸上回放 CPU 推理缓存，重新执行轮廓修复与评测。两版都统计所有符合尺寸条件的门窗，取消了按面积只取前 40 个的限制。三类平均 IoU 先汇总各类交并像素数，再对墙、窗、门等权平均。

| 指标 | 原版 | 微调及轮廓修复 |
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

另取 ResPlan-FP 测试集第 289 至 352 张低分辨率图做独立检查。两版均命中 415 / 493 扇门、202 / 470 扇窗，64 张图中门窗全对的为 0 张。低分辨率图仍容易漏窗。

## 开发与来源

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```

- 代码从 [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt) 的户型分割模块整理而来，沿用 [Apache License 2.0](LICENSE)。
- 基础模型来自 [Chunling1/OpenBIM-FloorPlan-AI](https://github.com/Chunling1/OpenBIM-FloorPlan-AI)，保留[上游 MIT 许可](LICENSE-OpenBIM)。
- 实验数据来自 [CubiCasa5K YOLO](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo) 与 [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp)。使用和分发权重、图片及标注时，请分别核对来源许可。
