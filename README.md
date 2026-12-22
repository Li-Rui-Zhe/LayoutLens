# LayoutLens

**English** · [简体中文](README.zh-CN.md)

**Segment walls, windows, and doors in floor plans.** LayoutLens runs locally on CPU or GPU and saves a transparent PNG mask.

![A two-bedroom floor plan beside its CPU prediction. Walls are green, windows are blue, and doors are purple.](examples/comparison.png)

All **4 doors and 8 windows** were detected on this [sample plan](examples/plan.png).

[Quick start](#quick-start) · [Mask format](#mask-format) · [Benchmarks](#benchmarks) · [Fine-tuning](TRAINING.md)

## Quick start

Inference needs one model file. **[Download LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.2.0/LayoutLens.onnx)** ([v0.2.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.2.0), 93.2 MiB) and save it in a `models/` directory at the repository root.

<details>
<summary>SHA-256 for LayoutLens.onnx (v0.2.0)</summary>

```text
377f3bbbb1006da8682826688d0b569e9f1fbcaab422a961282faf4c54486884
```

</details>

Use Python 3.11 or later. Run the commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step.

Replace `examples/plan.png` with your drawing. Open `outputs/mask.png` to view the result.

The default `--device auto` tries CUDA, Core ML, then CPU. If GPU inference fails, it retries on CPU. To select a device, append `--device cpu`, `--device coreml` (macOS), or `--device cuda` (see below).

<details>
<summary>NVIDIA CUDA on Linux or Windows</summary>

Start with a fresh virtual environment and a compatible NVIDIA driver. Replace the `pip install .` step with the following commands, then run LayoutLens from the repository root.

```sh
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group cuda
```

The group installs `onnxruntime-gpu` with CUDA and cuDNN libraries. Keep one ONNX Runtime distribution per environment. For `evaluate` and `check_windows` in the CUDA environment, also run `python -m pip install "onnx>=1.18,<2" "scipy>=1.14,<2"`.

</details>

## Mask format

The example produces a 512 × 512 indexed PNG with one class label per pixel. The mask dimensions match the model’s input dimensions.

| PNG index | Class | Display color |
|---:|---|---|
| 0 | Background or low confidence | Transparent |
| 1 | Wall | Green |
| 2 | Window | Blue |
| 3 | Door | Purple |

<details>
<summary>Overlay the mask on the drawing</summary>

Use nearest-neighbor resizing to preserve the class indices. This example maps the mask back to the original drawing and saves an overlay.

```python
from PIL import Image

plan = Image.open("examples/plan.png").convert("RGBA")
mask = Image.open("outputs/mask.png").resize(plan.size, Image.Resampling.NEAREST)
Image.alpha_composite(plan, mask.convert("RGBA")).save("outputs/overlay.png")
```

</details>

<details>
<summary>Batch inference in Python</summary>

Core ML compiles the model when a session starts. For multiple drawings, create one `Predictor` and reuse it to pay that cost once.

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

## Door and window refinement

LayoutLens blends predictions from the same model on the original drawing (70%) and its horizontal mirror (30%). It then looks for missed windows using similar symbols in the drawing.

![The same region before and after window recovery. A blue window replaces the green wall segment in the orange box.](examples/window-recovery.png)

## Benchmarks

On 1,093 CubiCasa5K plans, we compared cached CPU predictions using the same fine-tuned weights.

| Metric | Dual-head checks | Single output |
|---|---:|---:|
| Mean IoU | 79.70% | 80.08% |
| Matched doors / 9,776 | 9,196 | 9,225 |
| False door detections | 355 | 329 |
| Matched windows / 7,427 | 6,398 | 6,419 |
| False window detections | 575 | 529 |

For door and window hits and false positives, 132 plans improved, 94 worsened, 18 had mixed results and 849 tied. This is a regression set. Related plans may have appeared in pretraining.

On 256 ResPlan-FP plans, window recovery increased recall from **50.34% to 56.45%** with 342 false positives in both runs. [Evaluation details](TRAINING.md#evaluation)

## Credits and licenses

- LayoutLens grew out of the floor plan segmentation module in [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt). The code uses the [Apache License 2.0](LICENSE).
- **Model weights.** For `LayoutLens.onnx` v0.1.0, we fine-tuned the last convolution of Chunling1’s [M2-DA checkpoint](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) and retained the original segmentation head for opening checks. v0.2.0 keeps only the fine-tuned head. The upstream project applies the [MIT license](LICENSE-OpenBIM) to its source code. Check the terms for the weights separately before redistributing them. [Upstream model card](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/main/MODEL_CARD.md)
- **Fine-tuning and evaluation data.** We used 318 drawings for fine-tuning and 48 for validation in v0.1.0. Ahti Kalervo et al. published [CubiCasa5K](https://doi.org/10.5281/zenodo.2613548) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The images and polygon labels came from [v1nz’s YOLO version](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo/tree/ecb65e025d2aa2691c81aa4cd31364b422bce74b), marked [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Window recovery example and evaluation.** We cropped, colored, and annotated the predicted masks for `resplan/16653` from [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp). He Zhang derived ResPlan-FP from [ResPlan](https://arxiv.org/abs/2508.14006) by Mohamed Abouagour and Eleftherios Garyfallidis. Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
