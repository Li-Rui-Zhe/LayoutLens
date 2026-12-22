# LayoutLens

**English** · [简体中文](README.zh-CN.md)

**Segment walls, windows, and doors in floor plans on a CPU or GPU.** LayoutLens runs one ONNX model locally and saves a transparent PNG with one class label per pixel. Use it as an overlay or read the labels in your own application.

![A two-bedroom floor plan beside its CPU prediction. Walls are green, windows are blue, and doors are purple.](examples/comparison.png)

LayoutLens found all **4 doors and 8 windows** on this [synthetic two-bedroom plan](examples/plan.png). The preview shows the mask at the original drawing size.

[Quick start](#quick-start) · [Mask format](#mask-format) · [Door and window refinement](#door-and-window-refinement) · [Fine-tuning](#fine-tuning) · [Benchmarks](#benchmarks)

## Quick start

Inference needs one model file. **[Download LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.1.0/LayoutLens.onnx)** ([v0.1.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.1.0), 93.2 MiB) and save it in a `models/` directory at the repository root.

<details>
<summary>SHA-256 for LayoutLens.onnx (v0.1.0)</summary>

```text
5d7a80943f1d63af53c0c637b73d64624c36a885f535890da20d0c09f512d22b
```

</details>

### 1. Install

Use Python 3.11 or later. Run the commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step.

The standard installation supports CPU and, on compatible Macs, Core ML.

<details>
<summary>NVIDIA CUDA on Linux or Windows</summary>

Start with a fresh virtual environment and a compatible NVIDIA driver. Replace the `pip install .` step with the following commands, then run LayoutLens from the repository root.

```sh
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group cuda
```

The group installs `onnxruntime-gpu` with CUDA and cuDNN libraries. Keep one ONNX Runtime distribution per environment. For `evaluate` and `check_windows` in the CUDA environment, also run `python -m pip install "onnx>=1.18,<2" "scipy>=1.14,<2"`.

</details>

<details>
<summary>Optional conversion to single-output ONNX</summary>

The v0.1.0 download works directly. To remove the unused original head from the file, run the following commands and use `models/LayoutLens-single.onnx` in the examples.

```sh
python -m pip install "onnx>=1.18,<2"
python -m layoutlens.export --single-output models/LayoutLens.onnx models/LayoutLens-single.onnx
```

</details>

### 2. Run the example

```sh
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

Open `outputs/mask.png` to see the prediction. The command creates the output directory and prints the selected ONNX Runtime provider, for example `{"provider": "CoreMLExecutionProvider"}`. To use your own drawing, replace `examples/plan.png` with its path.

### Choose a device

Inference defaults to `--device auto`. It tries CUDA, Core ML, then CPU. If a GPU fails during inference, automatic mode retries the drawing on CPU. To require a specific provider, append `--device cuda`, `--device coreml`, or `--device cpu`. The command reports an error if the requested provider is unavailable.

Core ML can use both the GPU and CPU. ONNX Runtime can assign individual operations to the CPU, and opening refinement runs on the CPU. The `evaluate` and `check_windows` commands accept the same device options and default to CPU for reproducible benchmarks.

## Mask format

The example produces a 512 × 512 indexed PNG with one class label per pixel. The mask dimensions match the model’s input dimensions.

| PNG index | Class | Display color |
|---:|---|---|
| 0 | Background or low confidence | Transparent |
| 1 | Wall | Green |
| 2 | Window | Blue |
| 3 | Door | Purple |

Use nearest-neighbor resizing to preserve the class indices. This example maps the mask back to the original drawing and saves an overlay.

```python
from PIL import Image

plan = Image.open("examples/plan.png").convert("RGBA")
mask = Image.open("outputs/mask.png").resize(plan.size, Image.Resampling.NEAREST)
Image.alpha_composite(plan, mask.convert("RGBA")).save("outputs/overlay.png")
```

**Doorless passages** require a separate geometric check. A transparent pixel can also mean that the model lacked confidence. Check wall continuity and the width of the gap before treating it as a route.

## Door and window refinement

LayoutLens runs one fine-tuned model twice, once on the drawing and once on its horizontal mirror. It flips the mirrored logits back, blends them with the original logits (70% original, 30% mirrored), then applies the confidence threshold and recovers missed windows using symbols in the drawing.

![The same region before and after window recovery. A blue window replaces the green wall segment in the orange box.](examples/window-recovery.png)

The orange box marks a pair of lines initially classified as a wall. The image on the right shows the recovered window. Across [256 low-resolution plans](#low-resolution-windows-on-resplan-fp), recovery raised window recall from **50.34% to 56.45%** with 342 false positives in both runs.

<details>
<summary>Using refinement in your application</summary>

In Python, call [`layoutlens.inference.predict`](layoutlens/inference.py) to get the refined class mask.

```python
import onnxruntime as ort
from layoutlens.inference import predict, read_image

mask = predict(ort, "models/LayoutLens.onnx", read_image("examples/plan.png"), device="auto")
```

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

New exports contain one output, `logits`. The Python predictor requests only that output from the v0.1.0 file as well. Mirror blending and window recovery run outside the ONNX graph.

</details>

<details>
<summary>Reproduce the highlighted case</summary>

The illustration uses v0.1.0 masks for ResPlan-FP `resplan/16653` (row 378). With the current predictor on Core ML, recovery increased window matches from 5 to 6 out of 11, with 4 false positives in both runs. Both runs matched 12 of 15 doors with 1 false positive.

With the [evaluation data and model](#low-resolution-windows-on-resplan-fp) in place, run the checker to compare counts.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1 --device coreml
```

</details>

## Fine-tuning

### Try the example with the upstream checkpoint

Create a `models/` directory and save [M2_DA_FT_v2_best.pt](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt) from [OpenBIM-FloorPlan-AI v1.0.0](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) there. These commands export the original M2-DA model as `structure.onnx` and run it on the sample plan.

```sh
python -m pip install ".[export]"
python -m layoutlens.export models/M2_DA_FT_v2_best.pt models/structure.onnx
python -m layoutlens.inference models/structure.onnx examples/plan.png outputs/mask.png
```

The predictor also applies mirror blending and window recovery to `structure.onnx`. Open `outputs/mask.png` to view the result. To fine-tune the segmentation head, continue below.

<details>
<summary>Export requirements and checkpoint verification</summary>

Export requires compatible PyTorch and torchvision builds. If pip cannot find a matching build on your machine, run the first two commands on a supported machine and copy `structure.onnx` back to `models/`.

SHA-256 for `M2_DA_FT_v2_best.pt`

```text
cd7f41460ca1d3cc99bca9c61db8ac83d0381ddec385d55257e3ccb99967ffd7
```

</details>

### Prepare labels and train

Put every version of the same floor plan in one split. Each PNG needs a matching text file with the same stem.

```text
data/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
```

Each line describes a polygon using normalized coordinates, `class x1 y1 x2 y2 x3 y3 ...`. **Training labels use 0 for walls, 1 for doors, and 2 for windows.** The loader converts those IDs to the PNG indices above.

```sh
python -m pip install ".[train]"
python -m layoutlens.train models/structure.onnx data runs/first
python -m layoutlens.evaluate models/structure.onnx data
```

Use a new output directory for each run. Training freezes the feature extractor and fits 580 parameters in the final convolution. It deduplicates images by file hash and checks for overlap between training and validation. Validation uses the original head as a baseline. Only the fitted head is exported.

Check `selected.filename` in `runs/first/validation.json`. A successful run exports `runs/first/LayoutLens.onnx`. You can use this path directly in the [quick start](#quick-start) and evaluation commands. If `selected` is `null`, no candidate passed all checks.

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx examples/plan.png outputs/refined.png
```

<details>
<summary>How a model qualifies for export</summary>

- Mean intersection over union (IoU) must exceed both the original model and the original model with mirrored inference.
- Each class must match or improve on the original model’s IoU, precision, and recall.
- A single validation drawing with fewer matched doors or windows, or more false positives for either class, disqualifies the model.

Among passing models, training prefers the fewest drawings with lower mean IoU, then the highest overall mean IoU.

</details>

## Benchmarks

### CubiCasa5K

We replayed cached CPU predictions for 1,093 drawings with the same fine-tuned weights. The previous pipeline checked openings against the original head. The current pipeline uses only the fitted head. Mean IoU averages the three foreground classes after pooling pixel counts across drawings.

| Metric | Dual-head checks | Single output |
|---|---:|---:|
| Mean IoU | 79.70% | 80.08% |
| Matched doors / 9,776 | 9,196 | 9,225 |
| False door detections | 355 | 329 |
| Matched windows / 7,427 | 6,398 | 6,419 |
| False window detections | 575 | 529 |
| Plans with all openings correct / 1,093 | 497 | 511 |
| Plans with misses | 504 | 501 |
| Plans with false positives | 432 | 416 |

For door and window hits and false positives, 132 plans improved, 94 worsened, 18 had mixed results and 849 tied. This is a regression set. Related plans may have appeared in pretraining.

### Low-resolution windows on ResPlan-FP

Window recovery looks for horizontal or vertical pairs of strokes between solid wall ends. It requires an existing window of similar thickness in the same drawing. Replacing a door requires two reference windows and an isolated door covering at least half of the proposed window. Recovered windows cannot become references. Diagonal windows, single strokes, and drawings without references remain difficult.

We used 224 records for tuning and 256 separate 256 × 256 drawings for evaluation. Both columns use the single-output model with mirror blending on Core ML.

| Metric | Recovery off | Recovery on |
|---|---:|---:|
| Matched windows / 1,768 | 890 | 998 |
| Window recall | 50.34% | 56.45% |
| False window detections | 342 | 342 |
| Matched doors / 1,868 | 1,578 | 1,578 |
| False door detections | 468 | 467 |
| Plans with all openings correct / 256 | 0 | 1 |

Matches or false positives improved on 89 drawings. No drawing lost a match or gained a false positive for either class. Window recovery changed none of the 1,093 CubiCasa5K predictions. These scores cover door and window center matches only.

<details>
<summary>Scoring and reproduction</summary>

Validation and evaluation match door and window centers one-to-one within each class. The distance tolerance is 1.5% of the drawing’s longer side. In `plan_openings`, `exact` counts drawings with every opening matched and zero false positives. `exact_rate` is the fraction from 0 to 1. A drawing can appear in both `with_misses` and `with_extras`.

The ResPlan-FP run used rows 377–632 of `test.jsonl` (one-based). We checked image hashes for overlap with the tuning set. The command below uses Core ML. Use `--device cpu` on other platforms. Scores may vary by device.

We extracted the fitted head from the v0.1.0 download in the [quick start](#quick-start).

Install the `train` extra and place `test.jsonl` and `images_test.tar` together under `data/resplan-fp/`. Use the path to your `LayoutLens.onnx` to rerun the interval. Results depend on the weights.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256 --device coreml
```

The checker deduplicates images by hash and reuses the same two-view predictions for both scores. It lists affected drawing IDs in `regressions` and exits with status 1 if any drawing loses a match or gains a false positive for either class.

</details>

## Development

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```

## Credits and licenses

- LayoutLens grew out of the floor plan segmentation module in [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt). The code uses the [Apache License 2.0](LICENSE).
- **Model weights.** For `LayoutLens.onnx` v0.1.0, we fine-tuned the last convolution of Chunling1’s [M2-DA checkpoint](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) and retained the original segmentation head for opening checks. The upstream project applies the [MIT license](LICENSE-OpenBIM) to its source code. Check the terms for the weights separately before redistributing them. [Upstream model card](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/blob/main/MODEL_CARD.md)
- **Fine-tuning and evaluation data.** We used 318 drawings for fine-tuning and 48 for validation in v0.1.0. Ahti Kalervo et al. published [CubiCasa5K](https://doi.org/10.5281/zenodo.2613548) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The images and polygon labels came from [v1nz’s YOLO version](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo/tree/ecb65e025d2aa2691c81aa4cd31364b422bce74b), marked [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Window recovery example and evaluation.** We cropped, colored, and annotated the predicted masks for `resplan/16653` from [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp). He Zhang derived ResPlan-FP from [ResPlan](https://arxiv.org/abs/2508.14006) by Mohamed Abouagour and Eleftherios Garyfallidis. Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
