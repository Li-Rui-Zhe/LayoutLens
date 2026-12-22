# LayoutLens

**English** · [简体中文](README.zh-CN.md)

**Segment walls, windows, and doors in floor plans on your CPU.** LayoutLens runs an ONNX model locally and saves a transparent PNG with one class label per pixel. Use it as an overlay or read the labels in your own application.

![A two-bedroom floor plan beside its CPU prediction. Walls are green, windows are blue, and doors are purple.](examples/comparison.png)

LayoutLens found all **4 doors and 8 windows** on this [synthetic two-bedroom plan](examples/plan.png). The preview shows the mask at the original drawing size.

[Quick start](#quick-start) · [Mask format](#mask-format) · [Door and window refinement](#door-and-window-refinement) · [Fine-tuning](#fine-tuning) · [Benchmarks](#benchmarks)

## Quick start

Inference needs one model file. **[Download LayoutLens.onnx](https://github.com/Li-Rui-Zhe/LayoutLens/releases/download/v0.1.0/LayoutLens.onnx)** ([v0.1.0](https://github.com/Li-Rui-Zhe/LayoutLens/releases/tag/v0.1.0), 93.2 MiB) and save it in a `models/` directory at the repository root.

<details>
<summary>SHA-256 for LayoutLens.onnx</summary>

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

### 2. Run the example

```sh
python -m layoutlens.inference models/LayoutLens.onnx examples/plan.png outputs/mask.png
```

Open `outputs/mask.png` to see the prediction. The command creates the output directory and prints `{"provider": "CPUExecutionProvider"}` on success. To use your own drawing, replace `examples/plan.png` with its path.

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

LayoutLens runs the same model on the drawing and its horizontal mirror image. It flips the second prediction back and blends the two predictions with weights of 70% and 30%, respectively. It checks doors and windows against the model’s original segmentation head, then looks for missed windows using symbols from the same drawing.

![The same region before and after window recovery. A blue window replaces the green wall segment in the orange box.](examples/window-recovery.png)

The orange box marks a pair of lines initially classified as a wall. The image on the right shows the recovered window. Across [256 low-resolution plans](#low-resolution-windows-on-resplan-fp), recovery raised window recall from **48.59% to 54.75%** with 372 false positives in both runs.

<details>
<summary>Using refinement in your application</summary>

In Python, call [`layoutlens.inference.predict`](layoutlens/inference.py) to get the refined class mask.

```python
import onnxruntime as ort
from layoutlens.inference import predict, read_image

mask = predict(ort, "models/LayoutLens.onnx", read_image("examples/plan.png"))
```

`LayoutLens.onnx` returns predictions from both the fine-tuned and original segmentation heads. The inference code uses the second output, `layoutsculpt_reference_logits`, to check for shifted, merged, missing, and fragmented openings. Reading only the first ONNX output skips mirror blending, opening checks, and window recovery.

</details>

<details>
<summary>Reproduce the highlighted case</summary>

Both crops use the same dual-output weights on ResPlan-FP `resplan/16653` (row 378). On the full drawing, window matches rose from 4 to 5 out of 11, with 5 false positives in both runs. Door matches stayed at 12 out of 15, with 2 false positives.

With the [evaluation data and model](#low-resolution-windows-on-resplan-fp) in place, run the checker to compare counts.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1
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

The base model runs a single segmentation pass. Open `outputs/mask.png` to see the result. To build a `LayoutLens.onnx` with [door and window refinement](#door-and-window-refinement), continue with your own labeled drawings below.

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

Use a new output directory for each run. Training freezes the feature extractor and fits 580 parameters in the final convolution. It deduplicates images by file hash and checks for overlap between training and validation.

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

We replayed cached CPU predictions for 1,093 drawings to compare the original M2-DA model with LayoutLens after fine-tuning and opening checks. Both versions count every opening that meets the size criteria, including those beyond the previous 40-opening limit. Mean IoU averages the three foreground classes equally after pooling pixel counts across all drawings.

| Metric | Original M2-DA | LayoutLens |
|---|---:|---:|
| Mean IoU | 78.91% | 79.70% |
| Matched doors / 9,776 | 9,180 | 9,196 |
| False door detections | 355 | 355 |
| Matched windows / 7,427 | 6,398 | 6,398 |
| False window detections | 575 | 575 |
| Plans with all openings correct / 1,093 | 496 | 497 |
| Plans with misses | 505 | 504 |
| Plans with false positives | 432 | 432 |

Per-plan mean IoU improved on 892 drawings, tied on 2, and fell on 199. The original model may have seen related samples. We also reran full CPU inference on 26 drawings with over 40 annotated openings. Each version got all openings right on one drawing. One false positive informed the wall-end check for restored doors, so we use this set for regression testing.

### Low-resolution windows on ResPlan-FP

Window recovery looks for horizontal or vertical pairs of strokes between solid wall ends. It requires an existing window of similar thickness in the same drawing. Replacing a door requires two reference windows and an isolated door covering at least half of the proposed window. Recovered windows cannot become references. Diagonal windows, single strokes, and drawings without references remain difficult.

We used 224 records for tuning and 256 separate 256 × 256 drawings for evaluation. Both columns use the same dual-output weights. Only window recovery changes.

| Metric | Recovery off | Recovery on |
|---|---:|---:|
| Matched windows / 1,768 | 859 | 968 |
| Window recall | 48.59% | 54.75% |
| False window detections | 372 | 372 |
| Matched doors / 1,868 | 1,562 | 1,562 |
| False door detections | 508 | 501 |
| Plans with all openings correct / 256 | 2 | 2 |

Matches or false positives improved on 88 drawings. No drawing lost a match or gained a false positive for either class. Window recovery changed none of the 1,093 CubiCasa5K predictions. These scores cover door and window center matches only.

<details>
<summary>Scoring and reproduction</summary>

Validation and evaluation match door and window centers one-to-one within each class. The distance tolerance is 1.5% of the drawing’s longer side. In `plan_openings`, `exact` counts drawings with every opening matched and zero false positives. `exact_rate` is the fraction from 0 to 1. A drawing can appear in both `with_misses` and `with_extras`.

The ResPlan-FP evaluation used rows 377–632 of `test.jsonl`, starting at row 1. We checked image hashes for overlap with the tuning set. We replayed CPU predictions for the first 128 drawings and ran the checker directly for the remaining 128.

We evaluated the v0.1.0 model linked in the [quick start](#quick-start), which includes its SHA-256 digest.

Install the `train` extra and place `test.jsonl` and `images_test.tar` together under `data/resplan-fp/`. Use the path to your `LayoutLens.onnx` to rerun the interval. Results depend on the weights.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256
```

The checker deduplicates images by hash and reuses the same two-view predictions for both scores. It lists affected drawing IDs in `regressions` and exits with status 1 if any drawing loses a match or gains a false positive for either class.

</details>

## Development

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```

## Credits

- LayoutLens grew out of the floor plan segmentation module in [LayoutSculpt](https://github.com/Li-Rui-Zhe/LayoutSculpt). The code uses the [Apache License 2.0](LICENSE).
- M2-DA comes from [Chunling1/OpenBIM-FloorPlan-AI](https://github.com/Chunling1/OpenBIM-FloorPlan-AI). See the [upstream MIT license](LICENSE-OpenBIM).
- Evaluation data comes from [CubiCasa5K YOLO](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo) and [ResPlan-FP](https://huggingface.co/datasets/Tristan12138/resplan-fp). Check the upstream terms for weights, images, and annotations before use or redistribution.
