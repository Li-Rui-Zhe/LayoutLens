# Fine-tuning LayoutLens

[Quick start](README.md#quick-start) · [Simplified Chinese translation](TRAINING.zh-CN.md)

Run these commands from the repository root in a Python 3.11+ virtual environment. Training fits 580 parameters in the final layer and freezes the rest of the network.

## Export the base model

Create a `models/` directory and save [M2_DA_FT_v2_best.pt](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/download/v1.0.0/M2_DA_FT_v2_best.pt) from [OpenBIM-FloorPlan-AI v1.0.0](https://github.com/Chunling1/OpenBIM-FloorPlan-AI/releases/tag/v1.0.0) there. These commands export the original M2-DA model as `structure.onnx` and run it on the sample plan.

SHA-256 for `M2_DA_FT_v2_best.pt`

```text
cd7f41460ca1d3cc99bca9c61db8ac83d0381ddec385d55257e3ccb99967ffd7
```

```sh
python -m pip install ".[export]"
python -m layoutlens.export models/M2_DA_FT_v2_best.pt models/structure.onnx
python -m layoutlens.inference models/structure.onnx examples/plan.png outputs/mask.png
```

Export requires compatible PyTorch and torchvision builds. If pip cannot find a matching build on your machine, run the first two commands on a supported machine and copy `structure.onnx` back to `models/`.

## Prepare labels and train

Put every version of the same floor plan in one split. Each PNG needs a matching text file with the same stem.

```text
data/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
```

Each line describes a polygon using normalized coordinates, `class x1 y1 x2 y2 x3 y3 ...`. **Training labels use 0 for walls, 1 for doors, and 2 for windows.** The loader converts those IDs to the [PNG indices](README.md#mask-format).

```sh
python -m pip install ".[train]"
python -m layoutlens.train models/structure.onnx data runs/first
python -m layoutlens.evaluate models/structure.onnx data
```

Use a new output directory for each run. The trainer deduplicates images and checks for overlap between training and validation.

If a candidate passes validation, the trainer exports its fitted head in `runs/first/LayoutLens.onnx`. A null `selected` in `runs/first/validation.json` means all candidates failed.

```sh
python -m layoutlens.evaluate runs/first/LayoutLens.onnx data
python -m layoutlens.inference runs/first/LayoutLens.onnx examples/plan.png outputs/refined.png
```

## Export criteria

- Mean intersection over union (IoU) must exceed both the original model and the original model with mirrored inference.
- Each class must match or improve on the original model’s IoU, precision, and recall.
- A single validation drawing with fewer matched doors or windows, or more false positives for either class, disqualifies the model.

Among passing models, training prefers the fewest drawings with lower mean IoU, then the highest overall mean IoU.

## Evaluation

Validation and evaluation match door and window centers one-to-one within each class. The distance tolerance is 1.5% of the drawing’s longer side. In `plan_openings`, `exact` counts drawings with every opening matched and zero false positives. `exact_rate` is the fraction from 0 to 1. A drawing can appear in both `with_misses` and `with_extras`.

### CubiCasa5K

We replayed cached CPU predictions for 1,093 floor plans. Both versions used the same fine-tuned weights. v0.1.0 also used the original segmentation head to check doors and windows. Mean IoU averages the intersection over union for walls, windows and doors.

| Metric | v0.1.0 (dual-head checks) | v0.2.0 (single output) |
|---|---:|---:|
| Mean IoU | 79.70% | 80.08% |
| Matched doors / 9,776 | 9,196 | 9,225 |
| False door detections | 355 | 329 |
| Matched windows / 7,427 | 6,398 | 6,419 |
| False window detections | 575 | 529 |

For door and window hits and false positives, 132 plans improved, 94 worsened, 18 had mixed results and 849 tied. This is a regression set. Related plans may have appeared in pretraining.

### ResPlan-FP

On 256 ResPlan-FP plans, window recovery increased recall from **50.34% to 56.45%** with 342 false positives in both runs.

The ResPlan-FP run used rows 377–632 of `test.jsonl` (one-based). We checked image hashes for overlap with the tuning set. The command below uses Core ML. Use `--device cpu` on other platforms. Scores may vary by device.

The [v0.2.0 model](README.md#quick-start) uses the fitted head extracted from v0.1.0.

Install the `train` extra and place `test.jsonl` and `images_test.tar` together under `data/resplan-fp/`. Use the path to your `LayoutLens.onnx` to rerun the interval. Results depend on the weights.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 377 --count 256 --device coreml
```

The checker deduplicates images by hash and reuses the same two-view predictions for both scores. It lists affected drawing IDs in `regressions` and exits with status 1 if any drawing loses a match or gains a false positive for either class.

The illustration uses v0.1.0 masks for ResPlan-FP `resplan/16653` (row 378). With the current predictor on Core ML, recovery increased window matches from 5 to 6 out of 11, with 4 false positives in both runs. Both runs matched 12 of 15 doors with 1 false positive.

```sh
python -m layoutlens.check_windows models/LayoutLens.onnx data/resplan-fp --start 378 --count 1 --device coreml
```

## Convert a v0.1.0 model

The v0.1.0 download works directly. To remove the unused original head from the file, run the following commands and use `models/LayoutLens-single.onnx` in the examples.

```sh
python -m pip install "onnx>=1.18,<2"
python -m layoutlens.export --single-output models/LayoutLens.onnx models/LayoutLens-single.onnx
```

## Development

Use English for code, CLI messages, commit messages, release notes, and documentation. Keep Simplified Chinese translations in `*.zh-CN.md` files.

Install the development dependencies and run the tests from the repository root.

```sh
python -m pip install -e ".[train,test]"
python -m pytest -q
```
