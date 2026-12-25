"""Evaluate an original or fine-tuned ONNX model on held-out floor plans."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .inference import Predictor, add_device_argument, device_diagnostics
from .train import (
    confusion,
    metrics,
    opening_counts,
    opening_metrics,
    read_pair,
    unique_pairs,
)


def score_pairs(predictor, pairs):
    total = np.zeros((4, 4), dtype=np.int64)
    detections = []
    for pair in pairs.values():
        tensor, truth, openings, aspect = read_pair(pair, predictor.size)
        mask = predictor.predict_tensor(tensor)
        total += confusion(truth, mask)
        detections.append(opening_counts(mask, openings, aspect))

    report = {
        "provider": predictor.provider,
        "images": len(pairs),
        "class_order": ["wall", "window", "door"],
        **metrics(total),
        **opening_metrics(detections),
    }
    return report, np.stack(detections)


def compare_openings(names, before, after):
    """Classify each plan once, keeping mixed changes visible."""
    if not np.array_equal(before[:, :, 2], after[:, :, 2]):
        raise ValueError("Opening labels differ between evaluations")
    # Positive values mean more hits or fewer false positives.
    gain = (after[:, :, :2] - before[:, :, :2]) * [1, -1]
    groups = {"improved": [], "worsened": [], "mixed": [], "tied": []}
    for name, delta in zip(names, gain, strict=True):
        better = (delta > 0).any()
        worse = (delta < 0).any()
        if better and worse:
            groups["mixed"].append(name)
        elif better:
            groups["improved"].append(name)
        elif worse:
            groups["worsened"].append(name)
        else:
            groups["tied"].append(name)
    return groups


def evaluate(model, dataset, device="cpu", *, baseline=None, split="test"):
    pairs = unique_pairs(dataset, split)
    report, counts = score_pairs(Predictor(ort, str(model), device), pairs)
    if baseline is not None:
        reference, previous = score_pairs(Predictor(ort, str(baseline), device), pairs)
        names = [image.stem for image, _ in pairs.values()]
        report["baseline"] = reference
        report["split"] = split
        report["opening_changes"] = compare_openings(names, previous, counts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Path to structure.onnx or LayoutLens.onnx"
    )
    parser.add_argument("dataset", type=Path, help="Root containing images/ and labels/")
    parser.add_argument("--baseline", type=Path, help="Reference ONNX model")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    add_device_argument(parser, default="cpu")
    args = parser.parse_args()
    with device_diagnostics(parser):
        report = evaluate(
            args.model,
            args.dataset,
            args.device,
            baseline=args.baseline,
            split=args.split,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
