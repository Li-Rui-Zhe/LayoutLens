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


def evaluate(model, dataset, device="cpu"):
    pairs = unique_pairs(dataset, "test")
    predictor = Predictor(ort, str(model), device)
    total = np.zeros((4, 4), dtype=np.int64)
    detections = []
    for pair in pairs.values():
        tensor, truth, openings, aspect = read_pair(pair, predictor.size)
        mask = predictor.predict_tensor(tensor)
        total += confusion(truth, mask)
        detections.append(opening_counts(mask, openings, aspect))

    return {
        "provider": predictor.provider,
        "images": len(pairs),
        "class_order": ["wall", "window", "door"],
        **metrics(total),
        **opening_metrics(detections),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Path to structure.onnx or LayoutLens.onnx"
    )
    parser.add_argument(
        "dataset", type=Path, help="Root with images/test and labels/test"
    )
    add_device_argument(parser, default="cpu")
    args = parser.parse_args()
    with device_diagnostics(parser):
        report = evaluate(args.model, args.dataset, args.device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
