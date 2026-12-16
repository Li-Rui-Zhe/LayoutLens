"""Evaluate an original or fine-tuned ONNX model on held-out floor plans."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .inference import cpu_session, predict_tensor
from .train import confusion, metrics, opening_counts, read_pair, unique_pairs


def evaluate(model, dataset):
    pairs = unique_pairs(dataset, "test")
    session = cpu_session(ort, str(model))
    size = tuple(reversed(session.get_inputs()[0].shape[2:]))
    total = np.zeros((4, 4), dtype=np.int64)
    counts = np.zeros((2, 3), dtype=np.int64)
    for pair in pairs.values():
        tensor, truth, openings, aspect = read_pair(pair, size)
        mask = predict_tensor(session, tensor)
        total += confusion(truth, mask)
        counts += opening_counts(mask, openings, aspect)

    report = {
        "images": len(pairs),
        "class_order": ["wall", "window", "door"],
        **metrics(total),
    }
    for kind, (hits, extra, labels) in zip(("door", "window"), counts, strict=True):
        report[kind] = {
            "hits": int(hits),
            "false_positives": int(extra),
            "labels": int(labels),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "dataset", type=Path, help="Root with images/test and labels/test"
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model, args.dataset), indent=2))


if __name__ == "__main__":
    main()
