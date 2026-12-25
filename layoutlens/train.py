# Adapted from LayoutSculpt for standalone use in LayoutLens.
"""Fit the output layer or progressively fine-tune the full LayoutLens network."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.distance import cdist

from .dataset import (
    mixed_samples,
    read_pair,
    samples,  # noqa: F401 (public import for existing callers)
    split_digest,
    unique_pairs,
)
from .inference import (
    Predictor,
    cpu_session,
    opening_components,
    refined_mask,
    segmentation_mask,
)

MODEL_FILENAME = "LayoutLens.onnx"


def head_parameters(model):
    head = model.graph.node[-1]
    if head.op_type != "Conv" or list(head.output) != [model.graph.output[0].name]:
        raise ValueError("Expected M2-DA with a final Conv producing logits")
    tensors = {entry.name: entry for entry in model.graph.initializer}
    kernel, bias = [tensors[name] for name in head.input[1:]]
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in head.attribute}
    if (
        list(kernel.dims) != [4, 16, 3, 3]
        or list(bias.dims) != [4]
        or attrs.get("pads") != [1, 1, 1, 1]
        or attrs.get("strides", [1, 1]) != [1, 1]
        or attrs.get("dilations", [1, 1]) != [1, 1]
        or attrs.get("group", 1) != 1
    ):
        raise ValueError("Expected a 16-channel 3x3 M2-DA segmentation head")
    return kernel, bias


def features(model, pairs, rng):
    # Expose the frozen decoder activations only in the training session.
    decoder = model.graph.node[-1].input[0]
    model.graph.output.append(
        helper.make_tensor_value_info(decoder, onnx.TensorProto.FLOAT, None)
    )
    session = cpu_session(ort, model.SerializeToString())
    del model.graph.output[-1]
    input_info = session.get_inputs()[0]
    size = tuple(reversed(input_info.shape[2:]))
    patches, targets, weights = [], [], []
    for index, pair in enumerate(pairs, 1):
        tensor, truth, _, _ = read_pair(pair, size)
        logits, activation = session.run(None, {input_info.name: tensor})
        # Reserve samples for missed openings and false positives. Weight each
        # stratum by its true population so tiny doors don't distort calibration.
        predicted = segmentation_mask(logits[0])
        difficult = (truth != predicted) & ((truth >= 2) | (predicted >= 2))
        focus = (truth > 0) | (logits[0, 1:].max(axis=0) > logits[0, 0] - 2)
        padded = np.pad(activation[0], ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        for region, count in [
            (difficult, 768),
            (focus & ~difficult, 2560),
            (~focus, 768),
        ]:
            positions = np.flatnonzero(region)
            if not len(positions):
                continue
            chosen = rng.choice(
                positions, size=min(count, len(positions)), replace=False
            )
            y, x = np.unravel_index(chosen, truth.shape)
            patches.append(windows[:, y, x].transpose(1, 0, 2, 3).reshape(len(y), -1))
            targets.append(truth[y, x])
            weights.append(np.full(len(y), len(positions) / len(y), dtype=np.float32))
        if index % 32 == 0:
            print(f"Extracted {index}/{len(pairs)}", flush=True)
    return np.concatenate(patches), np.concatenate(targets), np.concatenate(weights)


def fit(inputs, targets, weights, initial):
    # Limit drift from the pretrained head and compensate for rare opening pixels.
    counts = np.bincount(targets, weights=weights, minlength=4)
    if np.any(counts == 0):
        raise ValueError("Training requires all four classes")
    weights = weights * (counts.max() / counts[targets]) ** 0.25
    weights = (weights / weights.sum()).astype(np.float32)
    rows = np.arange(len(targets))

    def objective(params):
        head = params.reshape(initial.shape).astype(np.float32)
        delta = head - initial
        scores = inputs @ head[:, :-1].T + head[:, -1]
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        total = probs.sum(axis=1)
        loss = weights @ (np.log(total) - scores[rows, targets])
        probs /= total[:, None]
        probs[rows, targets] -= 1
        probs *= weights[:, None]
        grad = np.column_stack((probs.T @ inputs, probs.sum(axis=0)))
        penalty = 0.001
        return float(loss + penalty * np.sum(delta**2) / 2), (
            grad + penalty * delta
        ).ravel().astype(float)

    result = minimize(
        objective,
        initial.ravel().astype(float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 45, "ftol": 1e-8},
    )
    if not np.isfinite(result.fun) or result.status not in (0, 1):
        raise RuntimeError(result.message)
    print(f"Optimizer: {result.nit} iterations, loss {result.fun:.6f}", flush=True)
    return result.x.reshape(initial.shape).astype(np.float32)


def set_head(model, params):
    kernel, bias = head_parameters(model)
    kernel.CopyFrom(
        numpy_helper.from_array(params[:, :-1].reshape(kernel.dims), kernel.name)
    )
    bias.CopyFrom(numpy_helper.from_array(params[:, -1], bias.name))


def confusion(truth, prediction):
    return np.bincount((truth * 4 + prediction).ravel(), minlength=16).reshape(4, 4)


def metrics(matrix):
    correct = matrix.diagonal()[1:]
    actual = matrix.sum(axis=1)[1:]
    predicted = matrix.sum(axis=0)[1:]
    iou = correct / np.maximum(actual + predicted - correct, 1)
    return {
        "mean_iou": float(iou.mean()),
        "iou": iou.tolist(),
        "precision": (correct / np.maximum(predicted, 1)).tolist(),
        "recall": (correct / np.maximum(actual, 1)).tolist(),
    }


def add_reference_head(model):
    """Compute the pre-training baseline in the validation session only."""
    head = model.graph.node[-1]
    branch = onnx.NodeProto()
    branch.CopyFrom(head)
    branch.name = "layoutsculpt_reference_logits"
    branch.output[0] = branch.name
    for index, tensor in enumerate(head_parameters(model), 1):
        copy = onnx.TensorProto()
        copy.CopyFrom(tensor)
        copy.name += "_reference"
        branch.input[index] = copy.name
        model.graph.initializer.append(copy)
    model.graph.node.insert(len(model.graph.node) - 1, branch)
    output = onnx.ValueInfoProto()
    output.CopyFrom(model.graph.output[0])
    output.name = branch.output[0]
    model.graph.output.append(output)


def opening_counts(mask, openings, aspect):
    """Match each detected opening to at most one label within 1.5% of the long side."""
    scale = aspect / mask.shape[::-1]
    found = {"door": [], "window": []}
    for _, kind, (left, top, right, bottom) in opening_components(mask):
        found[kind].append(np.array([left + right, top + bottom]) * scale / 2)
    counts = []
    for kind in ("door", "window"):
        actual, predicted = openings[kind], found[kind]
        hits = 0
        if actual and predicted:
            distances = cdist(actual, predicted)
            rows, columns = linear_sum_assignment(
                np.where(distances <= 0.015, distances, 100)
            )
            hits = int((distances[rows, columns] <= 0.015).sum())
        counts.append([hits, len(predicted) - hits, len(actual)])
    return np.array(counts)


def opening_metrics(per_plan):
    """Summarize one-to-one matches without averaging away incomplete plans."""
    counts = np.stack(per_plan)
    misses = (counts[:, :, 0] < counts[:, :, 2]).any(axis=1)
    extras = (counts[:, :, 1] > 0).any(axis=1)
    exact = int(np.count_nonzero(~(misses | extras)))
    report = {
        "plan_openings": {
            "exact": exact,
            "exact_rate": exact / len(counts),
            "with_misses": int(misses.sum()),
            "with_extras": int(extras.sum()),
        }
    }
    for kind, (hits, extra, labels) in zip(
        ("door", "window"), counts.sum(axis=0), strict=True
    ):
        report[kind] = {
            "hits": int(hits),
            "false_positives": int(extra),
            "labels": int(labels),
        }
    return report


def calibration_bias(offset):
    return np.array([0, 0.4 - offset, -0.5 - offset, -0.5 - offset], dtype=np.float32)


def validate(model, validation, fitted):
    """Evaluate the deployed two-view path, including instance counts and drift."""
    validation_model = onnx.ModelProto()
    validation_model.CopyFrom(model)
    add_reference_head(validation_model)
    set_head(validation_model, fitted)
    session = cpu_session(ort, validation_model.SerializeToString())
    del validation_model
    input_info = session.get_inputs()[0]
    size = tuple(reversed(input_info.shape[2:]))
    offsets = (0.08, 0.15, 0.20)
    results = [{"head": "original"}, {"head": "original_mirrored"}]
    results.extend({"head": "fitted", "offset": z} for z in offsets)
    totals = np.zeros((len(results), 4, 4), dtype=np.int64)
    detections = [[] for _ in results]
    regressions = [[] for _ in results]
    for pair in validation:
        tensor, truth, openings, aspect = read_pair(pair, size)
        forward, raw = session.run(None, {input_info.name: tensor})
        flipped, raw_flip = session.run(None, {input_info.name: tensor[:, :, :, ::-1]})
        reference = segmentation_mask(raw[0])
        mirrored = refined_mask(raw[0], raw_flip[0, :, :, ::-1])
        masks = [reference, mirrored]
        for offset in offsets:
            bias = calibration_bias(offset)
            masks.append(
                refined_mask(
                    forward[0] * 1.5 + bias[:, None, None],
                    flipped[0, :, :, ::-1] * 1.5 + bias[:, None, None],
                    tensor=tensor,
                )
            )
        baseline = metrics(confusion(truth, reference))["mean_iou"]
        baseline_counts = None
        for index, mask in enumerate(masks):
            matrix = confusion(truth, mask)
            totals[index] += matrix
            counts = opening_counts(mask, openings, aspect)
            detections[index].append(counts)
            if index == 0:
                baseline_counts = counts
            for kind, current, previous in zip(
                ("door", "window"), counts, baseline_counts, strict=True
            ):
                if current[0] < previous[0]:
                    results[index].setdefault("lost_hits", []).append(
                        {
                            "image": pair[0].stem,
                            "kind": kind,
                            "lost": int(previous[0] - current[0]),
                        }
                    )
                if current[1] > previous[1]:
                    results[index].setdefault("added_false_positives", []).append(
                        {
                            "image": pair[0].stem,
                            "kind": kind,
                            "added": int(current[1] - previous[1]),
                        }
                    )
            if metrics(matrix)["mean_iou"] < baseline:
                regressions[index].append(pair[0].stem)
    for index, row in enumerate(results):
        row.update(metrics(totals[index]))
        row["regressed_images"] = regressions[index]
        row.update(opening_metrics(detections[index]))
    return results


def preserves_quality(row, baseline):
    if row.get("lost_hits") or row.get("added_false_positives"):
        return False
    for metric in ("iou", "precision", "recall"):
        if np.any(np.array(row[metric]) < baseline[metric]):
            return False
    for kind in ("door", "window"):
        if row[kind]["hits"] < baseline[kind]["hits"]:
            return False
        if row[kind]["false_positives"] > baseline[kind]["false_positives"]:
            return False
    return True


def choose_candidate(results):
    baseline, mirrored, *trained = results
    eligible = [
        row
        for row in trained
        if row["mean_iou"] > max(baseline["mean_iou"], mirrored["mean_iou"])
        and preserves_quality(row, baseline)
    ]
    return min(
        eligible,
        key=lambda row: (len(row["regressed_images"]), -row["mean_iou"]),
        default=None,
    )


def export_candidate(model, fitted, chosen, destination):
    params = fitted * 1.5
    params[:, -1] += calibration_bias(chosen["offset"])
    set_head(model, params)
    onnx.checker.check_model(model)
    with TemporaryDirectory(dir=destination.parent) as directory:
        path = Path(directory) / destination.name
        onnx.save(model, path)
        cpu_session(ort, str(path))
        path.replace(destination)


def epoch_rank(row, baseline):
    """Rank candidates for review separately from the strict release checks."""
    increases = 0
    total = 0
    for kind in ("door", "window"):
        current = row[kind]
        previous = baseline[kind]
        increases += max(0, previous["hits"] - current["hits"])
        increases += max(0, current["false_positives"] - previous["false_positives"])
        total += current["labels"] - current["hits"] + current["false_positives"]
    return increases, -row["plan_openings"]["exact"], total, -row["mean_iou"]


def save_summary(output, baseline, history):
    best = min(history, key=lambda row: epoch_rank(row, baseline))
    report = {
        "baseline": baseline,
        "epochs": history,
        "best_epoch": best["epoch"],
        "best_passes_opening_check": best["opening_regressions"] == 0,
    }
    with TemporaryDirectory(dir=output) as temp:
        selected = Path(temp) / "best.onnx"
        shutil.copyfile(output / best["file"], selected)
        selected.replace(output / selected.name)
        summary = Path(temp) / "validation.json"
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary.replace(output / summary.name)


def train_full(args, train, validation):
    import torch
    from filelock import FileLock

    from . import network
    from .evaluate import compare_openings, score_pairs

    device = network.resolve_device(args.device)
    recipe = {
        "format": 1,
        "model": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "train": split_digest(train),
        "val": split_digest(validation),
        "seed": args.seed,
        "crop_fraction": args.crop_fraction,
        "learning_rate": args.learning_rate,
        "device": device,
        "torch": str(torch.__version__),
    }
    output = args.output
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    manifest = output / "recipe.json"
    if args.resume and not manifest.is_file():
        raise ValueError("Missing run recipe. Resume an existing full training run.")
    with FileLock(str(output / "training.lock"), timeout=0):
        if args.resume:
            if json.loads(manifest.read_text()) != recipe:
                raise ValueError(
                    "Resume requires the same model, data and training settings"
                )
        else:
            manifest.write_text(json.dumps(recipe, indent=2), encoding="utf-8")

        torch.manual_seed(args.seed)
        reference = Predictor(ort, str(args.model), "cpu")
        if reference.size != (512, 512):
            raise ValueError("Full training expects 512x512 input")
        print(
            f"Training on {device}, {len(train)} plans, {len(validation)} validation",
            flush=True,
        )
        baseline, previous = score_pairs(reference, validation)
        names = [image.stem for image, _ in validation.values()]
        probe = read_pair(next(iter(validation.values())), reference.size)[0]
        history = []
        while (output / f"epoch-{len(history) + 1}").exists():
            record = output / f"epoch-{len(history) + 1}" / "metrics.json"
            history.append(json.loads(record.read_text()))
        if args.epochs < len(history):
            raise ValueError("Epoch target is less than the completed epoch count")
        if history:
            save_summary(output, baseline, history)
            if len(history) == args.epochs:
                print(f"Already completed {len(history)} epochs.")
                return

        source = output / history[-1]["file"] if history else args.model
        graph = onnx.load(source)
        if len(graph.graph.output) != 1:
            raise ValueError("Full training requires a single-output model")
        head_parameters(graph)
        net = network.load_network(graph)
        network.check_logits(
            net, Predictor(ort, str(source), "cpu") if history else reference, probe
        )
        net.to(device)
        optimizer = network.optimizer_for(net, args.learning_rate)
        if history:
            state = source.parent / "optimizer.pt"
            optimizer.load_state_dict(
                torch.load(state, map_location="cpu", weights_only=True)
            )
        cache = {}
        for epoch in range(len(history), args.epochs):
            batches = mixed_samples(
                list(train.values()),
                reference,
                cache,
                args.seed,
                epoch,
                args.crop_fraction,
            )
            network.train_epoch(net, optimizer, batches, len(train), epoch, device)
            target = output / f"epoch-{epoch + 1}"
            # Publish weights, optimizer and metrics as one completed epoch.
            with TemporaryDirectory(dir=output) as temp:
                stage = Path(temp) / "checkpoint"
                stage.mkdir()
                candidate = stage / "candidate.onnx"
                network.write_weights(net, graph, candidate)
                predictor = Predictor(ort, str(candidate), "cpu")
                network.check_logits(net, predictor, probe)
                row, counts = score_pairs(predictor, validation)
                changes = compare_openings(names, previous, counts)
                row.update(
                    epoch=epoch + 1,
                    file=f"{target.name}/{candidate.name}",
                    opening_changes=changes,
                    opening_regressions=len(changes["mixed"])
                    + len(changes["worsened"]),
                )
                torch.save(optimizer.state_dict(), stage / "optimizer.pt")
                (stage / "metrics.json").write_text(json.dumps(row, indent=2))
                stage.rename(target)
            history.append(row)
            save_summary(output, baseline, history)
            print(
                f"Epoch {epoch + 1}: mIoU={row['mean_iou']:.4%}, "
                f"opening regressions={row['opening_regressions']}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Single-output M2-DA or LayoutLens ONNX model"
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="images/{train,val} PNGs and matching labels/{train,val} YOLO polygons",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Run directory (new unless resuming)",
    )
    full = parser.add_argument_group("full-network training")
    full.add_argument(
        "--full", action="store_true", help="Use progressive mixed training"
    )
    full.add_argument(
        "--resume", action="store_true", help="Resume after the last complete epoch"
    )
    full.add_argument("--epochs", type=int, help="Total epochs (default: 5)")
    full.add_argument("--seed", type=int, help="Sampling seed (default: 73)")
    full.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    full.add_argument(
        "--crop-fraction", type=float, help="Fraction of 192px crops (default: 0.7)"
    )
    full.add_argument(
        "--learning-rate", type=float, help="Initial decoder rate (default: 3e-5)"
    )
    args = parser.parse_args()
    defaults = {
        "epochs": 5,
        "seed": 73,
        "device": "auto",
        "crop_fraction": 0.7,
        "learning_rate": 3e-5,
    }
    if not args.full and (
        args.resume or any(getattr(args, k) is not None for k in defaults)
    ):
        parser.error("Training options require --full")
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.epochs < 1 or args.seed < 0 or not 0 <= args.crop_fraction <= 1:
        parser.error(
            "Use positive epochs, a nonnegative seed and a crop fraction in [0, 1]"
        )
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Use a finite positive learning rate")
    train = unique_pairs(args.dataset, "train")
    validation = unique_pairs(args.dataset, "val")
    if train.keys() & validation.keys() or {f.stem for f, _ in train.values()} & {
        f.stem for f, _ in validation.values()
    }:
        parser.error("Overlapping training and validation images")
    if args.full:
        try:
            train_full(args, train, validation)
        except ImportError as exc:
            parser.error(
                f"Install the full training extra with pip install '.[full]': {exc}"
            )
        except (ValueError, FileExistsError, TimeoutError) as exc:
            parser.error(str(exc))
        return
    model = onnx.load(args.model)
    if len(model.graph.output) != 1:
        parser.error("Start from the original single-output M2-DA model")
    kernel, bias = head_parameters(model)
    args.output.mkdir(parents=True, exist_ok=False)
    initial = np.column_stack(
        (numpy_helper.to_array(kernel).reshape(4, -1), numpy_helper.to_array(bias))
    )
    inputs, targets, weights = features(
        model, train.values(), np.random.default_rng(42)
    )
    fitted = fit(inputs, targets, weights, initial)
    results = validate(model, validation.values(), fitted)
    chosen = choose_candidate(results)
    if chosen is not None:
        export_candidate(model, fitted, chosen, args.output / MODEL_FILENAME)
        chosen = {**chosen, "filename": MODEL_FILENAME}
    report = {
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "training_images": len(train),
        "validation_images": len(validation),
        "training_pixels": len(targets),
        "class_order": ["wall", "window", "door"],
        "results": results,
        "selected": chosen,
    }
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if chosen is None:
        print("No candidate passed validation.")
        return
    print(json.dumps(chosen))


if __name__ == "__main__":
    main()
