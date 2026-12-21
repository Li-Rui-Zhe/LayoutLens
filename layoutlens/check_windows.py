"""Compare window recovery on ResPlan-FP using one CPU inference per drawing."""

import argparse
import hashlib
import json
import tarfile
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .inference import (
    REFERENCE_OUTPUT,
    cpu_session,
    image_tensor,
    predict_tensor,
    read_image,
    recover_windows,
)
from .train import opening_counts, opening_metrics


def check_windows(model, dataset, start, count):
    session = cpu_session(ort, str(model))
    outputs = session.get_outputs()
    if len(outputs) != 2 or outputs[1].name != REFERENCE_OUTPUT:
        raise ValueError("补窗检查需要双输出的 LayoutLens 模型")
    height, width = session.get_inputs()[0].shape[2:]
    seen = set()
    before, after, regressions = [], [], []
    improved = 0
    with (
        (dataset / "test.jsonl").open(encoding="utf-8") as lines,
        tarfile.open(dataset / "images_test.tar") as archive,
    ):
        for line in islice(lines, start - 1, start - 1 + count):
            row = json.loads(line)
            member = archive.getmember(row["image"])
            if not member.isfile():
                raise ValueError(f"图片条目无效 {member.name}")
            with archive.extractfile(member) as source:
                data = source.read()
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                continue
            seen.add(digest)
            image = read_image(BytesIO(data))
            aspect = np.array(image.size) / max(image.size)
            openings = {"door": [], "window": []}
            for wall in row["gt"]["walls"]:
                for item in wall["openings"]:
                    kind = item["type"]
                    if kind in openings:
                        center = np.asarray(item["center"]) / row["frame"]
                        openings[kind].append(center * aspect)

            tensor = image_tensor(image, width, height)
            mask = predict_tensor(session, tensor, recover=False)
            previous = opening_counts(mask, openings, aspect)
            current = opening_counts(recover_windows(mask, tensor), openings, aspect)
            before.append(previous)
            after.append(current)
            if (current[:, 0] < previous[:, 0]).any() or (
                current[:, 1] > previous[:, 1]
            ).any():
                regressions.append(row["id"])
            elif not np.array_equal(previous, current):
                improved += 1

    if not seen:
        raise ValueError("所选范围内没有可评测的图纸")
    return {
        "images": len(seen),
        "improved": improved,
        "regressions": regressions,
        "before": opening_metrics(before),
        "after": opening_metrics(after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "dataset", type=Path, help="包含 test.jsonl 和 images_test.tar 的目录"
    )
    parser.add_argument("--start", type=int, default=1, help="起始行号，从 1 开始")
    parser.add_argument(
        "--count", type=int, required=True, help="读取的行数，评测前去重"
    )
    args = parser.parse_args()
    if args.start < 1 or args.count < 1:
        parser.error("起始行号和行数必须为正数")
    report = check_windows(args.model, args.dataset, args.start, args.count)
    print(json.dumps(report, indent=2))
    if report["regressions"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
