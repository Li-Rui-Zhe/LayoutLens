import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper
from PIL import Image

from layoutlens.export import convert_legacy
from layoutlens.inference import read_image
from layoutlens.train import (
    add_reference_head,
    choose_candidate,
    export_candidate,
    opening_counts,
    opening_metrics,
    read_pair,
    validate,
)


def test_transparent_plan_and_polygon_ids_match_inference(tmp_path):
    source = tmp_path / "plan.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(source)
    labels = tmp_path / "plan.txt"
    labels.write_text(
        "0 0 0 1 0 1 0.5 0 0.5\n"
        "1 0.2 0 0.4 0 0.4 0.5 0.2 0.5\n"
        "2 0.6 0 0.8 0 0.8 0.5 0.6 0.5\n"
    )
    assert read_image(source).getpixel((0, 0)) == (255, 255, 255)
    _, mask, openings, aspect = read_pair((source, labels), (64, 64))
    assert mask[8, [4, 20, 45]].tolist() == [1, 3, 2]
    assert opening_counts(mask, openings, aspect).tolist() == [[1, 0, 1], [1, 0, 1]]


def test_plan_metrics_count_missing_and_extra_openings_independently():
    report = opening_metrics(
        [
            [[1, 0, 1], [1, 0, 1]],
            [[0, 0, 1], [1, 0, 1]],
            [[1, 0, 1], [1, 1, 1]],
            [[1, 1, 1], [0, 0, 1]],
        ]
    )
    assert report["plan_openings"] == {
        "exact": 1,
        "exact_rate": 0.25,
        "with_misses": 2,
        "with_extras": 2,
    }
    assert (
        report["door"]
        == report["window"]
        == {
            "hits": 3,
            "false_positives": 1,
            "labels": 4,
        }
    )


@pytest.mark.parametrize("failure", ["lost_hits", "added_false_positives"])
def test_better_average_cannot_hide_single_image_regression(failure):
    baseline = {
        "mean_iou": 0.75,
        "iou": [0.75] * 3,
        "precision": [0.85] * 3,
        "recall": [0.85] * 3,
        "door": {"hits": 5, "false_positives": 1},
        "window": {"hits": 6, "false_positives": 0},
    }
    candidate = dict(baseline, mean_iou=0.8, iou=[0.8] * 3, regressed_images=[])
    results = [baseline, {"mean_iou": 0.77}, candidate]
    assert choose_candidate(results) == candidate
    candidate[failure] = [{"image": "plan", "kind": "door"}]
    assert choose_candidate(results) is None


def test_validation_and_legacy_conversion_keep_only_fitted_head(tmp_path):
    def value(name, channels):
        return helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, [1, channels, 128, 128]
        )

    def zeros(name, shape):
        return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name)

    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["image", "decoder"], ["features"]),
            helper.make_node(
                "Conv", ["features", "kernel", "bias"], ["logits"], pads=[1] * 4
            ),
        ],
        "test",
        [value("image", 3)],
        [value("logits", 4)],
        [
            zeros("decoder", (16, 3, 1, 1)),
            zeros("kernel", (4, 16, 3, 3)),
            zeros("bias", 4),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    image, labels = tmp_path / "plan.png", tmp_path / "plan.txt"
    Image.new("RGB", (128, 128), "white").save(image)
    labels.write_text("0 0 0 1 0 1 1 0 1\n")
    fitted = np.zeros((4, 145), dtype=np.float32)
    fitted[1, -1] = 5
    results = validate(model, [(image, labels)], fitted)
    assert results[2]["mean_iou"] > results[0]["mean_iou"]
    assert model.graph == graph

    candidate = tmp_path / "candidate.onnx"
    export_candidate(model, fitted, results[2], candidate)
    assert [o.name for o in onnx.load(candidate).graph.output] == ["logits"]

    legacy, converted = tmp_path / "legacy.onnx", tmp_path / "converted.onnx"
    add_reference_head(model)
    onnx.save(model, legacy)
    convert_legacy(legacy, converted)
    actual = onnx.load(converted).graph
    expected = onnx.load(candidate).graph
    assert actual.output == expected.output
    assert actual.node == expected.node
    assert actual.initializer == expected.initializer
    with pytest.raises(ValueError, match="separate"):
        convert_legacy(legacy, legacy)
    assert len(onnx.load(legacy).graph.output) == 2
