import pytest
from PIL import Image

from layoutlens.inference import read_image
from layoutlens.train import (
    choose_candidate,
    opening_counts,
    opening_metrics,
    read_pair,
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
