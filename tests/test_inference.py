# Adapted from LayoutSculpt for standalone use in LayoutLens.
import json
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from layoutlens import check_windows
from layoutlens.inference import (
    REFERENCE_OUTPUT,
    image_tensor,
    opening_components,
    predict,
    recover_windows,
    refined_mask,
    supported_fragment,
)
from layoutlens.inference import main as run_worker


def test_opening_components_preserve_edges_and_separate_rows():
    mask = np.zeros((12, 24), dtype=np.uint8)
    mask[:3, -10:] = 2
    mask[1:4, :10] = 2
    mask[-3:, -10:] = 3
    mask.flags.writeable = False
    assert opening_components(mask) == [
        (30, "window", (14, 0, 24, 3)),
        (30, "window", (0, 1, 10, 4)),
        (30, "door", (14, 9, 24, 12)),
    ]


def test_refinement_preserves_small_openings_beyond_the_first_forty():
    reference = np.zeros((128, 128), dtype=np.uint8)
    for index in range(40):
        row, col = divmod(index, 8)
        top, left = row * 12, col * 14
        reference[top : top + 4, left : left + 10] = 2 + index % 2
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[2, reference == 2] = 10
    logits[3, reference == 3] = 10
    reference[90:93, 10:19] = 3
    reference[100:103, 20:29] = 2
    assert len(opening_components(reference)) == 42
    assert np.array_equal(refined_mask(logits, logits, reference), reference)


@pytest.mark.parametrize("label", [2, 3])
def test_jamb_drift_keeps_frame_and_repairs_inner_gap(label):
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:26, 10:40] = label
    reference[21:25, 20:23] = 0
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[label, 20:26, 11:41] = 10
    result = refined_mask(logits, logits, reference)
    assert (result[20:26, 10:40] == label).all()
    assert np.count_nonzero(result) == 180
    assert not reference[22, 21]


def test_compact_fragment_cannot_create_a_door_at_a_wall_junction():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[10:15, 12:16] = 3
    reference[60:70, 10:100] = 3
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[3, 10:22, 10:17] = 10
    logits[3, 60:70, 10:100] = 10
    assert np.array_equal(refined_mask(logits, logits, reference), reference)


def test_door_scale_rejects_only_fragments_small_in_both_dimensions():
    reference = np.zeros((128, 128), dtype=np.uint8)
    for top in (10, 30, 50):
        reference[top : top + 10, 10:58] = 3
    baseline = opening_components(reference)
    reference[80:82, 10:30] = 3
    refined = reference.copy()
    refined[80:90, :10] = 1
    refined[80:90, 50:] = 1
    refined[80:84, 10:50] = 3
    assert not supported_fragment((10, 80, 30, 84), baseline, reference, refined)
    assert supported_fragment((10, 80, 50, 84), baseline, reference, refined)
    assert supported_fragment((10, 80, 30, 90), baseline, reference, refined)


@pytest.mark.parametrize("vertical", [False, True])
def test_door_fragment_requires_support_at_both_ends_when_scale_is_known(vertical):
    reference = np.zeros((128, 128), dtype=np.uint8)
    for top in (10, 30, 50):
        reference[top : top + 4, 10:30] = 3
    reference[80:82, 45:53] = 3
    refined = reference.copy()
    refined[80:84, 40:60] = 3
    refined[80:84, 62:90] = 1
    refined[80:84, :15] = 1
    box = (40, 80, 60, 84)
    if vertical:
        reference, refined = reference.T, refined.T
        box = (80, 40, 84, 60)
    baseline = opening_components(reference)
    assert not supported_fragment(box, baseline, reference, refined)
    wall = refined.T if vertical else refined
    wall[80:84, 30:38] = 1
    assert supported_fragment(box, baseline, reference, refined)


def test_refinement_keeps_adjacent_windows_separate():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[10:16, 20:42] = 2
    reference[10:16, 43:65] = 2
    reference[60:66, 30:54] = 3
    reference[60:66, 36:54:7] = 0
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[2, 10:16, 20:65] = 10
    logits[3, 60:66, 30:54] = 10
    result = refined_mask(logits, logits, reference)
    assert np.array_equal(result == 2, reference == 2)
    assert (result[60:66, 30:54] == 3).all()


def test_refinement_reverts_large_door_shift_despite_matching_walls():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:30] = 1
    reference[20:30, 45:63] = 3
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[1, 20:30] = 10
    logits[3, 20:30, 50:68] = 20
    assert np.array_equal(refined_mask(logits, logits, reference), reference)


def test_refinement_requires_both_views_to_add_a_door():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:24, 40:60] = 3
    reference[20:24, 46:60:7] = 0
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[3, 20:24, 40:60] = 10
    result = refined_mask(logits, np.zeros_like(logits), reference)
    assert np.array_equal(result, reference)


def test_equal_door_counts_at_different_locations_do_not_confirm_an_addition():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:24, 40:60] = 3
    reference[20:24, 46:60:7] = 0
    forward = np.zeros((4, 128, 128), dtype=np.float32)
    mirrored = np.zeros_like(forward)
    forward[3, 20:24, 40:60] = 10
    mirrored[3, 64:68, 40:60] = 5
    assert np.array_equal(refined_mask(forward, mirrored, reference), reference)


def test_two_views_do_not_create_a_door_in_an_empty_passage():
    reference = np.zeros((128, 128), dtype=np.uint8)
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[3, 20:24, 40:60] = 10
    assert np.array_equal(refined_mask(logits, logits, reference), reference)


def test_window_centre_drift_is_restored_locally():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:24, 40:60] = 2
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[2, 20:24, 41:61] = 10
    logits[1, 80:84, 40:60] = 10
    result = refined_mask(logits, logits, reference)
    assert np.array_equal(result == 2, reference == 2)
    assert (result[80:84, 40:60] == 1).all()


def test_refinement_preserves_small_door_and_keeps_unrelated_wall_improvement():
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:24, 30:38] = 3
    reference[60:70, 10:100] = 3
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[3, 60:70, 10:100] = 10
    logits[1, 90:94, 40:60] = 10
    result = refined_mask(logits, logits, reference)
    assert np.array_equal(result == 3, reference == 3)
    assert (result[90:94, 40:60] == 1).all()


@pytest.mark.parametrize("vertical", [False, True])
def test_refinement_keeps_door_position_when_one_jamb_moves_a_pixel(vertical):
    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[20:29, 20:57] = 3
    logits = np.zeros((4, 128, 128), dtype=np.float32)
    logits[3, 20:29, 21:57] = 10
    if vertical:
        reference = reference.T
        logits = logits.transpose(0, 2, 1)
    assert np.array_equal(refined_mask(logits, logits, reference), reference)


@pytest.fixture
def window_plan():
    pixels = np.full((128, 128), 255, dtype=np.uint8)
    mask = np.zeros_like(pixels)
    for top in (10, 50, 90):
        pixels[top : top + 8, 8:19] = 0
        pixels[top : top + 8, 53:63] = 0
        pixels[top : top + 2, 22:50] = 0
        pixels[top + 6 : top + 8, 22:50] = 0
        if top != 90:
            mask[top : top + 8, 22:50] = 2
    return pixels, mask


@pytest.mark.parametrize("vertical", [False, True])
def test_only_dual_output_recovers_matching_window(window_plan, vertical):
    pixels, mask = window_plan
    expected = mask.copy()
    expected[90:98, 22:50] = 2
    if vertical:
        pixels, mask, expected = pixels.T, mask.T, expected.T
    image = Image.fromarray(pixels).convert("RGB")
    runtime = Mock()
    session = runtime.InferenceSession.return_value
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(type="tensor(float)", shape=[1, 3, 128, 128], name="image")
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="logits"),
        SimpleNamespace(name=REFERENCE_OUTPUT),
    ]
    logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    logits[0, 2, mask == 2] = 10
    session.run.side_effect = [[logits], [logits, logits], [logits[:, :, :, ::-1]]]
    assert np.array_equal(predict(runtime, "structure.onnx", image), mask)
    assert np.array_equal(predict(runtime, "LayoutLens.onnx", image), expected)


@pytest.mark.parametrize(
    "case",
    [
        "no_anchor",
        "one_wall",
        "single_line",
        "window",
        "crossing",
        "two_doors",
        "small",
    ],
)
def test_window_recovery_skips_ambiguous_symbols(window_plan, case):
    pixels, mask = window_plan
    if case == "no_anchor":
        mask.fill(0)
    elif case == "one_wall":
        pixels[90:98, 53:63] = 255
    elif case == "single_line":
        pixels[90:92, 22:50] = 255
    elif case == "window":
        mask[90:98, 50:62] = 2
    elif case == "crossing":
        mask[90:98, 22:60] = 3
    elif case == "two_doors":
        mask[90:98, 22:34] = 3
        mask[90:98, 36:50] = 3
    elif case == "small":
        mask[90:98, 22:30] = 3
    mask.flags.writeable = False
    tensor = image_tensor(Image.fromarray(pixels).convert("RGB"), 128, 128)
    assert np.array_equal(recover_windows(mask, tensor), mask)


@pytest.mark.parametrize("second_anchor", [False, True])
def test_recovered_window_cannot_itself_justify_replacing_door(
    window_plan, second_anchor
):
    pixels, mask = window_plan
    if not second_anchor:
        mask[50:58] = 0
    mask[90:98, 23:49] = 3
    mask.flags.writeable = False
    tensor = image_tensor(Image.fromarray(pixels).convert("RGB"), 128, 128)
    expected = mask.copy()
    expected[50:58, 22:50] = 2
    if second_anchor:
        expected[90:98, 22:50] = 2
    assert np.array_equal(recover_windows(mask, tensor), expected)


def test_check_windows_fails_on_single_false_positive(
    window_plan, tmp_path, monkeypatch, capsys
):
    pixels, mask = window_plan
    image = tmp_path / "plan.png"
    Image.fromarray(pixels).save(image)
    with tarfile.open(tmp_path / "images_test.tar", "w") as archive:
        archive.add(image, arcname="images/plan.png")
    labels = [{"type": "window", "center": [36, y]} for y in (14, 54)]
    row = {
        "id": "plan",
        "image": "images/plan.png",
        "frame": 128,
        "gt": {"walls": [{"openings": labels}]},
    }
    (tmp_path / "test.jsonl").write_text((json.dumps(row) + "\n") * 2)
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(shape=[1, 3, 128, 128])]
    session.get_outputs.return_value = [Mock(), SimpleNamespace(name=REFERENCE_OUTPUT)]
    monkeypatch.setattr(check_windows, "cpu_session", Mock(return_value=session))
    predict_once = Mock(return_value=mask)
    monkeypatch.setattr(check_windows, "predict_tensor", predict_once)
    monkeypatch.setattr(
        sys, "argv", ["check_windows", "model.onnx", str(tmp_path), "--count", "2"]
    )
    with pytest.raises(SystemExit, match="1"):
        check_windows.main()
    report = json.loads(capsys.readouterr().out)
    assert report["regressions"] == ["plan"]
    assert report["before"]["window"]["false_positives"] == 0
    assert report["after"]["window"]["false_positives"] == 1
    assert report["images"] == predict_once.call_count == 1


def test_refined_worker_reverses_the_mirror_before_combining_views():
    runtime = Mock()
    session = runtime.InferenceSession.return_value
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(type="tensor(float)", shape=[1, 3, 128, 128], name="image")
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="logits"),
        SimpleNamespace(name=REFERENCE_OUTPUT),
    ]
    raw = np.zeros((1, 4, 128, 128), dtype=np.float32)
    raw[:, 3, 20:24, 16:28] = 10
    raw[:, 3, 20:24, 22] = 0
    mirrored = np.zeros_like(raw)
    mirrored[:, 3, 20:24, 100:112] = 12
    forward_logits = raw.copy()
    forward_logits[:, 3, 20:24, 16:28] = 3
    session.run.side_effect = [[forward_logits, raw], [mirrored]]
    image = Image.new("RGB", (128, 128), "white")
    image.putpixel((0, 0), (0, 0, 0))
    result = predict(runtime, "LayoutLens.onnx", image)
    assert (result[20:24, 16:28] == 3).all()
    assert not result[:, 100:112].any()
    forward, flipped = session.run.call_args_list
    assert np.array_equal(
        forward.args[1]["image"][:, :, :, ::-1], flipped.args[1]["image"]
    )


def test_worker_explains_missing_files(tmp_path, monkeypatch, capsys):
    model = tmp_path / "absent.onnx"
    monkeypatch.setattr(
        sys, "argv", ["worker", str(model), str(tmp_path / "plan.png"), "mask.png"]
    )
    with pytest.raises(SystemExit, match="2"):
        run_worker()
    assert f"Model not found: {model}" in capsys.readouterr().err
    model.touch()
    with pytest.raises(SystemExit, match="2"):
        run_worker()
    assert (
        f"Floor plan image not found: {tmp_path / 'plan.png'}"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("device_args", [[], ["--device", "auto"], ["--device", "cpu"]])
def test_worker_only_uses_cpu_with_legacy_options(
    device_args, tmp_path, monkeypatch, capsys
):
    source, output = tmp_path / "source.png", tmp_path / "mask.png"
    model = tmp_path / "model.onnx"
    model.touch()
    Image.new("RGB", (128, 128), "white").save(source)
    runtime = Mock()
    session = runtime.InferenceSession.return_value
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(type="tensor(float)", shape=[1, 3, 128, 128], name="image")
    ]
    logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    logits[:, 1] = 10
    session.run.return_value = [logits]
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setattr(
        sys, "argv", ["worker", str(model), str(source), str(output), *device_args]
    )

    run_worker()

    runtime.InferenceSession.assert_called_once_with(
        str(model),
        sess_options=runtime.SessionOptions.return_value,
        providers=["CPUExecutionProvider"],
    )
    assert json.loads(capsys.readouterr().out)["provider"] == "CPUExecutionProvider"
    with Image.open(output) as mask:
        assert mask.mode == "P" and np.all(np.asarray(mask) == 1)
