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
    COREML,
    CPU,
    CUDA,
    DeviceError,
    Predictor,
    image_tensor,
    opening_components,
    predict,
    recover_windows,
    refined_mask,
)
from layoutlens.inference import main as run_worker


def model_session(provider=CPU):
    session = Mock()
    session.get_providers.return_value = [CPU] if provider == CPU else [provider, CPU]
    session.get_inputs.return_value = [
        SimpleNamespace(type="tensor(float)", shape=[1, 3, 128, 128], name="image")
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="logits"),
    ]
    return session


@pytest.fixture
def runtime():
    ort = Mock()
    ort.get_available_providers.return_value = [CPU]
    ort.InferenceSession.return_value = model_session()
    return ort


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


def test_components_include_small_openings_beyond_the_first_forty():
    reference = np.zeros((128, 128), dtype=np.uint8)
    for index in range(40):
        row, col = divmod(index, 8)
        top, left = row * 12, col * 14
        reference[top : top + 4, left : left + 10] = 2 + index % 2
    reference[90:93, 10:19] = 3
    reference[100:103, 20:29] = 2
    assert len(opening_components(reference)) == 42


def test_blend_weights_apply_before_confidence_threshold():
    original = np.zeros((4, 1, 4), dtype=np.float32)
    mirrored = np.zeros_like(original)
    # With three tied alternatives, 80% confidence requires a logit above ln(12).
    original[3, 0, :2] = [3.5, 3.6]
    mirrored[2, 0, 2:] = [8.2, 8.4]
    assert refined_mask(original, mirrored).tolist() == [[0, 3, 0, 2]]


@pytest.mark.parametrize("view", [0, 1])
def test_invalid_logits_rejected_in_either_view(runtime, view):
    session = runtime.InferenceSession.return_value
    views = [np.zeros((1, 4, 128, 128), dtype=np.float32) for _ in range(2)]
    views[view][0, 0, 0, 0] = np.nan
    session.run.side_effect = [[v] for v in views]
    with pytest.raises(ValueError, match="finite segmentation logits"):
        predict(runtime, "model.onnx", Image.new("RGB", (128, 128)))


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
@pytest.mark.parametrize("legacy", [False, True])
def test_window_recovery_is_optional(runtime, window_plan, vertical, legacy):
    pixels, mask = window_plan
    expected = mask.copy()
    expected[90:98, 22:50] = 2
    if vertical:
        pixels, mask, expected = pixels.T, mask.T, expected.T
    image = Image.fromarray(pixels).convert("RGB")
    session = runtime.InferenceSession.return_value
    logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    logits[0, 2, mask == 2] = 10
    if legacy:
        session.get_outputs.return_value.append(
            SimpleNamespace(name="layoutsculpt_reference_logits")
        )
    session.run.side_effect = [[logits], [logits[:, :, :, ::-1]]] * 2
    predictor = Predictor(runtime, "LayoutLens.onnx")
    tensor = image_tensor(image, *predictor.size)
    assert np.array_equal(predictor.predict_tensor(tensor, recover=False), mask)
    assert np.array_equal(predictor.predict(image), expected)
    assert [call.args[0] for call in session.run.call_args_list] == [["logits"]] * 4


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
    predictor = Mock(size=(128, 128), session=model_session(), provider=CPU)
    predictor.predict_tensor.return_value = mask
    monkeypatch.setattr(check_windows, "Predictor", Mock(return_value=predictor))
    monkeypatch.setattr(
        sys, "argv", ["check_windows", "model.onnx", str(tmp_path), "--count", "2"]
    )
    with pytest.raises(SystemExit, match="1"):
        check_windows.main()
    report = json.loads(capsys.readouterr().out)
    assert report["regressions"] == ["plan"]
    assert report["before"]["window"]["false_positives"] == 0
    assert report["after"]["window"]["false_positives"] == 1
    assert report["images"] == predictor.predict_tensor.call_count == 1
    assert report["provider"] == CPU
    assert predictor.predict_tensor.call_args.kwargs == {"recover": False}


def test_refined_worker_reverses_the_mirror_before_combining_views(runtime):
    session = runtime.InferenceSession.return_value
    forward_logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    mirrored = np.zeros_like(forward_logits)
    mirrored[:, 3, 20:24, 100:112] = 4
    forward_logits[:, 3, 20:24, 16:28] = 3
    session.run.side_effect = [[forward_logits], [mirrored]]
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
    error = capsys.readouterr().err
    assert f"Model not found: {model}" in error
    assert "README.md" in error and "TRAINING.md" in error
    model.touch()
    with pytest.raises(SystemExit, match="2"):
        run_worker()
    assert (
        f"Floor plan image not found: {tmp_path / 'plan.png'}"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "device_args, available, expected",
    [
        ([], [CPU], CPU),
        ([], [COREML, CPU], COREML),
        (["--device", "auto"], [COREML, CUDA, CPU], CUDA),
        (["--device", "cpu"], [CUDA, CPU], CPU),
        (["--device", "cuda"], [CUDA, CPU], CUDA),
        (["--device", "coreml"], [CUDA, COREML, CPU], COREML),
    ],
)
def test_worker_selects_and_reports_provider(
    runtime, device_args, available, expected, tmp_path, monkeypatch, capsys
):
    source, output = tmp_path / "source.png", tmp_path / "mask.png"
    model = tmp_path / "model.onnx"
    model.touch()
    Image.new("RGB", (128, 128), "white").save(source)
    runtime.get_available_providers.return_value = available
    runtime.preload_dlls.side_effect = lambda: print("Loading CUDA")
    session = model_session(expected)
    runtime.InferenceSession.return_value = session
    logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    logits[:, 1] = 10
    session.run.return_value = [logits]
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setattr(
        sys, "argv", ["worker", str(model), str(source), str(output), *device_args]
    )

    run_worker()

    runtime.InferenceSession.assert_called_once()
    providers = runtime.InferenceSession.call_args.kwargs["providers"]
    if expected == COREML:
        assert providers == [
            (COREML, {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
            CPU,
        ]
    elif expected == CUDA:
        assert providers == [CUDA, CPU]
    else:
        assert providers == [CPU]
    assert runtime.preload_dlls.called == (expected == CUDA)
    session.disable_fallback.assert_called_once()
    assert json.loads(capsys.readouterr().out)["provider"] == expected
    with Image.open(output) as mask:
        assert mask.mode == "P" and np.all(np.asarray(mask) == 1)


@pytest.mark.parametrize("device", ["cuda", "coreml"])
def test_explicit_device_rejects_unavailable_and_silent_cpu_fallback(runtime, device):
    with pytest.raises(DeviceError, match="unavailable"):
        Predictor(runtime, "model.onnx", device)
    runtime.InferenceSession.assert_not_called()
    runtime.get_available_providers.return_value = [CUDA, COREML, CPU]
    with pytest.raises(DeviceError, match="Failed to activate"):
        Predictor(runtime, "model.onnx", device)


def test_auto_skips_unusable_providers(runtime):
    runtime.get_available_providers.return_value = [CUDA, COREML, CPU]
    runtime.InferenceSession.side_effect = [
        RuntimeError("missing driver"),
        model_session(COREML),
    ]
    with pytest.warns(RuntimeWarning, match="missing driver"):
        predictor = Predictor(runtime, "model.onnx")
    assert predictor.provider == COREML


def test_auto_retries_both_views_and_keeps_cpu_for_subsequent_plans(runtime):
    gpu, cpu = model_session(CUDA), model_session()
    runtime.get_available_providers.return_value = [CUDA, CPU]
    runtime.InferenceSession.side_effect = [gpu, cpu]
    logits = np.zeros((1, 4, 128, 128), dtype=np.float32)
    logits[:, 1] = 10
    gpu.run.side_effect = [[logits], RuntimeError("out of memory")]
    cpu.run.side_effect = [[logits]] * 4
    predictor = Predictor(runtime, "model.onnx")
    image = Image.new("RGB", (128, 128))
    with pytest.warns(RuntimeWarning, match="out of memory"):
        first = predictor.predict(image)
    assert predictor.provider == CPU
    assert np.array_equal(first, predictor.predict(image))
    assert cpu.run.call_count == 4
    assert runtime.InferenceSession.call_count == 2


def test_explicit_device_propagates_execution_failure(runtime):
    runtime.get_available_providers.return_value = [CUDA, CPU]
    gpu = model_session(CUDA)
    runtime.InferenceSession.return_value = gpu
    gpu.run.side_effect = RuntimeError("out of memory")
    with pytest.raises(DeviceError, match="out of memory"):
        predict(runtime, "model.onnx", Image.new("RGB", (128, 128)), device="cuda")
    runtime.InferenceSession.assert_called_once()
