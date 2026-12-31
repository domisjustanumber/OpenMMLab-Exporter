"""The gates of the parity run, on a made model with two points and on made detector rows. No test needs an ONNX file or an image."""

from types import SimpleNamespace

import numpy as np
import pytest

from openmmlab_exporter.parity import detector, run, topdown

BINS = 40  # the width and the height of the crop are 20 px, so a bin is 0.5 px


def _topdown(shift: float, matrix_error: int = 0, nan_in: str = ""):
    """The result of ``compare`` when the package keypoints are ``shift`` source pixels away from the upstream keypoints."""
    peaks, simcc = np.array([10, 30]), np.full((1, 2, BINS), 0.1, np.float32)
    simcc[0, [0, 1], peaks] = 0.9
    outputs = {"simcc_x": simcc, "simcc_y": simcc}
    points = np.repeat(peaks[:, None] / 2.0, 2, 1)
    found = SimpleNamespace(keypoints=(points + shift)[None], raw_scores=np.full((1, 2), 0.9))
    model = SimpleNamespace(run=lambda *_: (outputs, 0), detector=lambda *_: SimpleNamespace(detect=lambda *_: found, close=lambda: None))
    crop, tensor = np.zeros((20, 20, 3), np.uint8), np.zeros((3, 20, 20), np.float32)
    up = {"k/tensor": tensor, "k/raw_simcc_x": simcc[0], "k/raw_simcc_y": simcc[0], "k/final_keypoints": points.astype(np.float32),
          "k/final_scores": np.full(2, 0.9, np.float32), "k/crop_upstream": crop, "k/crop_package_matrix": crop + np.uint8(matrix_error)}
    if nan_in == "export":
        outputs = {**outputs, "simcc_x": np.where(np.arange(BINS) == 0, np.nan, simcc)}
    elif nan_in:
        up[nan_in] = np.where(up[nan_in] == up[nan_in].flat[-1], np.nan, up[nan_in])
    geometry = SimpleNamespace(values={"crop_w": 20, "crop_h": 20, "matrix": np.eye(2, 3)})
    state = topdown.State(["k"], [("f", [0, 0, 20, 20])], tensor[None], [geometry], up)
    return topdown.compare(model, "m", "fp32", state, {"f": crop}, np.random.default_rng(0))


@pytest.fixture(autouse=True)
def _small_sample(monkeypatch):
    monkeypatch.setattr(topdown, "SAMPLE", 8)


def test_a_keypoint_that_is_one_bin_away_passes() -> None:
    found = _topdown(0.5 + 1e-6)  # float rounding makes 1 bin a little larger than 1
    assert found.passed and found.report["median_outlier_fraction"] == 0
    assert found.arrays["k__peak_bin_simcc_x"].tolist() == [10, 30]


def test_a_wrong_unprojection_fails_although_the_raw_outputs_are_equal() -> None:
    found = _topdown(3.0)
    assert found.report["export_error_simcc"] == 0 and not found.passed


def test_a_crop_that_differs_fails() -> None:
    assert not _topdown(0.0, matrix_error=1).passed


def test_a_point_that_one_side_gives_is_an_outlier() -> None:
    given, missing = np.array([True, True, False]), np.array([True, False, False])
    assert topdown.outliers(np.array([0.0, np.nan, np.nan]), given, missing).tolist() == [False, True, False]


def _detector(rows, theirs=((0, 0, 10, 10),), their_scores=(0.9,), error=0.001, nan=False, shift=0.0, precision="fp32"):
    """The result of ``compare`` when the package gives ``rows`` of (box, score), and the export moves each score by ``error``.

    ``shift`` moves each raw box of the ONNX file, and the final boxes of the two sides agree with it.
    """
    decode = SimpleNamespace(min_score=0.7, nms=SimpleNamespace(score_threshold=0.01))
    raw = {"boxes": np.zeros((1, 4, 4), np.float32), "scores": np.full((1, 4), 0.5, np.float32)}
    exported = {"boxes": raw["boxes"] + np.float32(shift), "scores": np.full((1, 4), np.nan, np.float32) if nan else raw["scores"]}
    boxes, scores = np.array([r[0] for r in rows], float).reshape(-1, 4), np.array([r[1] for r in rows], float)
    model = SimpleNamespace(sidecar=SimpleNamespace(object=SimpleNamespace(decode=decode)), run=lambda *_: (raw, 0),
                            detector=lambda *_: SimpleNamespace(detect=lambda *_: [SimpleNamespace(boxes=boxes, scores=scores)], close=lambda: None))
    theirs, their_scores, tensor = np.array(theirs, np.float32), np.array(their_scores, np.float32), np.zeros((1, 3, 8, 8), np.float32)
    up = {"k/tensor": tensor[0], "k/raw_boxes": raw["boxes"][0], "k/raw_scores": raw["scores"][0], "k/final_boxes": theirs,
          "k/final_scores": their_scores, "k/final_labels": np.zeros(len(theirs), int),
          f"{precision}/k/final_boxes": theirs + np.float32(shift), f"{precision}/k/final_scores": their_scores + np.float32(error)}
    geometry = SimpleNamespace(values={"n_w": 8, "n_h": 8}, src_w=8, src_h=8)
    state = detector.State(["k"], tensor, [geometry], up, {precision: exported})
    return detector.compare(model, "m", precision, state, {"k": None}, np.random.default_rng(0))


def test_a_row_of_one_side_passes_only_when_its_score_is_near_a_threshold() -> None:
    same = ((0, 0, 10, 10), 0.9)
    assert _detector([same]).passed
    assert _detector([same, ((50, 50, 60, 60), 0.7005)]).passed
    assert not _detector([same, ((50, 50, 60, 60), 0.8)]).passed
    assert not _detector([]).passed
    # The upstream row near the threshold has no pair. It must not become the pair of the other box.
    near = ((0, 0, 10, 10), (50, 50, 60, 60)), (0.9, 0.7005)
    assert _detector([same], *near).passed


def test_a_wrong_export_fails_although_the_package_agrees_with_it() -> None:
    """The final limit is the export error, so only the raw limit finds an ONNX file with wrong boxes."""
    moved = [((3, 3, 13, 13), 0.9)]
    found = _detector(moved, shift=3.0)
    assert found.report["raw_export_error"]["boxes"] == 3 and all(i["passed"] for i in found.report["images"].values()) and not found.passed
    assert _detector(moved, shift=3.0, precision="fp16").passed  # checks.fp16 compares the fp16 file with the fp32 file


def test_a_moved_box_fails() -> None:
    assert not _detector([((0, 0, 10, 10.5), 0.9)]).passed


@pytest.mark.parametrize("place", ["export", "k/raw_simcc_x", "k/final_keypoints"])
def test_a_nan_fails_a_top_down_model(place: str) -> None:
    """One of two points: a median over the persons, or an argmax, must not hide it."""
    found = _topdown(0.0, nan_in=place)
    assert not found.report["finite"] and not found.passed


def test_a_nan_fails_a_detector() -> None:
    """max(0.0, nan) of Python is 0.0. An upstream box with a NaN is not the first row, and the package gives no such row."""
    same = ((0, 0, 10, 10), 0.9)
    assert not _detector([same], ((0, 0, 10, 10), (50, 50, 60, np.nan)), (0.9, 0.9)).passed
    assert not _detector([same], nan=True).passed


def test_only_a_passed_run_replaces_the_payload(tmp_path, monkeypatch) -> None:
    result = SimpleNamespace(arrays={"a": np.zeros(1)}, raw_limit={}, final_limit={}, passed=False, report={})
    side = SimpleNamespace(prepare=lambda *_: SimpleNamespace(keys=["k"], tensors=np.zeros((1, 1))), compare=lambda *_: result)
    model = SimpleNamespace(top_down=True, adapter=SimpleNamespace(SIZES=["m"], LIBRARY={"name": "l", "version": "1"}))
    for name, value in {"topdown": side, "HostModel": lambda *_: model, "head_of_clean_code": lambda: "a commit", "parity_frames": lambda _: ([], {}, [])}.items():
        monkeypatch.setattr(run, name, value)
    payload = tmp_path / "handover/model-f@openmmlab-exporter/parity"
    payload.mkdir(parents=True)
    (payload / "old.fp32.npz").write_bytes(b"good")
    arguments = ("f", tmp_path, tmp_path, tmp_path / "work", tmp_path / "handover")
    assert not run.main(*arguments) and [p.name for p in payload.iterdir()] == ["old.fp32.npz"]
    result.passed = True
    assert run.main(*arguments) and sorted(p.name for p in payload.iterdir()) == ["m.fp16.npz", "m.fp32.npz", "parity.yaml"]
