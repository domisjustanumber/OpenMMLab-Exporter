"""The limits of the fp16 checks, the recipe of the score maps, and the graph facts, on made values."""

import json
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from onnxconverter_common import float16

from openmmlab_exporter.checks import fp16, graph, score_map

NAN = [np.nan, np.nan]


def _boxes(*rows):
    return np.array(rows, float).reshape(-1, 4), np.full(len(rows), 0.8)


def test_keypoint_failures() -> None:
    full = np.array([[[0, 0], [0, 0], NAN, NAN, [5, 5]]], float)
    half = np.array([[[3, 4], [3, 4.1], NAN, [1, 1], NAN]], float)
    assert fp16.keypoint_failures(full, half, 5.0) == (3, 4)  # 5 px passes; one side only fails; two missing points are no position


def test_row_failures() -> None:
    one = _boxes([0, 0, 100, 100], [200, 0, 300, 100])
    assert fp16.row_failures(one, _boxes([200, 0, 300, 100], [0, 0, 100, 100]))[1:] == (0, 0)  # the largest IoU first, not the row order
    assert fp16.row_failures(one, _boxes([0, 0, 100, 100]))[1:] == (0, 1)
    assert fp16.row_failures(one, _boxes([0, 0, 100, 85], [200, 0, 300, 100]))[1:] == (1, 0)
    assert fp16.row_failures(_boxes([0, 0, 5, 5]), _boxes([0, 0, 5, 4]))[1:] == (0, 0)  # IoU 0.8, and no coordinate moves more than 1 px
    assert fp16.row_failures(_boxes([0, 0, 5, 5]), _boxes([5, 5, 9, 9]))[1:] == (0, 2)


def test_verdict() -> None:
    ok = {"detections": (1, 10), "keypoints": (0, 0)}
    assert fp16.verdict(9, {"row": 0.05}, ok)
    assert not fp16.verdict(9, {"row": 0.0501}, ok)
    assert not fp16.verdict(9, {"row": 0.0}, {"detections": (2, 19)})
    assert not fp16.verdict(9, {"row": float("nan")}, ok)
    assert not fp16.verdict(0, {}, {"detections": (0, 0)})


def test_an_input_is_lost_only_when_the_fp32_output_is_finite() -> None:
    half, full = np.zeros((4, 2)), np.zeros((4, 2))
    half[1, 0] = half[2, 1] = full[2, 0] = full[3, 0] = np.nan
    assert fp16.lost({"a": half}, lambda: {"a": full}) == (2, 1)
    assert fp16.lost({"a": np.zeros((4, 2))}, None) == (0, 0)  # a finite file needs no reference


def _graph(nodes, one=TensorProto.FLOAT):
    ends = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [3, 2]) for n in "xy"]
    made = helper.make_graph(nodes, "g", ends[:1], ends[1:], [helper.make_tensor("one", one, [1], [1.0])])
    return helper.make_model(made, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)


ADD, BIG, ROOT = (helper.make_node(op, i, [o], o) for op, i, o in (("Add", ["x", "one"], "a"), ("Mul", ["a", "a"], "b"), ("Sqrt", ["b"], "y")))


def _overflow(tmp_path, half, value=199.0) -> dict:
    files = {"fp32": tmp_path / "a_fp32.onnx", "fp16": tmp_path / "a_fp16.onnx"}
    onnx.save(_graph([ADD, BIG, ROOT]), files["fp32"]), onnx.save(half, files["fp16"])
    return fp16.overflow(SimpleNamespace(file=lambda size, precision: files[precision]), "m", np.full((4, 2), value, np.float32))


def test_a_large_value_fails_when_its_tensor_is_float16(tmp_path) -> None:
    found = _overflow(tmp_path, float16.convert_float_to_float16(_graph([ADD, BIG, ROOT]), keep_io_types=True))
    assert found["largest"] == 40000 and not found["passes"] and not found["no_twin"]


def test_a_nan_fails_the_overflow_check(tmp_path) -> None:
    found = _overflow(tmp_path, float16.convert_float_to_float16(_graph([ADD, BIG, ROOT]), keep_io_types=True), np.nan)
    assert np.isnan(found["largest"]) and not found["passes"]


def test_a_large_value_passes_when_its_tensor_stays_float32(tmp_path) -> None:
    down, up = helper.make_node("Cast", ["x"], ["x_cast"], to=TensorProto.FLOAT16), helper.make_node("Cast", ["a"], ["a_cast"], to=TensorProto.FLOAT)
    nodes = [down, helper.make_node("Add", ["x_cast", "one"], ["a"]), up, helper.make_node("Mul", ["a_cast", "a_cast"], ["b"]), ROOT]
    found = _overflow(tmp_path, _graph(nodes, TensorProto.FLOAT16))
    assert found["largest"] == 200 and found["passes"] and not found["no_twin"]


def test_the_fit_finds_the_pair_of_its_data() -> None:
    raw = np.repeat(np.linspace(0.1, 0.9, 9), 100_000)
    target = np.random.default_rng(0).random(raw.size) < score_map.probability(raw, (8.0, -4.0))
    a, b = score_map.fit(raw, target.astype(float))
    assert abs(a - 8) < 0.1 and abs(b + 4) < 0.1
    with pytest.raises((ArithmeticError, np.linalg.LinAlgError)), np.errstate(all="ignore"):
        score_map.fit(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0]))  # no maximum: the classes do not overlap


def test_a_group_gets_its_own_pair_only_when_it_needs_one() -> None:
    rng, groups = np.random.default_rng(0), {"body": slice(0, 3), "feet": slice(3, 4)}
    raw = rng.uniform(0.1, 0.9, (40_000, 4))
    truth = np.concatenate([score_map.probability(raw[:, :3], (8.0, -4.0)), score_map.probability(raw[:, 3:], (8.0, -2.0))], 1)
    full = score_map.Run(raw, np.ones(raw.shape, bool), rng.random(raw.shape) < truth)
    split = np.arange(len(raw)) % 2 == 0
    pairs, report = score_map.fit_size(full, split, groups)
    assert "feet" in pairs and report["feet"]["ece_own_pair"] < 0.02 < report["feet"]["ece_size_pair"]
    assert score_map.score_map_of(pairs)["groups"]["feet"] == dict(zip("ab", pairs["feet"], strict=True))
    one, _ = score_map.fit_size(full, split, {"body": slice(0, 4)})
    assert score_map.score_map_of(one).keys() == {"method", "a", "b"}


def test_step_9() -> None:
    groups = {"body": slice(0, 2), "feet": slice(2, 4)}
    pairs = score_map.published_pairs(SimpleNamespace(a=1.0, b=0.0, groups={"feet": SimpleNamespace(a=2.0, b=0.0)}))
    raw, every, split = np.full((50, 4), 0.5), np.ones((50, 4), bool), np.arange(50) % 2 == 0

    def step(half, in_set=every):
        return score_map.step_9(score_map.Run(raw, every, every), score_map.Run(half, in_set, every), split, pairs, groups)

    same = step(raw)
    assert same["p99"] == 0 and same["passes"] and same["points"] == 200
    # The slope is 0.235 a in raw for the size pair, and two times more for the group pair.
    near, far = step(raw + 0.03), step(raw + 0.06)
    assert 0.0071 < near["p99"] < 0.02 < far["p99"] and not far["passes"]
    # A point that is in the fit set of one file only does not count.
    gone = np.zeros(raw.shape, bool)
    gone[:, 0] = True
    assert step(np.where(gone, 9.0, raw), ~gone)["p99"] == 0
    # A point whose fp16 score is not finite is in no limit, so its count fails the file.
    nan = step(np.where(gone, np.nan, raw), ~gone)
    assert nan["lost"] == 50 and nan["p99"] == 0 and not nan["passes"] and same["lost"] == 0


def test_the_labelled_persons_and_their_groups() -> None:
    def person(number, points, **changes):
        return {"id": number, "image_id": 5 - number % 2, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0, "keypoints": points, **changes}

    halpe = score_map.SETS["rtmpose-halpe26"]
    body, neck, foot = ([v for i in range(136) for v in (1, 1, int(i == point))] for point in (0, 18, 20))
    found = score_map.persons([person(4, body), person(1, foot), person(2, neck), person(3, body, iscrowd=1), person(6, body, bbox=[0, 0, 1, 9]),
                               person(8, [0] * 408)], halpe)
    assert [(p.image_id, p.labelled) for p in found] == [(4, {"feet"}), (5, set()), (5, {"body"})]
    assert all(p.points.shape == (26, 3) for p in found)
    assert all(max(part.stop for part in s.groups.values()) <= len(s.sigmas) for s in score_map.SETS.values())


def test_the_graph_facts_that_differ(tmp_path) -> None:
    onnx.save(_graph([ADD, BIG, ROOT]), tmp_path / "a_fp32.onnx"), onnx.save(_graph([ADD, helper.make_node("Neg", ["a"], ["y"])]), tmp_path / "b_fp32.onnx")
    found = graph.compare(tmp_path / "a_fp32.onnx", tmp_path / "b_fp32.onnx")
    assert found["nodes"] == [3, 2] and found["op_count_changes"] == {"Mul": [1, 0], "Neg": [0, 1], "Sqrt": [1, 0]}
    assert found["differences"].keys() == {"op_types"} and json.dumps(found)
