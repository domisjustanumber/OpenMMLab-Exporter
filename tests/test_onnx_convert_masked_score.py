"""Tests for onnx_convert.masked_score (decision 0060)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper

from onnx_convert import fp16, masked_score
from onnx_convert.batch import specialize_batch
from tests._graphs import make_masked_score_test_model


def _run(path: Path, batch: int = 2) -> list[np.ndarray]:
    ort.preload_dlls()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).normal(size=(batch, 3, 4, 4)).astype(np.float32)
    return session.run(None, {"input": x})


def test_version_and_node_name_are_exposed() -> None:
    assert masked_score.MASKED_SCORE_VERSION == "mscore1"
    assert masked_score.CONCAT_NODE == "/masked_score/Concat"


@pytest.mark.parametrize("opset", [11, 17])
def test_masked_rows_score_zero_and_keep_their_boxes(tmp_path: Path, opset: int) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx", opset=opset)
    dst = tmp_path / "fixed.onnx"
    # /TopK also has unused values, but its indices reach dets only through /TopK_1
    assert masked_score.fix_masked_score(src, dst) == "/TopK_1"

    old_dets, old_keypoints = _run(src)
    new_dets, new_keypoints = _run(dst)
    np.testing.assert_array_equal(new_dets[..., :4], old_dets[..., :4])
    np.testing.assert_array_equal(new_keypoints, old_keypoints)
    # half of the rows are masked: the old graph gives them their real score, the new graph 0
    assert (old_dets[..., 4] > 0).all()
    np.testing.assert_array_equal(new_dets[..., 8:, 4], 0.0)
    assert (new_dets[..., :8, 4] > 0).all()
    np.testing.assert_array_equal(new_dets[..., :8, 4], old_dets[..., :8, 4])


def test_graph_keeps_every_node_and_adds_three(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    dst = tmp_path / "fixed.onnx"
    masked_score.fix_masked_score(src, dst)
    old, new = onnx.load(str(src)), onnx.load(str(dst))
    added = [node for node in new.graph.node if node.name.startswith("/masked_score/")]
    assert [node.op_type for node in added] == ["Slice", "Unsqueeze", "Concat"]
    assert len(new.graph.node) == len(old.graph.node) + 3
    assert [output.name for output in new.graph.output] == ["dets", "keypoints"]
    producers = {output: node for node in new.graph.node for output in node.output}
    assert producers["dets"].name == masked_score.CONCAT_NODE
    assert producers["dets__rows"].op_type == "GatherElements"
    keypoint_reader = next(node for node in new.graph.node if node.output[0] == "kpt_x")
    assert keypoint_reader.input[0] == "dets__rows"


def test_the_step_adds_no_batch_dependence(tmp_path: Path) -> None:
    # The mask of the test graph is the same for each batch item and there is no pad row, so the
    # unfixed graph also passes. The batch defect of the real graph is in decision 0060
    # (scripts/rtmo_masked_score_check.py on COCO val2017).
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    dst = tmp_path / "fixed.onnx"
    masked_score.fix_masked_score(src, dst)
    b1, b2 = tmp_path / "b1.onnx", tmp_path / "b2.onnx"
    specialize_batch(dst, b1, 1)
    specialize_batch(dst, b2, 2)
    dets2, keypoints2 = _run(b2, batch=2)
    ort.preload_dlls()
    session = ort.InferenceSession(str(b1), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).normal(size=(2, 3, 4, 4)).astype(np.float32)
    for item in range(2):
        dets1, keypoints1 = session.run(None, {"input": x[item:item + 1]})
        np.testing.assert_array_equal(dets1[0], dets2[item])
        np.testing.assert_array_equal(keypoints1[0], keypoints2[item])


def test_fp16_keeps_the_concat_node_and_float32_outputs(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    fixed = tmp_path / "fixed.onnx"
    masked_score.fix_masked_score(src, fixed)
    half, _ = fp16.export_fp16_with_record(fixed, tmp_path / "half.onnx", output_names=["dets", "keypoints"])
    model = onnx.load(str(half))
    assert any(node.name == masked_score.CONCAT_NODE and node.op_type == "Concat" for node in model.graph.node)
    assert {output.type.tensor_type.elem_type for output in model.graph.output} == {onnx.TensorProto.FLOAT}
    new_dets, _ = _run(half)
    np.testing.assert_array_equal(new_dets[..., 8:, 4], 0.0)


def test_rejects_a_row_topk_on_rank_3_data(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    model = onnx.load(str(src))
    graph = model.graph
    graph.initializer.append(helper.make_tensor("c_last", onnx.TensorProto.INT64, [1], [2]))
    topk = next(node for node in graph.node if node.name == "/TopK_1")
    topk.input[0] = "masked_scores3"
    graph.node.insert(list(graph.node).index(topk),
                      helper.make_node("Unsqueeze", ["masked_scores", "c_last"], ["masked_scores3"]))
    onnx.save(model, str(src))
    with pytest.raises(masked_score.MaskedScoreError, match="rank-3 data"):
        masked_score.fix_masked_score(src, tmp_path / "fixed.onnx")


def test_rejects_a_graph_without_the_dets_output(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    with pytest.raises(masked_score.MaskedScoreError, match="not a graph output"):
        masked_score.fix_masked_score(src, tmp_path / "fixed.onnx", dets="boxes")


def test_rejects_a_topk_whose_values_are_used(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    model = onnx.load(str(src))
    model.graph.output.append(helper.make_tensor_value_info("topk_values", onnx.TensorProto.FLOAT, None))
    model.graph.output.append(helper.make_tensor_value_info("pre_values", onnx.TensorProto.FLOAT, None))
    onnx.save(model, str(src))
    with pytest.raises(masked_score.MaskedScoreError, match="expected one TopK"):
        masked_score.fix_masked_score(src, tmp_path / "fixed.onnx")


def test_rejects_a_smallest_topk(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    model = onnx.load(str(src))
    topk = next(node for node in model.graph.node if node.name == "/TopK_1")
    topk.attribute.append(helper.make_attribute("largest", 0))
    onnx.save(model, str(src))
    with pytest.raises(masked_score.MaskedScoreError, match="unexpected attributes"):
        masked_score.fix_masked_score(src, tmp_path / "fixed.onnx")


def test_rejects_a_second_application(tmp_path: Path) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    fixed = tmp_path / "fixed.onnx"
    masked_score.fix_masked_score(src, fixed)
    # the new Unsqueeze uses the TopK values, so no row TopK is left
    with pytest.raises(masked_score.MaskedScoreError, match="expected one TopK"):
        masked_score.fix_masked_score(fixed, tmp_path / "twice.onnx")
    assert not (tmp_path / "twice.onnx").exists()


@pytest.mark.parametrize("name", ["dets__rows", "/masked_score/start"])
def test_rejects_a_graph_that_already_has_the_names(tmp_path: Path, name: str) -> None:
    src = make_masked_score_test_model(tmp_path / "src.onnx")
    model = onnx.load(str(src))
    model.graph.initializer.append(helper.make_tensor(name, onnx.TensorProto.INT64, [1], [0]))
    onnx.save(model, str(src))
    with pytest.raises(masked_score.MaskedScoreError, match="already has the names"):
        masked_score.fix_masked_score(src, tmp_path / "fixed.onnx")
