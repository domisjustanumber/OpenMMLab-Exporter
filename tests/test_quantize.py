import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper
from PIL import Image

from exporter import models, quantize
from exporter.export_onnx import make_dynamic_test_model, specialize_batch


def _tiny_fp32(path: Path) -> Path:
    return make_dynamic_test_model(path)


def _tiny_fp32_with_cast(path: Path) -> Path:
    """fp32 graph with a pre-existing int64 -> float Cast (mmdeploy-style)."""
    input_info = helper.make_tensor_value_info(
        "x", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    output_info = helper.make_tensor_value_info(
        "y", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    idx = helper.make_tensor("idx", onnx.TensorProto.INT64, [], [2])
    cast = helper.make_node(
        "Cast", ["idx"], ["idx_f"], to=onnx.TensorProto.FLOAT, name="idx_cast"
    )
    mul = helper.make_node("Mul", ["x", "idx_f"], ["y"], name="mul")
    graph = helper.make_graph([cast, mul], "with_cast", [input_info], [output_info], [idx])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def _make_coco_cache(root: Path, count: int) -> Path:
    val_dir = root / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for i in range(count):
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(val_dir / f"{i:012d}.jpg")
    return root


def _write_instances_annotations(root: Path, person_ids: list[int]) -> None:
    import json

    ann_dir = root / "coco" / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}],
        "annotations": [{"image_id": i, "category_id": 1} for i in person_ids]
        + [{"image_id": 999999, "category_id": 2}],
    }
    (ann_dir / "instances_val2017.json").write_text(json.dumps(doc), encoding="utf-8")


def test_export_fp16_keeps_fp32_io(tmp_path):
    src = _tiny_fp32(tmp_path / "fp32.onnx")
    out = tmp_path / "fp16.onnx"
    quantize.export_fp16(src, out)
    model = onnx.load(str(out))
    assert model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    weight = {i.name: i for i in model.graph.initializer}["w"]
    assert weight.data_type == onnx.TensorProto.FLOAT16
    onnx.checker.check_model(str(out))

    # nodes are topologically ordered: every node input is produced earlier
    producers = {}
    for index, node in enumerate(model.graph.node):
        for output in node.output:
            producers[output] = index
    initializers = {i.name for i in model.graph.initializer}
    graph_inputs = {v.name for v in model.graph.input}
    for index, node in enumerate(model.graph.node):
        for name in node.input:
            if name in initializers or name in graph_inputs:
                continue
            if name in producers:
                assert producers[name] < index

    # fp16 model runs and stays close to fp32
    x = np.random.default_rng(0).normal(size=(1, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(ref, got, atol=1e-2)


def test_export_fp16_repairs_existing_cast_attribute(tmp_path):
    """Regression: converter rewrites Cast output value_info to fp16 in place.

    The Cast's ``to`` attribute must follow, otherwise ONNX Runtime refuses to
    load the model with a type mismatch on the Cast output.
    """
    src = _tiny_fp32_with_cast(tmp_path / "fp32.onnx")
    out = tmp_path / "fp16.onnx"
    quantize.export_fp16(src, out)

    model = onnx.load(str(out))
    original_cast = next(n for n in model.graph.node if n.name == "idx_cast")
    assert next(a.i for a in original_cast.attribute if a.name == "to") == (
        onnx.TensorProto.FLOAT16
    )
    onnx.checker.check_model(model, full_check=True)
    ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    x = np.random.default_rng(0).normal(size=(2, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(ref, got, atol=1e-2)


def test_export_fp16_summarizes_clamp_warnings(tmp_path, capsys):
    """Tiny weights are clamped to fp16 range; report once instead of per value."""
    input_info = helper.make_tensor_value_info(
        "x", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    output_info = helper.make_tensor_value_info(
        "y", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    tiny = helper.make_tensor("tiny", onnx.TensorProto.FLOAT, [], [1e-11])
    mul = helper.make_node("Mul", ["x", "tiny"], ["y"], name="mul")
    graph = helper.make_graph([mul], "tiny_weight", [input_info], [output_info], [tiny])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    src = tmp_path / "fp32.onnx"
    onnx.save(model, str(src))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quantize.export_fp16(src, tmp_path / "fp16.onnx")

    assert "clamped 1 constant value" in capsys.readouterr().out
    assert not [w for w in caught if "will be truncated" in str(w.message)]


def test_calib_image_paths_deterministic_subset(tmp_path):
    cache = _make_coco_cache(tmp_path / "cache", 7)
    subset = quantize.calib_image_paths(cache, 3)
    assert len(subset) == 3
    assert subset == quantize.calib_image_paths(cache, 3)
    assert all(p.is_file() for p in quantize.calib_image_paths(cache, 100))
    with pytest.raises(FileNotFoundError):
        quantize.calib_image_paths(tmp_path / "missing", 5)


def test_coco_calib_reader_batches():
    stacked = np.zeros((5, 3, 8, 8), dtype=np.float32)
    reader = quantize.CocoCalibDataReader(stacked, "input", batch_size=2)
    batches = []
    while (batch := reader.get_next()) is not None:
        batches.append(batch["input"])
    assert len(batches) == 2  # only complete batches
    assert all(batch.shape[0] == 2 for batch in batches)
    with pytest.raises(ValueError):
        quantize.CocoCalibDataReader(stacked[:1], "input", batch_size=2)


def test_export_int8_produces_runnable_qdq_model(tmp_path):
    from types import SimpleNamespace

    src = _tiny_fp32(tmp_path / "fp32.onnx")
    cache = _make_coco_cache(tmp_path / "cache", 3)
    # 8x8 identity so calibration inputs match the tiny model's input shape
    identity = SimpleNamespace(input_height=8, input_width=8)
    out = tmp_path / "int8.onnx"
    quantize.export_int8(src, out, identity=identity, coco_cache=cache, calib_image_count=3)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(1, 3, 8, 8)).astype(np.float32)
    result = session.run(None, {"x": x})[0]
    assert np.isfinite(result).all()


def test_export_int8_calibrates_at_static_batch(tmp_path):
    from types import SimpleNamespace

    src = _tiny_fp32(tmp_path / "fp32.onnx")
    batched = specialize_batch(src, tmp_path / "fp32_b2.onnx", 2)
    cache = _make_coco_cache(tmp_path / "cache", 4)
    identity = SimpleNamespace(input_height=8, input_width=8)
    out = tmp_path / "int8.onnx"
    quantize.export_int8(
        batched, out, identity=identity, coco_cache=cache, calib_image_count=4
    )
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(2, 3, 8, 8)).astype(np.float32)
    result = session.run(None, {"x": x})[0]
    assert result.shape[0] == 2


def test_person_image_ids_reads_annotations(tmp_path):
    cache = _make_coco_cache(tmp_path / "cache", 4)
    _write_instances_annotations(cache, person_ids=[2, 0, 2])
    assert quantize.person_image_ids(cache) == {0, 2}
    with pytest.raises(FileNotFoundError):
        quantize.person_image_ids(tmp_path / "no_annotations")


def test_calib_image_paths_person_only_filters(tmp_path):
    cache = _make_coco_cache(tmp_path / "cache", 6)
    _write_instances_annotations(cache, person_ids=[1, 3, 5])
    subset = quantize.calib_image_paths(cache, 100, person_only=True)
    assert [p.name for p in subset] == [
        "000000000001.jpg",
        "000000000003.jpg",
        "000000000005.jpg",
    ]
    # the stride is applied after filtering
    strided = quantize.calib_image_paths(cache, 2, person_only=True)
    assert [p.name for p in strided] == ["000000000001.jpg", "000000000005.jpg"]


def test_calib_person_only_requires_annotations(tmp_path):
    cache = _make_coco_cache(tmp_path / "cache", 3)
    with pytest.raises(FileNotFoundError):
        quantize.calib_image_paths(cache, 2, person_only=True)
