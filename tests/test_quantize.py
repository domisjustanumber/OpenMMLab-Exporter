from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper
from PIL import Image

from exporter import models, quantize
from exporter.export_onnx import make_dynamic_test_model


def _tiny_fp32(path: Path) -> Path:
    return make_dynamic_test_model(path)


def _make_coco_cache(root: Path, count: int) -> Path:
    val_dir = root / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for i in range(count):
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(val_dir / f"{i:012d}.jpg")
    return root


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
    seen = 0
    while reader.get_next() is not None:
        seen += 1
    assert seen == 3  # ceil(5 / 2)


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
