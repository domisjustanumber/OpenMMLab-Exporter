from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper

from exporter import benchmark
from exporter.export_onnx import make_dynamic_test_model


def test_compute_drop_last_stats():
    stats = benchmark.compute_drop_last_stats(5000, 2)
    assert stats == {
        "batching_policy": "drop_last",
        "static_batch_size": 2,
        "full_image_count": 5000,
        "evaluated_image_count": 5000,
        "dropped_image_count": 0,
        "dropped_percent": 0.0,
    }
    stats = benchmark.compute_drop_last_stats(10, 4)
    assert stats["evaluated_image_count"] == 8
    assert stats["dropped_image_count"] == 2
    assert stats["dropped_percent"] == 20.0
    assert benchmark.compute_drop_last_stats(0, 4)["dropped_percent"] == 0.0
    with pytest.raises(ValueError):
        benchmark.compute_drop_last_stats(5, 0)


def _tiny_model(path: Path, batch: int) -> Path:
    input_info = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [batch, 3, 8, 8])
    output_info = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [batch, 3, 8, 8])
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph([node], "tiny", [input_info], [output_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def test_benchmark_synthetic_images(tmp_path):
    artifact = _tiny_model(tmp_path / "m.onnx", 4)
    result = benchmark.benchmark_onnx(
        artifact, 4, input_h=8, input_w=8, coco_cache=None, image_count=10, warmup_batches=1, seed=1
    )
    assert result["device"] == "cpu"
    assert result["fps"] and result["fps"] > 0
    assert result["full_image_count"] == 10
    assert result["evaluated_image_count"] == 8
    assert result["dropped_image_count"] == 2


def test_benchmark_with_coco_cache_subset(tmp_path):
    from PIL import Image

    val_dir = tmp_path / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(val_dir / f"{i:012d}.jpg")
    artifact = _tiny_model(tmp_path / "m.onnx", 1)
    result = benchmark.benchmark_onnx(
        artifact, 1, input_h=8, input_w=8, coco_cache=tmp_path, image_count=2, warmup_batches=0
    )
    assert result["full_image_count"] == 2
    assert result["evaluated_image_count"] == 2
