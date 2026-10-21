import numpy as np
import pytest
import yaml

from exporter import benchmark, export_onnx, nms_cut
from tests._graphs import make_detector_test_model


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


def _person_artifact(tmp_path, batch):
    """NMS-free single-class detector (8x8 input, 64 rows) and its family sidecar."""
    raw = make_detector_test_model(tmp_path / "raw.onnx", classes=1)
    dense = tmp_path / "dense.onnx"
    nms_cut.cut_nms(raw, dense)
    artifact = export_onnx.specialize_batch(dense, tmp_path / f"m_b{batch}.onnx", batch)
    contract = {
        "input": {
            "name": "input", "color_format": "bgr", "normalization": "imagenet_bgr",
            "resize": {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
                       "pad_value": 114, "interpolation": "linear"},
        },
        "outputs": [
            {"name": "boxes", "shape": [-1, -1, 4], "semantic": "boxes"},
            {"name": "scores", "shape": [-1, -1], "semantic": "scores"},
        ],
        "decode": {
            "selection": "nms", "boxes_output": "boxes", "scores_output": "scores",
            "is_person_only": True, "confidence_threshold_default": 0.7, "clamp_boxes": True,
            "nms": {"iou_threshold": 0.6, "score_threshold": 0.05, "class_agnostic": False,
                    "post_nms_top_k": 100},
        },
        "sizes": {"t": {"input": {"shape": [-1, 3, 8, 8], "resize": {"target_size": [8, 8]}}}},
    }
    sidecar = tmp_path / "family.yaml"
    sidecar.write_text(yaml.safe_dump(contract), encoding="utf-8")
    return artifact, sidecar


def test_benchmark_is_end_to_end_with_nms_at_the_sidecar_default(tmp_path):
    artifact, sidecar = _person_artifact(tmp_path, 4)
    result = benchmark.benchmark_onnx(
        artifact, 4, sidecar_path=sidecar, size_key="t", coco_cache=None,
        image_count=10, warmup_batches=1, seed=1,
    )
    assert result["device"] == "cpu"
    breakdown = result["speed_breakdown_ms"]
    assert set(breakdown) == {"preprocess", "inference", "postprocess"}
    assert breakdown["postprocess"] > 0  # the NMS decode is timed
    # FPS covers the three Ultralytics stages; the letterbox is reported but excluded
    assert result["speed_ms_per_image"] == pytest.approx(sum(breakdown.values()), abs=0.01)
    assert result["fps"] == pytest.approx(1000 / result["speed_ms_per_image"], rel=0.01)
    assert result["letterbox_ms_per_image"] >= 0
    # runtime default: max(nms.score_threshold 0.05, confidence_threshold_default 0.7)
    assert result["nms_score_threshold"] == 0.7
    assert "NonMaxSuppression" in result["postprocess_scope"]
    assert result["full_image_count"] == 10
    assert result["evaluated_image_count"] == 8
    assert result["dropped_image_count"] == 2


def test_benchmark_with_coco_cache_subset(tmp_path):
    import cv2

    val_dir = tmp_path / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(val_dir / f"{i:012d}.jpg"), np.full((6, 9, 3), 40 * i, np.uint8))
    artifact, sidecar = _person_artifact(tmp_path, 1)
    result = benchmark.benchmark_onnx(
        artifact, 1, sidecar_path=sidecar, size_key="t", coco_cache=tmp_path,
        image_count=2, warmup_batches=0,
    )
    assert result["full_image_count"] == 2
    assert result["evaluated_image_count"] == 2
    assert result["detections_per_image"] is not None
