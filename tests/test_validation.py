import json
from pathlib import Path

from exporter import models, validation
from PIL import Image
import numpy as np


def _write(p: Path, content: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _fake_weights(tmp_path, name="ckpt.pth") -> Path:
    return _write(tmp_path / "mmdeploy-convert" / "pth" / name, "weights")


def test_count_val_images(tmp_path):
    assert validation.count_val_images(tmp_path) == 0
    val_dir = tmp_path / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(val_dir / f"{i}.jpg")
    assert validation.count_val_images(tmp_path) == 3


def test_weights_sha256_stable(tmp_path):
    path = _write(tmp_path / "w.pth", "abc")
    assert validation.weights_sha256(path) == validation.weights_sha256(path)
    assert len(validation.weights_sha256(path)) == 64


def test_baseline_cache_path_and_flow(tmp_path, monkeypatch):
    identity = models.RTMDET_BY_SIZE["nano"]
    weights = _fake_weights(tmp_path, identity.weights)
    monkeypatch.setattr(models, "PTH_DIR", tmp_path / "mmdeploy-convert" / "pth")
    cache_root = tmp_path / "model_cache"
    exports_root = tmp_path / "exports"

    calls = []

    def fake_run_worker(script, args, **kwargs):
        calls.append((script, args))
        out = Path(args[args.index("--out") + 1].replace("/repo", str(tmp_path)))
        _write(out, json.dumps({"ap": 0.5, "ar": 0.6, "metrics_detail": {"box_ap": 0.5, "box_ar": 0.6}}))

    monkeypatch.setattr(validation, "run_worker", fake_run_worker)
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha-1")
    monkeypatch.setattr(models, "MODEL_CACHE", cache_root)

    baseline = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, exports_root=exports_root
    )
    assert baseline["ap"] == 0.5
    assert baseline["from_cache"] is False
    assert baseline["weights_sha256"] == "sha-1"
    assert len(calls) == 1

    # cached on second call (same fingerprint)
    baseline2 = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, exports_root=exports_root
    )
    assert baseline2["from_cache"] is True
    assert len(calls) == 1

    # fingerprint change re-runs
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha-2")
    baseline3 = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, exports_root=exports_root
    )
    assert baseline3["from_cache"] is False
    assert len(calls) == 2


def test_baseline_uses_baseline_cfg_and_pose_flag(tmp_path, monkeypatch):
    identity = models.RTMW_BY_SIZE["m"]
    monkeypatch.setattr(models, "PTH_DIR", tmp_path / "pth")
    monkeypatch.setattr(models, "MODEL_CFG_DIR", tmp_path / "model_cfgs")
    monkeypatch.setattr(models, "MODEL_CACHE", tmp_path / "cache")
    _write(tmp_path / "pth" / identity.weights, "w")
    _write(tmp_path / "model_cfgs" / identity.model_cfg, "# cfg")
    captured = {}

    def fake_run_worker(script, args, **kwargs):
        captured["script"] = script
        captured["args"] = args
        out = Path(args[args.index("--out") + 1].replace("/repo", str(tmp_path)))
        _write(out, json.dumps({"ap": 0.7, "ar": 0.8, "metrics_detail": {"pose_ap": 0.7, "pose_ar": 0.8}}))

    monkeypatch.setattr(validation, "run_worker", fake_run_worker)
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha")
    baseline = validation.get_or_create_source_baseline(
        identity, 1, coco_cache=tmp_path, exports_root=tmp_path / "exports"
    )
    assert baseline["ap"] == 0.7
    assert captured["script"] == "eval_pth.py"
    assert "--pose" in captured["args"]
    assert "--model-cfg" in captured["args"]


def test_validate_onnx_fills_drop_last_stats(tmp_path, monkeypatch):
    identity = models.RTMDET_BY_SIZE["tiny"]
    monkeypatch.setattr(validation, "run_worker", lambda *a, **k: None)
    monkeypatch.setattr(validation, "count_val_images", lambda cache: 10)
    metrics_path = validation._metrics_out(tmp_path, f"{identity.model_id}_fp32_b4_metrics.json")
    _write(metrics_path, json.dumps({"ap": 0.4, "ar": 0.5, "metrics_detail": {"box_ap": 0.4, "box_ar": 0.5}}))
    artifact = tmp_path / "rtmdet-tiny_b4_fp32.onnx"
    artifact.write_bytes(b"onnx")
    result = validation.validate_onnx_artifact(
        identity, 4, "fp32", artifact, coco_cache=tmp_path, exports_root=tmp_path
    )
    assert result["evaluated_image_count"] == 8
    assert result["dropped_image_count"] == 2
    assert result["batching_policy"] == "drop_last"
    assert result["static_batch_size"] == 4
