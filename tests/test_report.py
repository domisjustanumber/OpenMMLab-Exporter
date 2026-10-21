import json
from pathlib import Path

from exporter import models, report


def _performance(ap=0.5, ar=0.6):
    return {
        "dataset": models.DATASET_NAME,
        "pytorch": {"ap": ap, "ar": ar, "fps": None, "speed_ms_per_image": None,
                     "from_cache": False, "cache_path": "/tmp/cache.json"},
        "converted": {"ap": ap - 0.01, "ar": ar - 0.01, "fps": 42.5, "speed_ms_per_image": 23.5,
                      "batching_policy": "drop_last", "static_batch_size": 2,
                      "full_image_count": 10, "evaluated_image_count": 10,
                      "dropped_image_count": 0, "dropped_percent": 0.0},
    }


def _payload(tmp_path, identity=None, precision="fp16", batch=2):
    identity = identity or models.RTMDET_PERSON_BY_SIZE["medium"]
    artifact = tmp_path / f"{identity.model_id}_b{batch}_{precision}.onnx"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"onnx-bytes")
    env = report.collect_host_environment()
    payload = report.build_report_payload(
        identity=identity, batch_size=batch, precision=precision, artifact_path=artifact,
        performance=_performance(), environment=env,
    )
    return payload


def test_human_filesize():
    assert report.human_filesize(None) is None
    assert report.human_filesize(512) == "512 B"
    assert report.human_filesize(1024) == "1.0 KB"
    assert report.human_filesize(50331648) == "48.0 MB"


def test_reports_complete_and_load(tmp_path):
    payload = _payload(tmp_path)
    json_path, html_path = report.write_report_files(payload)
    assert report.reports_complete(Path(payload["artifact"]["onnx_path"]))
    loaded = report.load_report(Path(payload["artifact"]["onnx_path"]))
    assert loaded["artifact"]["model_id"] == "rtmdet-person-medium_b2_fp16"

    html_path.unlink()
    assert not report.reports_complete(Path(payload["artifact"]["onnx_path"]))
    json_path.write_text("{not json")
    html_path.write_text("x")
    assert not report.reports_complete(Path(payload["artifact"]["onnx_path"]))
    json_path.write_text(json.dumps({"artifact": {"other": 1}}))
    assert not report.reports_complete(Path(payload["artifact"]["onnx_path"]))


def test_build_report_payload_schema(tmp_path):
    payload = _payload(tmp_path)
    artifact = payload["artifact"]
    assert artifact["model_id"] == "rtmdet-person-medium_b2_fp16"
    assert artifact["base_model_id"] == "rtmdet-person-medium"
    assert artifact["role"] == models.ROLE_OBJECT_DETECTOR
    assert artifact["precision"] == "fp16"
    assert artifact["batch_size"] == 2
    assert artifact["filesize_bytes"] == len(b"onnx-bytes")
    assert artifact["sha256"]
    assert payload["performance"]["dataset"] == models.DATASET_NAME
    assert payload["environment"]["project_version"]
    assert payload["environment"]["packages"]["onnx"]


def test_write_report_html(tmp_path):
    payload = _payload(tmp_path)
    _, html_path = report.write_report_files(payload)
    html = html_path.read_text(encoding="utf-8")
    assert "Export Report: Rtmdet Medium B2 FP16" in html or "Export Report:" in html
    assert "Performance" in html
    assert "Export Environment" in html
    assert "sortable" in html
    assert "drop_last" in html


def test_report_includes_notes(tmp_path):
    payload = _payload(tmp_path)
    assert {note["id"] for note in payload["notes"]} == {"nms", "fps_scope", "batch_size"}
    _, html_path = report.write_report_files(payload)
    html = html_path.read_text(encoding="utf-8")
    assert "Notes &amp; Caveats" in html
    assert "NMS is applied outside the ONNX graph" in html
    assert "Throughput depends on batch size" in html
    assert "FPS is end to end" in html


def test_environment_merge():
    host = report.collect_host_environment()
    host["gpu"] = None
    container = {"gpu": {"device": 0, "name": "RTX", "cuda_version": "11.8", "driver_version": "595"},
                 "packages": {"mmdet": "3.3.0", "onnx": "container-onnx"}}
    merged = report.merge_environment(host, container)
    assert merged["gpu"]["name"] == "RTX"
    assert merged["packages"]["mmdet"] == "3.3.0"
    assert merged["packages"]["onnx"] == "container-onnx"  # container wins
    assert report.merge_environment(host, None)["gpu"] is None


def test_overview_two_rows_per_payload(tmp_path):
    det = _payload(tmp_path / "a")
    pose_identity = models.RTMW_BY_SIZE["m"]
    pose = _payload(tmp_path / "b", identity=pose_identity, precision="fp32", batch=1)
    payload = report.build_overview_payload([det, pose])
    assert len(payload["rows"]) == 4
    formats = [r["model_format"] for r in payload["rows"]]
    assert formats == ["PyTorch", "ONNX", "PyTorch", "ONNX"]
    det_rows = [r for r in payload["rows"] if r["role_label"] == "detection"]
    assert det_rows[0]["ap"] == 0.5 and det_rows[1]["ap"] == 0.49
    assert det_rows[1]["fps"] == 42.5


def test_write_overview_relative_links(tmp_path):
    identity = models.RTMDET_PERSON_BY_SIZE["nano"]
    exports_root = tmp_path / "exports"
    artifact = models.artifact_path(identity, 1, "fp32", exports_root)
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"onnx")
    payload = report.build_report_payload(
        identity=identity, batch_size=1, precision="fp32", artifact_path=artifact,
        performance=_performance(), environment=report.collect_host_environment(),
    )
    report.write_report_files(payload)
    json_path, html_path = report.write_overview(exports_root, [payload])
    assert json_path.name.startswith("report-overview-") and json_path.suffix == ".json"
    html = html_path.read_text(encoding="utf-8")
    assert "Detector Conversions" in html
    assert "Pose Estimator Conversions" not in html
    rel = "detectors/object_detectors/rtmdet-person/rtmdet-person-nano_b1_fp32.onnx.report.html"
    assert f"href='{rel}'" in html
