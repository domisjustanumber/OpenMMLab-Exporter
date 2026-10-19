import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exporter import export_all, models


def test_parse_defaults():
    args = export_all.parse_args([])
    assert args.detectors is False and args.pose is False
    assert args.batches == (models.DEFAULT_BATCH_SIZE,)
    assert args.sizes is None
    assert args.skip_validation is False


def test_parse_lists_and_sizes():
    args = export_all.parse_args([
        "--detectors", "--sizes", "[nano,medium]", "--batch", "1,4", "--fp32", "--int8",
    ])
    assert args.sizes == ("nano", "medium")
    assert args.batches == (1, 4)
    assert export_all._selected_precisions(args) == ("fp32", "int8")


def test_precision_default_is_fp16():
    args = export_all.parse_args([])
    assert export_all._selected_precisions(args) == ("fp16",)


def test_invalid_batch_rejected():
    with pytest.raises(SystemExit):
        export_all.parse_args(["--batch", "0"])


def test_unknown_size_rejected():
    with pytest.raises(SystemExit):
        export_all.parse_args(["--sizes", "gigantic"])


def test_parse_weights_management_flags():
    defaults = export_all.parse_args([])
    assert not (defaults.rebuild_image or defaults.force or defaults.use_image_weights)
    args = export_all.parse_args(["--rebuild-image", "--force", "--use-image-weights"])
    assert args.rebuild_image and args.force and args.use_image_weights


def test_build_matrix_batch_outer_precision_inner():
    args = export_all.parse_args([
        "--detectors", "--sizes", "nano", "--batch", "1,2", "--fp32", "--fp16",
    ])
    matrix = export_all.build_matrix(args)
    assert [(i.size_key, b, p) for i, b, p in matrix] == [
        ("nano", 1, "fp32"), ("nano", 1, "fp16"),
        ("nano", 2, "fp32"), ("nano", 2, "fp16"),
    ]


def test_dry_run_prints_matrix(capsys):
    assert export_all.main(["--detectors", "--sizes", "nano", "--batch", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "rtmdet-person-nano b1 fp16" in out


def test_medium_selection_dry_run_includes_both_families(capsys):
    assert export_all.main([
        "--detectors", "--sizes", "medium", "--batch", "1", "--dry-run",
    ]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["rtmdet-medium b1 fp16", "rtmdet-person-medium b1 fp16"]


def _fake_modules(monkeypatch, tmp_path):
    calls = {"export_fp32": 0, "fp16": 0, "int8": 0, "baseline": 0, "validate": 0, "benchmark": 0,
             "reports": 0, "sidecar": 0, "overviews": 0}

    def export_fp32(identity, batch, exports_root, *, build_root=None, build=True, weights_source=None):
        calls["export_fp32"] += 1
        path = models.artifact_path(identity, batch, "fp32", exports_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fp32")
        models.env_json_path(path).write_text("{}")
        return path

    def fp16(src, dst):
        calls["fp16"] += 1
        Path(dst).write_bytes(b"fp16")
        return dst

    def int8(src, dst, **kwargs):
        calls["int8"] += 1
        Path(dst).write_bytes(b"int8")
        return dst

    def baseline(identity, batch, *, coco_cache, build_root=None, weights_source=None):
        calls["baseline"] += 1
        return {"ap": 0.5, "ar": 0.6, "metrics_detail": {"box_ap": 0.5, "box_ar": 0.6},
                "from_cache": False, "cache_path": None}

    def validate(identity, batch, precision, artifact_path, *, coco_cache, build_root=None):
        calls["validate"] += 1
        return {"ap": 0.49, "ar": 0.59, "metrics_detail": {"box_ap": 0.49, "box_ar": 0.59},
                "evaluated_image_count": 10, "dropped_image_count": 0, "dropped_percent": 0.0,
                "batching_policy": "drop_last", "static_batch_size": batch}

    def bench(artifact_path, batch, **kwargs):
        calls["benchmark"] += 1
        return {"fps": 100.0, "speed_ms_per_image": 10.0, "device": "cpu",
                "batching_policy": "drop_last", "static_batch_size": batch,
                "full_image_count": 10, "evaluated_image_count": 10,
                "dropped_image_count": 0, "dropped_percent": 0.0}

    monkeypatch.setattr(export_all.export_onnx, "export_fp32_onnx", export_fp32)
    monkeypatch.setattr(export_all.docker_runner, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(export_all.quantize, "export_fp16", fp16)
    monkeypatch.setattr(export_all.quantize, "export_int8", int8)
    monkeypatch.setattr(export_all.validation, "get_or_create_source_baseline", baseline)
    monkeypatch.setattr(export_all.validation, "validate_onnx_artifact", validate)
    monkeypatch.setattr(export_all.benchmark, "benchmark_onnx", bench)
    monkeypatch.setattr(export_all.sidecar, "write_sidecar",
                        lambda family, root: calls.__setitem__("sidecar", calls["sidecar"] + 1))
    return calls


def test_main_fp16_happy_path(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    exports_root = tmp_path / "exports"
    rc = export_all.main([
        "--detectors", "--sizes", "nano", "--batch", "1", "--fp16",
        "--exports-root", str(exports_root), "--coco-cache", str(tmp_path),
    ])
    assert rc == 0
    assert calls["export_fp32"] == 1 and calls["fp16"] == 1
    assert calls["baseline"] == 1 and calls["validate"] == 1 and calls["benchmark"] == 1
    artifact = models.artifact_path(models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp16", exports_root)
    assert artifact.is_file()
    assert calls["reports"] >= 0
    from exporter import report
    assert report.reports_complete(artifact)
    payload = report.load_report(artifact)
    assert payload["performance"]["converted"]["fps"] == 100.0
    assert payload["performance"]["pytorch"]["ap"] == 0.5
    assert list(exports_root.glob("report-overview-*.html"))


def test_main_skips_complete_variants(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    exports_root = tmp_path / "exports"
    argv = ["--detectors", "--sizes", "nano", "--batch", "1", "--fp16",
            "--exports-root", str(exports_root), "--coco-cache", str(tmp_path)]
    assert export_all.main(argv) == 0
    assert calls["export_fp32"] == 1
    sidecar_calls = calls["sidecar"]
    assert export_all.main(argv) == 0  # everything skipped on rerun
    assert calls["export_fp32"] == 1 and calls["fp16"] == 1
    assert calls["sidecar"] == sidecar_calls + 1  # sidecar still rewritten per skip


def test_main_skip_validation_flag(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    exports_root = tmp_path / "exports"
    rc = export_all.main([
        "--detectors", "--sizes", "nano", "--batch", "1", "--fp32",
        "--exports-root", str(exports_root), "--coco-cache", str(tmp_path),
        "--skip-validation",
    ])
    assert rc == 0
    assert calls["baseline"] == 0 and calls["validate"] == 0 and calls["benchmark"] == 0
    artifact = models.artifact_path(models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32", exports_root)
    from exporter import report
    payload = report.load_report(artifact)
    assert payload["performance"]["converted"]["ap"] is None


def test_main_int8_uses_coco_cache(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    exports_root = tmp_path / "exports"
    assert export_all.main([
        "--pose", "--sizes", "m", "--batch", "1", "--int8",
        "--exports-root", str(exports_root), "--coco-cache", str(tmp_path),
    ]) == 0
    assert calls["int8"] == 1
    artifact = models.artifact_path(models.RTMW_BY_SIZE["m"], 1, "int8", exports_root)
    assert artifact.is_file()
