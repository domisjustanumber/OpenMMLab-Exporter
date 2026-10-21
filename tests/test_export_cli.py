import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exporter import docker_runner, export_all, models


@pytest.fixture(autouse=True)
def _no_real_docker(monkeypatch):
    """No test in this file may reach real Docker: every call is recorded and answered 'absent'."""
    import subprocess

    calls = []

    def fake(args, *, env=None, stream=False):
        calls.append(list(args))
        return subprocess.CompletedProcess(["docker", *args], 1, "", "")

    monkeypatch.setattr(docker_runner, "_docker", fake)
    monkeypatch.setattr(docker_runner, "manifest_checkpoints", lambda: {})
    return calls


def test_parse_defaults():
    args = export_all.parse_args([])
    assert args.detectors is False and args.pose is False
    assert args.batches == (models.DEFAULT_BATCH_SIZE,)
    assert args.sizes is None
    assert args.skip_validation is False


def test_parse_lists_and_sizes():
    args = export_all.parse_args([
        "--detectors", "--sizes", "[nano,medium]", "--batch", "1,4", "--fp32",
    ])
    assert args.sizes == ("nano", "medium")
    assert args.batches == (1, 4)
    assert export_all._selected_precisions(args) == ("fp32",)


def test_precision_default_is_fp16():
    args = export_all.parse_args([])
    assert export_all._selected_precisions(args) == ("fp16",)


def test_invalid_batch_rejected():
    with pytest.raises(SystemExit):
        export_all.parse_args(["--batch", "0"])


def test_unknown_size_rejected():
    with pytest.raises(SystemExit):
        export_all.parse_args(["--sizes", "gigantic"])


def test_parse_docker_flags():
    defaults = export_all.parse_args([])
    assert not (defaults.rebuild_docker or defaults.no_docker_build)
    args = export_all.parse_args(["--rebuild-docker"])
    assert args.rebuild_docker and not args.no_docker_build
    assert export_all.parse_args(["--no-docker-build"]).no_docker_build


@pytest.mark.parametrize("flag", ["--no-build", "--rebuild-image", "--use-image-weights", "--force"])
def test_legacy_docker_flags_are_gone(flag):
    with pytest.raises(SystemExit) as excinfo:
        export_all.parse_args([flag])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("other", ["--no-docker-build", "--dry-run"])
def test_rebuild_docker_contradictions_exit_2_before_any_work(other, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("work started")

    monkeypatch.setattr(export_all.docker_runner, "ensure_image", boom)
    with pytest.raises(SystemExit) as excinfo:
        export_all.main(["--detectors", "--rebuild-docker", other])
    assert excinfo.value.code == 2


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
    assert "image domscott/openmmlab-exporter:df-" in out


def test_dry_run_makes_no_state_changing_docker_call(_no_real_docker, capsys):
    assert export_all.main(["--detectors", "--sizes", "nano", "--batch", "1", "--dry-run"]) == 0
    read_only = {("image", "inspect"), ("buildx", "imagetools"), ("info",)}
    assert all(tuple(args[:2]) in read_only or tuple(args[:1]) in read_only for args in _no_real_docker)


def test_medium_selection_dry_run_is_the_person_detector(capsys):
    assert export_all.main([
        "--detectors", "--sizes", "medium", "--batch", "1", "--dry-run",
    ]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "rtmdet-person-medium b1 fp16"
    assert out[1].startswith("image ")


def _fake_modules(monkeypatch, tmp_path):
    calls = {"export_fp32": 0, "fp16": 0, "baseline": 0, "validate": 0, "benchmark": 0,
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

    def baseline(identity, batch, *, coco_cache, build_root=None, weights_source=None):
        calls["baseline"] += 1
        return {"ap": 0.5, "ar": 0.6, "metrics_detail": {"box_ap": 0.5, "box_ar": 0.6},
                "from_cache": False, "cache_path": None}

    def validate(identity, batch, precision, artifact_path, *, coco_cache, exports_root=None, build_root=None):
        calls["validate"] += 1
        return {"ap": 0.49, "ar": 0.59, "metrics_detail": {"box_ap": 0.49, "box_ar": 0.59},
                "evaluated_image_count": 10, "dropped_image_count": 0, "dropped_percent": 0.0,
                "batching_policy": "drop_last", "static_batch_size": batch}

    def bench(artifact_path, batch, **kwargs):
        calls["benchmark"] += 1
        return {"fps": 100.0, "speed_ms_per_image": 10.0, "device": "cpu",
                "speed_breakdown_ms": {"preprocess": 1.0, "inference": 8.0, "postprocess": 1.0},
                "letterbox_ms_per_image": 0.5, "postprocess_scope": "nms",
                "nms_score_threshold": 0.7, "detections_per_image": 3.0,
                "batching_policy": "drop_last", "static_batch_size": batch,
                "full_image_count": 10, "evaluated_image_count": 10,
                "dropped_image_count": 0, "dropped_percent": 0.0}

    monkeypatch.setattr(export_all.export_onnx, "export_fp32_onnx", export_fp32)
    calls["ensure_image"] = []
    monkeypatch.setattr(
        export_all.docker_runner, "ensure_image",
        lambda *args, **kwargs: calls["ensure_image"].append((args, kwargs)),
    )
    monkeypatch.setattr(export_all.quantize, "export_fp16", fp16)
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


def test_image_workflow_is_skipped_when_every_variant_is_reused(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    argv = ["--detectors", "--sizes", "nano", "--batch", "1", "--fp16",
            "--exports-root", str(tmp_path / "exports"), "--coco-cache", str(tmp_path)]
    assert export_all.main(argv) == 0
    assert len(calls["ensure_image"]) == 1
    assert export_all.main(argv) == 0
    assert len(calls["ensure_image"]) == 1  # nothing needed the container


def test_rebuild_docker_runs_the_workflow_even_when_everything_is_reused(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    argv = ["--detectors", "--sizes", "nano", "--batch", "1", "--fp16",
            "--exports-root", str(tmp_path / "exports"), "--coco-cache", str(tmp_path)]
    assert export_all.main(argv) == 0
    assert export_all.main(argv + ["--rebuild-docker"]) == 0
    assert calls["ensure_image"][-1][1] .items() >= {"build": True, "rebuild": True}.items()


def test_no_docker_build_reaches_the_image_workflow(tmp_path, monkeypatch):
    calls = _fake_modules(monkeypatch, tmp_path)
    assert export_all.main([
        "--detectors", "--sizes", "nano", "--batch", "1", "--fp32", "--skip-validation",
        "--no-docker-build", "--exports-root", str(tmp_path / "exports"),
        "--coco-cache", str(tmp_path),
    ]) == 0
    assert calls["ensure_image"][0][1] .items() >= {"build": False, "rebuild": False}.items()
