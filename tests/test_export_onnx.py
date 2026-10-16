from pathlib import Path

import onnx
import pytest

from exporter import export_onnx, models


def _tiny_dynamic_model(path: Path) -> Path:
    return export_onnx.make_dynamic_test_model(path)


def test_specialize_batch_pins_dim0(tmp_path):
    src = _tiny_dynamic_model(tmp_path / "dyn.onnx")
    out = tmp_path / "static.onnx"
    export_onnx.specialize_batch(src, out, 3)
    model = onnx.load(str(out))
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 3
    assert model.graph.output[0].type.tensor_type.shape.dim[0].dim_value == 3
    # other dims untouched
    assert model.graph.input[0].type.tensor_type.shape.dim[2].dim_value == 8
    onnx.checker.check_model(str(out))


def test_specialize_batch_requires_positive_batch(tmp_path):
    src = _tiny_dynamic_model(tmp_path / "dyn.onnx")
    with pytest.raises(ValueError):
        export_onnx.specialize_batch(src, tmp_path / "x.onnx", 0)


def test_export_fp32_onnx_uses_worker_and_caches(tmp_path, monkeypatch):
    identity = models.RTMDET_BY_SIZE["medium"]
    exports_root = tmp_path / "exports"
    calls = {"count": 0}

    def fake_run_worker(script, args, **kwargs):
        calls["count"] += 1
        out = Path(args[args.index("--out") + 1].replace("/repo", str(models.REPO_ROOT)))
        pipeline = Path(args[args.index("--pipeline-out") + 1].replace("/repo", str(models.REPO_ROOT)))
        env = Path(args[args.index("--env-out") + 1].replace("/repo", str(models.REPO_ROOT)))
        _tiny_dynamic_model(out)
        pipeline.write_text("{}")
        env.write_text('{"gpu": null, "packages": {}}')
        return None

    monkeypatch.setattr(export_onnx, "run_worker", fake_run_worker)
    monkeypatch.setattr(export_onnx, "ensure_image", lambda build=True: None)

    artifact = export_onnx.export_fp32_onnx(identity, 2, exports_root)
    assert artifact == models.artifact_path(identity, 2, "fp32", exports_root)
    assert calls["count"] == 1
    model = onnx.load(str(artifact))
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 2
    assert models.pipeline_json_path(artifact).is_file()
    assert models.env_json_path(artifact).is_file()

    # second export (different batch) reuses the dynamic cache
    export_onnx.export_fp32_onnx(identity, 4, exports_root)
    assert calls["count"] == 1
