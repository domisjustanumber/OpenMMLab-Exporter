from pathlib import Path

import onnx
import pytest

from exporter import docker_runner, export_onnx, models
from tests._graphs import make_detector_test_model


def _tiny_dynamic_model(path: Path) -> Path:
    return export_onnx.make_dynamic_test_model(path)


def test_dynamic_cache_stem_invalidates_on_weights_cfg_and_image(tmp_path, monkeypatch):
    """The cached dynamic graph must not outlive the weights or configs it came from."""
    identity = models.RTMDET_PERSON_BY_SIZE["medium"]
    cfg_dir, deploy_dir = tmp_path / "model_cfgs", tmp_path / "deploy_cfgs"
    cfg_dir.mkdir()
    deploy_dir.mkdir()
    monkeypatch.setattr(models, "MODEL_CFG_DIR", cfg_dir)
    monkeypatch.setattr(models, "DEPLOY_CFG_DIR", deploy_dir)
    identity.model_cfg_path.write_text("# cfg v1", encoding="utf-8")
    identity.deploy_cfg_path.write_text("# deploy v1", encoding="utf-8")

    def stem(weights_sha: str = "w1", image: str = "sha256:" + "a" * 64) -> str:
        source = docker_runner.WeightsSource(image, {identity.weights: weights_sha}, {}, True)
        return export_onnx.dynamic_cache_stem(identity, source)

    base = stem()
    assert stem(weights_sha="w2") != base
    assert stem(image="sha256:" + "b" * 64) != base
    identity.model_cfg_path.write_text("# cfg v2", encoding="utf-8")
    assert stem() != base
    identity.deploy_cfg_path.write_text("# deploy v2", encoding="utf-8")
    assert stem() != base
    # unchanged inputs keep the key stable, so caching still works
    assert stem() == stem()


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
    identity = models.RTMDET_PERSON_BY_SIZE["medium"]
    exports_root = tmp_path / "exports"
    build_root = tmp_path / "build"
    calls = {"count": 0}

    def fake_run_worker(script, args, **kwargs):
        calls["count"] += 1
        out = Path(args[args.index("--out") + 1].replace("/repo", str(models.REPO_ROOT)))
        pipeline = Path(args[args.index("--pipeline-out") + 1].replace("/repo", str(models.REPO_ROOT)))
        env = Path(args[args.index("--env-out") + 1].replace("/repo", str(models.REPO_ROOT)))
        make_detector_test_model(out, classes=1)  # mmdeploy-style graph: the host cuts its NMS tail
        pipeline.write_text("{}")
        env.write_text('{"gpu": null, "packages": {}}')
        return None

    monkeypatch.setattr(export_onnx, "run_worker", fake_run_worker)
    monkeypatch.setattr(export_onnx, "ensure_image", lambda build=True: None)

    artifact = export_onnx.export_fp32_onnx(identity, 2, exports_root, build_root=build_root)
    assert artifact == models.artifact_path(identity, 2, "fp32", exports_root)
    assert calls["count"] == 1
    model = onnx.load(str(artifact))
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 2
    # detectors ship the NMS-free dense layout, and the raw mmdeploy graph is not kept
    assert [o.name for o in model.graph.output] == ["boxes", "scores"]
    assert not list((build_root / "dynamic").glob("*.mmdeploy.onnx"))
    assert models.pipeline_json_path(artifact).is_file()
    assert models.env_json_path(artifact).is_file()
    # the dynamic graph is an intermediate, so it belongs under build/, not exports/
    assert list((build_root / "dynamic").glob("*.onnx"))
    assert not list(exports_root.rglob("*_fp32_dynamic.onnx"))

    # second export (different batch) reuses the dynamic cache
    export_onnx.export_fp32_onnx(identity, 4, exports_root, build_root=build_root)
    assert calls["count"] == 1
