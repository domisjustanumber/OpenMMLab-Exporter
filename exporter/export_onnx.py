"""Host-side fp32 ONNX export: dynamic-batch export via Docker + batch specialization.

mmdeploy's onnxruntime export path emits a dynamic-batch graph (the existing
deploy_cfgs carry dynamic_axes). We export that dynamic fp32 ONNX once per
model (cached under exports/.cache) and pin dim0 of every input/output to the
requested fixed batch size — this is what the b<N> artifact naming promises.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import onnx
from onnx import helper

from exporter import models
from exporter.docker_runner import ensure_image, host_to_container, run_worker, worker_path


def dynamic_cache_paths(identity: models.RtmModelIdentity, exports_root: Path) -> tuple[Path, Path, Path]:
    cache_dir = exports_root / ".cache"
    stem = f"{identity.model_id}_fp32_dynamic"
    return (
        cache_dir / f"{stem}.onnx",
        cache_dir / f"{stem}.pipeline.json",
        cache_dir / f"{stem}.env.json",
    )


def export_dynamic_fp32(
    identity: models.RtmModelIdentity,
    exports_root: Path = models.EXPORTS_ROOT,
    *,
    build: bool = True,
) -> Path:
    """Export (or reuse the cached) dynamic-batch fp32 ONNX for a model."""
    onnx_path, pipeline_path, env_path = dynamic_cache_paths(identity, exports_root)
    if onnx_path.is_file():
        print(f"reusing cached dynamic onnx: {onnx_path}")
        return onnx_path

    for path in (onnx_path, pipeline_path, env_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    ensure_image(build)
    args = [
        "--model-cfg", host_to_container(identity.model_cfg_path),
        "--deploy-cfg", host_to_container(identity.deploy_cfg_path),
        "--weights", host_to_container(identity.weights_path),
        "--out", worker_path(onnx_path),
        "--pipeline-out", worker_path(pipeline_path),
        "--env-out", worker_path(env_path),
        "--img-h", str(identity.input_height),
        "--img-w", str(identity.input_width),
    ]
    run_worker("export_fp32.py", args)
    if not onnx_path.is_file():
        raise RuntimeError(f"worker did not produce {onnx_path}")
    return onnx_path


def _set_dim0(value_info, batch_size: int) -> None:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return
    dims = tensor_type.shape.dim
    if len(dims) == 0:
        return
    dims[0].ClearField("dim_value")
    dims[0].ClearField("dim_param")
    dims[0].dim_value = batch_size


def specialize_batch(onnx_path: Path, out_path: Path, batch_size: int) -> Path:
    """Pin dim0 of every graph input/output to batch_size; other dims untouched."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    model = onnx.load(str(onnx_path))
    graph = model.graph
    for value_info in list(graph.input) + list(graph.output):
        _set_dim0(value_info, batch_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    onnx.save(model, str(tmp_path))
    onnx.checker.check_model(str(tmp_path))
    shutil.move(str(tmp_path), str(out_path))
    return out_path


def export_fp32_onnx(
    identity: models.RtmModelIdentity,
    batch_size: int,
    exports_root: Path = models.EXPORTS_ROOT,
    *,
    build: bool = True,
) -> Path:
    """Produce the fp32 b<N> artifact for a model (exports dynamic graph if needed)."""
    dynamic_onnx, dynamic_pipeline, dynamic_env = dynamic_cache_paths(identity, exports_root)
    dynamic = export_dynamic_fp32(identity, exports_root, build=build)
    out = models.artifact_path(identity, batch_size, "fp32", exports_root)
    specialize_batch(dynamic, out, batch_size)
    for source_getter, source in (
        (models.pipeline_json_path, dynamic_pipeline),
        (models.env_json_path, dynamic_env),
    ):
        target = source_getter(out)
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return out


def make_dynamic_test_model(path: Path, batch_dim: str = "batch") -> Path:
    """Tiny dynamic-batch conv model used by tests (kept here so worker and tests agree)."""
    input_info = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [batch_dim, 3, 8, 8])
    output_info = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [batch_dim, 2, 8, 8])
    weight = helper.make_tensor(
        "w", onnx.TensorProto.FLOAT, [2, 3, 3, 3],
        [0.05 * ((i % 7) + 1) for i in range(2 * 3 * 3 * 3)],
    )
    node = helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    graph = helper.make_graph([node], "tiny", [input_info], [output_info], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path
