"""Host-side fp32 ONNX export: dynamic-batch export via Docker + batch specialization.

mmdeploy's onnxruntime export path emits a dynamic-batch graph (the existing
deploy_cfgs carry dynamic_axes). We export that dynamic fp32 ONNX once per
model (cached under build/dynamic) and pin dim0 of every input/output to the
requested fixed batch size — this is what the b<N> artifact naming promises.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import onnx
from onnx import helper

from exporter import models, nms_cut
from exporter.docker_runner import (
    WeightsSource,
    container_weights_path,
    ensure_image,
    host_to_container,
    run_worker,
    worker_path,
)


# Part of a detector's dynamic-graph cache key: bump it whenever the host-side graph surgery
# changes, so a graph cached before the change is re-exported rather than reused.
DETECTOR_GRAPH_VERSION = "nmscut1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dynamic_cache_stem(
    identity: models.RtmModelIdentity, weights_source: WeightsSource | None = None
) -> str:
    """Cache key for the dynamic fp32 graph.

    The traced graph is a function of the weights, both mmdeploy configs and the
    image that produced it, so all four go into the name. Without them, swapping
    a checkpoint would silently reuse a graph traced from the previous one.
    """
    weights_sha = (weights_source.sha256(identity.weights) if weights_source else None) or "unknown"
    image = (weights_source.image_id if weights_source else None) or "noimage"
    parts = [
        identity.model_id,
        weights_sha[:12],
        _sha256_file(identity.model_cfg_path)[:12],
        _sha256_file(identity.deploy_cfg_path)[:12],
        image.removeprefix("sha256:")[:12],
    ]
    if identity.role == models.ROLE_OBJECT_DETECTOR:
        parts.append(DETECTOR_GRAPH_VERSION)
    return "_".join(parts)


def dynamic_cache_paths(
    identity: models.RtmModelIdentity,
    build_root: Path = models.BUILD_ROOT,
    weights_source: WeightsSource | None = None,
) -> tuple[Path, Path, Path]:
    cache_dir = Path(build_root) / "dynamic"
    stem = f"{dynamic_cache_stem(identity, weights_source)}_fp32_dynamic"
    return (
        cache_dir / f"{stem}.onnx",
        cache_dir / f"{stem}.pipeline.json",
        cache_dir / f"{stem}.env.json",
    )


def export_dynamic_fp32(
    identity: models.RtmModelIdentity,
    build_root: Path = models.BUILD_ROOT,
    *,
    build: bool = True,
    weights_source: WeightsSource | None = None,
) -> Path:
    """Export (or reuse the cached) dynamic-batch fp32 ONNX for a model."""
    if weights_source is None:
        weights_source = ensure_image(build)
    onnx_path, pipeline_path, env_path = dynamic_cache_paths(
        identity, build_root, weights_source
    )
    if onnx_path.is_file():
        print(f"reusing cached dynamic onnx: {onnx_path}")
        return onnx_path

    for path in (onnx_path, pipeline_path, env_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    # Detectors: mmdeploy's graph ends in its NMS tail, which the host cuts off below.
    is_detector = identity.role == models.ROLE_OBJECT_DETECTOR
    worker_out = onnx_path.with_name(onnx_path.stem + ".mmdeploy.onnx") if is_detector else onnx_path
    args = [
        "--model-cfg", host_to_container(identity.model_cfg_path),
        "--deploy-cfg", host_to_container(identity.deploy_cfg_path),
        "--weights", container_weights_path(identity.weights, weights_source),
        "--out", worker_path(worker_out),
        "--pipeline-out", worker_path(pipeline_path),
        "--env-out", worker_path(env_path),
        "--img-h", str(identity.input_height),
        "--img-w", str(identity.input_width),
    ]
    run_worker("export_fp32.py", args)
    if not worker_out.is_file():
        raise RuntimeError(f"worker did not produce {worker_out}")
    if is_detector:
        outputs = nms_cut.cut_nms(worker_out, onnx_path)
        worker_out.unlink()
        print(f"cut NMS tail: {onnx_path.name} outputs {outputs}")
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
    build_root: Path = models.BUILD_ROOT,
    build: bool = True,
    weights_source: WeightsSource | None = None,
) -> Path:
    """Produce the fp32 b<N> artifact for a model (exports dynamic graph if needed)."""
    if weights_source is None:
        weights_source = ensure_image(build)
    dynamic = export_dynamic_fp32(
        identity, build_root, build=build, weights_source=weights_source
    )
    dynamic_onnx, dynamic_pipeline, dynamic_env = dynamic_cache_paths(
        identity, build_root, weights_source
    )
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
