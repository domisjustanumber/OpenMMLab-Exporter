"""Accuracy passes: one report for each subject, on the same images, batches and GPU.

This module uses ASD-STE100 Simplified Technical English.

For each size and batch, the passes run one after the other, never at the same time:

1. **Source pass** (D4, D20, D21). ``adapter.run_source_validation`` runs the benchmark tool of the
   source library in the container. The pipeline writes the predictions file, builds the external
   environment with ``skellybench.blocks.build_external_environment`` and writes the ``torch-cuda``
   accuracy report with the metrics of the tool (``method.scored_by: "source_tool"``). skellybench
   does not score it again. The protocol stores the source key (D11). The container GPU UUID must
   be the UUID of the host CUDA device, else the run stops.
2. **ONNX passes** (fp32, then fp16) on the ``cuda`` provider of the host. ``onnx_runtime`` does the
   preprocessing that ``adapter.onnx_input`` declares, and :mod:`pipeline.decoders` does the decode
   that ``adapter.onnx_decode`` declares. The pass writes its predictions file, then skellybench
   scores the stored file with ``category_ids`` from ``adapter.evaluation``
   (``method.scored_by: "skellybench"``).

All passes of a group use the same image ids, image order and batch chunks. Each pass frees its
model before the next pass loads one, so only one model is on the GPU at a time.

The dataset block of each report comes from ``adapter.dataset(identity)`` (name, split, annotation
file, categories) and from the image selection of the group (hashes, counts). The reference timing
of an ONNX pass has the stages of :data:`ACCURACY_STAGE_DEFINITIONS`. The source tool gives one wall
time only, so the source pass writes each stage as ``None`` (0034).
"""

from __future__ import annotations

import gc
import logging
import time
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onnx_runtime.inference import run_raw
from onnx_runtime.preprocess import load_image_bgr, preprocess_batch
from onnx_runtime.session import create_session
from report_core import read_json
from skellybench import (
    ScoringError,
    accuracy_protocol,
    benchmark_report_id,
    build_benchmark_report,
    encode_columns,
    ep_slug,
    protocol_block,
    read_predictions_file,
    score_columns,
    write_benchmark_predictions,
    write_benchmark_report,
)
from skellybench import blocks

from .artifacts import ArtifactInfo, CheckpointInfo
from .coco_dataset import AccuracyImages
from .decoders import build_decoder
from .devices import SOURCE_PROVIDER, bare_execution, ort_execution, source_execution
from .errors import DeviceMismatchError, RunStopError
from .reuse import SOURCE_KEY_PARAM
from .run_context import RunContext

LOGGER = logging.getLogger("openmmlab_exporter")

ACCURACY_PROVIDER = "cuda"
ACCURACY_DEVICE_ID = 0
SOURCE_SLUG = ep_slug(SOURCE_PROVIDER)

COCO_KEYS = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large",
             "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large")
METRIC_ALIASES = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl",
                           "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"), COCO_KEYS, strict=True))
"""The pycocotools ``stats`` names to the skellybench metric keys."""

TIMED_STAGES = ("preprocess", "inference", "postprocess")

ACCURACY_STAGE_DEFINITIONS: dict[str, dict[str, str]] = {
    "host": {
        "preprocess": "Image loading, the letterbox, normalization and NCHW stacking of the batch. "
                      "This pass has no excluded stage.",
        "inference": "session.run only. It also holds the internal input and output copies of ONNX Runtime.",
        "postprocess": "The sidecar decode at confidence threshold 0 (NMS, unprojection, clamping), and the "
                       "conversion of the detections into prediction columns.",
    },
}
"""The stages of the reference timing of an ONNX accuracy pass. It is not a performance benchmark."""

DATASET_DESCRIPTION_KEYS = ("name", "split", "annotation_file", "categories")
"""The keys of ``adapter.dataset(identity)``."""


@dataclass(frozen=True)
class AccuracyResult:
    """One accuracy benchmark report: written in this run, or reused from an earlier run."""

    subject_id: str
    report_id: str
    json_path: Path
    status: str
    run_id: str
    reason: str | None = None
    ap: float | None = None
    reused: bool = False

    @property
    def measured(self) -> bool:
        return self.status == "measured"


def result_from_report(path: str | Path, *, reused: bool) -> AccuracyResult:
    """Return the :class:`AccuracyResult` of an accuracy report on disk."""
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"{Path(path).name} is not a readable report")
    values = ((payload.get("accuracy") or {}).get("metrics") or {}).get("values") or {}
    return AccuracyResult(
        subject_id=str(payload["subject"]["subject_id"]),
        report_id=str(payload["report_id"]),
        json_path=Path(path),
        status=str(payload["status"]),
        run_id=str(payload["run"]["run_id"]),
        reason=payload.get("reason"),
        ap=float(values["ap"]) if "ap" in values else None,
        reused=reused,
    )


def normalize_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Return the twelve COCO values with skellybench keys. Accept the pycocotools names too."""
    values: dict[str, float] = {}
    for key, value in metrics.items():
        name = METRIC_ALIASES.get(str(key), str(key))
        if name in COCO_KEYS:
            values[name] = round(float(value), 6)
    missing = [key for key in COCO_KEYS if key not in values]
    if missing:
        raise ValueError(f"the source metrics are missing {missing}")
    return values


class ColumnBuilder:
    """Collect detections batch by batch into typed columns, grouped by image in pass order."""

    def __init__(self) -> None:
        self.image_ids: list[int] = []
        self.counts: list[int] = []
        self.categories = array("H")
        self.boxes = array("f")
        self.scores = array("f")

    def add(self, detections: Sequence[Mapping[str, Any]], image_ids: Sequence[int]) -> None:
        """Add the detections of *image_ids*. A detection of another image raises."""
        by_image: dict[int, list[Mapping[str, Any]]] = {int(image_id): [] for image_id in image_ids}
        for detection in detections:
            image_id = int(detection["image_id"])
            if image_id not in by_image:
                raise ValueError(f"detection for image {image_id}, which is not in this pass")
            by_image[image_id].append(detection)
        for image_id in image_ids:
            rows = by_image[int(image_id)]
            self.image_ids.append(int(image_id))
            self.counts.append(len(rows))
            for detection in rows:
                self.categories.append(int(detection["category_id"]))
                self.boxes.extend(float(value) for value in detection["bbox_xywh"])
                self.scores.append(float(detection["score"]))

    def columns(self) -> Any:
        uniform = len(set(self.counts)) <= 1
        return encode_columns(
            image_ids=self.image_ids,
            category_ids=self.categories,
            bboxes=self.boxes,
            scores=self.scores,
            per_image=(self.counts[0] if self.counts else 0) if uniform else None,
            counts=None if uniform else self.counts,
        )


def subject(adapter: Any, identity: Any, batch: int, precision: str | None, artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Return a benchmark ``subject``: the family part from the adapter plus the artifact block."""
    return {**dict(adapter.subject_block(identity, batch, precision)), "artifact": dict(artifact)}


def dataset_block(adapter: Any, identity: Any, images: Mapping[str, Any], *, annotations: bool) -> dict[str, Any]:
    """Return a benchmark ``dataset`` block: the description of the adapter plus the image selection.

    *images* holds the hashes, the counts and the selection of the pass. With ``annotations=False``
    (a performance pass), ``annotation_file``, ``categories`` and ``annotation_sha256`` are ``None``,
    because the pass reads no annotations.
    """
    description = dict(adapter.dataset(identity))
    missing = [key for key in DATASET_DESCRIPTION_KEYS if key not in description]
    if missing:
        raise ValueError(f"{adapter.family}: adapter.dataset() is missing {missing}")
    block = {key: description[key] for key in DATASET_DESCRIPTION_KEYS}
    block["categories"] = [{"id": int(entry["id"]), "name": str(entry["name"])} for entry in block["categories"]]
    block.update(images)
    if not annotations:
        block.update(annotation_file=None, categories=None, annotation_sha256=None)
    return block


def source_report_id(adapter: Any, identity: Any, batch: int, run_id: str) -> str:
    subject_id = str(adapter.subject_block(identity, batch, None)["subject_id"])
    return benchmark_report_id(subject_id, "accuracy", SOURCE_SLUG, run_id, batch_size=batch)


def onnx_report_id(adapter: Any, identity: Any, batch: int, precision: str, run_id: str) -> str:
    return benchmark_report_id(adapter.artifact_stem(identity, batch, precision), "accuracy",
                               ep_slug(ACCURACY_PROVIDER), run_id)


def _timing(images: int, seconds: Mapping[str, float], *, provider: str | None) -> dict[str, Any]:
    """Return the reference timing of an ONNX pass with the stages of :data:`ACCURACY_STAGE_DEFINITIONS`."""
    total = sum(seconds.values())
    timing: dict[str, Any] = {
        "images_per_second": round(images / total, 3) if total > 0 else 0.0,
        "ms_per_image": round(total * 1000.0 / images, 4) if images else 0.0,
        "total_ms": round(total * 1000.0, 3),
        "stages_ms_per_image": {stage: (round(seconds[stage] * 1000.0 / images, 4) if images else 0.0)
                                for stage in TIMED_STAGES},
        "stage_providers": {"preprocess": None, "inference": provider, "postprocess": provider},
    }
    return timing


def _source_timing(raw: Mapping[str, Any], images: int) -> dict[str, Any]:
    """Return the timing of a source pass: the wall time of the tool, and no stage breakdown."""
    timing: dict[str, Any] = {str(key): float(value) for key, value in raw.items()
                              if isinstance(value, (int, float)) and not isinstance(value, bool)}
    wall = timing.get("wall_seconds")
    if "images_per_second" not in timing:
        timing["images_per_second"] = round(images / wall, 3) if wall else 0.0
    timing["stages_ms_per_image"] = {stage: None for stage in TIMED_STAGES}
    return timing


def _write(
    ctx: RunContext,
    family_dir: Path,
    *,
    subject_block: Mapping[str, Any],
    execution: Mapping[str, Any],
    status: str,
    reason: str | None = None,
    dataset: Mapping[str, Any] | None = None,
    protocol: Mapping[str, Any] | None = None,
    performance: Mapping[str, Any] | None = None,
    accuracy: Mapping[str, Any] | None = None,
) -> AccuracyResult:
    report = build_benchmark_report(
        benchmark_type="accuracy",
        status=status,
        execution=execution,
        subject=subject_block,
        dataset=dataset,
        protocol=protocol,
        performance=performance,
        accuracy=accuracy,
        reason=reason,
        **ctx.blocks,
    )
    path = write_benchmark_report(family_dir, report).json
    ap = (accuracy or {}).get("metrics", {}).get("values", {}).get("ap") if accuracy else None
    return AccuracyResult(str(subject_block["subject_id"]), report["report_id"], path, status, ctx.run_id,
                          reason, float(ap) if ap is not None else None)


def write_unavailable(
    ctx: RunContext,
    family_dir: Path,
    *,
    subject_block: Mapping[str, Any],
    source: bool,
    reason: str,
) -> AccuracyResult:
    """Write an ``unavailable`` accuracy report for a pass that could not run."""
    execution = (source_execution(ctx.host, None) if source
                 else bare_execution(ctx.host, ACCURACY_PROVIDER))
    LOGGER.warning("accuracy %s: unavailable (%s)", subject_block["subject_id"], reason)
    return _write(ctx, family_dir, subject_block=subject_block, execution=execution, status="unavailable",
                  reason=reason)


def source_protocol(*, batch: int, images: int, evaluation: Mapping[str, Any], source_key: str) -> dict[str, Any]:
    """The protocol block of a source pass. ``params.source_key`` is the D11 reuse key."""
    return protocol_block({
        "benchmark_type": "accuracy",
        "version": 1,
        "batch_size": batch,
        "images": images,
        "timing_scope": "end_to_end",
        "evaluation": dict(evaluation),
        "params": {SOURCE_KEY_PARAM: source_key},
    })


def run_source_pass(
    adapter: Any,
    identity: Any,
    *,
    ctx: RunContext,
    family_dir: Path,
    batch: int,
    images: AccuracyImages,
    checkpoint: CheckpointInfo,
    source_key: str,
    host_gpu_uuid: str,
    dataset_root: Path,
    build_root: Path,
    pair: Mapping[str, Any] | None = None,
) -> AccuracyResult:
    """Run the source library tool on the images of this group and write the source report.

    Raises:
        DeviceMismatchError: when the container ran on another GPU than the host CUDA device.
    """
    subject_block = subject(adapter, identity, batch, None, checkpoint.artifact)
    evaluation = dict(adapter.evaluation(identity))
    dataset = dataset_block(adapter, identity, images.dataset, annotations=True)
    try:
        result = adapter.run_source_validation(identity, batch, list(images.image_ids), dataset_root, build_root)
    except RunStopError:
        raise
    except Exception as exc:  # The tool failed. The report tells why; the run continues.
        reason = f"source pass failed: {type(exc).__name__}: {exc}"
        LOGGER.warning("%s", reason)
        return _write(ctx, family_dir, subject_block=subject_block,
                      execution=source_execution(ctx.host, host_gpu_uuid), status="error", reason=reason)

    container_uuid = str(result.get("gpu_uuid") or "")
    if container_uuid.lower() != host_gpu_uuid.lower():
        raise DeviceMismatchError(
            f"the source pass of {subject_block['subject_id']} ran on GPU {container_uuid or 'unknown'}, "
            f"but the host CUDA device is {host_gpu_uuid}; the passes would not be comparable"
        )
    environment_input = dict(result["environment"])
    environment = blocks.build_external_environment(
        python=environment_input["python"],
        packages=environment_input.get("packages") or {},
        package_sources=environment_input.get("package_sources"),
        container=environment_input.get("container"),
        collected_by=str(environment_input.get("collected_by") or "exporter:docker"),
    )
    report_id = benchmark_report_id(str(subject_block["subject_id"]), "accuracy", SOURCE_SLUG, ctx.run_id,
                                    batch_size=batch)
    builder = ColumnBuilder()
    builder.add(result["detections"], images.image_ids)
    reference = write_benchmark_predictions(
        family_dir, subject_id=str(subject_block["subject_id"]), report_id=report_id, columns=builder.columns()
    )
    scorer = dict(result.get("scorer") or {})
    tool = str(scorer.get("tool") or "unknown")
    accuracy = {
        "evaluation": evaluation,
        "method": blocks.build_accuracy_method(
            decode=result.get("decode") or {}, scorer_tool=tool, scorer_version=scorer.get("version"),
            scored_by="source_tool",
        ),
        "metrics": {"tool": tool, "version": scorer.get("version"), "values": normalize_metrics(result["metrics"])},
        "predictions": reference,
    }
    if pair:
        accuracy["pair"] = dict(pair)
    report = build_benchmark_report(
        benchmark_type="accuracy",
        status="measured",
        run=ctx.run,
        host=ctx.host,
        environment=environment,
        execution=source_execution(ctx.host, host_gpu_uuid,
                                   runtime_version=(environment.get("packages") or {}).get("torch")),
        subject=subject_block,
        dataset=dataset,
        protocol=source_protocol(batch=batch, images=len(images.paths), evaluation=evaluation, source_key=source_key),
        performance={"records": [{"mode": "host", "timing_scope": "end_to_end",
                                  "timing": _source_timing(result.get("timing") or {}, len(images.paths))}]},
        accuracy=accuracy,
    )
    path = write_benchmark_report(family_dir, report).json
    return AccuracyResult(str(subject_block["subject_id"]), report_id, path, "measured", ctx.run_id,
                          ap=accuracy["metrics"]["values"]["ap"])


def _release(*objects: Any) -> None:
    """Drop the references of a pass and collect them, so the next model loads alone."""
    del objects
    gc.collect()


def _detections(decoded: Sequence[Any], image_ids: Sequence[int], category_map: Mapping[int, int]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for image_id, (boxes, scores, classes) in zip(image_ids, decoded, strict=True):
        for box, score, label in zip(boxes, scores, classes, strict=True):
            x1, y1, x2, y2 = (float(value) for value in box)
            detections.append({
                "image_id": int(image_id),
                "category_id": int(category_map[int(label)]),
                "bbox_xywh": (x1, y1, x2 - x1, y2 - y1),
                "score": float(score),
            })
    return detections


def run_onnx_pass(
    info: ArtifactInfo,
    *,
    ctx: RunContext,
    family_dir: Path,
    images: AccuracyImages,
    annotation_file: Path,
    pair: Mapping[str, Any] | None = None,
    load_image: Callable[[Path], Any] = load_image_bgr,
) -> AccuracyResult:
    """Run one ONNX artifact on the host ``cuda`` provider, score it with skellybench, write the report."""
    spec = info.spec
    adapter, identity = spec.adapter, spec.identity
    subject_block = subject(adapter, identity, spec.batch, spec.precision, info.artifact)
    evaluation = dict(adapter.evaluation(identity))
    dataset = dataset_block(adapter, identity, images.dataset, annotations=True)
    onnx_input = dict(adapter.onnx_input(identity))
    onnx_decode = dict(adapter.onnx_decode(identity))
    category_map = {int(key): int(value) for key, value in adapter.category_map().items()}
    target_hw = (int(onnx_input["height"]), int(onnx_input["width"]))
    builder = ColumnBuilder()
    seconds = {stage: 0.0 for stage in TIMED_STAGES}
    bundle = decoder = execution = None
    try:
        bundle = create_session(info.path, provider=ACCURACY_PROVIDER, device_id=ACCURACY_DEVICE_ID,
                                precision=spec.precision, batch_size=spec.batch, run_first_inference=False)
        ranks = {str(output.name): len(output.shape) for output in bundle.session.get_outputs()}
        decoder = build_decoder(onnx_decode, provider=ACCURACY_PROVIDER, device_id=ACCURACY_DEVICE_ID,
                                output_ranks=ranks, confidence_threshold=0.0)
        for start in range(0, len(images.paths), spec.batch):
            paths = images.paths[start : start + spec.batch]
            ids = images.image_ids[start : start + spec.batch]
            started = time.perf_counter()
            batch, metas = preprocess_batch(
                [load_image(path) for path in paths], target_hw,
                resize=onnx_input.get("resize"), normalization=str(onnx_input.get("normalization")),
                color_format=str(onnx_input.get("color_format")),
            )
            seconds["preprocess"] += time.perf_counter() - started
            started = time.perf_counter()
            outputs = run_raw(bundle.session, batch, name=bundle.input_name)
            seconds["inference"] += time.perf_counter() - started
            started = time.perf_counter()
            builder.add(_detections(decoder(outputs, metas), ids, category_map), ids)
            seconds["postprocess"] += time.perf_counter() - started
        execution = ort_execution(ctx.host, ctx.cuda_devices, ACCURACY_PROVIDER, bundle=bundle,
                                  device_id=ACCURACY_DEVICE_ID)
    except RunStopError:
        raise
    except Exception as exc:
        reason = f"ONNX {ACCURACY_PROVIDER} pass failed: {type(exc).__name__}: {exc}"
        LOGGER.warning("%s", reason)
        _release(bundle, decoder)
        return _write(ctx, family_dir, subject_block=subject_block,
                      execution=bare_execution(ctx.host, ACCURACY_PROVIDER), status="error", reason=reason)
    finally:
        bundle = decoder = None
        _release()

    report_id = onnx_report_id(adapter, identity, spec.batch, spec.precision, ctx.run_id)
    reference = write_benchmark_predictions(
        family_dir, subject_id=str(subject_block["subject_id"]), report_id=report_id, columns=builder.columns()
    )
    performance = {"records": [{"mode": "host", "timing_scope": "end_to_end",
                                "timing": _timing(len(images.paths), seconds,
                                                  provider=str(execution["provider"]["ep_name"]))}]}
    common = {"subject_block": subject_block, "execution": execution, "dataset": dataset,
              "protocol": accuracy_protocol(batch_size=spec.batch, images=len(images.paths), evaluation=evaluation,
                                            stage_definitions=ACCURACY_STAGE_DEFINITIONS)}
    try:
        stored = read_predictions_file(family_dir / reference["filename"])
        scored = score_columns(stored, annotation_file, category_ids=evaluation.get("category_ids"))
    except (ScoringError, ValueError) as exc:
        reason = f"scoring failed: {type(exc).__name__}: {exc}"
        return _write(ctx, family_dir, status="error", reason=reason, **common)
    if scored.category_ids:
        evaluation["category_ids"] = list(scored.category_ids)
    accuracy = {
        "evaluation": evaluation,
        "method": blocks.build_accuracy_method(
            decode={"key": onnx_decode.get("key"), **dict(onnx_decode.get("params") or {}),
                    "confidence_threshold": 0.0},
            scorer_tool=scored.tool, scorer_version=scored.version, scored_by="skellybench",
        ),
        "metrics": scored.as_metrics_block(),
        "predictions": reference,
    }
    if pair:
        accuracy["pair"] = dict(pair)
    return _write(ctx, family_dir, status="measured", performance=performance, accuracy=accuracy, **common)


__all__ = [
    "ACCURACY_DEVICE_ID",
    "ACCURACY_PROVIDER",
    "ACCURACY_STAGE_DEFINITIONS",
    "AccuracyResult",
    "ColumnBuilder",
    "DATASET_DESCRIPTION_KEYS",
    "METRIC_ALIASES",
    "TIMED_STAGES",
    "dataset_block",
    "normalize_metrics",
    "onnx_report_id",
    "result_from_report",
    "run_onnx_pass",
    "run_source_pass",
    "source_protocol",
    "source_report_id",
    "subject",
    "write_unavailable",
]
