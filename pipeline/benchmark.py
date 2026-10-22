"""Performance benchmarks: one report for each artifact and execution provider (D8).

This module uses ASD-STE100 Simplified Technical English.

Timing scope ``end_to_end`` (D8, decisions 0018 and 0034): each timed batch does the preprocessing
after the letterbox, the inference and the sidecar decode at the run-time threshold. The letterbox
runs one time before the passes, outside the timed region. The protocol records it as
``excluded_stages: ["letterbox"]``, and each record has its time in ``timing.excluded_ms_per_image``.

``onnx_runtime.throughput.StageTimer`` splits the timed region into ``preprocess``, ``inference``
and ``postprocess``. :data:`STAGE_DEFINITIONS` says which work each stage holds in each mode. The
boundaries follow the Ultralytics validator (0018), so the figures stay comparable with YOLO26:

- ``device``: preprocess is the normalization, the stacking, the IO binding set-up and an explicit
  host-to-device copy of the input (``OrtValue.ortvalue_from_numpy``). Inference is
  ``run_with_iobinding`` only. Postprocess is ``copy_outputs_to_cpu`` and the decode.
- ``host``: preprocess is the normalization and the stacking. Inference is ``session.run``, with the
  internal copies of ONNX Runtime. Postprocess is the decode.

``timing.stage_providers`` names the execution provider of each stage. Preprocess runs in numpy on
the host (``None``). Inference runs on the provider of the session. Postprocess names the provider
of the decode graph: a TensorRT RTX pass decodes on CUDA, an OpenVINO pass decodes on CPU.

A provider that is not available writes an ``unavailable`` report. A provider whose modes all fail
writes an ``error`` report. A CPU timing never replaces another provider.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from onnx_runtime.preprocess import letterbox, load_image_bgr, make_normalizer, stack_batch
from onnx_runtime.providers import provider_spec, resolve_provider
from onnx_runtime.session import create_session
from onnx_runtime.throughput import StageTimer, run_passes
from skellybench import PerformanceProtocol, build_benchmark_report, write_benchmark_report

from .accuracy import dataset_block, subject
from .artifacts import ArtifactInfo
from .coco_dataset import performance_images
from .decoders import build_decoder, decoder_provider
from .devices import bare_execution, ort_execution
from .errors import RunStopError
from .run_context import RunContext

LOGGER = logging.getLogger("openmmlab_exporter")
EXCLUDED_STAGES = ("letterbox",)
STAGES = ("preprocess", "inference", "postprocess")
"""The timed stages of ``timing.stages_ms_per_image``, in pipeline order."""

STAGE_DEFINITIONS: dict[str, dict[str, str]] = {
    "device": {
        "preprocess": "Normalization and NCHW stacking of the letterboxed batch, the IO binding set-up, "
                      "and the host-to-device copy of the input.",
        "inference": "The session run only.",
        "postprocess": "The device-to-host copy of the outputs, then the sidecar decode "
                       "(NMS, unprojection, clamping).",
        "letterbox": "Excluded. Timed separately.",
    },
    "host": {
        "preprocess": "Normalization and NCHW stacking of the letterboxed batch.",
        "inference": "session.run only. It also holds the internal input and output copies of ONNX Runtime.",
        "postprocess": "The sidecar decode (NMS, unprojection, clamping).",
        "letterbox": "Excluded. Timed separately.",
    },
}
"""What each stage holds, for each mode. The text is the skellybench reference text (0034)."""


@dataclass(frozen=True)
class PerformanceResult:
    """One performance benchmark report of this run."""

    subject_id: str
    report_id: str
    json_path: Path
    provider: str
    status: str
    reason: str | None = None


def end_to_end_protocol(
    *,
    images: int = 120,
    warmup_passes: int = 1,
    passes: int = 5,
    min_pass_seconds: float = 1.0,
    max_pass_seconds: float = 30.0,
    cpu_threads: int = 0,
) -> PerformanceProtocol:
    """Return the D8 performance protocol: ``end_to_end`` without the letterbox, with the stage texts."""
    return PerformanceProtocol(
        images=images,
        warmup_passes=warmup_passes,
        passes=passes,
        min_pass_seconds=min_pass_seconds,
        max_pass_seconds=max_pass_seconds,
        cpu_threads=cpu_threads,
        timing_scope="end_to_end",
        excluded_stages=EXCLUDED_STAGES,
        stage_definitions=STAGE_DEFINITIONS,
    )


@dataclass(frozen=True)
class LetterboxedBatch:
    """One batch after the letterbox: the canvases, their metadata and the letterbox time."""

    canvases: tuple[np.ndarray, ...]
    metas: tuple[Any, ...]
    letterbox_seconds: float = 0.0
    """The time of the letterbox calls of this batch. The image load is not in it."""


def letterbox_batches(
    paths: Sequence[Path],
    *,
    batch_size: int,
    onnx_input: Mapping[str, Any],
    load_image: Callable[[Path], np.ndarray] = load_image_bgr,
    clock: Callable[[], float] = time.perf_counter,
) -> list[LetterboxedBatch]:
    """Load and letterbox complete batches one time, outside every timed region.

    The function times each letterbox call. The image load is not in that time.
    """
    target_hw = (int(onnx_input["height"]), int(onnx_input["width"]))
    batches: list[LetterboxedBatch] = []
    for start in range(0, len(paths) - batch_size + 1, batch_size):
        canvases, metas = [], []
        seconds = 0.0
        for path in paths[start : start + batch_size]:
            image = load_image(path)
            started = clock()
            canvas, meta = letterbox(image, target_hw, onnx_input.get("resize"))
            seconds += clock() - started
            canvases.append(canvas)
            metas.append(meta)
        batches.append(LetterboxedBatch(tuple(canvases), tuple(metas), seconds))
    return batches


def letterbox_ms_per_image(batches: Sequence[LetterboxedBatch]) -> float:
    """Return the mean letterbox time per image of *batches*, in milliseconds."""
    images = sum(len(batch.canvases) for batch in batches)
    seconds = sum(batch.letterbox_seconds for batch in batches)
    return round(seconds * 1000.0 / images, 4) if images else 0.0


def stage_timing(
    timing: Mapping[str, Any],
    *,
    stage_providers: Mapping[str, str | None],
    excluded_ms_per_image: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return *timing* with the skellybench stage fields.

    ``stages_ms_per_image`` gets exactly :data:`STAGES`. A stage that the runner did not time is
    ``None``. A stage name that is not in :data:`STAGES` raises ``ValueError``.
    """
    result = dict(timing)
    measured = dict(result.pop("stages_ms_per_image", None) or {})
    unknown = sorted(set(measured) - set(STAGES))
    if unknown:
        raise ValueError(f"unknown timing stages {unknown}; expected {list(STAGES)}")
    result["stages_ms_per_image"] = {stage: measured.get(stage) for stage in STAGES}
    result["stage_providers"] = {stage: stage_providers.get(stage) for stage in STAGES}
    if excluded_ms_per_image is not None:
        result["excluded_ms_per_image"] = dict(excluded_ms_per_image)
    return result


def _write(
    ctx: RunContext,
    family_dir: Path,
    *,
    subject_block: Mapping[str, Any],
    execution: Mapping[str, Any],
    status: str,
    provider: str,
    dataset: Mapping[str, Any] | None = None,
    protocol: Mapping[str, Any] | None = None,
    performance: Mapping[str, Any] | None = None,
    reason: str | None = None,
) -> PerformanceResult:
    report = build_benchmark_report(
        benchmark_type="performance",
        status=status,
        execution=execution,
        subject=subject_block,
        dataset=dataset,
        protocol=protocol,
        performance=performance,
        reason=reason,
        **ctx.blocks,
    )
    path = write_benchmark_report(family_dir, report).json
    return PerformanceResult(str(subject_block["subject_id"]), report["report_id"], path, provider, status, reason)


def _execution_without_session(ctx: RunContext, provider: str, ort: Any) -> dict[str, Any]:
    try:
        return ort_execution(ctx.host, ctx.cuda_devices, provider, bundle=None, ort_module=ort, libraries={})
    except Exception:
        return bare_execution(ctx.host, provider, runtime_version=getattr(ort, "__version__", None))


def _runner(
    ort: Any,
    bundle: Any,
    batches: Sequence[LetterboxedBatch],
    *,
    mode: str,
    normalize: Callable[[np.ndarray], np.ndarray],
    decode: Callable[[Mapping[str, np.ndarray], Sequence[Any]], Any],
    timer: StageTimer,
    device_id: int = 0,
) -> Callable[[int], None]:
    """Return the runner of one mode. The stage boundaries follow :data:`STAGE_DEFINITIONS`."""
    session = bundle.session
    names = [str(output.name) for output in session.get_outputs()]

    def run_device(index: int) -> None:
        batch = batches[index % len(batches)]
        with timer.stage("preprocess"):
            tensor = stack_batch([normalize(canvas) for canvas in batch.canvases])
            binding = session.io_binding()
            # The explicit upload puts the host-to-device copy in preprocess. When the binding
            # device is "cpu", the value stays on the host and nothing is copied.
            value = ort.OrtValue.ortvalue_from_numpy(tensor, bundle.binding_device, device_id)
            binding.bind_ortvalue_input(bundle.input_name, value)
            for name in names:
                binding.bind_output(name, bundle.binding_device)
        with timer.stage("inference"):
            session.run_with_iobinding(binding)
        with timer.stage("postprocess"):
            outputs = dict(zip(names, binding.copy_outputs_to_cpu(), strict=True))
            decode(outputs, batch.metas)

    def run_host(index: int) -> None:
        batch = batches[index % len(batches)]
        with timer.stage("preprocess"):
            tensor = stack_batch([normalize(canvas) for canvas in batch.canvases])
        with timer.stage("inference"):
            raw = session.run(None, {bundle.input_name: tensor})
        with timer.stage("postprocess"):
            decode(dict(zip(names, raw, strict=True)), batch.metas)

    if mode == "device":
        return run_device
    if mode == "host":
        return run_host
    raise ValueError(f"unknown benchmark mode {mode!r}; expected 'device' or 'host'")


def run_benchmark(
    info: ArtifactInfo,
    *,
    ctx: RunContext,
    family_dir: Path,
    image_paths: Sequence[Path],
    providers: Sequence[str],
    modes: Sequence[str],
    protocol: PerformanceProtocol,
    plugin_paths: Mapping[str, str] | None = None,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
    load_image: Callable[[Path], np.ndarray] = load_image_bgr,
) -> list[PerformanceResult]:
    """Benchmark one artifact on each provider. Write one report per provider, also when it fails."""
    spec = info.spec
    adapter, identity = spec.adapter, spec.identity
    subject_block = subject(adapter, identity, spec.batch, spec.precision, info.artifact)
    onnx_input = dict(adapter.onnx_input(identity))
    onnx_decode = dict(adapter.onnx_decode(identity))
    paths, images_block = performance_images(image_paths, count=int(protocol.images), batch_size=spec.batch)
    dataset = dataset_block(adapter, identity, images_block, annotations=False)
    batches = letterbox_batches(paths, batch_size=spec.batch, onnx_input=onnx_input, load_image=load_image)
    excluded = {"letterbox": letterbox_ms_per_image(batches)}
    normalize = make_normalizer(str(onnx_input.get("normalization")), str(onnx_input.get("color_format")))
    protocol_block = protocol.block(batch_size=spec.batch)
    ort = ort_module
    if ort is None:
        import onnxruntime as ort

    results: list[PerformanceResult] = []
    for provider in providers:
        resolution = resolve_provider(provider, plugin_paths=plugin_paths, ort_module=ort)
        if not resolution.available:
            results.append(_write(ctx, family_dir, subject_block=subject_block,
                                  execution=_execution_without_session(ctx, provider, ort),
                                  status="unavailable", provider=provider, reason=resolution.reason))
            continue
        records: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        execution = None
        for mode in modes:
            bundle = decoder = None
            try:
                bundle = create_session(
                    info.path, provider=provider, device_id=0, cpu_threads=protocol.cpu_threads,
                    precision=spec.precision, batch_size=spec.batch, plugin_paths=plugin_paths,
                    resolution=resolution, cache_root=cache_root, ort_module=ort, run_first_inference=True,
                )
                ranks = {str(output.name): len(output.shape) for output in bundle.session.get_outputs()}
                decode_on = decoder_provider(provider)
                decoder = build_decoder(onnx_decode, provider=decode_on, device_id=0, output_ranks=ranks)
                timer = StageTimer()
                runner = _runner(ort, bundle, batches, mode=mode, normalize=normalize, decode=decoder, timer=timer,
                                 device_id=0)
                timing = stage_timing(
                    run_passes(runner, batch_count=len(batches), batch_rows=spec.batch,
                               protocol=protocol.as_dict(), stage_timer=timer),
                    stage_providers={"preprocess": None, "inference": str(bundle.ep_name),
                                     "postprocess": provider_spec(decode_on).ep_name},
                    excluded_ms_per_image=excluded,
                )
                if execution is None:
                    execution = ort_execution(ctx.host, ctx.cuda_devices, provider, bundle=bundle, ort_module=ort)
                records.append({
                    "mode": mode,
                    "timing_scope": protocol.timing_scope,
                    "timing": timing,
                    "session": {
                        "create_ms": round(bundle.create_ms, 3),
                        "first_inference_ms": (round(bundle.first_inference_ms, 3)
                                               if bundle.first_inference_ms is not None else None),
                        "providers": list(bundle.providers),
                        "decode_provider": decode_on,
                    },
                })
            except RunStopError:
                raise
            except Exception as exc:
                failures.append({"mode": mode, "reason": f"{type(exc).__name__}: {exc}"})
            finally:
                runner = bundle = decoder = None
                gc.collect()
        if execution is None:
            execution = _execution_without_session(ctx, provider, ort)
        if records:
            results.append(_write(ctx, family_dir, subject_block=subject_block, execution=execution,
                                  status="measured", provider=provider, dataset=dataset, protocol=protocol_block,
                                  performance={"records": records, "unavailable": failures}))
        else:
            reason = "; ".join(f"{item['mode']}: {item['reason']}" for item in failures) or "no mode ran"
            results.append(_write(ctx, family_dir, subject_block=subject_block, execution=execution,
                                  status="error", provider=provider, reason=reason))
    return results


__all__ = [
    "EXCLUDED_STAGES",
    "LetterboxedBatch",
    "PerformanceResult",
    "STAGES",
    "STAGE_DEFINITIONS",
    "end_to_end_protocol",
    "letterbox_batches",
    "letterbox_ms_per_image",
    "run_benchmark",
    "stage_timing",
]
