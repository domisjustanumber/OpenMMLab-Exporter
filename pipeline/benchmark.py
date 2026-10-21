"""Performance benchmarks: one report for each artifact and execution provider (D8).

This module uses ASD-STE100 Simplified Technical English.

Timing scope ``end_to_end`` (D8, decision 0018): each timed batch does the preprocessing after the
letterbox (normalize and stack), the inference and the sidecar decode at the run-time threshold. The
letterbox resize runs one time before the passes, outside the timed region. The protocol records it
as ``excluded_stages: ["letterbox"]``. ``onnx_runtime.throughput.StageTimer`` splits the time into
``preprocess``, ``inference`` and ``decode``.

Two modes:

- ``host``: ``session.run`` with numpy input and output.
- ``device``: IO binding with the outputs on the device of the provider, then one copy to the host
  for the decode.

A provider that is not available writes an ``unavailable`` report. A provider whose modes all fail
writes an ``error`` report. A CPU timing never replaces another provider.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from onnx_runtime.preprocess import letterbox, load_image_bgr, make_normalizer, stack_batch
from onnx_runtime.providers import resolve_provider
from onnx_runtime.session import create_session
from onnx_runtime.throughput import StageTimer, run_passes
from skellybench import PerformanceProtocol, build_benchmark_report, write_benchmark_report

from .accuracy import subject
from .artifacts import ArtifactInfo
from .coco_dataset import performance_images
from .decoders import build_decoder, decoder_provider
from .devices import bare_execution, ort_execution
from .errors import RunStopError
from .run_context import RunContext

LOGGER = logging.getLogger("openmmlab_exporter")
EXCLUDED_STAGES = ("letterbox",)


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
    """Return the D8 performance protocol: ``end_to_end`` without the letterbox."""
    return PerformanceProtocol(
        images=images,
        warmup_passes=warmup_passes,
        passes=passes,
        min_pass_seconds=min_pass_seconds,
        max_pass_seconds=max_pass_seconds,
        cpu_threads=cpu_threads,
        timing_scope="end_to_end",
        excluded_stages=EXCLUDED_STAGES,
    )


@dataclass(frozen=True)
class LetterboxedBatch:
    """One batch after the letterbox: the canvases and their metadata."""

    canvases: tuple[np.ndarray, ...]
    metas: tuple[Any, ...]


def letterbox_batches(
    paths: Sequence[Path],
    *,
    batch_size: int,
    onnx_input: Mapping[str, Any],
    load_image: Callable[[Path], np.ndarray] = load_image_bgr,
) -> list[LetterboxedBatch]:
    """Load and letterbox complete batches one time, outside every timed region."""
    target_hw = (int(onnx_input["height"]), int(onnx_input["width"]))
    batches: list[LetterboxedBatch] = []
    for start in range(0, len(paths) - batch_size + 1, batch_size):
        canvases, metas = [], []
        for path in paths[start : start + batch_size]:
            canvas, meta = letterbox(load_image(path), target_hw, onnx_input.get("resize"))
            canvases.append(canvas)
            metas.append(meta)
        batches.append(LetterboxedBatch(tuple(canvases), tuple(metas)))
    return batches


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
) -> Callable[[int], None]:
    session = bundle.session
    names = [str(output.name) for output in session.get_outputs()]

    def infer(tensor: np.ndarray) -> dict[str, np.ndarray]:
        if mode == "device":
            binding = session.io_binding()
            binding.bind_cpu_input(bundle.input_name, tensor)
            for name in names:
                binding.bind_output(name, bundle.binding_device)
            session.run_with_iobinding(binding)
            return dict(zip(names, binding.copy_outputs_to_cpu(), strict=True))
        return dict(zip(names, session.run(None, {bundle.input_name: tensor}), strict=True))

    def run(index: int) -> None:
        batch = batches[index % len(batches)]
        with timer.stage("preprocess"):
            tensor = stack_batch([normalize(canvas) for canvas in batch.canvases])
        with timer.stage("inference"):
            outputs = infer(tensor)
        with timer.stage("decode"):
            decode(outputs, batch.metas)

    return run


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
    paths, dataset = performance_images(image_paths, count=int(protocol.images), batch_size=spec.batch)
    batches = letterbox_batches(paths, batch_size=spec.batch, onnx_input=onnx_input, load_image=load_image)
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
                runner = _runner(ort, bundle, batches, mode=mode, normalize=normalize, decode=decoder, timer=timer)
                timing = run_passes(runner, batch_count=len(batches), batch_rows=spec.batch,
                                    protocol=protocol.as_dict(), stage_timer=timer)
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
    "end_to_end_protocol",
    "letterbox_batches",
    "run_benchmark",
]
