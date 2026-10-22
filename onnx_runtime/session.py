"""ONNX Runtime session creation with explicit provider selection.

Every session starts with ``onnxruntime.preload_dlls()``.
Without torch on the host, the CUDA provider cannot load ``cublasLt64_13.dll`` otherwise.
The provider check is strict.
A session whose providers do not include the requested one raises an error.
This module never falls back to the CPU provider silently.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .providers import (
    ProviderResolution,
    is_openvino_gpu,
    provider_options,
    provider_spec,
    resolve_provider,
    unregister_provider,
)


@dataclass(frozen=True)
class SessionBundle:
    """A session plus the runtime metadata a report needs."""

    session: Any
    input_name: str
    ep_name: str
    providers: list[str]
    provider_options: dict[str, Any]
    create_ms: float
    first_inference_ms: float | None
    binding_device: str
    library_path: str | None = None
    registration_name: str | None = None


def preload_dlls(ort: Any) -> None:
    """Call ``ort.preload_dlls()`` when this onnxruntime build has it."""
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        preload()


def _session_options(ort: Any, *, provider: str, cpu_threads: int) -> Any:
    options = ort.SessionOptions()
    if cpu_threads > 0:
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = cpu_threads
    if provider == "openvino_gpu":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def create_session(
    artifact: str | Path | bytes,
    *,
    provider: str,
    device_id: int = 0,
    cpu_threads: int = 0,
    precision: str = "fp32",
    batch_size: int = 1,
    plugin_paths: Mapping[str, str] | None = None,
    resolution: ProviderResolution | None = None,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
    run_first_inference: bool = True,
) -> SessionBundle:
    """Create an ONNX Runtime session on the requested provider.

    Args:
        artifact: ONNX model path, or serialized model bytes.
        provider: canonical provider key (``cpu``, ``openvino_gpu``, ``cuda``, ``tensorrt_rtx``).
        device_id: CUDA device index. The option is left out for device 0, the provider default.
        cpu_threads: ORT intra/inter-op threads. ``0`` keeps the defaults.
        precision: used for OpenVINO precision hints.
        batch_size: used for OpenVINO performance hints and the first inference.
        plugin_paths: explicit EP plugin DLL paths keyed by provider.
        resolution: pre-resolved provider registration, if the caller already has it.
        cache_root: optional cache root for provider caches.
        ort_module: injected onnxruntime module for tests.
        run_first_inference: time a first inference separately.

    Raises:
        RuntimeError: when the provider is unavailable, or when the session does not use it.
    """
    if isinstance(artifact, (bytes, bytearray)):
        model: str | bytes = bytes(artifact)
    else:
        artifact_path = Path(artifact)
        if not artifact_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {artifact_path}")
        model = str(artifact_path)
    spec = provider_spec(provider)
    ort = ort_module
    if ort is None:
        import onnxruntime as ort
    preload_dlls(ort)

    info = resolution or resolve_provider(provider, plugin_paths=plugin_paths, ort_module=ort)
    if not info.available:
        raise RuntimeError(f"{provider}: {info.reason}")

    ep_name = info.ep_name or spec.ep_name
    options = provider_options(
        provider,
        precision=precision,
        batch_size=batch_size,
        cache_root=cache_root,
    )
    if provider == "cuda" and device_id != 0:
        # Set "device_id" only for a non-default device. ORT 1.31 warns "No registered plugin EP
        # device found" when "device_id" is set for the built-in CUDA provider, even for device 0,
        # which is the default. Do not lower the ORT log level to hide this.
        options["device_id"] = str(device_id)
    session_options = _session_options(ort, provider=provider, cpu_threads=cpu_threads)

    started = time.perf_counter()
    use_device_api = provider in {"openvino_gpu", "tensorrt_rtx"} or (
        provider == "cuda" and info.library_path is not None
    )
    if use_device_api:
        devices = [
            device
            for device in getattr(ort, "get_ep_devices", lambda: [])()
            if str(getattr(device, "ep_name", None)) == ep_name
        ]
        if provider == "openvino_gpu":
            # The OpenVINO plugin also lists the CPU as a device. With more than one device it uses
            # the first one, so a CPU listed first would run the iGPU pass on the CPU. Pass the GPU
            # only. Passing both devices also makes ORT warn about a duplicate "load_config".
            devices = [device for device in devices if is_openvino_gpu(device)][:1]
        if not devices:
            unregister_provider(provider, info)
            kind = "GPU device" if provider == "openvino_gpu" else "device"
            raise RuntimeError(f"no {ep_name} {kind} available")
        session_options.add_provider_for_devices(devices, options)
        session = ort.InferenceSession(model, sess_options=session_options)
    elif provider == "cpu":
        session = ort.InferenceSession(
            model,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
    else:
        session = ort.InferenceSession(
            model,
            sess_options=session_options,
            providers=[(ep_name, options), "CPUExecutionProvider"],
        )
    providers = list(session.get_providers())
    if ep_name not in providers:
        unregister_provider(provider, info)
        raise RuntimeError(f"{ep_name} was requested but the session fell back to {providers}")
    create_ms = (time.perf_counter() - started) * 1000.0

    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    first_inference_ms: float | None = None
    if run_first_inference:
        shape = [
            int(dimension) if isinstance(dimension, int) else batch_size
            for dimension in input_meta.shape
        ]
        dummy = np.zeros(shape, dtype=np.float32)
        if dummy.shape and dummy.shape[0] != batch_size:
            dummy = np.zeros((batch_size, *dummy.shape[1:]), dtype=np.float32)
        started = time.perf_counter()
        session.run(None, {input_name: dummy})
        first_inference_ms = (time.perf_counter() - started) * 1000.0

    return SessionBundle(
        session=session,
        input_name=input_name,
        ep_name=ep_name,
        providers=providers,
        provider_options=options,
        create_ms=create_ms,
        first_inference_ms=first_inference_ms,
        binding_device="cuda" if provider in {"cuda", "tensorrt_rtx"} else "cpu",
        library_path=info.library_path,
        registration_name=info.registration_name,
    )


__all__ = ["SessionBundle", "create_session", "preload_dlls"]
