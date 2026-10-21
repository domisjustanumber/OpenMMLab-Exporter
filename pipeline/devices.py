"""Link each execution provider to the physical device that it runs on.

This module uses ASD-STE100 Simplified Technical English.

This module does not detect hardware. The facts come from ``skellybench.probes`` through the run
context: ``host.gpus`` (from ``nvidia-smi`` and the OS) and ``cuda_devices`` (from the CUDA driver
API, in CUDA order). The rules:

- Map a CUDA ``device_id`` to a GPU by UUID, never by index. CUDA counts the fastest GPU first.
  ``nvidia-smi`` counts by PCI bus. ``cuda_devices`` gives the UUID of each CUDA index. The UUID must
  be in ``host.gpus``, else the run stops.
- Do not set ``CUDA_DEVICE_ORDER``. The source library and ONNX Runtime use the default order.
- Record only the native libraries of the provider of the pass. One process loads the libraries of
  every pass.
- The source pass runs in the Docker container. Its execution block names the host GPU that has the
  UUID the container reported. :func:`source_execution` builds it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from onnx_runtime.providers import provider_spec, sanitize_provider_options
from skellybench import blocks, ep_slug
from skellybench.probes import local

from .errors import DeviceMismatchError

GPU_PROVIDERS = frozenset({"cuda", "tensorrt_rtx"})
SOURCE_PROVIDER = "torch_cuda"
SOURCE_LABEL = "PyTorch CUDA"
# One process loads the libraries of every pass, so each report lists only the libraries of its
# provider.
PROVIDER_LIBRARIES: dict[str, tuple[str, ...]] = {
    "cpu": (),
    "cuda": ("cudart", "cudnn", "cublas"),
    "tensorrt_rtx": ("tensorrt_rtx", "nvinfer", "cudart"),
    "openvino_gpu": ("openvino",),
}


class DeviceMappingError(DeviceMismatchError):
    """A CUDA device index does not match a GPU of the host."""


def cuda_uuid(cuda_devices: Sequence[Mapping[str, Any]] | None, device_id: int) -> str:
    """Return the ``GPU-...`` UUID of CUDA device *device_id*. Raise when it is not known."""
    if not cuda_devices:
        raise DeviceMappingError(f"no CUDA device is available for CUDA device {device_id}")
    for device in cuda_devices:
        if int(device.get("cuda_index", -1)) == int(device_id) and device.get("uuid"):
            uuid = str(device["uuid"])
            return uuid if uuid.upper().startswith("GPU-") else f"GPU-{uuid}"
    raise DeviceMappingError(f"the CUDA driver does not report a UUID for CUDA device {device_id}")


def mapped_gpu_uuid(host: Mapping[str, Any], cuda_devices: Sequence[Mapping[str, Any]] | None, device_id: int) -> str:
    """Map a CUDA ``device_id`` to a ``host.gpus`` UUID. Raise when no host GPU has that UUID."""
    uuid = cuda_uuid(cuda_devices, device_id)
    if blocks.find_gpu(host, uuid) is None:
        known = [gpu.get("uuid") for gpu in host.get("gpus") or []]
        raise DeviceMappingError(f"CUDA device {device_id} has UUID {uuid}, which matches no host GPU {known}")
    return uuid


def loaded_libraries(provider_key: str) -> dict[str, str | None]:
    """Return the native libraries of *provider_key* that this process loaded.

    Call it after the first inference, when the runtime has loaded its libraries.
    """
    patterns = PROVIDER_LIBRARIES.get(provider_key, ())
    return local.loaded_native_libraries(patterns) if patterns else {}


def _plugin_block(provider_key: str, bundle: Any) -> dict[str, Any] | None:
    spec = provider_spec(provider_key)
    if not spec.plugin_package and not getattr(bundle, "library_path", None):
        return None
    block: dict[str, Any] = {}
    if spec.plugin_package:
        from importlib.metadata import PackageNotFoundError, version

        block["package"] = spec.plugin_package
        try:
            block["version"] = version(spec.plugin_package)
        except PackageNotFoundError:
            block["version"] = None
    if getattr(bundle, "library_path", None):
        block["library"] = Path(str(bundle.library_path)).name
    if getattr(bundle, "registration_name", None):
        block["registration_name"] = str(bundle.registration_name)
    return block


def _openvino_gpu(host: Mapping[str, Any], ort: Any) -> tuple[str | None, str | None]:
    """Return ``(host GPU UUID, device name)`` of the OpenVINO GPU device that ORT lists.

    The match uses the vendor and the PCI device ID, because OpenVINO does not report a UUID.
    """
    for device in getattr(ort, "get_ep_devices", lambda: [])():
        metadata = dict(getattr(device, "ep_metadata", {}) or {})
        if not str(metadata.get("ov_device", "")).startswith("GPU"):
            continue
        hardware = getattr(device, "device", None)
        device_id = getattr(hardware, "device_id", None)
        description = dict(getattr(hardware, "metadata", {}) or {}).get("Description")
        for gpu in host.get("gpus") or []:
            if gpu.get("vendor") != "intel":
                continue
            if device_id is None or f"DEV_{int(device_id):04X}" in str(gpu.get("uuid") or "").upper():
                return gpu.get("uuid"), description or gpu.get("name")
        return None, description
    intel = [gpu for gpu in host.get("gpus") or [] if gpu.get("vendor") == "intel"]
    return (intel[0].get("uuid"), intel[0].get("name")) if len(intel) == 1 else (None, None)


def ort_execution(
    host: Mapping[str, Any],
    cuda_devices: Sequence[Mapping[str, Any]] | None,
    provider_key: str,
    *,
    bundle: Any | None = None,
    device_id: int = 0,
    ort_module: Any | None = None,
    libraries: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Return the ``execution`` block of an ONNX Runtime provider.

    Give *bundle* (a session bundle) when the session started. The block then records the options,
    the plugin and the loaded libraries. Without it (a provider that did not start), the block names
    only the device.
    """
    ort = ort_module
    if ort is None:
        import onnxruntime as ort
    spec = provider_spec(provider_key)
    gpu_uuid = device_name = None
    device_kind = "cpu"
    if provider_key in GPU_PROVIDERS:
        device_kind = "gpu"
        gpu_uuid = mapped_gpu_uuid(host, cuda_devices, device_id)
    elif provider_key == "openvino_gpu":
        device_kind = "gpu"
        gpu_uuid, device_name = _openvino_gpu(host, ort)
    options = sanitize_provider_options(getattr(bundle, "provider_options", {}) or {}) if bundle else {}
    if libraries is None:
        libraries = loaded_libraries(provider_key) if bundle is not None else None
    return blocks.build_execution(
        host=host,
        runtime="onnxruntime",
        runtime_version=getattr(ort, "__version__", None),
        provider_key=provider_key,
        provider_slug=ep_slug(provider_key),
        provider_label=spec.label,
        ep_name=str(getattr(bundle, "ep_name", None) or spec.ep_name),
        device_kind=device_kind,
        gpu_uuid=gpu_uuid,
        ep_device_id=device_id if provider_key in GPU_PROVIDERS else None,
        device_name=device_name,
        options=options,
        plugin=_plugin_block(provider_key, bundle) if bundle is not None else None,
        loaded_libraries=libraries,
    )


def bare_execution(host: Mapping[str, Any], provider_key: str, *, runtime_version: str | None = None) -> dict[str, Any]:
    """Return an ``execution`` block without a device mapping, for a provider that did not start."""
    spec = provider_spec(provider_key)
    return blocks.build_execution(
        host=host,
        runtime="onnxruntime",
        runtime_version=runtime_version,
        provider_key=provider_key,
        provider_slug=ep_slug(provider_key),
        provider_label=spec.label,
        ep_name=spec.ep_name,
        device_kind="cpu" if provider_key == "cpu" else "gpu",
    )


def source_execution(
    host: Mapping[str, Any],
    gpu_uuid: str | None,
    *,
    runtime_version: str | None = None,
    device_index: int = 0,
) -> dict[str, Any]:
    """Return the ``execution`` block of a source pass on ``cuda:<device_index>`` in the container.

    *gpu_uuid* is the UUID of the host GPU that the container used. ``None`` gives a block for a pass
    that did not run.
    """
    return blocks.build_execution(
        host=host,
        runtime="pytorch",
        runtime_version=runtime_version,
        provider_key=SOURCE_PROVIDER,
        provider_slug=ep_slug(SOURCE_PROVIDER),
        provider_label=SOURCE_LABEL,
        ep_name=f"torch cuda:{device_index}",
        device_kind="gpu",
        gpu_uuid=gpu_uuid,
        ep_device_id=device_index,
        options={},
        extra_drivers={"location": "docker container"},
    )


__all__ = [
    "DeviceMappingError",
    "GPU_PROVIDERS",
    "PROVIDER_LIBRARIES",
    "SOURCE_LABEL",
    "SOURCE_PROVIDER",
    "bare_execution",
    "cuda_uuid",
    "loaded_libraries",
    "mapped_gpu_uuid",
    "ort_execution",
    "source_execution",
]
