"""In-container environment collector (runs inside the openmmlab-exporter image).

Writes env.json: package versions (mmdeploy/mmdet/mmpose/...), GPU details.
Merged host-side into every per-variant report's environment block.

The container runs Python 3.8: keep this file 3.8-compatible. Optional flags: ``--all-packages``
adds every installed distribution; ``--gpu-uuid`` adds the UUID of CUDA device 0 (CUDA driver API,
``ctypes``) and the cuDNN version from torch. Without the flags the output is as before.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGES = ("mmdeploy", "mmdet", "mmpose", "mmengine", "mmcv", "onnx", "onnxruntime", "numpy")


def _package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_info() -> dict | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        name = torch.cuda.get_device_name(0)
        cuda_version = getattr(torch.version, "cuda", None)
    except Exception:
        name, cuda_version = None, None
    driver = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0 and result.stdout.strip():
            driver = result.stdout.splitlines()[0].strip()
    except Exception:
        driver = None
    if name is None and driver is None:
        return None
    return {"device": 0, "name": name, "cuda_version": cuda_version, "driver_version": driver}


def all_package_versions() -> dict:
    """Every installed distribution and its version, sorted by name."""
    versions = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            versions[str(name)] = distribution.version
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def cuda_device_uuid(index: int = 0) -> str | None:
    """UUID of a CUDA device through the CUDA driver API, as ``GPU-xxxxxxxx-xxxx-...``.

    Uses ``ctypes`` and ``libcuda.so.1`` only (no torch: torch 2.0 has no ``uuid`` property).
    These are the same calls as the skellybench probe: ``cuInit``, ``cuDeviceGet`` and
    ``cuDeviceGetUuid_v2``. Returns ``None`` when there is no driver or the call fails.
    """
    import ctypes

    try:
        library = ctypes.CDLL("libcuda.so.1")
        if library.cuInit(0) != 0:
            return None
        device = ctypes.c_int()
        if library.cuDeviceGet(ctypes.byref(device), index) != 0:
            return None
        raw = (ctypes.c_ubyte * 16)()
        if library.cuDeviceGetUuid_v2(raw, device) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return format_gpu_uuid(bytes(raw))


def format_gpu_uuid(raw: bytes) -> str:
    """Format 16 UUID bytes as ``GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`` (as nvidia-smi does)."""
    digits = raw.hex()
    return "GPU-%s-%s-%s-%s-%s" % (digits[:8], digits[8:12], digits[12:16], digits[16:20], digits[20:])


def _cudnn_version() -> int | None:
    try:
        import torch

        return int(torch.backends.cudnn.version())
    except Exception:
        return None


def collect(*, all_packages: bool = False, gpu_uuid: bool = False) -> dict:
    payload = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "gpu": _gpu_info(),
    }
    if all_packages:
        payload["all_packages"] = all_package_versions()
    if gpu_uuid:
        payload["gpu_uuid"] = cuda_device_uuid(0)
        payload["cudnn_version"] = _cudnn_version()
    return payload


def write_env(out_path: str | Path, *, all_packages: bool = False, gpu_uuid: bool = False) -> dict:
    payload = collect(all_packages=all_packages, gpu_uuid=gpu_uuid)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--all-packages", action="store_true", help="list every installed distribution")
    parser.add_argument("--gpu-uuid", action="store_true", help="add the UUID of CUDA device 0 and the cuDNN version")
    args = parser.parse_args()
    payload = write_env(args.out, all_packages=args.all_packages, gpu_uuid=args.gpu_uuid)
    print(f"wrote env json: {args.out}")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
