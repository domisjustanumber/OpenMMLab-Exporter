"""In-container environment collector (runs inside the openmmlab-exporter image).

Writes env.json: package versions (mmdeploy/mmdet/mmpose/...), GPU details.
Merged host-side into every per-variant report's environment block.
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


def collect() -> dict:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "gpu": _gpu_info(),
    }


def write_env(out_path: str | Path) -> dict:
    payload = collect()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    payload = write_env(args.out)
    print(f"wrote env json: {args.out}")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
