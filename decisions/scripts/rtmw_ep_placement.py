"""Node placement of the ``rtmw-wholebody133`` artifacts on an ONNX Runtime plugin EP (ADR-69KK).

This file uses ASD-STE100 Simplified Technical English.

The script does the placement check that the skellytracker hardware and EP session asked for. It
registers one plugin EP, selects its GPU device and makes one session for each ONNX file. The session
option ``session.record_ep_graph_assignment_info`` is ``1``. The script then counts the nodes of
``get_provider_graph_assignment_info()`` for each EP. The gate: no node of a file is on
``CPUExecutionProvider``.

Environment. The script does not run in the project environment. The project has
``onnxruntime-gpu``, and a plugin EP needs the ``onnxruntime`` core package (skellytracker ADR-MWY9).
Run it from the repository root in an isolated environment:

```text
uv run --no-project --python 3.12 --with onnxruntime==1.31.0 --with onnx==1.23.2 \
    --with <wheel of onnxruntime-ep-cuda13 0.3.0> \
    --with "nvidia-cuda-runtime>=13,<14" --with "nvidia-cublas>=13,<14" \
    --with "nvidia-cufft>=12,<13" --with "nvidia-curand>=10.4" --with nvidia-cudnn-cu13 \
    python -I decisions/scripts/rtmw_ep_placement.py --ep cuda

uv run --no-project --python 3.12 --with onnxruntime==1.31.0 --with onnx==1.23.2 \
    --with onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.0 \
    python -I decisions/scripts/rtmw_ep_placement.py --ep trt-rtx
```

``onnxruntime-ep-cuda13`` 0.3.0 is not on PyPI or on ``pypi.nvidia.com``. Its wheel holds only the
plugin DLL. The DLL needs the CUDA 13 runtime DLLs. The script loads the DLLs of the ``nvidia``
packages of the environment before it registers the plugin.

The script reads the files of ``exports/detectors/keypoint_detectors/rtmw/wholebody133/`` and writes
one JSON file to ``--out``. It changes nothing else. The results give paths relative to the
repository.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import glob
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import onnx
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
EXPORTS = REPO / "exports" / "detectors" / "keypoint_detectors" / "rtmw" / "wholebody133"
DEFAULT_OUT = REPO / "plans" / "handover" / "model-rtmw-wholebody133@openmmlab-exporter" / "placement"
SIZES = ("m", "l-256", "x-256", "l-384", "x-384")
BATCHES = (1, 2, 3, 6)
PRECISIONS = ("fp32", "fp16")
PLUGINS = {"cuda": "onnxruntime-ep-cuda13", "trt-rtx": "onnxruntime-ep-nv-tensorrt-rtx-cu13"}
GATE = "each file: zero nodes on CPUExecutionProvider (the request of the skellytracker hardware and EP session)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def load_nvidia_dlls() -> list[str]:
    """Load the DLLs of the ``nvidia`` packages, so that the plugin DLL finds them. Return the file names."""
    try:
        import nvidia  # noqa: PLC0415 (namespace package of the CUDA runtime wheels)
    except ImportError:
        return []
    folders = sorted({os.path.dirname(path) for root in list(nvidia.__path__)
                      for path in glob.glob(os.path.join(root, "**", "*.dll"), recursive=True)})
    os.environ["PATH"] = os.pathsep.join([*folders, os.environ.get("PATH", "")])
    for folder in folders:
        os.add_dll_directory(folder)
    loaded: list[str] = []
    for _ in range(3):  # a DLL can need another DLL of a later folder
        for folder in folders:
            for path in sorted(glob.glob(os.path.join(folder, "*.dll"))):
                if os.path.basename(path) in loaded:
                    continue
                try:
                    ctypes.WinDLL(path)
                except OSError:
                    continue
                loaded.append(os.path.basename(path))
    return sorted(loaded)


def plugin_library(distribution: str) -> Path:
    """Return the ``onnxruntime_providers_*`` library of the plugin distribution."""
    files = importlib.metadata.files(distribution) or []
    hits = [file for file in files if file.name.lower().startswith("onnxruntime_providers_")
            and file.suffix.lower() in (".dll", ".so")]
    if len(hits) != 1:
        raise SystemExit(f"{distribution}: expected one provider library, found {[str(h) for h in hits]}")
    return Path(hits[0].locate()).resolve()


def artifact_paths(sizes: list[str], batches: list[int]) -> list[Path]:
    paths = [EXPORTS / f"rtmw-wholebody133-{size}_b{batch}_{precision}.onnx"
             for size in sizes for batch in batches for precision in PRECISIONS]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"missing artifacts: {missing}")
    return paths


def placement(path: Path, device) -> dict:
    options = ort.SessionOptions()
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    options.add_provider_for_devices([device], {})
    session = ort.InferenceSession(str(path), sess_options=options)
    counts: collections.Counter[str] = collections.Counter()
    cpu_ops: collections.Counter[str] = collections.Counter()
    for item in session.get_provider_graph_assignment_info():
        for node in item.get_nodes():
            counts[item.ep_name] += 1
            if item.ep_name == "CPUExecutionProvider":
                cpu_ops[node.op_type] += 1
    del session
    model = onnx.load(str(path), load_external_data=False)
    opset = next(entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx"))
    return {
        "path": path.relative_to(REPO).as_posix(),
        "sha256": sha256_file(path),
        "opset": opset,
        "ir_version": model.ir_version,
        "graph_nodes": len(model.graph.node),
        "counts": dict(sorted(counts.items())),
        "cpu_nodes": counts.get("CPUExecutionProvider", 0),
        "cpu_op_types": dict(sorted(cpu_ops.items())),
        "pass": counts.get("CPUExecutionProvider", 0) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ep", choices=sorted(PLUGINS), required=True)
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    parser.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    distribution = PLUGINS[args.ep]
    nvidia_dlls = load_nvidia_dlls()
    library = plugin_library(distribution)
    ort.register_execution_provider_library(args.ep, str(library))
    devices = [device for device in ort.get_ep_devices()
               if device.ep_name != "CPUExecutionProvider" and device.device.type == ort.OrtHardwareDeviceType.GPU]
    if len(devices) != 1:
        raise SystemExit(f"expected one GPU device of the plugin, found {[d.ep_name for d in devices]}")
    device = devices[0]

    files = [placement(path, device) for path in artifact_paths(args.sizes, args.batches)]
    for record in files:
        print(f"{Path(record['path']).name}: opset {record['opset']} {record['counts']} "
              f"cpu_op_types={record['cpu_op_types']} pass={record['pass']}")
    script = Path(__file__).resolve().relative_to(REPO).as_posix()
    blob = git("hash-object", script)
    head_blob = git("rev-parse", f"HEAD:{script}")
    results = {
        "script": script,
        "script_committed_unchanged": bool(head_blob) and blob == head_blob,
        "repo": {"commit": git("rev-parse", "HEAD"), "tracked_changes": bool(git("status", "--porcelain", "-uno"))},
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate": GATE,
        "environment": {
            "python": sys.version.split()[0],
            "onnxruntime": ort.__version__,
            "plugin": {"distribution": distribution, "version": importlib.metadata.version(distribution),
                       "library": library.name, "library_sha256": sha256_file(library)},
            "ep_name": device.ep_name,
            "device": {"vendor": device.device.vendor, "vendor_id": device.device.vendor_id,
                       "device_id": device.device.device_id},
            "nvidia_dlls_loaded": len(nvidia_dlls),
            "onnx": onnx.__version__,
        },
        "files": files,
        "summary": {"files": len(files), "files_pass": sum(r["pass"] for r in files),
                    "cpu_nodes_total": sum(r["cpu_nodes"] for r in files),
                    "all_pass": all(r["pass"] for r in files)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"placement-{args.ep}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"]))
    print(f"wrote {out_path.relative_to(REPO).as_posix() if out_path.is_relative_to(REPO) else out_path.name} "
          f"sha256 {sha256_file(out_path)}")
    return 0 if results["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
