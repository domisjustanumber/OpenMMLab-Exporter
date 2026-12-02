"""Host side of the export chain: the raw export in the container, the fp16 file and the hashes.

    uv run python -m openmmlab_exporter.export.chain <output folder>

The command exports each family, size and verification batch as fp32 (in the container) and fp16
(on the host), and prints the SHA-256 of each file as JSON. It reads no dataset.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import onnx
from onnxconverter_common import float16

from openmmlab_exporter.families import FAMILIES, package_name

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO / "docker" / "Dockerfile"
BATCHES = (1, 2, 3, 6)


def file_name(model_id: str, size: str, batch: int, precision: str) -> str:
    return f"{model_id}-{size}_b{batch}_{precision}.onnx"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_ref() -> str:
    """The local image of the export environment (ADR-Z73T)."""
    return f"openmmlab-exporter-v2:df-{sha256(DOCKERFILE)[:12]}"


def raw_export(family: str, size: str, batch: int, path: Path) -> None:
    relative = path.resolve().relative_to(REPO).as_posix()
    subprocess.run([
        "docker", "run", "--rm", "--shm-size", "2g", "-e", "PYTHONPATH=/repo",
        "-v", f"{REPO}:/repo", "-v", f"{REPO / 'weights'}:/weights:ro", image_ref(),
        "python3", "-m", "openmmlab_exporter.export.raw", family, size, str(batch), f"/repo/{relative}",
    ], check=True)


def to_fp16(src: Path, dst: Path) -> None:
    """fp16 copy of an fp32 file. The inputs and the outputs stay float32."""
    onnx.save(float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))


def export_all(out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for family in FAMILIES:
        adapter = importlib.import_module(package_name(family))
        for size in adapter.SIZES:
            for batch in BATCHES:
                fp32 = out / file_name(adapter.MODEL_ID, size, batch, "fp32")
                fp16 = out / file_name(adapter.MODEL_ID, size, batch, "fp16")
                raw_export(family, size, batch, fp32)
                to_fp16(fp32, fp16)
                hashes[fp32.name] = sha256(fp32)
                hashes[fp16.name] = sha256(fp16)
    return hashes


if __name__ == "__main__":
    print(json.dumps(export_all(Path(sys.argv[1])), indent=2))
