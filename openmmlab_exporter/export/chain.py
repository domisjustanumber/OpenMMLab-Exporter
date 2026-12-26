"""Host side of the export chain: the raw export in the container, the fp16 file, the hashes and the lineage.

    uv run python -m openmmlab_exporter.export.chain <export root> <clean scratch folder> [<family> ...]

The command exports each named family, or each family of ``FAMILIES``. It exports each size and
verification batch as fp32 (in the container) and fp16 (on the host), two times: into the clean
scratch folder, then into the export root. Each SHA-256 must be equal in the two exports. Then it
writes `lineage.json` in the sidecar folder of each family (ADR-CQ20). It reads no dataset.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import onnx
from onnxconverter_common import float16

from openmmlab_exporter.families import FAMILIES, package_name

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO / "docker" / "Dockerfile"
BATCHES = (1, 2, 3, 6)
FP16_SETTINGS = {"keep_io_types": True}
CONTAINERS = 3  # the export containers that run at the same time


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


def fp16_settings(adapter, size: str) -> dict:
    """The converter settings of a size. The nodes of the two block lists of the adapter stay float32 (ADR-CQ20 item 2)."""
    blocked = [*getattr(adapter, "FP16_NODE_BLOCK_LIST", ()), *getattr(adapter, "FP16_SIZE_BLOCK_LIST", {}).get(size, ())]
    return {**FP16_SETTINGS, "node_block_list": blocked} if blocked else FP16_SETTINGS


def to_fp16(src: Path, dst: Path, settings: dict = FP16_SETTINGS) -> None:
    """fp16 copy of an fp32 file. The inputs and the outputs stay float32. No value_info (ADR-CQ20)."""
    model = onnx.load(str(src))
    # The converter ignores a name that is not in the graph.
    if missing := set(settings.get("node_block_list", ())) - {n.name for n in model.graph.node}:
        raise ValueError(f"{src.name}: no node has the name {sorted(missing)}")
    model = float16.convert_float_to_float16(model, **settings)
    # static-batch-v1 fails its strict shape check on the converter's value_info (shape vectors of length B).
    model.graph.ClearField("value_info")
    onnx.save(model, str(dst))


def export_all(out: Path, families=FAMILIES) -> list[Path]:
    """Export every file into ``out/<sidecar folder>/`` and return the paths."""
    jobs = []
    for family in families:
        adapter = importlib.import_module(package_name(family))
        folder = out / adapter.FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        for size in adapter.SIZES:
            for batch in BATCHES:
                fp32 = folder / file_name(adapter.MODEL_ID, size, batch, "fp32")
                fp16 = folder / file_name(adapter.MODEL_ID, size, batch, "fp16")
                jobs.append((family, size, batch, fp32, fp16))

    def run(job) -> None:
        family, size, batch, fp32, fp16 = job
        raw_export(family, size, batch, fp32)
        to_fp16(fp32, fp16, fp16_settings(importlib.import_module(package_name(family)), size))

    with ThreadPoolExecutor(CONTAINERS) as pool:
        list(pool.map(run, jobs))
    return [path for job in jobs for path in job[3:]]


def lineage_record(adapter, size: str, batch: int, precision: str, path: Path) -> dict:
    """The lineage values of one ONNX file (exporter guide, "Lineage")."""
    model = onnx.load(str(path), load_external_data=False)
    values = adapter.SIZES[size]
    return {
        "family": adapter.MODEL_ID,
        "size": size,
        "precision": precision,
        "batch": batch,
        "file": path.name,
        "library": adapter.LIBRARY,
        "config_library": getattr(adapter, "CONFIG_LIBRARY", adapter.LIBRARY),
        "config": values["config"],
        "checkpoint_url": values["url"],
        "checkpoint_sha256": values["sha256"],
        "export_tool": {"name": model.producer_name, "version": model.producer_version},
        "export_image": image_ref(),
        "opset": next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
        "ir_version": model.ir_version,
        "graph_changes": [{"entry": k, "change": v} for k, v in adapter.GRAPH_CHANGES.items()],
        "fp16_conversion": (
            {"tool": "onnxconverter-common", "version": version("onnxconverter-common"),
             "call": "float16.convert_float_to_float16", "settings": fp16_settings(adapter, size),
             "after": ["remove graph.value_info"]}
            if precision == "fp16" else None
        ),
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        # Decided by the batch-conversion check of phase 2b; until then null.
        "published": None,
    }


def write_lineage(root: Path, families=FAMILIES) -> None:
    """Write ``lineage.json`` in the sidecar folder of each family under the export root."""
    for family in families:
        adapter = importlib.import_module(package_name(family))
        folder = root / adapter.FOLDER
        records = [
            lineage_record(adapter, size, batch, precision,
                           folder / file_name(adapter.MODEL_ID, size, batch, precision))
            for size in adapter.SIZES for batch in BATCHES for precision in ("fp32", "fp16")
        ]
        text = json.dumps({"files": records}, indent=2) + "\n"
        (folder / "lineage.json").write_text(text, encoding="utf-8", newline="\n")


def differing(first: list[Path], second: list[Path]) -> list[str]:
    """The names of the files whose SHA-256 differs between two exports of the same files."""
    return [a.name for a, b in zip(first, second, strict=True) if sha256(a) != sha256(b)]


def main(root: Path, scratch: Path, families=FAMILIES) -> None:
    if scratch.exists():
        sys.exit(f"the scratch folder must not exist: {scratch}")
    first, second = export_all(scratch, families), export_all(root, families)
    if bad := differing(first, second):
        sys.exit(f"determinism check failed: {bad}")
    write_lineage(root, families)
    print(f"{len(second)} files, two equal exports; lineage written")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or FAMILIES)
