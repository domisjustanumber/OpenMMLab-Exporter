"""Host side of the export chain: the raw export in the container, the fp16 file, the hashes and the lineage.

    uv run python -m openmmlab_exporter.export.chain <export root> <clean scratch folder> [<family> ...]

The command exports each named family, or each family of ``FAMILIES``. It exports each size and
verification batch as fp32 (in the container) and fp16 (on the host), two times, into two folders of
the clean scratch folder. Each SHA-256 must be equal in the two exports. Only then it moves the files of
the second export into the export root, with `lineage.json` of each family (ADR-5D61). A failure before
that leaves the export root as it was. The command reads no dataset.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import onnx
from onnxconverter_common import float16

from openmmlab_exporter import families as fam
from openmmlab_exporter import lineage
from openmmlab_exporter.export import container
from openmmlab_exporter.export.container import CONTAINERS, image_ref
from openmmlab_exporter.families import FAMILIES
from openmmlab_exporter.repo import REPO, sha256

BATCHES = (1, 2, 3, 6)
FP16_SETTINGS = {"keep_io_types": True}


def file_name(model_id: str, size: str, batch: int, precision: str) -> str:
    return f"{model_id}-{size}_b{batch}_{precision}.onnx"


def raw_export(family: str, size: str, batch: int, path: Path) -> None:
    container.run("openmmlab_exporter.export.raw", family, size, batch, path)


def fp16_settings(adapter, size: str) -> dict:
    """The converter settings of a size. The nodes of the two block lists of the adapter stay float32 (ADR-5D61 item 2)."""
    blocked = [*adapter.FP16_NODE_BLOCK_LIST, *adapter.FP16_SIZE_BLOCK_LIST.get(size, ())]
    return {**FP16_SETTINGS, "node_block_list": blocked} if blocked else FP16_SETTINGS


def to_fp16(src: Path, dst: Path, settings: dict = FP16_SETTINGS) -> None:
    """fp16 copy of an fp32 file. The inputs and the outputs stay float32. No value_info (ADR-5D61)."""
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
        adapter = fam.adapter(family)
        folder = out / adapter.FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        for size in adapter.SIZES:
            for batch in BATCHES:
                fp32 = folder / file_name(adapter.MODEL_ID, size, batch, "fp32")
                fp16 = folder / file_name(adapter.MODEL_ID, size, batch, "fp16")
                jobs.append((family, size, batch, fp32, fp16, fp16_settings(adapter, size)))

    def run(job) -> None:
        family, size, batch, fp32, fp16, settings = job
        raw_export(family, size, batch, fp32)
        to_fp16(fp32, fp16, settings)

    with ThreadPoolExecutor(CONTAINERS) as pool:
        list(pool.map(run, jobs))
    return [path for job in jobs for path in job[3:5]]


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
        "config_library": adapter.CONFIG_LIBRARY,
        "config": values["config"],
        "checkpoint_url": adapter.WEIGHTS_URL + values["checkpoint"],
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
    """Write ``lineage.json`` in the sidecar folder of each family under ``root``."""
    for family in families:
        adapter = fam.adapter(family)
        folder = root / adapter.FOLDER
        lineage.save(folder, [
            lineage_record(adapter, size, batch, precision,
                           folder / file_name(adapter.MODEL_ID, size, batch, precision))
            for size in adapter.SIZES for batch in BATCHES for precision in ("fp32", "fp16")
        ])


def differing(first: list[Path], second: list[Path]) -> list[str]:
    """The names of the files whose SHA-256 differs between two exports of the same files."""
    return [a.name for a, b in zip(first, second, strict=True) if sha256(a) != sha256(b)]


def wrong_checkpoints(families=FAMILIES) -> list[str]:
    """The checkpoints in ``weights/`` whose SHA-256 is not that of the adapter. The lineage names the SHA-256 of the adapter."""
    values = {v["checkpoint"]: v["sha256"] for f in families for v in fam.adapter(f).SIZES.values()}
    return [name for name, digest in values.items() if sha256(REPO / "weights" / name) != digest]


def main(root: Path, scratch: Path, families=FAMILIES) -> None:
    if scratch.exists():
        sys.exit(f"the scratch folder must not exist: {scratch}")
    if wrong := wrong_checkpoints(families):
        sys.exit(f"these files of weights/ do not have the SHA-256 of their adapter: {wrong}")
    checked = scratch / "second"
    first, second = export_all(scratch / "first", families), export_all(checked, families)
    if bad := differing(first, second):
        sys.exit(f"determinism check failed, and {root} did not change: {bad}")
    write_lineage(checked, families)
    # The lineage of a family goes last, so it never names a file that is not there.
    for path in [*second, *(checked / fam.adapter(f).FOLDER / "lineage.json" for f in families)]:
        target = root / path.relative_to(checked)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
    print(f"{len(second)} files, two equal exports; lineage written")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or FAMILIES)
