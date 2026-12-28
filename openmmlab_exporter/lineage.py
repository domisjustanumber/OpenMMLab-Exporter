"""Read and write ``lineage.json``, the record of each ONNX file in a sidecar folder (ADR-CQ20 item 4)."""

from __future__ import annotations

import json
from pathlib import Path

from openmmlab_exporter.repo import write_json


def _load(folder: Path) -> list[dict]:
    return json.loads((folder / "lineage.json").read_text(encoding="utf-8"))["files"]


def save(folder: Path, records: list[dict]) -> None:
    write_json(folder / "lineage.json", {"files": records})


def decided(folder: Path) -> list[dict]:
    """The records, after the batch-conversion check decided ``published`` of each one."""
    records = _load(folder)
    if any(r["published"] is None for r in records):
        raise ValueError(f"{folder}: a lineage record has published null; run the batch-conversion check first")
    return records


def with_published(folder: Path, batch: int) -> list[dict]:
    """The records with ``published`` true for ``batch``, and false for the other verification batches. It writes no file."""
    records = _load(folder)
    if batch not in {r["batch"] for r in records}:
        raise ValueError(f"{folder}: no lineage record has the batch {batch}")
    return [{**r, "published": r["batch"] == batch} for r in records]
