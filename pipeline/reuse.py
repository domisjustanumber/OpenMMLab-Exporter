"""Reuse of raw exports (D10) and of source passes (D11).

This module uses ASD-STE100 Simplified Technical English.

Two caches let a run skip work that has the same inputs as earlier work:

- **Raw export (D10).** ``build/raw/<stem>.onnx`` has a creation record ``<stem>.creation.json``:
  ``{export_key, export_key_inputs, raw_sha256, run, host, environment, steps}``, from the run that
  made the file. A run reuses the file when the export key of the adapter (hashed here) is equal and
  the file still has the recorded SHA-256. The steps keep the ``run_id`` of the run that made them.
- **Source pass (D11).** A measured source accuracy report stores the hash of its source key in
  ``protocol.params.source_key``. A run reuses the newest report of the same subject and batch with
  an equal key.

``--force`` ignores both caches. ``--limit`` ignores the source-pass cache. ``build/`` is disposable:
without the files, the run exports again.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from report_core import atomic_write_json, read_json, sha256_file
from skellybench import canonical_json, validate_benchmark_report
from skellybench.paths import BENCHMARKS_DIR, parse_benchmark_filename

CREATION_SUFFIX = ".creation.json"
SOURCE_KEY_PARAM = "source_key"


def key_hash(key: Mapping[str, Any]) -> str:
    """Return the SHA-256 of the canonical JSON of a reuse key."""
    return hashlib.sha256(canonical_json(dict(key)).encode("utf-8")).hexdigest()


# --- raw export (D10) ------------------------------------------------------------------------------


def creation_path(raw_path: str | Path) -> Path:
    """Return the creation record path beside a raw export: ``<stem>.creation.json``."""
    path = Path(raw_path)
    return path.with_name(path.stem + CREATION_SUFFIX)


@dataclass(frozen=True)
class RawRecord:
    """The creation record of a raw export."""

    export_key: str
    raw_sha256: str
    run: dict[str, Any]
    host: dict[str, Any]
    environment: dict[str, Any]
    steps: tuple[dict[str, Any], ...]

    @property
    def run_id(self) -> str:
        return str(self.run["run_id"])


def read_raw_record(raw_path: str | Path) -> RawRecord | None:
    """Return the creation record of a raw export, or ``None`` when it is missing or damaged."""
    payload = read_json(creation_path(raw_path))
    if not isinstance(payload, dict):
        return None
    try:
        return RawRecord(
            export_key=str(payload["export_key"]),
            raw_sha256=str(payload["raw_sha256"]),
            run=dict(payload["run"]),
            host=dict(payload["host"]),
            environment=dict(payload["environment"]),
            steps=tuple(dict(step) for step in payload["steps"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def find_raw_export(raw_path: str | Path, export_key: str) -> RawRecord | None:
    """Return the record of a reusable raw export, or ``None``.

    The raw file must exist, its record must have the same export key, and the file must still have
    the recorded SHA-256.
    """
    path = Path(raw_path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    record = read_raw_record(path)
    if record is None or record.export_key != export_key:
        return None
    if sha256_file(path) != record.raw_sha256:
        return None
    return record


def write_raw_record(
    raw_path: str | Path,
    *,
    export_key: str,
    export_key_inputs: Mapping[str, Any],
    raw_sha256: str,
    blocks: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
) -> Path:
    """Write the creation record of a new raw export. A new export replaces an old record."""
    return atomic_write_json(
        creation_path(raw_path),
        {
            "export_key": export_key,
            "export_key_inputs": dict(export_key_inputs),
            "raw_sha256": raw_sha256,
            "run": dict(blocks["run"]),
            "host": dict(blocks["host"]),
            "environment": dict(blocks["environment"]),
            "steps": [dict(step) for step in steps],
        },
    )


# --- source pass (D11) -----------------------------------------------------------------------------


def source_report_key(payload: Mapping[str, Any]) -> str | None:
    """Return the source key hash that a source accuracy report stores, or ``None``."""
    params = (payload.get("protocol") or {}).get("params") or {}
    value = params.get(SOURCE_KEY_PARAM)
    return str(value) if value else None


def find_source_report(family_dir: str | Path, subject_id: str, batch: int, source_key: str) -> Path | None:
    """Return the newest measured source accuracy report with *source_key*, or ``None``."""
    directory = Path(family_dir) / BENCHMARKS_DIR / subject_id
    if not directory.is_dir():
        return None
    found: list[tuple[str, str, Path]] = []
    for path in directory.glob("*.json"):
        parsed = parse_benchmark_filename(path.name)
        if (
            parsed is None
            or parsed["predictions"]
            or parsed["benchmark_type"] != "accuracy"
            or parsed["batch_size"] != batch
        ):
            continue
        payload = read_json(path)
        if not isinstance(payload, dict) or payload.get("status") != "measured":
            continue
        if source_report_key(payload) != source_key:
            continue
        try:
            validate_benchmark_report(payload)
        except ValueError:
            continue
        found.append((str(payload["run"]["started_at"]), str(payload["run"]["run_id"]), path))
    return max(found)[2] if found else None


__all__ = [
    "CREATION_SUFFIX",
    "RawRecord",
    "SOURCE_KEY_PARAM",
    "creation_path",
    "find_raw_export",
    "find_source_report",
    "key_hash",
    "read_raw_record",
    "source_report_key",
    "write_raw_record",
]
