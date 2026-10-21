"""Hermetic tests for the shared report_core helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from report_core import (
    atomic_write_json,
    atomic_write_text,
    describe_file,
    format_filesize,
    format_number,
    format_percent,
    iso_now,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_stamp,
    write_json_once,
)

STAMP = datetime(2026, 10, 19, 12, 34, 56, tzinfo=UTC)


def test_atomic_text_write_round_trips_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.txt"
    assert atomic_write_text(target, "hello\n") == target
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert not list(target.parent.glob("*.tmp"))


def test_atomic_json_write_round_trips(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    payload = {"schema_version": 1, "values": [1, 2, 3]}
    atomic_write_json(target, payload)
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert read_json(target) == payload


def test_atomic_write_failure_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_write_json_once_refuses_to_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    write_json_once(target, {"run": 1})
    with pytest.raises(FileExistsError):
        write_json_once(target, {"run": 2})
    assert read_json(target) == {"run": 1}


def test_read_json_returns_none_for_missing_or_invalid(tmp_path: Path) -> None:
    assert read_json(tmp_path / "missing.json") is None
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    assert read_json(invalid) is None


def test_hashes_are_stable() -> None:
    assert sha256_bytes(b"abc") == sha256_text("abc")
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_describe_file_reports_name_size_and_hash_without_a_path(tmp_path: Path) -> None:
    artifact = tmp_path / "rtmdet-m_b3_fp32.onnx"
    artifact.write_bytes(b"onnx")
    description = describe_file(artifact)
    assert description == {
        "filename": "rtmdet-m_b3_fp32.onnx",
        "size_bytes": 4,
        "filesize_human": "4 B",
        "sha256": sha256_file(artifact),
    }
    assert str(tmp_path) not in json.dumps(description)
    assert "sha256" not in describe_file(artifact, include_hash=False)


def test_format_helpers() -> None:
    assert format_filesize(None) == "n/a"
    assert format_filesize(0) == "0 B"
    assert format_filesize(1536) == "1.5 KB"
    assert format_number(1.2345, 2) == "1.23"
    assert format_number(None) == "n/a"
    assert format_number("text") == "text"
    assert format_percent(0.1234) == "12.3%"
    assert format_percent(None) == "n/a"


@pytest.mark.parametrize(
    ("size", "expected"),
    [(None, "n/a"), (0, "0 B"), (512, "512 B"), (1024, "1.0 KB"), (5 * 1024**2, "5.0 MB")],
)
def test_format_filesize_parametrized(size: int | None, expected: str) -> None:
    assert format_filesize(size) == expected


def test_utc_stamp_is_windows_safe() -> None:
    assert utc_stamp(STAMP) == "20261019T123456Z"
    assert ":" not in utc_stamp(STAMP)


def test_iso_now_is_utc() -> None:
    assert datetime.fromisoformat(iso_now()).utcoffset().total_seconds() == 0
