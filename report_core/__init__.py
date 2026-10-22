"""Small, dependency-free helpers shared by report writers.

The package knows nothing about any model family, ONNX Runtime, or any benchmark implementation.
Callers pass plain data in. These helpers only handle the work every report needs: atomic file
writes, stable hashes, timestamps, and human-readable formatting. Environment capture lives in
``skellybench.probes``.
"""

from __future__ import annotations

from .formatting import format_filesize, format_number, format_percent
from .hashing import describe_file, sha256_bytes, sha256_file, sha256_text
from .io import atomic_write_json, atomic_write_text, read_json, write_json_once
from .timestamps import iso_now, utc_now, utc_stamp

__all__ = [
    "atomic_write_json",
    "atomic_write_text",
    "describe_file",
    "format_filesize",
    "format_number",
    "format_percent",
    "iso_now",
    "read_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "utc_now",
    "utc_stamp",
    "write_json_once",
]
