"""Atomic JSON and text I/O.

Resumed runs and benchmark-only runs rewrite reports. A partly written JSON file must never
look like a complete report. Every write goes to a temporary file in the destination directory.
Then :func:`os.replace` moves it into place.

:func:`write_json_once` writes a report that must not change after it exists.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write *text* to *path* atomically, creating parent directories as needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp_path, destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return destination


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    """Serialize *payload* as JSON and write it atomically."""
    return atomic_write_text(
        path,
        json.dumps(payload, indent=indent, sort_keys=sort_keys) + "\n",
    )


def write_json_once(path: str | Path, payload: Any, **kwargs: Any) -> Path:
    """Write JSON atomically and refuse to replace an existing file.

    Raises:
        FileExistsError: When *path* already exists.
    """
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination.name}")
    return atomic_write_json(destination, payload, **kwargs)


def read_json(path: str | Path) -> Any | None:
    """Read JSON from *path*. Return ``None`` when it is missing or unparseable.

    Completeness checks treat an unreadable file as absent. A damaged report is then rebuilt
    and not trusted.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
