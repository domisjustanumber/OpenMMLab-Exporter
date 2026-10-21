"""The family sidecar beside the ONNX artifacts.

This module uses ASD-STE100 Simplified Technical English.

The writer looks for the published artifacts of one family in its family directory. It finds them by
the artifact stem of the adapter, for each identity, precision and batch. It checks each graph with
``adapter.validate_artifact`` and lists only the artifacts that pass. It also leaves out the
artifacts in *blocked*: an artifact whose accuracy comparison failed, or whose ancestor's comparison
failed. ``adapter.sidecar`` builds the content. This module writes it as YAML.

The run writes the sidecar after the model reports. A partial run keeps the sizes and batches that
are already on disk.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import onnx
import yaml

from report_core import atomic_write_text, sha256_file

LOGGER = logging.getLogger("openmmlab_exporter")

_BATCH_PROBE = 987654321


def _stem_pattern(adapter: Any, identity: Any, precision: str) -> re.Pattern[str]:
    """Return the pattern of ``<stem>.onnx`` for every batch of one identity and precision."""
    template = str(adapter.artifact_stem(identity, _BATCH_PROBE, precision))
    prefix, marker, suffix = template.partition(str(_BATCH_PROBE))
    if not marker:
        raise ValueError(f"the artifact stem of {adapter.family} does not contain the batch: {template}")
    return re.compile(re.escape(prefix) + r"(?P<batch>[1-9][0-9]*)" + re.escape(suffix) + r"\.onnx")


def discover_artifacts(
    adapter: Any,
    family_dir: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return every valid, unblocked artifact of the family as sidecar entries.

    Each entry has ``identity``, ``batch``, ``precision``, ``path`` and ``sha256``.
    """
    directory = Path(family_dir)
    if not directory.is_dir():
        return []
    files = sorted(path for path in directory.glob("*.onnx") if path.is_file())
    found: list[dict[str, Any]] = []
    for identity in adapter.identities():
        for precision in adapter.precisions:
            pattern = _stem_pattern(adapter, identity, precision)
            for path in files:
                match = pattern.fullmatch(path.name)
                if match is None or path.stat().st_size == 0:
                    continue
                if blocked and path.name in blocked:
                    LOGGER.warning("sidecar leaves out %s: %s", path.name, blocked[path.name])
                    continue
                batch = int(match["batch"])
                try:
                    problems = list(adapter.validate_artifact(onnx.load(str(path)), identity, batch))
                except Exception as exc:  # An unreadable graph is not listed.
                    problems = [f"{type(exc).__name__}: {exc}"]
                if problems:
                    LOGGER.warning("sidecar leaves out %s: %s", path.name, "; ".join(problems))
                    continue
                found.append({"identity": identity, "batch": batch, "precision": precision,
                              "path": path, "sha256": sha256_file(path)})
    return found


def render_sidecar(document: Mapping[str, Any]) -> str:
    """Return the sidecar YAML text."""
    return yaml.safe_dump(dict(document), explicit_start=True, sort_keys=False, width=120)


def write_family_sidecar(
    adapter: Any,
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
) -> Path | None:
    """Write the family sidecar. Return ``None`` when the family has no valid artifact."""
    family_dir = Path(adapter.family_dir(Path(exports_root)))
    artifacts = discover_artifacts(adapter, family_dir, blocked=blocked)
    if not artifacts:
        LOGGER.warning("sidecar of %s not written: no valid artifacts", adapter.family)
        return None
    document = adapter.sidecar(artifacts)
    return atomic_write_text(family_dir / adapter.sidecar_filename(), render_sidecar(document))


__all__ = ["discover_artifacts", "render_sidecar", "write_family_sidecar"]
