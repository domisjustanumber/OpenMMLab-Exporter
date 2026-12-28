"""Run a module of this package in the export container (ADR-Z73T)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from openmmlab_exporter.repo import REPO, sha256

DOCKERFILE = REPO / "docker" / "Dockerfile"
CONTAINERS = 3  # the containers that run at the same time


def image_ref() -> str:
    """The local image of the export environment."""
    return f"openmmlab-exporter-v2:df-{sha256(DOCKERFILE)[:12]}"


def run(module: str, *args) -> None:
    """Run ``python3 -m <module>`` with the repository at ``/repo``. A ``Path`` argument must be in the repository."""
    inside = [f"/repo/{a.resolve().relative_to(REPO).as_posix()}" if isinstance(a, Path) else str(a) for a in args]
    subprocess.run([
        "docker", "run", "--rm", "--shm-size", "2g", "-e", "PYTHONPATH=/repo",
        "-v", f"{REPO}:/repo", "-v", f"{REPO / 'weights'}:/weights:ro", image_ref(), "python3", "-m", module, *inside,
    ], check=True, stdout=sys.stderr)  # the banner of the image must not go into the JSON that a caller prints
