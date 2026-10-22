"""Export, accuracy, benchmark and report orchestration.

This package uses ASD-STE100 Simplified Technical English.

The package can import every other package. It has no model-family branches: each family supplies
an adapter (see :mod:`pipeline.family`), and ``export_all.py`` gives the adapters to
:func:`pipeline.execute`. The contracts are in ``ARTIFACT_CONTRACT.md`` and ``REPORT_CONTRACT.md``.
"""

from __future__ import annotations

from .artifacts import ArtifactInfo, ArtifactSpec, CheckpointInfo
from .errors import ArtifactContractError, DeviceMismatchError, LineageError, PublishedApError, RunStopError
from .image import DockerImage, ImageService, ImageWeights
from .orchestrator import describe_plan, execute, expand_specs
from .reports import blocked_artifacts, rebuild_reports
from .run_context import RunContext, capture_run_context

__all__ = [
    "ArtifactContractError",
    "ArtifactInfo",
    "ArtifactSpec",
    "CheckpointInfo",
    "DeviceMismatchError",
    "DockerImage",
    "ImageService",
    "ImageWeights",
    "LineageError",
    "PublishedApError",
    "RunContext",
    "RunStopError",
    "blocked_artifacts",
    "capture_run_context",
    "describe_plan",
    "execute",
    "expand_specs",
    "rebuild_reports",
]
