"""The errors that stop a run.

This module uses ASD-STE100 Simplified Technical English.

A :class:`RunStopError` stops the run. The orchestrator writes a "run failed" summary, and the CLI
exits with code 1. Use a subclass that tells the cause.
"""

from __future__ import annotations


class RunStopError(RuntimeError):
    """A condition that makes the results of the run wrong. The run must stop."""


class LineageError(RunStopError):
    """A reused artifact or checkpoint does not agree with its model report."""


class PublishedApError(RunStopError):
    """A full-dataset source pass is too far from the published model-zoo AP (decision 0002)."""


class DeviceMismatchError(RunStopError):
    """A device does not map to the physical GPU that the run expects."""


class ArtifactContractError(RunStopError):
    """A published artifact does not satisfy the artifact contract of its family."""


__all__ = [
    "ArtifactContractError",
    "DeviceMismatchError",
    "LineageError",
    "PublishedApError",
    "RunStopError",
]
