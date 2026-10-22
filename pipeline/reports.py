"""Model reports, lineage checks, the published-AP gate and the sidecar block list.

This module uses ASD-STE100 Simplified Technical English.

- A model report is written only for an artifact that this run published (``created``), and only
  when the run measured the accuracy of the artifact and of its parent. It holds full copies
  (snapshots) of both accuracy reports and a comparison with ``adapter.thresholds(precision)``
  (D5: no warn band). The parent pass can come from an earlier run (a reused source pass, D11). The
  report then has ``accuracy.parent_run_id``.
- The notes of the adapter (D23) go into the model report.
- The top-level ``dataset`` block of a model report comes from the dataset of its own accuracy pass
  (``accuracy.self``), through ``skellybench.blocks.build_model_dataset``.
- The source model report is written one time for each checkpoint. Its accuracy is the smallest
  batch of the run that writes it.
- A replaced model report moves to ``superseded/<created_run_id>/``.
- Lineage checks stop the run: a changed checkpoint against its source model report (``--force``
  supersedes that lineage), and a reused fp16 whose model report names another fp32 SHA-256.
- The published-AP gate (decision 0002): a full-dataset source pass whose AP is more than
  :data:`PUBLISHED_AP_TOLERANCE` from ``adapter.reference_ap`` stops the run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from skellybench import blocks
from skellybench import (
    accuracy_entry,
    build_model_report,
    compare_metrics,
    read_model_report,
    scan_family,
    supersede_model_report,
    write_model_report,
)
from skellybench.render import rebuild_all

from .accuracy import AccuracyResult
from .artifacts import ArtifactInfo, CheckpointInfo
from .errors import LineageError, PublishedApError
from .run_context import RunContext

LOGGER = logging.getLogger("openmmlab_exporter")

PUBLISHED_AP_TOLERANCE = 0.01
"""A source AP farther than this from the published model-zoo AP means a wrong evaluation (0002)."""


def source_subject_id(adapter: Any, identity: Any) -> str:
    """Return the report id of the source checkpoint, for example ``<model_id>_source``."""
    return str(adapter.subject_block(identity, None, None)["model_report_id"])


def checkpoint_source(checkpoint: CheckpointInfo) -> dict[str, Any]:
    """Return ``creation.source``: the upstream URL, the MD5 (``None`` for OpenMMLab) and the SHA-256."""
    record = checkpoint.record
    return {
        "kind": "checkpoint",
        "filename": checkpoint.filename,
        "url": record["url"],
        "md5": record.get("md5"),
        "sha256": checkpoint.sha256,
    }


def checkpoint_step(checkpoint: CheckpointInfo, *, image_ref: str | None, run_id: str) -> dict[str, Any]:
    """Return the creation step of a checkpoint: the image holds the file (D24)."""
    return {
        "step": "image_weights",
        "tool": "docker image",
        "version": None,
        "settings": {"image": image_ref, "filename": checkpoint.filename, "url": checkpoint.record["url"]},
        "output_sha256": checkpoint.sha256,
        "run_id": run_id,
    }


def model_dataset(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the model report ``dataset`` block from the accuracy entry of ``accuracy.self``."""
    return blocks.build_model_dataset(entry["snapshot"]["dataset"])


def _creation(ctx: RunContext, checkpoint: CheckpointInfo, *, parent: Mapping[str, Any] | None,
              steps: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        **ctx.blocks,
        "source": checkpoint_source(checkpoint),
        "parent": dict(parent) if parent is not None else None,
        "config_sidecar": checkpoint.record.get("config_sidecar"),
        "steps": [dict(step) for step in steps],
    }


def write_source_model_report(
    ctx: RunContext,
    family_dir: Path,
    *,
    checkpoint: CheckpointInfo,
    result: AccuracyResult,
    image_ref: str | None,
) -> Path | None:
    """Write the source checkpoint report when none exists and the accuracy was measured."""
    adapter, identity = checkpoint.adapter, checkpoint.identity
    report_id = source_subject_id(adapter, identity)
    if read_model_report(family_dir, report_id) is not None:
        return None
    if not result.measured:
        ctx.warn(f"model report not written for {report_id}: source accuracy {result.status} ({result.reason})")
        return None
    self_entry = accuracy_entry(family_dir, result.json_path)
    report = build_model_report(
        report_id=report_id,
        created_run_id=ctx.run_id,
        model={**dict(adapter.model_block(identity, None, None)), "artifact": checkpoint.artifact},
        creation=_creation(ctx, checkpoint, parent=None,
                           steps=[checkpoint_step(checkpoint, image_ref=image_ref, run_id=ctx.run_id)]),
        accuracy_self=self_entry,
        dataset=model_dataset(self_entry),
    )
    return write_model_report(family_dir, report).json


def write_onnx_model_report(
    ctx: RunContext,
    family_dir: Path,
    *,
    info: ArtifactInfo,
    checkpoint: CheckpointInfo,
    self_result: AccuracyResult | None,
    parent_result: AccuracyResult | None,
) -> dict[str, Any] | None:
    """Write the model report of an artifact that this run published. Return it, or ``None``."""
    spec = info.spec
    adapter, identity = spec.adapter, spec.identity
    if not info.created:
        return None
    for label, result in (("self", self_result), ("parent", parent_result)):
        if result is None:
            ctx.warn(f"model report not written for {spec.stem}: no {label} accuracy benchmark")
            return None
        if not result.measured:
            ctx.warn(f"model report not written for {spec.stem}: {label} accuracy {result.status} ({result.reason})")
            return None
    assert self_result is not None and parent_result is not None
    if spec.precision == "fp32":
        source = adapter.subject_block(identity, spec.batch, None)
        parent = {"report_id": str(source["model_report_id"]), "format": source.get("format"),
                  "filename": checkpoint.filename, "sha256": checkpoint.sha256}
    else:
        fp32 = spec.sibling("fp32")
        fp32_subject = adapter.subject_block(identity, spec.batch, "fp32")
        parent = {"report_id": fp32.stem, "format": fp32_subject.get("format"), "filename": f"{fp32.stem}.onnx",
                  "sha256": info.parent_sha256}
    self_entry = accuracy_entry(family_dir, self_result.json_path)
    parent_entry = accuracy_entry(family_dir, parent_result.json_path)
    thresholds = dict(adapter.thresholds(spec.precision))
    comparison = compare_metrics(
        parent_entry["snapshot"]["accuracy"]["metrics"]["values"],
        self_entry["snapshot"]["accuracy"]["metrics"]["values"],
        warn_ap=float(thresholds["warn_ap"]),
        fail_ap=float(thresholds["fail_ap"]),
    )
    parent_run_id = parent_entry["snapshot"]["run"]["run_id"]
    notes = dict(adapter.notes(identity, spec.precision) or {})
    report = build_model_report(
        report_id=spec.stem,
        created_run_id=ctx.run_id,
        model={**dict(adapter.model_block(identity, spec.batch, spec.precision)), "artifact": info.artifact},
        creation=_creation(ctx, checkpoint, parent=parent, steps=info.steps),
        accuracy_self=self_entry,
        accuracy_parent=parent_entry,
        dataset=model_dataset(self_entry),
        comparison=comparison,
        parent_run_id=parent_run_id if parent_run_id != ctx.run_id else None,
        accuracy_notes=notes.get("accuracy_notes") or None,
        performance_notes=notes.get("performance_notes") or None,
    )
    write_model_report(family_dir, report)
    delta = comparison["deltas"]["delta_ap"]
    if comparison["status"] == "fail":
        ctx.warn(f"accuracy comparison failed for {spec.stem}: delta AP {delta:+.4f} "
                 f"(limit {thresholds['fail_ap']})")
    elif comparison["status"] == "warn":
        ctx.warn(f"accuracy comparison warning for {spec.stem}: delta AP {delta:+.4f}")
    return report


def supersede(family_dir: Path, subjects: Iterable[str]) -> list[str]:
    """Move the current model reports of *subjects* to ``superseded/``. Return the moved subjects."""
    moved = []
    for subject in subjects:
        if supersede_model_report(family_dir, subject) is not None:
            LOGGER.info("superseded model report: %s", subject)
            moved.append(subject)
    return moved


def check_source_checkpoint(ctx: RunContext, family_dir: Path, checkpoint: CheckpointInfo, *, force: bool) -> list[str]:
    """Compare the checkpoint of the image with its source model report.

    A changed checkpoint stops the run. With *force*, the run supersedes the source report and every
    model report of the same model instead. Return the superseded subjects.
    """
    adapter, identity = checkpoint.adapter, checkpoint.identity
    report_id = source_subject_id(adapter, identity)
    report = read_model_report(family_dir, report_id)
    if report is None:
        return []
    recorded = report["creation"]["source"].get("sha256")
    if recorded == checkpoint.sha256:
        return []
    if not force:
        raise LineageError(
            f"the checkpoint {checkpoint.filename} ({checkpoint.sha256}) differs from its source model report "
            f"({recorded}); run with --force to supersede the source report and every model made from it"
        )
    model_id = report["model"]["model_id"]
    lineage = [subject for subject, entry in scan_family(family_dir).models.items()
               if entry.payload["model"]["model_id"] == model_id]
    moved = supersede(family_dir, lineage)
    ctx.warn(f"{checkpoint.filename} changed: superseded {', '.join(moved)}")
    return moved


def check_fp16_parent(family_dir: Path, info: ArtifactInfo) -> None:
    """Stop when the model report of a reused fp16 artifact names another fp32 parent."""
    if info.created or info.spec.precision != "fp16":
        return
    report = read_model_report(family_dir, info.spec.stem)
    if report is None:
        return
    recorded = (report["creation"].get("parent") or {}).get("sha256")
    if recorded != info.parent_sha256:
        raise LineageError(
            f"{info.spec.stem} was converted from another fp32 file than the published "
            f"{info.spec.sibling('fp32').stem}.onnx; run with --force"
        )


def check_published_ap(adapter: Any, identity: Any, result: AccuracyResult) -> None:
    """Stop when a full-dataset source pass is too far from the published AP (decision 0002)."""
    reference = adapter.reference_ap(identity)
    if reference is None or not result.measured or result.ap is None:
        return
    delta = result.ap - float(reference)
    if abs(delta) > PUBLISHED_AP_TOLERANCE:
        raise PublishedApError(
            f"{result.subject_id}: source AP {result.ap:.4f} differs from the published AP {reference:.4f} "
            f"by {delta:+.4f} (limit {PUBLISHED_AP_TOLERANCE}); the evaluation is not correct"
            + (" (this pass was reused; run with --force to measure it again)" if result.reused else "")
        )


def blocked_artifacts(family_dir: Path) -> dict[str, str]:
    """Return ``{artifact filename: reason}`` for the artifacts that the sidecar leaves out.

    An artifact is blocked when the comparison of its own model report, or of an ancestor, failed.
    """
    models = scan_family(family_dir).models
    failed = {subject for subject, entry in models.items()
              if (entry.payload["accuracy"].get("comparison") or {}).get("status") == "fail"}
    blocked: dict[str, str] = {}
    for subject, entry in models.items():
        if entry.payload["creation"].get("parent") is None:
            continue
        chain = [subject]
        parent = entry.payload["creation"].get("parent")
        while parent and parent.get("report_id") in models and parent["report_id"] not in chain:
            chain.append(parent["report_id"])
            parent = models[parent["report_id"]].payload["creation"].get("parent")
        failing = [name for name in chain if name in failed]
        if failing:
            blocked[entry.payload["model"]["artifact"]["filename"]] = f"accuracy comparison failed for {failing[0]}"
    return blocked


def rebuild_reports(exports_root: str | Path) -> dict[str, int]:
    """Render every HTML page again from the JSON reports. Write no JSON."""
    return rebuild_all(exports_root)


__all__ = [
    "PUBLISHED_AP_TOLERANCE",
    "blocked_artifacts",
    "check_fp16_parent",
    "check_published_ap",
    "check_source_checkpoint",
    "checkpoint_source",
    "checkpoint_step",
    "model_dataset",
    "rebuild_reports",
    "source_subject_id",
    "supersede",
    "write_onnx_model_report",
    "write_source_model_report",
]
