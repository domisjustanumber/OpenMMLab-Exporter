"""Artifact staging: raw export, byte-identical fp32 publication and fp16 conversion.

This module uses ASD-STE100 Simplified Technical English.

Lineage: checkpoint -> raw export (``build/raw/``) -> published fp32 (a byte-identical copy) -> fp16.

- The adapter makes the raw export (``adapter.export_raw``). The pipeline reuses a raw export when
  its export key is equal (D10, :mod:`pipeline.reuse`).
- :func:`publish_fp32` copies the raw file and compares the SHA-256 before and after the copy.
- The fp16 artifact is converted from the **published** fp32 file with ``onnx_convert.fp16``, never
  from ``build/raw``.
- ``adapter.validate_artifact`` checks every new and every reused artifact. A failure stops the run.
- A reused published fp32 must have the ``raw_sha256`` of its creation record
  (:func:`check_published_fp32`). A difference stops the run. ``--force`` replaces the file.
- The creation steps form one chain. Each step has the ``run_id`` of the run that made it.
  :func:`link_steps` checks the chain and keeps ``input_sha256`` only on a step whose input is the
  parent artifact, as the skellybench model report contract requires.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import onnx

from onnx_convert import FP16_CONVERSION_PARAMS, export_fp16_with_record
from report_core import sha256_file

from . import reuse
from .errors import ArtifactContractError, LineageError
from .run_context import PRODUCER_NAME, project_version


@dataclass(frozen=True)
class ArtifactSpec:
    """One artifact of the matrix: a family adapter, an identity, a batch and a precision."""

    adapter: Any
    identity: Any
    batch: int
    precision: str

    @property
    def family(self) -> str:
        return str(self.adapter.family)

    @property
    def stem(self) -> str:
        return str(self.adapter.artifact_stem(self.identity, self.batch, self.precision))

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.family, str(self.identity.size_key), self.batch, self.precision)

    def family_dir(self, exports_root: str | Path) -> Path:
        return Path(self.adapter.family_dir(Path(exports_root)))

    def path(self, exports_root: str | Path) -> Path:
        return self.family_dir(exports_root) / f"{self.stem}.onnx"

    def sibling(self, precision: str) -> ArtifactSpec:
        return ArtifactSpec(self.adapter, self.identity, self.batch, precision)

    def __str__(self) -> str:
        return f"{self.family} {self.identity.size_key} b{self.batch} {self.precision}"


@dataclass(frozen=True)
class CheckpointInfo:
    """The source checkpoint of one identity. The record comes from ``adapter.checkpoint``."""

    adapter: Any
    identity: Any
    record: dict[str, Any]

    @property
    def sha256(self) -> str:
        return str(self.record["sha256"])

    @property
    def filename(self) -> str:
        return str(self.record["filename"])

    @property
    def artifact(self) -> dict[str, Any]:
        """The benchmark ``subject.artifact`` block. The file is in the image, so the size is unknown."""
        return {"filename": self.filename, "sha256": self.sha256, "size_bytes": None}


@dataclass(frozen=True)
class ArtifactInfo:
    """One published artifact.

    ``created`` is true when this run wrote the published file. Only a created artifact has
    ``steps``, because a run cannot recreate the creation record of a file that it did not write.
    ``raw_reused`` is true when the published fp32 is a copy of a reused raw export (D10).
    """

    spec: ArtifactSpec
    path: Path
    sha256: str
    size_bytes: int
    created: bool
    parent_sha256: str
    steps: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    raw_reused: bool = False

    @property
    def artifact(self) -> dict[str, Any]:
        return {"filename": self.path.name, "sha256": self.sha256, "size_bytes": self.size_bytes}


@dataclass(frozen=True)
class RawExport:
    """A raw export in ``build/raw/`` with its creation steps."""

    path: Path
    sha256: str
    steps: tuple[dict[str, Any], ...]
    reused: bool
    run_id: str


def raw_export_path(build_root: str | Path, stem: str) -> Path:
    """Return ``build/raw/<stem>.onnx``."""
    return Path(build_root) / "raw" / f"{stem}.onnx"


def validate_artifact_file(spec: ArtifactSpec, path: str | Path) -> None:
    """Check a published file against the artifact contract of its family.

    Raises:
        ArtifactContractError: with every problem that the adapter reports.
    """
    model = onnx.load(str(path))
    problems = list(spec.adapter.validate_artifact(model, spec.identity, spec.batch))
    if problems:
        raise ArtifactContractError(f"{Path(path).name} breaks the artifact contract: " + "; ".join(problems))


def link_steps(steps: Sequence[Mapping[str, Any]], *, parent_sha256: str | None) -> list[dict[str, Any]]:
    """Check the creation chain and return the steps in the model report form.

    - A step whose ``input_sha256`` is the parent SHA-256 keeps it.
    - Any other step with ``input_sha256`` must take the output of the step before it. Its
      ``input_sha256`` is then removed, because the order of the steps gives the same link, and the
      skellybench contract allows ``input_sha256`` only for the parent.

    Raises:
        LineageError: when a step does not take the parent or the output of the step before it.
    """
    linked: list[dict[str, Any]] = []
    previous_output: str | None = None
    for index, original in enumerate(steps):
        step = dict(original)
        source = step.get("input_sha256")
        if source is not None and source != parent_sha256:
            if index == 0 or source != previous_output:
                raise LineageError(
                    f"creation step {step.get('step')!r} takes {source}, which is neither the parent "
                    f"({parent_sha256}) nor the output of the step before it ({previous_output})"
                )
            del step["input_sha256"]
        previous_output = step.get("output_sha256") or previous_output
        linked.append(step)
    return linked


def publish_fp32(raw: str | Path, destination: str | Path) -> str:
    """Copy the raw export to the published path. Return the SHA-256.

    Raises:
        RuntimeError: when the copy does not have the SHA-256 of the raw file.
    """
    source = Path(raw)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_file(source)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)
    actual = sha256_file(target)
    if actual != expected:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"published {target.name} is not byte-identical to the raw export ({actual} != {expected})")
    return actual


def find_raw(spec: ArtifactSpec, *, build_root: str | Path, export_key: str) -> reuse.RawRecord | None:
    """Return the record of a reusable raw export of *spec* (always the fp32 stem), or ``None``."""
    return reuse.find_raw_export(raw_export_path(build_root, spec.sibling("fp32").stem), export_key)


def ensure_raw(
    spec: ArtifactSpec,
    *,
    blocks: Mapping[str, Any],
    build_root: str | Path,
    export_key_inputs: Mapping[str, Any],
    force: bool,
) -> RawExport:
    """Reuse or make the raw export of *spec* (D10)."""
    run_id = str(blocks["run"]["run_id"])
    key = reuse.key_hash(export_key_inputs)
    if not force:
        record = find_raw(spec, build_root=build_root, export_key=key)
        if record is not None:
            path = raw_export_path(build_root, spec.sibling("fp32").stem)
            return RawExport(path, record.raw_sha256, record.steps, True, record.run_id)
    result = spec.adapter.export_raw(spec.identity, spec.batch, Path(build_root))
    path = Path(result["path"])
    if not path.is_file():
        raise RuntimeError(f"the raw export of {spec} did not write {path.name}")
    sha = sha256_file(path)
    steps = tuple({**dict(step), "run_id": run_id} for step in result["steps"])
    if steps and steps[-1].get("output_sha256") not in (None, sha):
        raise LineageError(f"the last export step of {spec} does not output the raw file {path.name}")
    reuse.write_raw_record(
        path, export_key=key, export_key_inputs=export_key_inputs, raw_sha256=sha, blocks=blocks, steps=steps
    )
    return RawExport(path, sha, steps, False, run_id)


def _onnxconverter_version() -> str | None:
    try:
        return version("onnxconverter-common")
    except PackageNotFoundError:
        return None


def check_published_fp32(spec: ArtifactSpec, path: str | Path, *, build_root: str | Path) -> str:
    """Return the SHA-256 of a published fp32 file. Stop when it is not its recorded raw export.

    A published fp32 is a byte-identical copy of its raw export. The creation record
    (``build/raw/<stem>.creation.json``) holds the ``raw_sha256`` of that export. Without a record,
    the function cannot compare the file. The orchestrator warns about that case.

    Raises:
        LineageError: when the file does not have the ``raw_sha256`` of its creation record.
    """
    actual = sha256_file(path)
    raw = raw_export_path(build_root, spec.stem)
    record = reuse.read_raw_record(raw)
    if record is not None and record.raw_sha256 != actual:
        raise LineageError(
            f"published {Path(path).name} is not the raw export of its creation record "
            f"{reuse.creation_path(raw).name}: the file has SHA-256 {actual}, the record has raw_sha256 "
            f"{record.raw_sha256}; run with --force to replace it"
        )
    return actual


def reuse_artifact(spec: ArtifactSpec, *, exports_root: str | Path, build_root: str | Path,
                   checkpoint_sha256: str) -> ArtifactInfo | None:
    """Return the published artifact of *spec* after its checks, or ``None`` when absent.

    Every artifact gets the contract check. A published fp32 also gets
    :func:`check_published_fp32`.
    """
    path = spec.path(exports_root)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    validate_artifact_file(spec, path)
    if spec.precision == "fp32":
        sha = check_published_fp32(spec, path, build_root=build_root)
        return ArtifactInfo(spec, path, sha, path.stat().st_size, False, checkpoint_sha256)
    fp32 = spec.sibling("fp32").path(exports_root)
    if not fp32.is_file():
        raise LineageError(f"{path.name} has no published fp32 parent {fp32.name}; run with --force")
    parent = sha256_file(fp32)
    return ArtifactInfo(spec, path, sha256_file(path), path.stat().st_size, False, parent)


def ensure_artifact(
    spec: ArtifactSpec,
    *,
    blocks: Mapping[str, Any],
    exports_root: str | Path,
    build_root: str | Path,
    checkpoint_sha256: str,
    export_key_inputs: Mapping[str, Any] | None,
    force: bool,
    replace: bool = False,
) -> ArtifactInfo:
    """Reuse or make one published artifact.

    The caller makes fp32 before fp16 of the same size and batch. *export_key_inputs* is needed
    only for a new fp32 artifact. *replace* makes a stale published artifact again. Unlike *force*,
    it can still reuse a raw export whose export key matches.
    """
    if not force and not replace:
        reused = reuse_artifact(spec, exports_root=exports_root, build_root=build_root,
                                checkpoint_sha256=checkpoint_sha256)
        if reused is not None:
            return reused
    run_id = str(blocks["run"]["run_id"])
    path = spec.path(exports_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if spec.precision == "fp32":
        if export_key_inputs is None:
            raise ValueError(f"{spec}: a new fp32 artifact needs the export key")
        raw = ensure_raw(spec, blocks=blocks, build_root=build_root, export_key_inputs=export_key_inputs, force=force)
        sha = publish_fp32(raw.path, path)
        validate_artifact_file(spec, path)
        publish = {
            "step": "publish_fp32",
            "tool": PRODUCER_NAME,
            "version": project_version(),
            "settings": {"byte_identical": True, "raw_export_reused": raw.reused, "raw_export_run_id": raw.run_id},
            "input_sha256": raw.sha256,
            "output_sha256": sha,
            "run_id": run_id,
        }
        steps = link_steps([*raw.steps, publish], parent_sha256=checkpoint_sha256)
        return ArtifactInfo(spec, path, sha, path.stat().st_size, True, checkpoint_sha256, tuple(steps), raw.reused)
    if spec.precision == "fp16":
        fp32 = spec.sibling("fp32").path(exports_root)
        if not fp32.is_file():
            raise RuntimeError(f"fp16 needs the published fp32 artifact {fp32.name}; make fp32 first")
        parent = sha256_file(fp32)
        _, repairs = export_fp16_with_record(fp32, path, output_names=spec.adapter.output_names(spec.identity))
        validate_artifact_file(spec, path)
        sha = sha256_file(path)
        step = {
            "step": "fp16_convert",
            "tool": "onnxconverter-common",
            "version": _onnxconverter_version(),
            "settings": {**FP16_CONVERSION_PARAMS, "repairs": dict(repairs), "source": "published fp32"},
            "input_sha256": parent,
            "output_sha256": sha,
            "run_id": run_id,
        }
        steps = link_steps([step], parent_sha256=parent)
        return ArtifactInfo(spec, path, sha, path.stat().st_size, True, parent, tuple(steps))
    raise ValueError(f"unsupported precision {spec.precision!r}")


__all__ = [
    "ArtifactInfo",
    "ArtifactSpec",
    "CheckpointInfo",
    "RawExport",
    "check_published_fp32",
    "ensure_artifact",
    "ensure_raw",
    "find_raw",
    "link_steps",
    "publish_fp32",
    "raw_export_path",
    "reuse_artifact",
    "validate_artifact_file",
]
