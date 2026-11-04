"""The run flow: export, accuracy, performance, model reports, sidecar and pages.

This module uses ASD-STE100 Simplified Technical English.

:func:`execute` runs one invocation. It has no family branches: it calls the adapters.

1. Expand the matrix. ``fp16`` adds ``fp32``. ``--force`` on fp32 adds the fp16 child on disk.
2. Probe the machine one time, build the shared blocks and claim ``runs/<run_id>.html``. After the
   claim, a failure writes a "run failed" summary.
3. Read the weights label of the image (read only). When a checkpoint that the run needs is not in
   the label, or with ``--rebuild-docker``, run the image workflow now.
4. Plan the work: reuse of published artifacts, of raw exports (D10) and of source passes (D11).
5. When an export or a source pass needs the container and step 3 did not run the image workflow,
   run it now (D31). ``--no-docker-build`` stops where a build is necessary.
6. Check each checkpoint against its source model report. Export: fp32 (raw export, byte-identical
   publication), then fp16 from the published fp32. Check reused fp16 parents. Supersede the model
   reports of new artifacts.
7. Accuracy, for each size and batch, one pass after the other: the source pass (new or reused, with
   the published-AP gate on the full dataset), then fp32, then fp16.
8. Performance: one report for each artifact and provider.
9. Model reports (not with ``--skip-validation`` or ``--limit``).
10. The sidecar of each family that declares one (``capabilities['sidecar']``, default True), without
    blocked lineages. The family must also set ``capabilities['sidecar_writer']`` to True, and its
    batch-conversion verdict must be ``converts`` (``pipeline.sidecar.batch_conversion_verdict``).
11. Render the pages and the run summary. Exit 1 when a comparison failed.

Export-only families (``capabilities`` both False) skip steps 7 to 9 (D6, 0058).
The run summary tells why.
A family with ``sidecar`` False gets no sidecar. The run summary tells why.
The run never calls a sidecar writer with ``sidecar_writer`` False (a draft writer).
A family without the verdict ``converts`` gets no sidecar. The run summary tells why.
:func:`describe_plan` does steps 1, 3 and 4 as read-only checks for ``--dry-run``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.protobuf.message import DecodeError

from onnx_convert import FP16_CONVERSION_VERSION, read_fp16_conversion_version
from report_core import sha256_file
from skellybench.render import claim_run, render_family, write_run_summary

from . import coco_dataset, devices, reuse
from .accuracy import (
    AccuracyResult,
    onnx_report_id,
    result_from_report,
    run_onnx_pass,
    run_source_pass,
    source_report_id,
    subject,
    write_unavailable,
)
from .artifacts import (
    ArtifactInfo,
    ArtifactSpec,
    CheckpointInfo,
    ensure_artifact,
    find_raw,
    raw_export_path,
    validate_artifact_file,
)
from .benchmark import end_to_end_protocol, run_benchmark
from .family import CAPABILITY_DEFAULTS
from .image import DockerImage, ImageService, ImageWeights
from .reports import (
    blocked_artifacts,
    check_fp16_parent,
    check_published_ap,
    check_source_checkpoint,
    supersede,
    write_onnx_model_report,
    write_source_model_report,
)
from .run_context import RunContext, capture_run_context
from .sidecar import CONVERTS, batch_conversion_verdict, write_family_sidecar

LOGGER = logging.getLogger("openmmlab_exporter")

EXPORT_ONLY_REASON = (
    "{family}: export only. Accuracy and performance are not implemented for this family (D6, 0058), "
    "so the run writes no accuracy, performance or model reports for it."
)
NO_SIDECAR_REASON = (
    "{family}: no sidecar. The adapter sets capabilities['sidecar'] to False while the sidecar spec of "
    "this family is pending (decision 0050), so the run writes no {filename}."
)
DRAFT_WRITER_REASON = (
    "{family}: no sidecar. capabilities['sidecar'] is True, but capabilities['sidecar_writer'] is False. "
    "The run does not call a draft sidecar writer, so it writes no {filename}."
)
NO_CONVERSION_REASON = (
    "{family}: no sidecar. A batch 3 sidecar needs the batch-conversion verdict 'converts', but the verdict "
    "is '{verdict}': {detail}. The run writes no {filename}."
)
EARLIER_SIDECAR_REASON = (
    "{family}: {filename} from an earlier run is on disk. The run does not write it and does not remove "
    "it. It can list artifacts that are not current."
)


def has(adapter: Any, capability: str) -> bool:
    """Return the value of *capability* for the adapter (``accuracy``, ``performance`` or ``sidecar``).

    A capability that the adapter does not declare takes its value from ``CAPABILITY_DEFAULTS``. An
    unknown capability name raises ``KeyError``.
    """
    default = CAPABILITY_DEFAULTS[capability]
    return bool((getattr(adapter, "capabilities", None) or {}).get(capability, default))


def sidecar_skip_reason(adapter: Any) -> str | None:
    """Return why the run writes no sidecar for the family, or ``None`` when it can write one.

    The order of the checks: ``sidecar`` False, then ``sidecar_writer`` False (the run never calls a
    draft writer), then a batch-conversion verdict that is not ``converts``. Read only.
    """
    filename = adapter.sidecar_filename()
    if not has(adapter, "sidecar"):
        return NO_SIDECAR_REASON.format(family=adapter.family, filename=filename)
    if not has(adapter, "sidecar_writer"):
        return DRAFT_WRITER_REASON.format(family=adapter.family, filename=filename)
    verdict, detail = batch_conversion_verdict(Path(filename).stem)
    if verdict != CONVERTS:
        return NO_CONVERSION_REASON.format(family=adapter.family, verdict=verdict, detail=detail, filename=filename)
    return None


def expand_specs(specs: Sequence[ArtifactSpec], *, exports_root: Path, force: bool) -> list[ArtifactSpec]:
    """Return the specs to run, fp32 before fp16 for each size and batch.

    ``fp16`` implies ``fp32``. With *force*, a requested fp32 also makes again an fp16 child that is on
    disk, so that no fp16 points to a superseded parent.
    """
    groups: dict[tuple[str, str, int], tuple[ArtifactSpec, set[str]]] = {}
    for spec in specs:
        key = (spec.family, str(spec.identity.size_key), spec.batch)
        base, precisions = groups.setdefault(key, (spec, set()))
        precisions.add(spec.precision)
        if spec.precision == "fp16":
            precisions.add("fp32")
    expanded: list[ArtifactSpec] = []
    for base, precisions in groups.values():
        if force and "fp32" in precisions and base.sibling("fp16").path(exports_root).is_file():
            precisions.add("fp16")
        for precision in ("fp32", "fp16"):
            if precision in precisions:
                expanded.append(base.sibling(precision))
    return expanded


def _adapters(specs: Sequence[ArtifactSpec]) -> list[Any]:
    found: dict[int, Any] = {}
    for spec in specs:
        found.setdefault(id(spec.adapter), spec.adapter)
    return list(found.values())


def _identities(specs: Sequence[ArtifactSpec]) -> list[tuple[Any, Any]]:
    found: dict[tuple[str, str], tuple[Any, Any]] = {}
    for spec in specs:
        found.setdefault((spec.family, str(spec.identity.size_key)), (spec.adapter, spec.identity))
    return list(found.values())


def _identity_key(adapter: Any, identity: Any) -> tuple[str, str]:
    return (str(adapter.family), str(identity.size_key))


# --- planning ---------------------------------------------------------------------------------------


@dataclass
class SourcePlan:
    """The source pass of one size and batch."""

    key_inputs: dict[str, Any] | None
    key: str | None
    reuse_path: Path | None

    @property
    def action(self) -> str:
        return "reuse" if self.reuse_path is not None else "run"


@dataclass
class RunPlan:
    """What the run does, before it does anything."""

    checkpoints: dict[tuple[str, str], CheckpointInfo] = field(default_factory=dict)
    exports: dict[tuple[str, str, int, str], str] = field(default_factory=dict)
    export_keys: dict[tuple[str, str, int, str], dict[str, Any]] = field(default_factory=dict)
    sources: dict[tuple[str, str, int], SourcePlan] = field(default_factory=dict)
    container_reasons: list[str] = field(default_factory=list)
    stale: set[tuple[str, str, int, str]] = field(default_factory=set)
    """Published artifacts whose export inputs changed. The run makes them again."""
    added: list[ArtifactSpec] = field(default_factory=list)
    """fp16 artifacts on disk whose fp32 parent is stale. The run converts them again."""
    warnings: list[str] = field(default_factory=list)

    @property
    def needs_container(self) -> bool:
        return bool(self.container_reasons)


@dataclass
class AccuracySetup:
    """The dataset of the accuracy passes: images for each batch and the host CUDA GPU."""

    dataset: coco_dataset.CocoValDataset
    images: dict[int, coco_dataset.AccuracyImages]
    gpu_uuid: str | None
    reason: str | None = None


def _needed_identities(specs: Sequence[ArtifactSpec], *, exports_root: Path, force: bool,
                       accuracy: bool) -> set[tuple[str, str]]:
    """The identities whose checkpoint the run needs: a new fp32 export or an accuracy pass."""
    needed: set[tuple[str, str]] = set()
    for spec in specs:
        key = _identity_key(spec.adapter, spec.identity)
        if accuracy and has(spec.adapter, "accuracy"):
            needed.add(key)
        elif spec.precision == "fp32" and (force or not spec.path(exports_root).is_file()):
            needed.add(key)
    return needed


def resolve_checkpoints(specs: Sequence[ArtifactSpec], index: Mapping[str, str] | None) -> dict[tuple[str, str], CheckpointInfo]:
    """Return the checkpoint of each identity that the weights *index* holds."""
    found: dict[tuple[str, str], CheckpointInfo] = {}
    if index is None:
        return found
    for adapter, identity in _identities(specs):
        try:
            record = adapter.checkpoint(identity, index)
        except (KeyError, RuntimeError):
            continue
        found[_identity_key(adapter, identity)] = CheckpointInfo(adapter, identity, dict(record))
    return found


def _published_is_stale(spec: ArtifactSpec, plan: RunPlan, *, exports_root: Path, build_root: Path,
                        checkpoints: Mapping[tuple[str, str], CheckpointInfo]) -> str | None:
    """Return why a published artifact must be made again, or ``None`` to reuse it (D10).

    A published fp32 is a byte copy of a raw export. Its creation record (``build/raw``) holds the
    export key of that raw export. A different key means that the export inputs changed. An fp16
    artifact is stale when its fp32 parent is stale, or when its metadata does not have the current
    ``FP16_CONVERSION_VERSION`` (an fp16 of version 1 has no version). Without a creation record, or
    without the checkpoint in the image weights label, the run cannot check the inputs: it reuses the
    artifact and warns. The hash check of the published fp32 (``check_published_fp32``) applies in all
    cases.
    """
    if spec.precision != "fp32":
        if spec.sibling("fp32").key in plan.stale:
            return "its fp32 parent is made again"
        try:
            recorded = read_fp16_conversion_version(spec.path(exports_root))
        except (DecodeError, OSError):
            return None  # the contract check of the reused file reports a damaged file
        except ValueError as error:
            return f"its {error}, not {FP16_CONVERSION_VERSION}"
        if recorded != FP16_CONVERSION_VERSION:
            return (f"its fp16 conversion version is {recorded if recorded is not None else 1}, "
                    f"not {FP16_CONVERSION_VERSION}")
        return None
    if _identity_key(spec.adapter, spec.identity) not in checkpoints:
        plan.warnings.append(
            f"{spec.stem}: its checkpoint is not in the image weights label, so the run cannot compute "
            "its export key; it reuses the published file with no export-key check (use --force to make it again)"
        )
        return None
    record = reuse.read_raw_record(raw_export_path(build_root, spec.stem))
    if record is None:
        plan.warnings.append(
            f"{spec.stem}: no creation record in the build root, so the run cannot check its export "
            "inputs; it reuses the published file (use --force to make it again)"
        )
        return None
    key = reuse.key_hash(dict(spec.adapter.export_key(spec.identity, spec.batch)))
    if record.export_key != key:
        return "its export inputs changed (export key)"
    # A published file that is not its recorded raw export was changed by hand. Do not replace it
    # without notice: the lineage checks stop the run, and --force replaces it.
    return None


def plan_run(
    specs: Sequence[ArtifactSpec],
    *,
    exports_root: Path,
    build_root: Path,
    checkpoints: Mapping[tuple[str, str], CheckpointInfo],
    accuracy: AccuracySetup | None,
    force: bool,
    limit: int | None,
) -> RunPlan:
    """Decide what to reuse and what to make. Read only.

    *accuracy* is ``None`` when no accuracy pass runs.
    """
    plan = RunPlan(checkpoints=dict(checkpoints))
    requested = {spec.key for spec in specs}
    for spec in specs:
        identity_key = _identity_key(spec.adapter, spec.identity)
        if not force and spec.path(exports_root).is_file():
            reason = _published_is_stale(spec, plan, exports_root=exports_root, build_root=build_root,
                                         checkpoints=checkpoints)
            if reason is None:
                plan.exports[spec.key] = "reuse artifact"
                continue
            plan.stale.add(spec.key)
            plan.warnings.append(f"{spec.stem}: {reason}; the run makes it again")
            if spec.precision == "fp32":
                child = spec.sibling("fp16")
                if child.key not in requested and child.path(exports_root).is_file():
                    plan.added.append(child)
                    plan.stale.add(child.key)
                    plan.exports[child.key] = "convert again from the new fp32"
        if spec.precision == "fp16":
            if spec.key not in plan.stale:
                plan.exports[spec.key] = "convert from the published fp32"
            elif spec.sibling("fp32").key in plan.stale:
                plan.exports[spec.key] = "convert again from the new fp32"
            else:
                plan.exports[spec.key] = "convert again (fp16 conversion version changed)"
            continue
        if identity_key not in checkpoints:
            plan.exports[spec.key] = "export (checkpoint not in the image label)"
            plan.container_reasons.append(f"export {spec.stem}: its checkpoint is not in the image weights label")
            continue
        key_inputs = dict(spec.adapter.export_key(spec.identity, spec.batch))
        plan.export_keys[spec.key] = key_inputs
        if not force and find_raw(spec, build_root=build_root, export_key=reuse.key_hash(key_inputs)) is not None:
            plan.exports[spec.key] = "publish the reused raw export"
        else:
            plan.exports[spec.key] = "export again (export inputs changed)" if spec.key in plan.stale else "export"
            plan.container_reasons.append(f"export {spec.stem}")
    if accuracy is None or accuracy.gpu_uuid is None:
        return plan
    groups = sorted({(spec.adapter.family, str(spec.identity.size_key), spec.batch): spec
                     for spec in specs if has(spec.adapter, "accuracy")}.items())
    for (family, size_key, batch), spec in groups:
        identity_key = (family, size_key)
        if identity_key not in checkpoints:
            plan.sources[(family, size_key, batch)] = SourcePlan(None, None, None)
            plan.container_reasons.append(f"source pass {family} {size_key} b{batch}: checkpoint not in the label")
            continue
        images = accuracy.images[batch]
        dataset = {
            "annotation_sha256": images.dataset["annotation_sha256"],
            "image_list_sha256": images.dataset["image_list_sha256"],
            "gpu_uuid": accuracy.gpu_uuid,
        }
        key_inputs = dict(spec.adapter.source_key(spec.identity, batch, dataset))
        key = reuse.key_hash(key_inputs)
        found = None
        if not force and limit is None:
            subject_id = str(spec.adapter.subject_block(spec.identity, batch, None)["subject_id"])
            found = reuse.find_source_report(spec.family_dir(exports_root), subject_id, batch, key)
        plan.sources[(family, size_key, batch)] = SourcePlan(key_inputs, key, found)
        if found is None:
            plan.container_reasons.append(f"source pass {family} {size_key} b{batch}")
    return plan


def prepare_accuracy(args: Any, cuda_devices: Sequence[Mapping[str, Any]] | None,
                     host: Mapping[str, Any] | None, batches: Sequence[int]) -> AccuracySetup:
    """Check the dataset, select the images of each batch and find the host CUDA GPU."""
    dataset = coco_dataset.ensure_validation_dataset(args.coco_root, require_full_split=args.limit is None)
    ground_truth = coco_dataset.build_ground_truth(dataset.annotation_file)
    annotation_sha = coco_dataset.annotation_sha256(dataset.annotation_file)
    paths = coco_dataset.list_image_paths(dataset)
    images = {
        batch: coco_dataset.accuracy_images(paths, ground_truth, batch_size=batch, limit=args.limit,
                                            annotation_sha=annotation_sha)
        for batch in sorted(set(batches))
    }
    try:
        if host is not None:
            uuid = devices.mapped_gpu_uuid(host, cuda_devices, 0)
        else:
            uuid = devices.cuda_uuid(cuda_devices, 0)
        return AccuracySetup(dataset, images, uuid)
    except devices.DeviceMappingError as exc:
        return AccuracySetup(dataset, images, None, reason=str(exc))


# --- execution --------------------------------------------------------------------------------------


@dataclass
class _State:
    artifacts: dict[tuple[str, str, int, str], ArtifactInfo] = field(default_factory=dict)
    sources: dict[tuple[str, str, int], AccuracyResult] = field(default_factory=dict)
    onnx: dict[tuple[str, str, int, str], AccuracyResult] = field(default_factory=dict)
    failed_comparisons: list[str] = field(default_factory=list)


def execute(
    args: Any,
    specs: Sequence[ArtifactSpec],
    *,
    capture: Callable[..., RunContext] = capture_run_context,
    image: ImageService | None = None,
    image_weights: ImageWeights | None = None,
) -> int:
    """Run the export, accuracy, benchmark and report flow. Return the exit code.

    *image_weights* is the provider that the adapters were made with. The run sets the weights index
    on it before an adapter needs the index.
    """
    exports_root = Path(args.exports_root)
    image = image or DockerImage()
    image_weights = image_weights or ImageWeights()
    if args.benchmark_only:
        run_specs = list(specs)
    else:
        run_specs = expand_specs(specs, exports_root=exports_root, force=bool(args.force))
    ctx = capture(exports_root)
    claim_run(exports_root, ctx.state(status="in_progress"))
    LOGGER.info("run id: %s", ctx.run_id)
    try:
        for adapter in _adapters(run_specs):
            if not has(adapter, "accuracy") and not has(adapter, "performance"):
                ctx.warn(EXPORT_ONLY_REASON.format(family=adapter.family))
        if args.benchmark_only:
            exit_code = _benchmark_only(args, run_specs, ctx, image)
        else:
            exit_code = _run(args, run_specs, ctx, image, image_weights)
    except BaseException as exc:
        write_run_summary(exports_root, ctx.state(status="failed", exit_code=1, error=f"{type(exc).__name__}: {exc}"))
        raise
    write_run_summary(exports_root, ctx.state(status="finished", exit_code=exit_code))
    LOGGER.info("run summary: %s", exports_root / "runs" / f"{ctx.run_id}.html")
    return exit_code


def _needed_weights(specs: Sequence[ArtifactSpec], needed: set[tuple[str, str]]) -> list[str]:
    """The checkpoint filenames of the needed identities. The image workflow must supply them (D29)."""
    return sorted({identity.weights for adapter, identity in _identities(specs)
                   if _identity_key(adapter, identity) in needed and getattr(identity, "weights", None)})


def _ensure_image(args: Any, image: ImageService, reasons: Sequence[str],
                  required: Sequence[str] = ()) -> dict[str, str]:
    LOGGER.info("image workflow: %s", "; ".join(reasons) if reasons else "--rebuild-docker")
    return image.ensure(build=not bool(args.no_docker_build), rebuild=bool(args.rebuild_docker),
                        required=list(required))


def _run(args: Any, specs: Sequence[ArtifactSpec], ctx: RunContext, image: ImageService,
         image_weights: ImageWeights) -> int:
    exports_root = Path(args.exports_root)
    build_root = Path(args.build_root)
    force = bool(args.force)
    state = _State()
    accuracy_specs = [spec for spec in specs if has(spec.adapter, "accuracy")]
    run_accuracy = not args.skip_validation and bool(accuracy_specs)
    performance_specs = [spec for spec in specs if has(spec.adapter, "performance")]
    run_performance = bool(args.benchmark_providers) and bool(performance_specs)

    accuracy = None
    if run_accuracy:
        accuracy = prepare_accuracy(args, ctx.cuda_devices, ctx.host, [spec.batch for spec in accuracy_specs])
        if accuracy.gpu_uuid is None:
            ctx.warn(f"accuracy passes are unavailable: {accuracy.reason}")

    # Step 3: the weights label, and the image workflow when a needed checkpoint is not in it.
    ensured = False
    index = image.lookup_weights()
    needed = _needed_identities(specs, exports_root=exports_root, force=force, accuracy=run_accuracy)
    checkpoints = resolve_checkpoints(specs, index)
    missing = sorted(needed - set(checkpoints))
    if missing or args.rebuild_docker:
        reasons = [f"checkpoint of {family} {size} is not in the image weights label" for family, size in missing]
        index = _ensure_image(args, image, reasons, _needed_weights(specs, needed))
        ensured = True
        checkpoints = resolve_checkpoints(specs, index)
        still = sorted(needed - set(checkpoints))
        if still:
            raise RuntimeError(f"the image does not hold the checkpoints of {still}")
    image_weights.set(index)

    # Steps 4 and 5: plan, then the image workflow when the container is needed (D31).
    plan = plan_run(specs, exports_root=exports_root, build_root=build_root, checkpoints=checkpoints,
                    accuracy=accuracy, force=force, limit=args.limit)
    for warning in plan.warnings:
        ctx.warn(warning)
    if plan.added:
        specs = expand_specs([*specs, *plan.added], exports_root=exports_root, force=force)
        accuracy_specs = [spec for spec in specs if has(spec.adapter, "accuracy")]
        performance_specs = [spec for spec in specs if has(spec.adapter, "performance")]
    if plan.needs_container and not ensured:
        index = _ensure_image(args, image, plan.container_reasons, _needed_weights(specs, needed))
        image_weights.set(index)

    # Step 6: lineage checks and exports.
    for adapter, identity in _identities(accuracy_specs):
        checkpoint = checkpoints.get(_identity_key(adapter, identity))
        if checkpoint is not None:
            check_source_checkpoint(ctx, Path(adapter.family_dir(exports_root)), checkpoint, force=force)
    for spec in specs:
        checkpoint = checkpoints.get(_identity_key(spec.adapter, spec.identity))
        info = ensure_artifact(
            spec,
            blocks=ctx.blocks,
            exports_root=exports_root,
            build_root=build_root,
            checkpoint_sha256=checkpoint.sha256 if checkpoint is not None else "",
            export_key_inputs=plan.export_keys.get(spec.key),
            force=force,
            replace=spec.key in plan.stale,
        )
        family_dir = spec.family_dir(exports_root)
        check_fp16_parent(family_dir, info)
        state.artifacts[spec.key] = info
        LOGGER.info("artifact %s: %s", info.path.name, "published" if info.created else "reused")
        if info.created:
            supersede(family_dir, [spec.stem])

    # Step 7: accuracy.
    if run_accuracy and accuracy is not None:
        _accuracy(args, ctx, state, accuracy_specs, accuracy, plan, image)

    # Step 8: performance.
    if run_performance:
        protocol = _protocol(args)
        paths = None
        for spec in performance_specs:
            if paths is None:
                dataset = coco_dataset.ensure_validation_dataset(args.coco_root, require_full_split=False)
                paths = coco_dataset.list_image_paths(dataset)
            for result in run_benchmark(
                state.artifacts[spec.key], ctx=ctx, family_dir=spec.family_dir(exports_root), image_paths=paths,
                providers=args.benchmark_providers, modes=args.benchmark_modes, protocol=protocol,
                plugin_paths=args.benchmark_ep_plugins, cache_root=args.cache_root,
            ):
                LOGGER.info("performance %s %s: %s", result.subject_id, result.provider, result.status)

    # Step 9: model reports.
    _model_reports(args, ctx, state, accuracy_specs, checkpoints, image.ref())

    # Steps 10 and 11: sidecars and pages.
    _sidecars_and_pages(ctx, specs, exports_root)
    LOGGER.info("done: %d artifact(s)", len(state.artifacts))
    if state.failed_comparisons:
        LOGGER.error("accuracy comparison failed: %s", ", ".join(state.failed_comparisons))
        return 1
    return 0


def _protocol(args: Any) -> Any:
    return end_to_end_protocol(
        images=args.benchmark_images,
        warmup_passes=args.benchmark_warmup_passes,
        passes=args.benchmark_passes,
        min_pass_seconds=args.benchmark_min_pass_seconds,
        max_pass_seconds=args.benchmark_max_pass_seconds,
        cpu_threads=args.benchmark_cpu_threads,
    )


def _accuracy(args: Any, ctx: RunContext, state: _State, specs: Sequence[ArtifactSpec], accuracy: AccuracySetup,
              plan: RunPlan, image: ImageService) -> None:
    exports_root = Path(args.exports_root)
    groups: dict[tuple[str, str, int], dict[str, ArtifactSpec]] = {}
    for spec in specs:
        groups.setdefault((spec.family, str(spec.identity.size_key), spec.batch), {})[spec.precision] = spec
    for (family, size_key, batch), by_precision in sorted(groups.items()):
        first = next(iter(by_precision.values()))
        adapter, identity = first.adapter, first.identity
        family_dir = first.family_dir(exports_root)
        images = accuracy.images[batch]
        checkpoint = plan.checkpoints[(family, size_key)]
        group = (family, size_key, batch)
        if accuracy.gpu_uuid is None:
            reason = f"no host CUDA device: {accuracy.reason}"
            state.sources[group] = write_unavailable(
                ctx, family_dir, subject_block={**subject(adapter, identity, batch, None, checkpoint.artifact)},
                source=True, reason=reason)
            for precision, spec in by_precision.items():
                info = state.artifacts[spec.key]
                state.onnx[spec.key] = write_unavailable(
                    ctx, family_dir, subject_block=subject(adapter, identity, batch, precision, info.artifact),
                    source=False, reason=reason)
            continue
        fp32_id = onnx_report_id(adapter, identity, batch, "fp32", ctx.run_id) if "fp32" in by_precision else None
        source_plan = plan.sources[group]
        if source_plan.reuse_path is not None:
            source = result_from_report(source_plan.reuse_path, reused=True)
            LOGGER.info("accuracy %s b%d: reused from run %s", source.subject_id, batch, source.run_id)
        else:
            source = run_source_pass(
                adapter, identity, ctx=ctx, family_dir=family_dir, batch=batch, images=images,
                checkpoint=checkpoint, source_key=str(source_plan.key), host_gpu_uuid=accuracy.gpu_uuid,
                dataset_root=accuracy.dataset.root, build_root=Path(args.build_root),
                pair={"run_id": ctx.run_id, "partner_report_id": fp32_id} if fp32_id else None,
            )
            LOGGER.info("accuracy %s b%d: %s", source.subject_id, batch, source.status)
        state.sources[group] = source
        if images.full:
            check_published_ap(adapter, identity, source)
        for precision in ("fp32", "fp16"):
            spec = by_precision.get(precision)
            if spec is None:
                continue
            if precision == "fp32":
                pair = {"run_id": source.run_id, "partner_report_id": source.report_id}
            else:
                pair = {"run_id": ctx.run_id, "partner_report_id": fp32_id} if fp32_id else None
            result = run_onnx_pass(state.artifacts[spec.key], ctx=ctx, family_dir=family_dir, images=images,
                                   annotation_file=accuracy.dataset.annotation_file, pair=pair)
            state.onnx[spec.key] = result
            LOGGER.info("accuracy %s: %s", spec.stem, result.status)


def _model_reports(args: Any, ctx: RunContext, state: _State, specs: Sequence[ArtifactSpec],
                   checkpoints: Mapping[tuple[str, str], CheckpointInfo], image_ref: str) -> None:
    exports_root = Path(args.exports_root)
    infos = [state.artifacts[spec.key] for spec in specs]
    created = [info for info in infos if info.created]
    for info in infos:
        family_dir = info.spec.family_dir(exports_root)
        if not info.created and not (family_dir / f"{info.spec.stem}.model.json").is_file():
            ctx.warn(f"{info.path.name} has no model report and this run did not publish it; "
                     "its creation record cannot be made again, so make it again with --force")
    if args.skip_validation:
        for info in created:
            ctx.warn(f"model report not written for {info.spec.stem}: accuracy not run (--skip-validation)")
        return
    if args.limit is not None:
        for info in created:
            ctx.warn(f"model report not written for {info.spec.stem}: --limit")
        return
    for adapter, identity in _identities(specs):
        key = _identity_key(adapter, identity)
        results = sorted(((group[2], result) for group, result in state.sources.items() if group[:2] == key),
                         key=lambda item: (not item[1].measured, item[0]))
        if results and key in checkpoints:
            write_source_model_report(ctx, Path(adapter.family_dir(exports_root)), checkpoint=checkpoints[key],
                                      result=results[0][1], image_ref=image_ref)
    for info in created:
        spec = info.spec
        group = (spec.family, str(spec.identity.size_key), spec.batch)
        self_result = state.onnx.get(spec.key)
        parent_result = state.sources.get(group) if spec.precision == "fp32" else state.onnx.get(spec.sibling("fp32").key)
        report = write_onnx_model_report(
            ctx, spec.family_dir(exports_root), info=info,
            checkpoint=checkpoints[_identity_key(spec.adapter, spec.identity)],
            self_result=self_result, parent_result=parent_result,
        )
        if report is not None:
            status = report["accuracy"]["comparison"]["status"]
            LOGGER.info("model report: %s (%s)", spec.stem, status)
            if status == "fail":
                state.failed_comparisons.append(spec.stem)


def _sidecars_and_pages(ctx: RunContext, specs: Sequence[ArtifactSpec], exports_root: Path) -> None:
    for adapter in _adapters(specs):
        family_dir = Path(adapter.family_dir(exports_root))
        reason = sidecar_skip_reason(adapter)
        if reason is not None:
            filename = adapter.sidecar_filename()
            ctx.warn(reason)
            if (family_dir / filename).is_file():
                ctx.warn(EARLIER_SIDECAR_REASON.format(family=adapter.family, filename=filename))
        else:
            sidecar, why = write_family_sidecar(adapter, exports_root, blocked=blocked_artifacts(family_dir),
                                                batch_conversion=True)
            if sidecar is None:
                ctx.warn(f"no sidecar written for {adapter.family}: {why}")
            else:
                LOGGER.info("sidecar: %s", sidecar.name)
        if family_dir.is_dir():
            render_family(family_dir)


def _benchmark_only(args: Any, specs: Sequence[ArtifactSpec], ctx: RunContext, image: ImageService) -> int:
    """Benchmark published artifacts after a contract check. Write no model reports."""
    exports_root = Path(args.exports_root)
    if args.rebuild_docker:
        _ensure_image(args, image, [])
    paths = None
    count = 0
    families: dict[int, Path] = {}
    for spec in specs:
        if not has(spec.adapter, "performance"):
            continue
        artifact = spec.path(exports_root)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            ctx.warn(f"benchmark skipped for {artifact.name}: the artifact is missing")
            continue
        validate_artifact_file(spec, artifact)
        info = ArtifactInfo(spec, artifact, sha256_file(artifact), artifact.stat().st_size, False, "")
        if paths is None:
            dataset = coco_dataset.ensure_validation_dataset(args.coco_root, require_full_split=False)
            paths = coco_dataset.list_image_paths(dataset)
        family_dir = spec.family_dir(exports_root)
        families[id(spec.adapter)] = family_dir
        for result in run_benchmark(
            info, ctx=ctx, family_dir=family_dir, image_paths=paths, providers=args.benchmark_providers,
            modes=args.benchmark_modes, protocol=_protocol(args), plugin_paths=args.benchmark_ep_plugins,
            cache_root=args.cache_root,
        ):
            count += 1
            LOGGER.info("performance %s %s: %s", result.subject_id, result.provider, result.status)
    for family_dir in families.values():
        render_family(family_dir)
    LOGGER.info("done: %d benchmark report(s)", count)
    return 0


# --- dry run ----------------------------------------------------------------------------------------


def describe_plan(
    args: Any,
    specs: Sequence[ArtifactSpec],
    *,
    image: ImageService | None = None,
    image_weights: ImageWeights | None = None,
    cuda_devices: Callable[[], Sequence[Mapping[str, Any]] | None] | None = None,
) -> list[str]:
    """Return the lines of the ``--dry-run`` plan. Read only: no pull, build, export or report."""
    exports_root = Path(args.exports_root)
    image = image or DockerImage()
    image_weights = image_weights or ImageWeights()
    force = bool(args.force)
    run_specs = list(specs) if args.benchmark_only else expand_specs(specs, exports_root=exports_root, force=force)
    lines = [f"{len(run_specs)} artifact(s):"]
    if args.benchmark_only:
        lines += [f"  {spec}: benchmark the published artifact" for spec in run_specs]
        lines.append("image: not used (--benchmark-only)" + (", but --rebuild-docker rebuilds it" if args.rebuild_docker else ""))
        return lines
    accuracy_specs = [spec for spec in run_specs if has(spec.adapter, "accuracy")]
    run_accuracy = not args.skip_validation and bool(accuracy_specs)
    accuracy = None
    if run_accuracy:
        if cuda_devices is None:
            from skellybench.probes import local

            cuda_devices = local.cuda_devices
        try:
            accuracy = prepare_accuracy(args, cuda_devices(), None, [spec.batch for spec in accuracy_specs])
        except (coco_dataset.CocoDatasetError, ValueError) as exc:
            lines.append(f"accuracy: cannot plan the source passes: {exc}")
    index = image.lookup_weights()
    image_weights.set(index)
    checkpoints = resolve_checkpoints(run_specs, index)
    needed = _needed_identities(run_specs, exports_root=exports_root, force=force, accuracy=run_accuracy)
    plan = plan_run(run_specs, exports_root=exports_root, build_root=Path(args.build_root),
                    checkpoints=checkpoints, accuracy=accuracy, force=force, limit=args.limit)
    for spec in [*run_specs, *plan.added]:
        lines.append(f"  {spec}: {plan.exports.get(spec.key, '?')}")
    lines += [f"warning: {warning}" for warning in plan.warnings]
    for (family, size_key, batch), source in sorted(plan.sources.items()):
        what = f"reuse {source.reuse_path.name}" if source.reuse_path is not None else "run in the container"
        lines.append(f"  source pass {family} {size_key} b{batch}: {what}")
    if accuracy is not None and accuracy.gpu_uuid is None:
        lines.append(f"accuracy: unavailable ({accuracy.reason})")
    for adapter in _adapters(run_specs):
        if not has(adapter, "accuracy") and not has(adapter, "performance"):
            lines.append(EXPORT_ONLY_REASON.format(family=adapter.family))
        reason = sidecar_skip_reason(adapter)
        if reason is not None:
            lines.append(reason)
    missing = sorted(needed - set(checkpoints))
    reasons = [f"checkpoint of {family} {size} is not in the image weights label" for family, size in missing]
    reasons += plan.container_reasons
    if reasons or args.rebuild_docker:
        lines.append("the run needs the container: " + ("; ".join(reasons) or "--rebuild-docker"))
        lines.append(image.plan(build=not bool(args.no_docker_build), rebuild=bool(args.rebuild_docker),
                              required=_needed_weights(run_specs, needed)))
    else:
        lines.append("image: not needed (every export and source pass is reused)")
    return lines


__all__ = [
    "AccuracySetup",
    "DRAFT_WRITER_REASON",
    "EARLIER_SIDECAR_REASON",
    "EXPORT_ONLY_REASON",
    "NO_CONVERSION_REASON",
    "NO_SIDECAR_REASON",
    "RunPlan",
    "SourcePlan",
    "describe_plan",
    "execute",
    "expand_specs",
    "has",
    "plan_run",
    "prepare_accuracy",
    "resolve_checkpoints",
    "sidecar_skip_reason",
]
