"""Export matrix CLI: roles x sizes x batch sizes x precisions.

Mirrors Ultralytics-Exporter/export_all.py: per-variant artifacts under
exports/, skip-and-resume via report presence, PyTorch-vs-ONNX COCO val2017
validation reports beside every artifact, family sidecar rewritten after each
variant, and a run-level overview at the end.

Batch conversion is deliberately NOT part of this pipeline (excluded scope).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exporter import (
    benchmark,
    docker_runner,
    export_onnx,
    models,
    quantize,
    report,
    sidecar,
    validation,
)


def _parse_list(value: str) -> tuple[str, ...]:
    cleaned = value.strip().strip("[]")
    return tuple(item.strip() for item in cleaned.split(",") if item.strip())


def _parse_batch_list(value: str) -> tuple[int, ...]:
    batches = tuple(int(item) for item in _parse_list(value))
    if not batches or any(batch < 1 for batch in batches):
        raise argparse.ArgumentTypeError(f"invalid batch list: {value!r} (need ints >= 1)")
    return batches


def _selected_precisions(args: argparse.Namespace) -> tuple[str, ...]:
    chosen = tuple(p for p in models.PRECISIONS if getattr(args, p))
    return chosen or (models.DEFAULT_PRECISION,)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detectors", action="store_true", help="export detector models")
    parser.add_argument("--pose", action="store_true", help="export pose models")
    parser.add_argument(
        "--sizes",
        type=str,
        default="",
        help=f"comma list from {models.DETECTOR_SIZE_KEYS} / {models.POSE_SIZE_KEYS}",
    )
    parser.add_argument("--batch", "--batches", dest="batches", type=_parse_batch_list,
                        default=(models.DEFAULT_BATCH_SIZE,))
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--coco-cache", type=str, default=None,
                        help="COCO val2017 cache (default: ../_datasets/coco_data/coco_val2017)")
    parser.add_argument("--exports-root", type=Path, default=models.EXPORTS_ROOT,
                        help="publishable output: artifacts, reports, sidecars, overviews")
    parser.add_argument("--build-root", type=Path, default=models.BUILD_ROOT,
                        help="disposable intermediates: dynamic-graph cache and eval metrics")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--rebuild-docker", action="store_true",
                        help="always rebuild and publish the Docker image, even when no export needs it")
    parser.add_argument("--no-docker-build", action="store_true",
                        help="pull the image if needed, but stop where a build would be required")
    parser.add_argument("--dry-run", action="store_true", help="print the matrix and the image plan; change nothing")
    args = parser.parse_args(argv)

    if args.rebuild_docker and (args.no_docker_build or args.dry_run):
        parser.error("--rebuild-docker cannot be combined with --no-docker-build or --dry-run")
    if args.sizes:
        sizes = _parse_list(args.sizes)
        known = set(models.DETECTOR_SIZE_KEYS) | set(models.POSE_SIZE_KEYS)
        unknown = [s for s in sizes if s not in known]
        if unknown:
            parser.error(f"unknown sizes: {unknown}")
        args.sizes = sizes
    else:
        args.sizes = None
    return args


def build_matrix(args: argparse.Namespace) -> list[tuple[models.RtmModelIdentity, int, str]]:
    identities = models.selected_identities(args.detectors, args.pose, args.sizes)
    precisions = _selected_precisions(args)
    return [
        (identity, batch, precision)
        for identity in identities
        for batch in args.batches
        for precision in precisions
    ]


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _skip_validation_performance(batch_size: int) -> dict:
    none_block = {"ap": None, "ar": None, "fps": None, "speed_ms_per_image": None}
    return {
        "dataset": models.DATASET_NAME,
        "pytorch": {**none_block, "from_cache": False, "cache_path": None},
        "converted": {
            **none_block,
            "batching_policy": "drop_last",
            "static_batch_size": batch_size,
            "full_image_count": None,
            "evaluated_image_count": None,
            "dropped_image_count": None,
            "dropped_percent": None,
        },
    }


def _safe_rewrite_sidecar(family: str, exports_root: Path) -> None:
    try:
        sidecar.write_sidecar(family, exports_root)
    except sidecar.SidecarError as exc:
        print(f"warning: sidecar not rewritten for {family}: {exc}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    matrix = build_matrix(args)
    if args.dry_run:
        for identity, batch, precision in matrix:
            print(f"{identity.model_id} b{batch} {precision}")
        if matrix:
            print(docker_runner.plan_image(build=not args.no_docker_build).render())
        return 0

    coco_cache = models.resolve_coco_cache(args.coco_cache)
    exports_root = Path(args.exports_root)
    build_root = Path(args.build_root)
    # The image workflow runs only when an export or source pass needs the container, or
    # with --rebuild-docker (D31). Skipped-only runs never touch Docker.
    needs_container = any(
        not report.reports_complete(models.artifact_path(identity, batch, precision, exports_root))
        for identity, batch, precision in matrix
    )
    weights_source = None
    if needs_container or args.rebuild_docker:
        weights_source = docker_runner.ensure_image(
            build=not args.no_docker_build, rebuild=args.rebuild_docker
        )
    payloads: list[dict] = []
    baselines: dict[tuple[str, int], dict] = {}

    for identity, batch, precision in matrix:
        variant = f"{identity.model_id}_b{batch}_{precision}"
        print(f"\n=== {variant} ===")
        artifact = models.artifact_path(identity, batch, precision, exports_root)

        if report.reports_complete(artifact):
            print(f"skipping {variant}: reports already complete")
            payload = report.load_report(artifact)
            if payload:
                payloads.append(payload)
            _safe_rewrite_sidecar(identity.family, exports_root)
            continue

        fp32_artifact = export_onnx.export_fp32_onnx(
            identity, batch, exports_root, build_root=build_root, build=not args.no_docker_build,
            weights_source=weights_source,
        )
        if precision == "fp16":
            quantize.export_fp16(fp32_artifact, artifact)
        if precision != "fp32":
            import shutil

            for getter in (models.pipeline_json_path, models.env_json_path):
                source, target = getter(fp32_artifact), getter(artifact)
                if source.is_file() and not target.is_file():
                    shutil.copy2(source, target)

        if args.skip_validation:
            performance = _skip_validation_performance(batch)
        else:
            key = (identity.model_id, batch)
            if key not in baselines:
                baselines[key] = validation.get_or_create_source_baseline(
                    identity, batch, coco_cache=coco_cache, build_root=build_root,
                    weights_source=weights_source,
                )
            baseline = baselines[key]
            # The host-side eval decodes as the family sidecar declares, so it must list this artifact.
            _safe_rewrite_sidecar(identity.family, exports_root)
            converted = validation.validate_onnx_artifact(
                identity, batch, precision, artifact, coco_cache=coco_cache,
                exports_root=exports_root, build_root=build_root,
            )
            bench = benchmark.benchmark_onnx(
                artifact,
                batch,
                sidecar_path=models.sidecar_path(identity.family, exports_root),
                size_key=identity.size_key,
                coco_cache=coco_cache,
            )
            performance = {
                "dataset": models.DATASET_NAME,
                "pytorch": {
                    "ap": baseline["ap"],
                    "ar": baseline["ar"],
                    "fps": None,
                    "speed_ms_per_image": None,
                    "from_cache": baseline["from_cache"],
                    "cache_path": baseline.get("cache_path"),
                },
                "converted": {
                    "ap": converted["ap"],
                    "ar": converted["ar"],
                    "fps": bench["fps"],
                    "speed_ms_per_image": bench["speed_ms_per_image"],
                    "speed_breakdown_ms": bench["speed_breakdown_ms"],
                    "letterbox_ms_per_image": bench["letterbox_ms_per_image"],
                    "postprocess_scope": bench["postprocess_scope"],
                    "nms_score_threshold": bench["nms_score_threshold"],
                    "detections_per_image": bench["detections_per_image"],
                    "batching_policy": converted["batching_policy"],
                    "static_batch_size": batch,
                    "full_image_count": bench["full_image_count"],
                    "evaluated_image_count": converted["evaluated_image_count"],
                    "dropped_image_count": converted["dropped_image_count"],
                    "dropped_percent": converted["dropped_percent"],
                },
            }

        environment = report.merge_environment(
            report.collect_host_environment(), _read_json(models.env_json_path(artifact))
        )
        payload = report.build_report_payload(
            identity=identity,
            batch_size=batch,
            precision=precision,
            artifact_path=artifact,
            performance=performance,
            environment=environment,
        )
        json_path, html_path = report.write_report_files(payload)
        print(f"wrote report: {json_path}")
        _safe_rewrite_sidecar(identity.family, exports_root)
        payloads.append(payload)

    if payloads:
        overview_json, overview_html = report.write_overview(exports_root, payloads)
        print(f"\nwrote overview: {overview_html}")
    # RTMO is sidecar-only: refresh it when its artifacts are present, without
    # making it part of the export matrix.
    if models.family_dir(models.FAMILY_RTMO_BODY7, exports_root).is_dir():
        _safe_rewrite_sidecar(models.FAMILY_RTMO_BODY7, exports_root)
    print(f"done: {len(payloads)} variant report(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
