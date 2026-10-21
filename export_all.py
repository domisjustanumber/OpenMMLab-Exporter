"""CLI: export OpenMMLab models to ONNX, validate them, benchmark them and write the reports.

This module uses ASD-STE100 Simplified Technical English.

The CLI only parses the arguments, makes the family adapters, builds the size x batch x precision
matrix and calls :func:`pipeline.execute`. ``--dry-run`` and ``--render-reports`` run before the
pipeline. All export, accuracy, benchmark and report behavior is in the packages.

Families: ``--detectors`` selects ``rtmdet_person``. ``--pose`` selects ``rtmw`` and ``rtmo`` when
their packages exist. Without either flag, the CLI selects all families (D17). A size key that two
selected families share must use the form ``<family>:<size>``.

Exit codes: 0 for success, 1 for a failed comparison, a lineage error, a claimed run ID or another
condition that stops the run, 2 for invalid arguments.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from onnx_runtime.providers import MODES, PROVIDER_KEYS, provider_spec

LOGGER = logging.getLogger("openmmlab_exporter")

REPO_ROOT = Path(__file__).resolve().parent
EXPORTS_ROOT_DEFAULT = REPO_ROOT / "exports"
BUILD_ROOT_DEFAULT = REPO_ROOT / "build"
CACHE_ROOT_DEFAULT = REPO_ROOT / "build" / "cache"

DEFAULT_BATCH_SIZE = 3
"""D15: the default batch size."""
DEFAULT_PRECISIONS: tuple[str, ...] = ("fp16",)
"""D15: the default precision. fp16 implies fp32, its parent."""
PRECISIONS: tuple[str, ...] = ("fp32", "fp16")

FAMILY_PACKAGES: dict[str, tuple[str, ...]] = {
    "detectors": ("rtmdet_person",),
    "pose": ("rtmw", "rtmo"),
}
"""The adapter packages of each role (D17). A missing package is skipped."""


# --- adapters ---------------------------------------------------------------------------------------


def _make_adapter(module: Any, image_weights: Callable[[], Any] | None) -> Any:
    """Return the adapter of *module*, made with the pipeline weights provider when it accepts one."""
    default = module.ADAPTER
    if image_weights is None:
        return default
    try:
        return type(default)(image_weights=image_weights)
    except TypeError:
        return default


def load_adapters(roles: Iterable[str], *, image_weights: Callable[[], Any] | None = None) -> list[Any]:
    """Import the adapter packages of *roles*. Skip a package that does not exist yet."""
    adapters = []
    for role in roles:
        for package in FAMILY_PACKAGES[role]:
            try:
                module = importlib.import_module(package)
            except ModuleNotFoundError as exc:
                if exc.name != package:
                    raise
                continue
            adapters.append(_make_adapter(module, image_weights))
    return adapters


# --- argument parsing -------------------------------------------------------------------------------


def _parse_list(value: str, *, cast: Callable[[str], Any] = str, valid: Iterable[Any] | None = None,
                name: str = "value") -> list[Any]:
    """Parse ``a,b`` or ``[a, b]`` into a list in order, without duplicates."""
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"{name} must not be empty")
    allowed = list(valid) if valid is not None else None
    parsed: list[Any] = []
    for token in tokens:
        try:
            item = cast(token)
        except (TypeError, ValueError):
            raise ValueError(f"{name} has an invalid value {token!r}") from None
        if allowed is not None and item not in allowed:
            raise ValueError(f"{name} has an invalid value {token!r}; expected one of {allowed}")
        if item not in parsed:
            parsed.append(item)
    return parsed


def _parse_batches(value: str) -> list[int]:
    batches = _parse_list(value, cast=int, name="--batch")
    if any(batch < 1 for batch in batches):
        raise ValueError(f"--batch must be >= 1, got {batches}")
    return batches


def _parse_providers(value: str | None) -> list[str]:
    if not value:
        return []
    requested = _parse_list(value, valid=(*PROVIDER_KEYS, "all"), name="--benchmark-providers")
    if "all" in requested:
        return list(PROVIDER_KEYS)
    return [provider for provider in PROVIDER_KEYS if provider in requested]


def _parse_modes(value: str) -> list[str]:
    requested = _parse_list(value, valid=(*MODES, "both"), name="--benchmark-modes")
    if "both" in requested:
        return list(MODES)
    return [mode for mode in MODES if mode in requested]


def _parse_ep_plugins(values: Sequence[str]) -> dict[str, str]:
    plugins: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not separator or not name or not path:
            raise ValueError(f"--benchmark-ep-plugin expects NAME=PATH, got {value!r}")
        if name not in PROVIDER_KEYS:
            raise ValueError(f"--benchmark-ep-plugin has an unknown provider {name!r}")
        spec = provider_spec(name)
        if not spec.plugin_env and not spec.plugin_package:
            raise ValueError(f"--benchmark-ep-plugin does not apply to {name!r}; onnxruntime includes it")
        plugins[name] = str(Path(path).expanduser().resolve())
    return plugins


def _selected_precisions(args: argparse.Namespace) -> list[str]:
    """Return the precisions. fp16 implies fp32, except for ``--benchmark-only``."""
    requested = {precision for precision in PRECISIONS if getattr(args, precision, False)}
    if not requested:
        requested = set(DEFAULT_PRECISIONS)
    if "fp16" in requested and not args.benchmark_only:
        requested.add("fp32")
    return [precision for precision in PRECISIONS if precision in requested]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export OpenMMLab models to ONNX (fp32/fp16, static batches) with COCO val2017 validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--detectors", action="store_true", help="select the detector families (rtmdet-person)")
    parser.add_argument("--pose", action="store_true", help="select the pose families (rtmw, rtmo)")
    parser.add_argument("--sizes", default="", help="comma list of size keys, or <family>:<size>; default all")
    parser.add_argument("--batch", "--batches", dest="batches", default=str(DEFAULT_BATCH_SIZE),
                        help="comma list of static batch sizes")
    parser.add_argument("--fp32", action="store_true", help="export the fp32 artifact")
    parser.add_argument("--fp16", action="store_true", help="export the fp16 artifact (also exports fp32, its parent)")
    parser.add_argument("--coco-root", default=None,
                        help="COCO val2017 root (else OPENMMLAB_EXPORTER_DATA_ROOT, else ../_datasets/coco_data/coco_val2017)")
    parser.add_argument("--exports-root", default=str(EXPORTS_ROOT_DEFAULT))
    parser.add_argument("--build-root", default=str(BUILD_ROOT_DEFAULT),
                        help="raw exports and container work files; must be inside the repository")
    parser.add_argument("--cache-root", default=str(CACHE_ROOT_DEFAULT), help="execution provider caches")
    parser.add_argument("--skip-validation", action="store_true",
                        help="skip accuracy; the run writes no model reports for new artifacts")
    parser.add_argument("--limit", type=int, default=None,
                        help="debug: evaluate a stride sample of N images; no source-pass reuse, no model reports")
    parser.add_argument("--force", action="store_true",
                        help="make fresh raw exports and source passes, publish again and supersede the old reports")
    parser.add_argument("--rebuild-docker", action="store_true", help="always rebuild and publish the image")
    parser.add_argument("--no-docker-build", action="store_true",
                        help="allow an image pull, but stop where the image workflow would build")
    parser.add_argument("--benchmark-providers", default=None,
                        help=f"comma list of providers to benchmark: {','.join(PROVIDER_KEYS)} or 'all' (default: none)")
    parser.add_argument("--benchmark-modes", default="both", help="device,host or both")
    parser.add_argument("--benchmark-images", type=int, default=120, help="images in the stride-sampled subset")
    parser.add_argument("--benchmark-warmup-passes", type=int, default=1)
    parser.add_argument("--benchmark-passes", type=int, default=5)
    parser.add_argument("--benchmark-min-pass-seconds", type=float, default=1.0)
    parser.add_argument("--benchmark-max-pass-seconds", type=float, default=30.0)
    parser.add_argument("--benchmark-cpu-threads", type=int, default=0, help="0 keeps the ORT default")
    parser.add_argument("--benchmark-ep-plugin", action="append", default=[], metavar="NAME=PATH",
                        help="EP plugin library for openvino_gpu or tensorrt_rtx (repeatable)")
    parser.add_argument("--benchmark-only", action="store_true",
                        help="benchmark the published artifacts after a contract check; no export or accuracy")
    parser.add_argument("--render-reports", action="store_true",
                        help="render every HTML page again from the JSON reports, then exit (writes no JSON)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and check the arguments. Exit 2 for an invalid argument, before any work."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rebuild_docker:
        for flag, name in ((args.no_docker_build, "--no-docker-build"), (args.dry_run, "--dry-run"),
                           (args.render_reports, "--render-reports")):
            if flag:
                parser.error(f"--rebuild-docker contradicts {name}")
    try:
        args.batch_sizes = _parse_batches(args.batches)
        args.benchmark_providers = _parse_providers(args.benchmark_providers)
        args.benchmark_modes = _parse_modes(args.benchmark_modes)
        args.benchmark_ep_plugins = _parse_ep_plugins(args.benchmark_ep_plugin)
    except ValueError as exc:
        parser.error(str(exc))
    args.size_tokens = [token.strip() for token in args.sizes.split(",") if token.strip()]
    args.precisions = _selected_precisions(args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    checks = (
        (args.benchmark_images < 1, "--benchmark-images must be >= 1"),
        (args.benchmark_warmup_passes < 0, "--benchmark-warmup-passes must be >= 0"),
        (args.benchmark_passes < 1, "--benchmark-passes must be >= 1"),
        (args.benchmark_min_pass_seconds < 0, "--benchmark-min-pass-seconds must be >= 0"),
        (args.benchmark_max_pass_seconds < args.benchmark_min_pass_seconds,
         "--benchmark-max-pass-seconds must be >= --benchmark-min-pass-seconds"),
        (args.benchmark_cpu_threads < 0, "--benchmark-cpu-threads must be >= 0"),
        (args.benchmark_only and not args.benchmark_providers, "--benchmark-only requires --benchmark-providers"),
        (args.benchmark_only and args.render_reports, "--benchmark-only and --render-reports are mutually exclusive"),
        (args.render_reports and bool(args.benchmark_providers), "--render-reports does not accept --benchmark-providers"),
    )
    for failed, message in checks:
        if failed:
            parser.error(message)
    args.roles = [role for role, flag in (("detectors", args.detectors), ("pose", args.pose)) if flag] or list(FAMILY_PACKAGES)
    args.exports_root = Path(args.exports_root).expanduser().resolve()
    args.build_root = Path(args.build_root).expanduser().resolve()
    args.cache_root = Path(args.cache_root).expanduser().resolve()
    return args


# --- matrix -----------------------------------------------------------------------------------------


def select_identities(adapters: Sequence[Any], tokens: Sequence[str]) -> list[tuple[Any, Any]]:
    """Return ``(adapter, identity)`` pairs for the size *tokens*, or every identity when empty.

    Raises:
        ValueError: for an unknown size, or a size key that two selected families share.
    """
    if not tokens:
        return [(adapter, identity) for adapter in adapters for identity in adapter.identities()]
    chosen: list[tuple[Any, Any]] = []
    for token in tokens:
        family, separator, size = token.rpartition(":")
        matches = [
            (adapter, identity)
            for adapter in adapters
            if not separator or adapter.family == family
            for identity in adapter.identities()
            if identity.size_key == size
        ]
        if not matches:
            known = sorted({f"{adapter.family}:{identity.size_key}" for adapter in adapters
                            for identity in adapter.identities()})
            raise ValueError(f"--sizes has an unknown size {token!r}; expected one of {known}")
        if len(matches) > 1:
            families = sorted(adapter.family for adapter, _ in matches)
            raise ValueError(f"--sizes {token!r} is in {families}; use <family>:{size}")
        if matches[0] not in chosen:
            chosen.append(matches[0])
    order = {(id(adapter), identity.size_key): (index, adapter.size_rank(identity))
             for index, adapter in enumerate(adapters) for identity in adapter.identities()}
    return sorted(chosen, key=lambda pair: order[(id(pair[0]), pair[1].size_key)])


def build_matrix(pairs: Sequence[tuple[Any, Any]], batch_sizes: Sequence[int], precisions: Sequence[str]) -> list[Any]:
    """Return the artifact specs: family, then identity, then batch, then precision."""
    from pipeline import ArtifactSpec

    return [
        ArtifactSpec(adapter, identity, batch, precision)
        for adapter, identity in pairs
        for batch in batch_sizes
        for precision in precisions
        if precision in adapter.precisions
    ]


def main(
    argv: Sequence[str] | None = None,
    *,
    adapters: Sequence[Any] | None = None,
    image: Any | None = None,
    capture: Callable[..., Any] | None = None,
) -> int:
    """Run the CLI. *adapters*, *image* and *capture* replace the real ones in tests."""
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    if args.render_reports:
        from pipeline import rebuild_reports

        LOGGER.info("rendered pages again: %s", rebuild_reports(args.exports_root))
        return 0

    from pipeline import ImageWeights, RunStopError, describe_plan, execute

    image_weights = ImageWeights()
    if adapters is None:
        adapters = load_adapters(args.roles, image_weights=image_weights)
    try:
        pairs = select_identities(adapters, args.size_tokens)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    specs = build_matrix(pairs, args.batch_sizes, args.precisions)
    if not specs:
        print("error: no artifacts selected", file=sys.stderr)
        return 2

    if args.dry_run:
        for line in describe_plan(args, specs, image=image, image_weights=image_weights):
            print(line)
        return 0

    options: dict[str, Any] = {"image": image, "image_weights": image_weights}
    if capture is not None:
        options["capture"] = capture
    try:
        return execute(args, specs, **options)
    except (FileExistsError, RunStopError) as exc:
        LOGGER.error("%s", exc)
        return 1


__all__ = [
    "BUILD_ROOT_DEFAULT",
    "CACHE_ROOT_DEFAULT",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_PRECISIONS",
    "EXPORTS_ROOT_DEFAULT",
    "FAMILY_PACKAGES",
    "build_matrix",
    "build_parser",
    "load_adapters",
    "main",
    "parse_args",
    "select_identities",
]


if __name__ == "__main__":
    raise SystemExit(main())
