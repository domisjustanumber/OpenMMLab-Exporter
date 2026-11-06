"""Rerun of the simcc-score-rule parity with the reference file of the proposal bundle.

This file uses ASD-STE100 Simplified Technical English.

The parity run of ADR-0053 loaded an earlier draft of the SimCC reference file (SHA-256 ``14305a21``).
The proposal bundle ``proposal-simcc-score-rule@openmmlab-exporter`` has a new file,
``payload/reference/post_pose_decode_simcc.py``. It has the same rule with other function names
(``peak``, ``keypoint_score``, ``mark_low_scores``, ``bin_to_pixel``, ``decode``), only the 2D decode,
and no legacy score. Before acceptance the proposal needs a parity run that loads the bundle file.

The scripts of ADR-0053 must not change. This script does not change them. It imports
``simcc_score_rule_parity.py`` and ``pose_parity_common.py`` and changes these values in memory only:

- ``pose_parity_common.load_references`` loads the five reference files from ``--references-dir``
  (the files of the ADR-0053 run), then replaces the ``simcc`` entry with an adapter of the bundle file.
  The record of the ``simcc`` entry gives the path and the SHA-256 of the bundle file.
- ``pose_parity_common.REFERENCE_AFFINE_REPO_PATH`` is the affine file in ``--references-dir``. The
  container worker of ``dump`` makes the reference crop with this file. ``--references-dir`` must be in
  the repository, because the worker reads the repository at ``/repo``.
- ``simcc_score_rule_parity.script_record`` also records this file.

The adapter gives the old function names of the harness. Each name calls the bundle file, with one
exception: ``simcc_score_legacy`` (the mean of the two softmax peaks, the skellytracker score today).
The bundle file does not have it, because it is not the proposed rule. The harness uses it only for the
comparison AP of that rule. The adapter has the same formula as the file of the ADR-0053 run.

The subcommands are those of ``simcc_score_rule_parity.py`` (``gates``, ``dump``, ``analyze``, ``ap``,
``summary``). The large arrays of the ADR-0053 dumps were not kept, so the rerun makes new dumps with the
same command (``--device cuda --threads 4``, the same box set).

usage (from the repository root)::

    uv run python decisions/scripts/simcc_score_rule_bundle_rerun.py --reference <bundle file> \
        --references-dir <folder with the five reference files of the ADR-0053 run> -- gates --out <results>
    ... -- dump --family <family> --size <size> --set <box set> --device cuda --threads 4
    uv run python decisions/scripts/simcc_score_rule_bundle_rerun.py --reference <bundle file> \
        --references-dir <folder> -- analyze --out <results> --run <work>/runs/<family>-<size>-full-noflip
    ... -- ap --out <results>
    ... -- summary --out <results>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as c  # noqa: E402
import simcc_score_rule_parity as harness  # noqa: E402

THIS_FILE = Path(__file__).resolve()
BUNDLE_FUNCTIONS = ("peak", "keypoint_score", "mark_low_scores", "bin_to_pixel", "decode")


def load_bundle_module(path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("simcc_bundle_reference", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    missing = [name for name in BUNDLE_FUNCTIONS if not hasattr(module, name)]
    if missing:
        raise SystemExit(f"{path.name} has no function {', '.join(missing)}")
    return module


def softmax_mean_score(simcc_x: np.ndarray, simcc_y: np.ndarray) -> np.ndarray:
    """The comparison rule only: 0.5 * (max softmax(simcc_x) + max softmax(simcc_y)) (ADR-0053 file)."""

    def softmax_peak(simcc: np.ndarray) -> np.ndarray:
        simcc = np.asarray(simcc)
        e = np.exp(simcc - np.max(simcc, axis=-1, keepdims=True))
        return np.max(e / np.sum(e, axis=-1, keepdims=True), axis=-1)

    return 0.5 * (softmax_peak(simcc_x) + softmax_peak(simcc_y))


def make_adapter(bundle: types.ModuleType) -> types.ModuleType:
    """The function names of the ADR-0053 harness, on the functions of the bundle file."""
    adapter = types.ModuleType("simcc_bundle_adapter")

    def simcc_peak(simcc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return bundle.peak(np.asarray(simcc))

    def simcc_score(peak_x: np.ndarray, peak_y: np.ndarray) -> np.ndarray:
        return bundle.keypoint_score(np.asarray(peak_x), np.asarray(peak_y))

    def mark_low_score(bins: np.ndarray, score: np.ndarray) -> np.ndarray:
        # The harness compares and scales the result. The value is the same in int64 and in float64.
        return bundle.mark_low_scores(np.asarray(bins), np.asarray(score)).astype(np.float64)

    def bin_to_pixel(bin_index: np.ndarray, input_extent: int, bin_count: int) -> np.ndarray:
        return bundle.bin_to_pixel(np.asarray(bin_index), input_extent, bin_count)

    def simcc_decode(simcc_x: np.ndarray, simcc_y: np.ndarray, input_width: int, input_height: int,
                     legacy: bool = False) -> tuple[np.ndarray, np.ndarray]:
        simcc_x, simcc_y = np.asarray(simcc_x), np.asarray(simcc_y)
        if not legacy:
            result = bundle.decode(simcc_x, simcc_y, [input_height, input_width])
            return result["keypoints"], result["scores"]
        bin_x, _ = bundle.peak(simcc_x)
        bin_y, _ = bundle.peak(simcc_y)
        score = softmax_mean_score(simcc_x, simcc_y)
        bins = bundle.mark_low_scores(np.stack([bin_x, bin_y], axis=-1), score)
        keypoints = np.stack([bundle.bin_to_pixel(bins[..., 0], input_width, simcc_x.shape[-1]),
                              bundle.bin_to_pixel(bins[..., 1], input_height, simcc_y.shape[-1])], axis=-1)
        return keypoints, score

    adapter.simcc_peak = simcc_peak
    adapter.simcc_score = simcc_score
    adapter.simcc_score_legacy = softmax_mean_score
    adapter.mark_low_score = mark_low_score
    adapter.bin_to_pixel = bin_to_pixel
    adapter.simcc_decode = simcc_decode
    return adapter


def install(reference: Path, references_dir: Path) -> None:
    """Change the two harness functions in memory. The files of ADR-0053 do not change."""
    bundle = load_bundle_module(reference)
    adapter = make_adapter(bundle)
    try:
        bundle_path = reference.resolve().relative_to(c.REPO).as_posix()
    except ValueError:
        bundle_path = reference.name
    bundle_sha256 = c.sha256_file(reference)
    affine = references_dir / c.REFERENCE_FILES["affine"]
    try:
        affine_repo_path = affine.resolve().relative_to(c.REPO).as_posix()
    except ValueError:
        raise SystemExit("--references-dir must be in the repository (the container worker reads /repo)") from None
    original_load = c.load_references

    def load_references(plans_dir: Path = references_dir) -> dict[str, Any]:
        refs = original_load(references_dir)
        refs["simcc"] = c.Reference("simcc", adapter, bundle_path, bundle_sha256)
        return refs

    def script_record() -> dict[str, Any]:
        return c.repo_record([harness.THIS_FILE, harness.AP_WORKER, harness.WRAPPER_WORKER, THIS_FILE])

    c.load_references = load_references
    c.REFERENCE_AFFINE_REPO_PATH = affine_repo_path
    harness.script_record = script_record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="payload/reference/post_pose_decode_simcc.py of the proposal bundle")
    parser.add_argument("--references-dir", required=True, type=Path,
                        help="the folder with the five reference files of the ADR-0053 run")
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="-- <subcommand of simcc_score_rule_parity.py>")
    args = parser.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    if not rest or rest[0] not in ("gates", "dump", "analyze", "ap", "summary"):
        raise SystemExit("give -- gates|dump|analyze|ap|summary <options>")
    install(args.reference.resolve(), args.references_dir.resolve())
    sys.argv = [str(harness.THIS_FILE), *rest]
    return harness.main()


if __name__ == "__main__":
    raise SystemExit(main())
