"""Parity of the change proposal heatmap-decode-refinement (part 5) on the two ViTPose families.

This file uses ASD-STE100 Simplified Technical English.

Proposal: ``plans/sidecar-proposal-heatmap-decode-refinement.md`` (section ``post.pose.decode.heatmap``,
slug ``heatmap-decode-refinement``). It depends on ``plans/sidecar-proposal-pose-decode-flip-test.md``
(section ``post.pose.flip_test``). Part 5 of the proposal sets five gates. This script writes them to
``gates.json`` before a run, and then measures them.

The script uses the top-down pose parity harness. It does not change the harness:

- ``pose_parity_common.py``: the family table, the box rules, the image cache, the GPU lock, the docker
  runner, the dump reader, the sidecar path on the host and the export error;
- ``pose_parity_vitae_worker.py``: the upstream (ViTAE-Transformer/ViTPose ``c050ed2``, mmpose 0.24.0,
  torch 1.9.0+cpu) in the local image ``vitae-keycheck:scratch``;
- ``pose_parity_boxes.json`` (the recorded set) or the full set of ``pose_parity_boxes.py --set full``.

The host has no pycocotools (``AGENTS.md``, section 4). The AP scorer of gate 5 thus runs in a container
(``heatmap_decode_refinement_parity_scorer.py``, pycocotools in the exporter image, no GPU).

Families: ``vitposepp-wholebody133`` and ``vitpose-coco25`` (part 5). Box rule: ``coco_xywh`` (part 5, row
"Upstream reference": ViTAE gets the COCO ``xywh`` box unchanged with ``format='xywh'``; the host gets
``(x, y, x + w, y + h)``). Two runs: the config ``test_cfg`` (mode ``flip``) and ``flip_test=False``
(mode ``noflip``).

The sidecar path on the host uses the reference files of the proposals in place of the missing spec
features: the crop ``pixel_std_200`` (affine-crop-arithmetic; the same box as the upstream crop), the
normalization ``host_f32`` (the exporter host form; gate 1 records the difference), the flip test of the
pose-decode-flip-test reference (``shift_heatmap: true``, the name pairs of the upstream metainfo), the
decode of the reference file of this proposal (``quarter_offset``) and the closed-form unprojection of
the affine-crop-arithmetic reference (``x_src = x * crop_w / T_w + c_x - crop_w / 2``, the one-step form
of 2.3 of this proposal). The ONNX files are the interim exports of 2026-10-25 (fp32, batch 1) on ONNX
Runtime CUDA (TF32 on, D14).

Subcommands (run them from the repository root with ``uv run python``, in this order):

- ``gates``: write ``gates.json``: the gates of part 5 and the interpretations. Run it before any other step.
- ``dump``: the upstream dumps of one family and size (the harness worker, CPU), in chunks of persons.
- ``select``: the selection pass: the decode branches in the upstream outputs, and one COCO image ID and
  annotation ID for each branch. Run it before ``run``.
- ``run``: the gated run: the host sidecar path for each person, the export error with the same ONNX
  Runtime session, and gates 1 to 4. It also writes the COCO keypoint results for gate 5.
- ``ap``: gate 5: the body OKS AP of the host results and of the upstream results.
- ``prune``: remove the large upstream arrays of the chunks after ``run`` (the small arrays stay).
- ``summary``: collect the results of all runs in ``results.json``.

Folders: ``--results`` or ``HEATMAP_PARITY_RESULTS`` (outside the repository). The work folder is
``<results>/work`` (dumps and image cache). The harness variables give the other folders:
``POSE_PARITY_INTERIM``, ``POSE_PARITY_WEIGHTS`` and ``POSE_PARITY_GPU_LOCK``. The result files hold no
host path: paths are relative to the results folder, or container paths.

usage::

    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py gates
    uv run python notes/decisions/scripts/pose_parity_boxes.py --set full --out <results>/work/boxsets/full.json
    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py dump --family vitposepp-wholebody133 \
        --size s --set <results>/work/boxsets/full.json --chunk-size 500 --label full
    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py select --family vitposepp-wholebody133 \
        --size s --label full
    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py run --family vitposepp-wholebody133 \
        --size s --label full
    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py ap --family vitposepp-wholebody133 \
        --size s --label full
    uv run python notes/decisions/scripts/heatmap_decode_refinement_parity.py summary
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as c  # noqa: E402

SLUG = "heatmap-decode-refinement"
PROPOSAL = "plans/sidecar-proposal-heatmap-decode-refinement.md"
FAMILIES = ("vitposepp-wholebody133", "vitpose-coco25")
BOX_RULE = "coco_xywh"
MODES = ("flip", "noflip")
GATE3_PX = 1e-3
GATE5_AP = 0.005
SCORE_THRESHOLD = 0.2
SCORER = c.SCRIPTS / "heatmap_decode_refinement_parity_scorer.py"
SCORER_IMAGE = c.MMPOSE_IMAGE
ENV_RESULTS = "HEATMAP_PARITY_RESULTS"
GATES_FORMAT = "heatmap-decode-refinement-gates-1"
SELECTION_FORMAT = "heatmap-decode-refinement-selection-1"
RUN_FORMAT = "heatmap-decode-refinement-run-1"
LARGE_ARRAYS = ("crop", "input", "crop_reference", "flip.raw", "flip.raw_flip", "flip.back", "flip.decode_in",
                "noflip.raw")
"""The upstream arrays that ``prune`` removes. The cells, the keypoints and the scores stay."""
BRANCHES = ("step_both_axes", "equal_neighbours", "border_band", "row_or_column_1", "last_row_or_column",
            "mmpose_refine_differs", "low_score_minus_one", "argmax_tie")
LISTED = 200
"""The maximum number of listed points in one list of a result file."""


# ---------------------------------------------------------------------------
# Gates (part 5 of the proposal, set before the run)
# ---------------------------------------------------------------------------

PART5_GATES = {
    "G1_preprocessed_input": {
        "part5_text": "(1) Preprocessed input: record the maximum absolute difference. It is not 0 for these "
                      "families: the normalization row is a near-miss (plan T2; plan appendix A.3: 4.8e-7 for the "
                      "ViTAE float32 form, secondary), with its own proposal "
                      "(plans/sidecar-proposal-normalize-arithmetic.md, slug normalize-arithmetic).",
        "gate": "recorded, not gated",
        "measure": "for each crop and for each image: max |host tensor - upstream tensor|. The host tensor is host_f32 "
                   "of the host crop; the upstream tensor is the NormalizeTensor output of ViTAE. The script also "
                   "compares the two uint8 crops (expected equal: the same arithmetic and OpenCV 5.0.0 on both sides).",
        "expected": "about 4.8e-7 (plan appendix A.3, secondary)",
    },
    "G2_export_error": {
        "part5_text": "(2) Export error E of each crop: the maximum absolute difference of the heatmap between the "
                      "ONNX file and the ViTAE model on the same tensor. It is recorded, not gated.",
        "gate": "recorded, not gated; the report gives the maximum and the 99th percentile over the crops "
                "(part 5, row 'Export error')",
    },
    "G3_decode_only": {
        "part5_text": "(3) Decode only (this section alone): the upstream averaged heatmap (output_heatmap) goes "
                      "into the reference decode of part 3 and the host unprojection, with the host box of the box "
                      "rule (row 'Upstream reference'), so that the host crop and the upstream crop are the same "
                      "box. Against the upstream preds: per-point difference in source pixels at most 1e-3 px "
                      "(float32 noise of transform_preds, post_transforms.py:190-192, which writes into a float32 "
                      "array; the scratch check of part 1 gives 1.2e-4 px), and the score difference 0 (the same "
                      "maximum of the same array).",
        "bound_px": GATE3_PX,
        "bound_score": 0.0,
    },
    "G4_full_path": {
        "part5_text": "(4) Full path (the ONNX file, the host flip test of post.pose.flip_test, this decode): where "
                      "the upstream peak exceeds the second-largest value of its channel by more than 2 * E, the "
                      "host cell equals the upstream cell. Where also each neighbour difference that the step reads "
                      "is larger than 2 * E in absolute value, the host step equals the upstream step, and gate (3) "
                      "applies to the point. Other changes are allowed, counted and listed. Score: abs(score_host - "
                      "score_upstream) <= E of the crop (a maximum changes by at most the largest change of its "
                      "inputs).",
        "bound_px": GATE3_PX,
    },
    "G5_body_oks_ap": {
        "part5_text": "(5) Body OKS AP on the 17 COCO points of the full image set: abs(AP_host - AP_upstream) <= "
                      "0.005 (the fp32 gate of this exporter, D5 in notes/decisions/migration-decisions.md:55). The "
                      "25-point family has no OKS sigmas for neck and mid hip, so gates (3) and (4) are per-point "
                      "differences.",
        "bound_ap": GATE5_AP,
    },
}

EXTRA_GATES = {
    "row_count": {
        "gate": "the upstream pose count and the host pose count of each image equal the box count of the image",
        "source": "part 5, row 'Row count for each image': 'one pose for each box on both sides'",
    },
    "geometry": {
        "gate": "recorded: the host centre and crop size against the upstream centre and scale * 200 (expected equal)",
        "source": "part 5, gate (3): 'so that the host crop and the upstream crop are the same box'; part 5 gives no "
                  "numeric gate. A difference is a cause outside this section (box rule or crop arithmetic).",
    },
    "other_points": {
        "gate": "recorded: the per-point differences, the OKS of each person and the AP of the variants none and "
                "legacy",
        "source": "part 5 gives no gate for these quantities ('Other changes are allowed, counted and listed').",
    },
}

INTERPRETATIONS = [
    "E of a crop (G2, G4): the largest absolute heatmap difference between the ONNX outputs on the upstream input "
    "tensor and the upstream head outputs, measured with the same ONNX Runtime session as the host path of the crop "
    "(a CUDA session with TF32 can give other outputs than another session). Mode flip: the maximum over pass 1 "
    "(the tensor) and pass 2 (the tensor with the width axis reversed), because the decode reads the average of the "
    "two passes. Mode noflip: pass 1 only, because the decode reads pass 1 only.",
    "Host cell and upstream cell (G4): the argmax cell (the first maximum in row-major order) of the host decode "
    "input and of the upstream decode input (flip: the averaged heatmap output_heatmap; noflip: the head output).",
    "Peak margin (G4): the largest value minus the second-largest value of the upstream channel (0 for a tie).",
    "Step (G4): the refined cell minus the argmax cell. A step is read only when the upstream score is > 0 and "
    "1 < x < W - 1 and 1 < y < H - 1 at the upstream cell; then the neighbour differences are "
    "c[y, x + 1] - c[y, x - 1] and c[y + 1, x] - c[y - 1, x] of the upstream channel. When no step is read, the "
    "condition on the neighbour differences holds (there is no difference to test), so the host step must equal "
    "the upstream step (both 0, or both cell -1) and gate (3) applies.",
    "The -1 rule in G4: a point in the second subset must also have the same -1 state on both sides. A point whose "
    "upstream score is within E of 0 can change its -1 state. The script lists each such point.",
    "G3 host unprojection: the closed form of the affine-crop-arithmetic reference with the host geometry of "
    "pixel_std_200 (the proposed crop arithmetic of the ViTAE families) from the host box of the box rule "
    "coco_xywh. The script also records, not gated, the current-text composition (the exact-math crop geometry "
    "and the inverse of M) and the upstream geometry.",
    "G5: COCO keypoint AP (pycocotools COCOeval, iouType keypoints, the 17 COCO sigmas) on "
    "person_keypoints_val2017.json, over the images of the ground-truth persons of the set. One result for each "
    "ground-truth person box; synthetic boxes are left out. The instance score is the mean of the body keypoint "
    "scores above 0.2 (the same rule for the host and the upstream results). vitpose-coco25 gives its 17 COCO "
    "points (the easy_ViTPose order without neck and hip).",
    "The gates apply to both runs (flip and noflip). Gates (3) and (4) use per-point differences for both families.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def results_dir(args: argparse.Namespace) -> Path:
    folder = c.folder_from(getattr(args, "results", None), ENV_RESULTS, "--results")
    c.check_outside_repo(folder, "--results")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def work_dir(results: Path) -> Path:
    folder = results / "work"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def relative(path: Path, base: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def scripts_record() -> dict[str, Any]:
    return c.repo_record([Path(__file__), SCORER])


def chunk_persons(persons: list[dict[str, Any]], size: int | None) -> list[list[dict[str, Any]]]:
    if not size or size <= 0:
        return [persons]
    return [persons[start:start + size] for start in range(0, len(persons), size)]


def chunk_label(label: str, index: int, count: int) -> str:
    return label if count == 1 else f"{label}-c{index:02d}"


def parse_chunks(text: str | None, count: int) -> list[int]:
    if text in (None, "", "all"):
        return list(range(count))
    wanted = sorted({int(item) for item in text.split(",") if item.strip()})
    for index in wanted:
        if not 0 <= index < count:
            raise SystemExit(f"chunk {index} is not in 0..{count - 1}")
    return wanted


def chunk_folders(work: Path, family: str, size: str, label: str) -> list[Path]:
    prefix = f"{family}-{size}-{label}"
    pattern = re.compile(re.escape(prefix) + r"(-c\d\d)?")
    folders = sorted(path for path in (work / "runs").glob(prefix + "*")
                     if path.is_dir() and pattern.fullmatch(path.name))
    if not folders:
        raise SystemExit(f"no dump folder runs/{prefix}* in the work folder")
    return folders


def key_of(family: str, size: str, label: str) -> str:
    return f"{family}-{size}-{label}"


def host_folder(tag: str | None) -> str:
    """The host result folder of one run in ``<dump>/host/``: ``hdr`` (gated run) or ``hdr-<tag>``."""
    return "hdr" if not tag else f"hdr-{tag}"


def run_name(key: str, tag: str | None) -> str:
    return key if not tag else f"{key}-{tag}"


def neighbour_differences(heatmap: np.ndarray, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """c[y, x + 1] - c[y, x - 1] and c[y + 1, x] - c[y - 1, x] of each channel, in the dtype of the heatmap.

    The indices are clipped to the channel. A difference is valid only where its axis is inside
    ``1 < x < W - 1`` (x) or ``1 < y < H - 1`` (y).
    """
    k, h, w = heatmap.shape
    channel = np.arange(k)
    dx = heatmap[channel, py, np.clip(px + 1, 0, w - 1)] - heatmap[channel, py, np.clip(px - 1, 0, w - 1)]
    dy = heatmap[channel, np.clip(py + 1, 0, h - 1), px] - heatmap[channel, np.clip(py - 1, 0, h - 1), px]
    return dx, dy


def census(heatmap: np.ndarray) -> dict[str, np.ndarray]:
    """The decode branches of one crop. *heatmap* is (K, H, W). Returns one boolean array (K,) for each branch.

    The branches follow 2.3 of the proposal (ViTAE ``keypoints_from_heatmaps``). ``mmpose_refine_differs``
    marks the points where mmpose v1.3.2 ``refine_keypoints`` (each axis alone: x when ``1 < x < W - 1`` and
    ``0 < y < H``, y when ``1 < y < H - 1`` and ``0 < x < W``) gives another location than ``quarter_offset``.
    """
    k, h, w = heatmap.shape
    flat = heatmap.reshape(k, -1)
    peak = np.argmax(flat, axis=-1)
    maximum = flat[np.arange(k), peak]
    px = peak % w
    py = peak // w
    low = maximum <= 0
    ties = np.count_nonzero(flat == maximum[:, None], axis=-1) > 1
    inside_x = (px > 1) & (px < w - 1)
    inside_y = (py > 1) & (py < h - 1)
    interior = ~low & inside_x & inside_y
    dx, dy = neighbour_differences(heatmap, px, py)
    mmpose_x = ~low & inside_x & (py > 0) & (py < h)
    mmpose_y = ~low & inside_y & (px > 0) & (px < w)
    return {
        "step_both_axes": interior & (dx != 0) & (dy != 0),
        "equal_neighbours": interior & ((dx == 0) | (dy == 0)),
        "border_band": ~low & ~(inside_x & inside_y),
        "row_or_column_1": ~low & ((px == 1) | (py == 1)),
        "last_row_or_column": ~low & ((px == w - 1) | (py == h - 1)),
        "mmpose_refine_differs": ~interior & ((mmpose_x & (dx != 0)) | (mmpose_y & (dy != 0))),
        "low_score_minus_one": low,
        "argmax_tie": ties,
    }


def heatmap_scale(target_hw: tuple[int, int], heatmap_hw: tuple[int, int]) -> np.ndarray:
    """The cell-to-pixel scale (T_w / W, T_h / H)."""
    return np.asarray([target_hw[1] / heatmap_hw[1], target_hw[0] / heatmap_hw[0]], dtype=np.float64)


def check_onnx(run: c.RunSpec) -> dict[str, Any]:
    actual = c.sha256_file(run.onnx_path)
    if run.onnx_sha256 and actual != run.onnx_sha256:
        raise SystemExit(f"{run.onnx_label}: SHA-256 {actual} is not the recorded {run.onnx_sha256}")
    return {"onnx": run.onnx_label, "sha256": actual, "recorded_sha256": run.onnx_sha256}


def stats(values: Any) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        return {"count": 0}
    return {"count": int(data.size), "max": float(data.max()), "p99": float(np.percentile(data, 99)),
            "p50": float(np.percentile(data, 50)), "mean": float(data.mean()), "min": float(data.min())}


def file_record(path: Path, base: Path) -> dict[str, Any]:
    return {"path": relative(path, base), "sha256": c.sha256_file(path)}


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------


def command_gates(args: argparse.Namespace) -> None:
    results = results_dir(args)
    path = results / "gates.json"
    if path.is_file() and not args.force:
        raise SystemExit("gates.json exists. The gates are set one time before the run (use --force to supersede).")
    proposal = c.REPO / PROPOSAL
    payload = {
        "format": GATES_FORMAT,
        "created_utc": c.utc_now(),
        "slug": SLUG,
        "proposal": {"path": PROPOSAL, "sha256": c.sha256_file(proposal) if proposal.is_file() else None,
                     "part": "5. Parity evidence, row 'Gates, set before the run, and their source'"},
        "dependency": "plans/sidecar-proposal-pose-decode-flip-test.md (post.pose.flip_test): its reference file "
                      "plans/sidecar-reference-post_pose_flip_test.py runs the host flip test",
        "families": list(FAMILIES),
        "box_rule": BOX_RULE,
        "modes": {"flip": "the config test_cfg (flip_test=True, shift_heatmap=True, post_process='default')",
                  "noflip": "test_cfg.flip_test=False"},
        "part5_gates": PART5_GATES,
        "extra_gates": EXTRA_GATES,
        "interpretations": INTERPRETATIONS,
        "references": c.references_record(c.load_references()),
        "repo": scripts_record(),
    }
    c.write_json(path, payload)
    c.log(f"gates: wrote gates.json ({payload['created_utc']})")


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


def run_dump_threads(run: c.RunSpec, job: dict[str, Any], folder: Path, *, coco_root: Path, work: Path,
                     threads: int | None) -> dict[str, Any]:
    """``pose_parity_common.run_dump`` with a limit on the torch threads of the container (CPU only).

    Other jobs can share the CPU. Many torch threads on a shared CPU make each forward pass very slow, so
    the command sets ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS``. The worker records
    ``torch.get_num_threads()`` in ``dump.json``. Without *threads*, the harness function runs unchanged.
    """
    if not threads:
        return c.run_dump(run, job, folder, coco_root=coco_root, work=work, gpu_lock_path=None)
    folder.mkdir(parents=True, exist_ok=True)
    c.write_json(folder / "job.json", job)
    upstream = folder / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    mounts: list[tuple[Path, str, bool]] = [(c.REPO, "/repo", True), (Path(work) / "images", "/images", True),
                                            (folder, "/job", False)]
    if run.weights_dir is not None:
        mounts.append((run.weights_dir, "/weights", True))
    if run.cfg_dir is not None:
        mounts.append((run.cfg_dir, "/cfg", True))
    if job.get("coco_images"):
        mounts.append((Path(coco_root) / "images" / "val2017", "/coco", True))
    worker = "/repo/" + run.family.worker.relative_to(c.REPO).as_posix()
    command = c.docker_command(run.family.image, mounts, worker, ["--job", "/job/job.json", "--out", "/job/upstream"],
                               False)
    threads_env = ["-e", f"OMP_NUM_THREADS={int(threads)}", "-e", f"MKL_NUM_THREADS={int(threads)}"]
    position = command.index(run.family.image)
    command[position:position] = threads_env
    outcome = c.run_container(command, upstream / "worker.log")
    if outcome["exit_code"] != 0:
        raise SystemExit(f"the worker failed (exit {outcome['exit_code']}):\n" + "\n".join(outcome["tail"]))
    dump = c.read_json(upstream / "dump.json")
    record = c.command_record(run.family.image, mounts, False)
    record = record.replace(f" {run.family.image} ", " " + " ".join(threads_env) + f" {run.family.image} ")
    c.write_json(folder / "run.json", {
        "created_utc": c.utc_now(),
        "docker_run": record,
        "image": c.image_record(run.family.image),
        "seconds": outcome["seconds"],
        "threads": int(threads),
        "repo": c.repo_record([Path(__file__), SCORER]),
        "run": run.record(),
    })
    return dump


def command_cache(args: argparse.Namespace) -> None:
    """Decode the images of a box set into the image cache, in one process (parallel dumps then only read it)."""
    results = results_dir(args)
    work = work_dir(results)
    boxset_path = c.BOXSET_CPU if args.set == "cpu" else Path(args.set).resolve()
    persons = c.select_persons(c.load_boxset(boxset_path))
    images = {int(person["image_id"]): person["file_name"] for person in persons}
    started = time.perf_counter()
    c.ImageCache(work, args.coco_root).ensure(images)
    c.log(f"cache: {len(images)} images in {time.perf_counter() - started:.0f} s")


def command_dump(args: argparse.Namespace) -> None:
    results = results_dir(args)
    work = work_dir(results)
    interim = c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False)
    weights = c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False)
    if args.family not in FAMILIES:
        raise SystemExit(f"part 5 names the families {FAMILIES}")
    run = c.resolve_run(args.family, args.size, interim, weights)
    boxset_path = c.BOXSET_CPU if args.set == "cpu" else Path(args.set).resolve()
    boxset = c.load_boxset(boxset_path)
    persons = c.select_persons(boxset, limit=args.limit)
    chunks = chunk_persons(persons, args.chunk_size)
    wanted = parse_chunks(args.chunks, len(chunks))
    cache = c.ImageCache(work, args.coco_root)
    try:
        shown = boxset_path.resolve().relative_to(c.REPO).as_posix()
    except ValueError:
        shown = relative(boxset_path, results)
    boxset_sha = c.sha256_file(boxset_path)
    for index in wanted:
        chunk = chunks[index]
        label = chunk_label(args.label, index, len(chunks))
        folder = c.run_folder(work, run, label)
        if (folder / "upstream" / "dump.json").is_file() and not args.force:
            c.log(f"dump runs/{folder.name}: exists, skipped")
            continue
        images = cache.ensure({int(person["image_id"]): person["file_name"] for person in chunk})
        record = {"file": shown, "sha256": boxset_sha, "set": boxset.get("set"),
                  "selection": {"limit": args.limit, "chunk": index, "chunks": len(chunks),
                                "chunk_size": args.chunk_size, "count": len(chunk),
                                "first_person": chunk[0]["person_id"], "last_person": chunk[-1]["person_id"]}}
        job = c.build_job(run, chunk, images, box_rule=BOX_RULE, device="cpu", modes=list(MODES), save=args.save,
                          decode_check=True, sweep=False, boxset_record=record)
        for job_person, person in zip(job["persons"], chunk):
            job_person["area"] = float(person.get("area") or 0.0)
            job_person["num_keypoints"] = int(person.get("num_keypoints") or 0)
            job_person["classes"] = list(person.get("classes", []))
        c.log(f"dump {run.key} chunk {index + 1} of {len(chunks)}: {len(chunk)} persons, runs/{folder.name}")
        started = time.perf_counter()
        run_dump_threads(run, job, folder, coco_root=args.coco_root, work=work, threads=args.threads)
        c.log(f"dump runs/{folder.name}: done in {time.perf_counter() - started:.0f} s")


# ---------------------------------------------------------------------------
# select (the selection pass)
# ---------------------------------------------------------------------------


def box_branch(job_person: dict[str, Any], target_hw: tuple[int, int]) -> str:
    """The aspect branch of ViTAE ``_box2cs`` for the box that ViTAE gets (float64 ``xywh``)."""
    _, _, w, h = (float(value) for value in job_person["bbox_xywh_f64"])
    aspect = target_hw[1] / target_hw[0]
    if w > aspect * h:
        return "h_branch_wide_box"
    if w < aspect * h:
        return "w_branch_tall_box"
    return "no_change_equal_aspect"


def command_select(args: argparse.Namespace) -> None:
    results = results_dir(args)
    work = work_dir(results)
    key = key_of(args.family, args.size, args.label)
    folders = chunk_folders(work, args.family, args.size, args.label)
    gates_path = results / "gates.json"
    if not gates_path.is_file():
        raise SystemExit("run the subcommand gates first")
    counts: dict[str, dict[str, int]] = {mode: {name: 0 for name in BRANCHES} for mode in MODES}
    persons_with: dict[str, dict[str, int]] = {mode: {name: 0 for name in BRANCHES} for mode in MODES}
    images_with: dict[str, dict[str, set[int]]] = {mode: {name: set() for name in BRANCHES} for mode in MODES}
    examples: dict[str, dict[str, list[dict[str, Any]]]] = {mode: {name: [] for name in BRANCHES} for mode in MODES}
    boxes: dict[str, dict[str, Any]] = {}
    orientation: dict[str, dict[str, Any]] = {}
    nearest: dict[str, dict[str, Any]] = {mode: {} for mode in MODES}
    inputs = []
    persons_total = 0
    points_total = 0
    for folder in folders:
        dump = c.Dump(folder)
        names = dump.keypoint_names()
        target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
        inputs.append({"run": relative(folder, results), "dump_json": file_record(folder / "upstream" / "dump.json",
                                                                                     results),
                       "job_json": file_record(folder / "job.json", results)})
        for index, job_person in enumerate(dump.job["persons"]):
            persons_total += 1
            gt = not job_person["synthetic"]
            branch = box_branch(job_person, target_hw)
            entry = boxes.setdefault(branch, {"persons": 0, "gt_persons": 0, "first_gt": None})
            entry["persons"] += 1
            if gt:
                entry["gt_persons"] += 1
                if entry["first_gt"] is None:
                    entry["first_gt"] = {"image_id": job_person["image_id"],
                                         "annotation_id": job_person["annotation_id"],
                                         "person_id": job_person["person_id"],
                                         "bbox_xywh": job_person["bbox_xywh_f64"]}
            for tag in ("portrait_image", "landscape_image", "square_image"):
                if tag in job_person.get("classes", []):
                    item = orientation.setdefault(tag, {"persons": 0, "first_gt": None})
                    item["persons"] += 1
                    if gt and item["first_gt"] is None:
                        item["first_gt"] = {"image_id": job_person["image_id"],
                                            "annotation_id": job_person["annotation_id"]}
            for mode in MODES:
                heatmap = np.asarray(dump.outputs(mode, index, "decode")[0])
                if mode == MODES[0]:
                    points_total += heatmap.shape[0]
                flags = census(heatmap)
                # The nearest cases of the model-dependent branches (a record for a branch with no hit).
                k, h, w = heatmap.shape
                flat = heatmap.reshape(k, -1)
                peak = np.argmax(flat, axis=-1)
                maximum = flat[np.arange(k), peak].astype(np.float64)
                margin = c.peak_margin(heatmap, "heatmap")
                px, py = peak % w, peak // w
                dx, dy = neighbour_differences(heatmap, px, py)
                inside = (maximum > 0) & (px > 1) & (px < w - 1) & (py > 1) & (py < h - 1)
                smallest = np.where(inside, np.minimum(np.abs(dx), np.abs(dy)).astype(np.float64), np.inf)
                where = {"person_id": job_person["person_id"], "image_id": job_person["image_id"],
                         "annotation_id": job_person["annotation_id"], "synthetic": not gt}
                for label_, values in (("lowest_channel_maximum", maximum), ("smallest_peak_margin", margin),
                                       ("smallest_neighbour_difference_interior", smallest)):
                    keypoint = int(np.argmin(values))
                    value = float(values[keypoint])
                    current = nearest[mode].get(label_)
                    if np.isfinite(value) and (current is None or value < current["value"]):
                        nearest[mode][label_] = where | {"value": value, "keypoint": keypoint,
                                                         "name": names[keypoint]}
                for name in BRANCHES:
                    hits = np.flatnonzero(flags[name])
                    if hits.size == 0:
                        continue
                    counts[mode][name] += int(hits.size)
                    persons_with[mode][name] += 1
                    images_with[mode][name].add(int(job_person["image_id"]))
                    listed = examples[mode][name]
                    if len(listed) < LISTED:
                        for keypoint in hits[: max(0, LISTED - len(listed))]:
                            listed.append({"person_id": job_person["person_id"], "image_id": job_person["image_id"],
                                           "annotation_id": job_person["annotation_id"], "synthetic": not gt,
                                           "keypoint": int(keypoint), "name": names[int(keypoint)],
                                           "run": folder.name, "index": index})
    branches: dict[str, Any] = {}
    for mode in MODES:
        branches[mode] = {}
        for name in BRANCHES:
            listed = examples[mode][name]
            first_gt = next((item for item in listed if not item["synthetic"]), None)
            branches[mode][name] = {
                "keypoints": counts[mode][name], "persons": persons_with[mode][name],
                "images": len(images_with[mode][name]), "first_gt": first_gt,
                "first_any": listed[0] if listed else None,
                "examples": listed[:20] if name not in ("low_score_minus_one", "argmax_tie") else listed,
            }
    deviations = [f"{mode}: no point of the set runs the branch {name}"
                  for mode in MODES for name in BRANCHES if counts[mode][name] == 0]
    payload = {
        "format": SELECTION_FORMAT,
        "created_utc": c.utc_now(),
        "family": args.family,
        "size": args.size,
        "label": args.label,
        "purpose": "Selection pass of part 5 (row 'Test images'): the decode branches in the upstream decode input "
                   "(flip: the averaged heatmap; noflip: the head output) of the ViTAE model, before the gated run.",
        "persons": persons_total,
        "points_per_mode": points_total,
        "branches": branches,
        "box_aspect_branches": boxes,
        "image_orientation": orientation,
        "nearest_cases": nearest,
        "deviations": deviations,
        "gates_json": file_record(gates_path, results),
        "inputs": inputs,
        "repo": scripts_record(),
    }
    c.write_json(results / f"selection-{key}.json", payload)
    for mode in MODES:
        c.log(f"select {key} {mode}: " + ", ".join(f"{name} {counts[mode][name]}" for name in BRANCHES))
    if deviations:
        c.log("select: deviations: " + "; ".join(deviations))


# ---------------------------------------------------------------------------
# run (gates 1 to 4, and the COCO results of gate 5)
# ---------------------------------------------------------------------------


def decode_variant(heatmap: np.ndarray, target_hw: tuple[int, int], refs: dict[str, Any], variant: str
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The reference decode of one crop (K, H, W): ``quarter_offset``, ``none`` or ``legacy``."""
    module = refs["heatmap"].module
    t_h, t_w = target_hw
    batch = np.asarray(heatmap)[None]
    if variant == "legacy":
        keypoints, score = module.heatmap_decode(batch, t_w, t_h, refinement=None, legacy=True)
    else:
        keypoints, score = module.heatmap_decode(batch, t_w, t_h, refinement=variant, legacy=False)
    return keypoints[0], np.asarray(score)[0]


def host_chunk(dump: c.Dump, runner: c.OnnxRunner, same: dict[str, Any], family: c.FamilyInfo,
               refs: dict[str, Any], cache: c.ImageCache, normalize: str
               ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """The host sidecar path and the per-point quantities of gates 1 to 4 for each person of one dump.

    *normalize* is ``host_f32`` for the gated run. Another value (for example ``vitae_order_f32``, the
    order of the ViTAE NormalizeTensor) serves a cause analysis only.
    """
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    heat_w, heat_h = (int(value) for value in dump.meta["config"]["heatmap_size_wh"])
    scale_xy = heatmap_scale(target_hw, (heat_h, heat_w))
    spec_flip = replace(c.proposed_spec(family), normalize=normalize)
    spec_noflip = replace(spec_flip, flip_test=False)
    spec_current = replace(spec_flip, crop="current_f64")
    perm = c.flip_permutation_for(dump, refs)
    arrays: dict[str, list[np.ndarray]] = {}
    persons: list[dict[str, Any]] = []

    def put(name: str, value: Any) -> None:
        arrays.setdefault(name, []).append(np.asarray(value))

    for index, job_person in enumerate(dump.job["persons"]):
        image = cache.load(job_person["image_id"])
        image_sha_ok = c.sha256_array(image) == job_person["image_sha256"]
        box = job_person["host_xyxy"]
        result_flip = c.run_sidecar(image, box, target_hw, spec_flip, family, refs, runner, perm)
        result_noflip = c.run_sidecar(image, box, target_hw, spec_noflip, family, refs, runner, perm)
        geometry = result_flip["geometry"]
        upstream_geometry = dump.geometry(index)
        geometry_equal = (list(geometry.center) == upstream_geometry["center"]
                          and float(geometry.crop_w) == upstream_geometry["crop_w"]
                          and float(geometry.crop_h) == upstream_geometry["crop_h"])
        current_geometry = c.crop_geometry(box, target_hw, spec_current, refs)
        crop_cmp = c.compare_crops(dump.crop_bgr(index), result_flip["crop"])
        crop_ref_cmp = c.compare_crops(dump.crop_bgr(index, "crop_reference"), result_flip["crop"])
        upstream_tensor = np.asarray(dump.array("input")[index])
        tensor_cmp = c.compare_arrays(upstream_tensor, result_flip["tensor"])
        crop_e = same["per_crop"][index]
        e_values = {"flip": float(crop_e["E"]), "noflip": float(crop_e["pass1_heatmap"]["max_abs"])}
        put("E_flip", e_values["flip"])
        put("E_noflip", e_values["noflip"])
        put("geometry_equal", geometry_equal)
        put("crop_equal", crop_cmp["equal"])
        put("crop_max_abs", crop_cmp["max_abs"])
        put("crop_reference_equal", crop_ref_cmp["equal"])
        put("tensor_max_abs", tensor_cmp["max_abs"])
        put("tensor_elements_differ", tensor_cmp["elements_differ"])
        put("image_sha_ok", image_sha_ok)
        # The same host tensor goes through the same session two times (pass 1 of the flip run and the pass of the
        # noflip run). The largest difference of the two heatmaps is the call-to-call noise of the runtime.
        call_to_call = max(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                           for a, b in zip(result_flip["raw"], result_noflip["raw"]))
        put("call_to_call_max_abs", call_to_call)
        # The dependency alone (post.pose.flip_test, recorded): the reference flip test on the two upstream head
        # outputs (pass 1 and pass 2) against the upstream averaged heatmap.
        flip_module = refs["flip"].module
        upstream_back = flip_module.flip_back_heatmap(
            np.asarray(dump.outputs("flip", index, "raw_flip")[0])[None], perm, bool(spec_flip.shift_heatmap))
        upstream_average = flip_module.flip_average(np.asarray(dump.outputs("flip", index, "raw")[0])[None],
                                                    upstream_back)[0]
        put("flip_only_max_abs", float(np.max(np.abs(
            upstream_average.astype(np.float64) - np.asarray(dump.outputs("flip", index, "decode")[0], np.float64)))))
        for mode, result in (("flip", result_flip), ("noflip", result_noflip)):
            upstream = np.asarray(dump.outputs(mode, index, "decode")[0], dtype=np.float32)
            host = np.asarray(result["decode_input"][0], dtype=np.float32)
            k = upstream.shape[0]
            up_cells = np.asarray(dump.array(f"{mode}.cells")[index], dtype=np.float64)
            up_src = np.asarray(dump.array(f"{mode}.kpt_src")[index], dtype=np.float64)
            up_score = np.asarray(dump.array(f"{mode}.score")[index], dtype=np.float32)
            flat_u = upstream.reshape(k, -1)
            flat_h = host.reshape(k, -1)
            peak_u = np.argmax(flat_u, axis=-1)
            peak_h = np.argmax(flat_h, axis=-1)
            score_u = flat_u[np.arange(k), peak_u]
            score_h = flat_h[np.arange(k), peak_h]
            cell_u = np.stack([peak_u % heat_w, peak_u // heat_w], axis=-1)
            cell_h = np.stack([peak_h % heat_w, peak_h // heat_w], axis=-1)
            dx_u, dy_u = neighbour_differences(upstream, cell_u[:, 0], cell_u[:, 1])
            interior_u = ((score_u > 0) & (cell_u[:, 0] > 1) & (cell_u[:, 0] < heat_w - 1)
                          & (cell_u[:, 1] > 1) & (cell_u[:, 1] < heat_h - 1))
            # Gate 3: the decode of this section alone, on the upstream decode input.
            kd, sd = decode_variant(upstream, target_hw, refs, "quarter_offset")
            src_d = c.unproject_points(kd, geometry, target_hw, "closed_form", refs)
            src_current = c.unproject_points(kd, current_geometry, target_hw, "inverse_m", refs)
            src_upgeom = c.unproject_points(kd, upstream_geometry, target_hw, "closed_form", refs)
            put(f"{mode}.g3_dist", c.point_distances(up_src, src_d))
            put(f"{mode}.g3_score_diff", np.abs(sd.astype(np.float64) - up_score.astype(np.float64)))
            put(f"{mode}.g3_cells_differ", np.count_nonzero(kd / scale_xy != up_cells))
            put(f"{mode}.g3_dist_current_text", c.point_distances(up_src, src_current))
            put(f"{mode}.g3_dist_upstream_geometry", c.point_distances(up_src, src_upgeom))
            for variant in ("none", "legacy"):
                kv, _ = decode_variant(upstream, target_hw, refs, variant)
                src_v = c.unproject_points(kv, geometry, target_hw, "closed_form", refs)
                put(f"{mode}.g3_dist_{variant}", c.point_distances(up_src, src_v))
            put(f"{mode}.dump_score_is_max", np.count_nonzero(up_score != score_u))
            # Gate 4: the full path.
            host_cells = np.asarray(result["kpt_crop"], dtype=np.float64) / scale_xy
            put(f"{mode}.E", e_values[mode])
            put(f"{mode}.margin", c.peak_margin(upstream, "heatmap"))
            put(f"{mode}.cell_u", cell_u)
            put(f"{mode}.cell_h", cell_h)
            put(f"{mode}.score_u", score_u)
            put(f"{mode}.score_h", score_h)
            put(f"{mode}.score_host_decode", np.asarray(result["score"], dtype=np.float32))
            put(f"{mode}.refined_u", up_cells)
            put(f"{mode}.refined_h", host_cells)
            put(f"{mode}.interior_u", interior_u)
            put(f"{mode}.dx_u", np.where(interior_u, dx_u, 0.0))
            put(f"{mode}.dy_u", np.where(interior_u, dy_u, 0.0))
            put(f"{mode}.src_u", up_src)
            put(f"{mode}.src_h", np.asarray(result["kpt_src"], dtype=np.float64))
            put(f"{mode}.dist", c.point_distances(up_src, result["kpt_src"]))
            put(f"{mode}.decode_input_max_abs", float(np.max(np.abs(upstream.astype(np.float64)
                                                                    - host.astype(np.float64)))))
            for variant in ("none", "legacy"):
                kv, sv = decode_variant(host, target_hw, refs, variant)
                put(f"{mode}.src_h_{variant}", c.unproject_points(kv, geometry, target_hw, "closed_form", refs))
                put(f"{mode}.score_h_{variant}", sv)
            put(f"{mode}.score_up", up_score)
        persons.append({"index": index, "person_id": job_person["person_id"], "image_id": job_person["image_id"],
                        "annotation_id": job_person["annotation_id"], "synthetic": job_person["synthetic"],
                        "area": job_person.get("area", 0.0)})
        if index % 100 == 0 or index == len(dump.job["persons"]) - 1:
            c.log(f"    host {index + 1} of {len(dump.job['persons'])} ({job_person['person_id']})")
    stacked = {name: np.stack(values) for name, values in arrays.items()}
    return stacked, persons


def command_run(args: argparse.Namespace) -> None:
    results = results_dir(args)
    work = work_dir(results)
    key = key_of(args.family, args.size, args.label)
    gates_path = results / "gates.json"
    selection_path = results / f"selection-{key}.json"
    if not gates_path.is_file():
        raise SystemExit("run the subcommand gates first (part 5: the gates are set before the run)")
    if not selection_path.is_file() and not args.no_selection:
        raise SystemExit("run the subcommand select first (part 5: the image IDs are named before the gated run)")
    cause_analysis = args.normalize != "host_f32" or args.provider != "cuda" or args.chunks not in (None, "", "all")
    if cause_analysis and not args.tag:
        raise SystemExit("a run with another normalization, provider or a part of the chunks is a cause analysis: "
                         "give it a --tag")
    folders = chunk_folders(work, args.family, args.size, args.label)
    folders = [folders[index] for index in parse_chunks(args.chunks, len(folders))]
    interim = c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False)
    weights = c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False)
    lock = c.folder_from(args.gpu_lock, c.ENV_GPU_LOCK, "--gpu-lock", required=args.provider == "cuda")
    refs = c.load_references()
    family = c.FAMILIES[args.family]
    cache = c.ImageCache(work, args.coco_root)
    started_utc = c.utc_now()
    # Before the GPU lock: read each dump, check the ONNX file and hash the upstream arrays.
    pending = []
    for folder in folders:
        out = folder / "host" / host_folder(args.tag)
        if (out / "chunk.json").is_file() and not args.force:
            c.log(f"run runs/{folder.name}: exists, skipped")
            continue
        dump = c.Dump(folder)
        run = c.resolve_run(dump.job["family"], dump.job["size_key"], interim, weights)
        onnx = check_onnx(run)
        array_hashes = {name: c.sha256_file(folder / "upstream" / record["file"])
                        for name, record in sorted(dump.meta["arrays"].items())}
        pending.append((folder, out, dump, run, onnx, array_hashes))
    if pending:
        onnx_paths = {str(item[3].onnx_path) for item in pending}
        if len(onnx_paths) != 1:
            raise SystemExit("the chunks of one run must use one ONNX file")
        # One lock and one session for all chunks of the run. E of each crop comes from the same session as the host
        # path of the crop.
        context = c.gpu_lock(lock) if args.provider == "cuda" else contextlib.nullcontext()
        with context:
            runner = c.OnnxRunner(pending[0][3].onnx_path, args.provider)
            session = runner.record()
            for folder, out, dump, run, onnx, array_hashes in pending:
                c.log(f"run runs/{folder.name}: {len(dump.persons)} persons")
                started = time.perf_counter()
                same = c.export_error(dump, runner)
                arrays, persons = host_chunk(dump, runner, same, family, refs, cache, args.normalize)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / "points.npz", **arrays)
                c.write_json(out / "chunk.json", {
                    "created_utc": c.utc_now(), "run": folder.name, "seconds": round(time.perf_counter() - started, 1),
                    "onnx": onnx, "session": session, "session_note": "one session for all chunks of the run",
                    "host": c.host_record(), "references": c.references_record(refs), "repo": scripts_record(),
                    "spec_flip": asdict(replace(c.proposed_spec(family), normalize=args.normalize)),
                    "export_error_same_session": {key_: same[key_] for key_ in ("definition", "mode", "E",
                                                                                 "largest_by_output", "argmax")},
                    "dump_json": file_record(folder / "upstream" / "dump.json", results),
                    "job_json": file_record(folder / "job.json", results),
                    "run_json": file_record(folder / "run.json", results),
                    "upstream_arrays_sha256": array_hashes, "persons": persons,
                    "points_npz": file_record(out / "points.npz", results)})
    aggregate_run(results, work, args.family, args.size, args.label, folders, started_utc, gates_path,
                  selection_path if selection_path.is_file() else None, args.tag, args.normalize)


def listed_points(mask: np.ndarray, persons: list[dict[str, Any]], names: list[str], extra: dict[str, np.ndarray]
                  ) -> list[dict[str, Any]]:
    items = []
    for person_index, keypoint in zip(*np.nonzero(mask)):
        person = persons[int(person_index)]
        item = {"person_id": person["person_id"], "image_id": person["image_id"],
                "annotation_id": person["annotation_id"], "keypoint": int(keypoint), "name": names[int(keypoint)]}
        for name, values in extra.items():
            value = values[int(person_index)]
            value = value[int(keypoint)] if np.ndim(value) >= 1 and np.shape(value)[0] == len(names) else value
            item[name] = c.to_plain(value)
        items.append(item)
        if len(items) >= LISTED:
            break
    return items


def evaluate_mode(points: dict[str, np.ndarray], mode: str, persons: list[dict[str, Any]], names: list[str],
                  sigmas: np.ndarray | None, family: c.FamilyInfo) -> dict[str, Any]:
    """Gates 3 and 4 of one mode over all persons, and the recorded quantities."""
    e = points[f"{mode}.E"][:, None]
    margin = points[f"{mode}.margin"]
    cell_equal = np.all(points[f"{mode}.cell_u"] == points[f"{mode}.cell_h"], axis=-1)
    low_u = points[f"{mode}.score_u"] <= 0
    low_h = points[f"{mode}.score_h"] <= 0
    refined_equal = np.all(points[f"{mode}.refined_u"] == points[f"{mode}.refined_h"], axis=-1)
    dist = points[f"{mode}.dist"]
    interior = points[f"{mode}.interior_u"]
    dx = points[f"{mode}.dx_u"].astype(np.float64)
    dy = points[f"{mode}.dy_u"].astype(np.float64)
    subset_a = margin > 2.0 * e
    neighbours_ok = ~interior | ((np.abs(dx) > 2.0 * e) & (np.abs(dy) > 2.0 * e))
    subset_b = subset_a & neighbours_ok
    violation_a = subset_a & ~cell_equal
    point_ok_b = cell_equal & (low_u == low_h) & refined_equal & (dist <= GATE3_PX)
    violation_b = subset_b & ~point_ok_b
    score_difference = np.abs(points[f"{mode}.score_h"].astype(np.float64)
                              - points[f"{mode}.score_u"].astype(np.float64))
    violation_score = score_difference > e
    other_cell = ~subset_a & ~cell_equal
    other_location = ~subset_b & ~(cell_equal & (low_u == low_h) & refined_equal)
    other_px = ~subset_b & (dist > GATE3_PX)
    # Cause analysis (not a gate): the call-to-call noise N of the runtime for the crop (two calls of the same session
    # on the same host tensor). A violation that fits in E + N can come from the runtime noise alone.
    noise = points["call_to_call_max_abs"][:, None]
    bound = e + noise
    within_score = violation_score & (score_difference <= bound)
    within_a = violation_a & (margin <= 2.0 * bound)
    within_b = violation_b & ((margin <= 2.0 * bound)
                              | (interior & ((np.abs(dx) <= 2.0 * bound) | (np.abs(dy) <= 2.0 * bound))))
    extra = {"margin": margin, "E": points[f"{mode}.E"], "call_to_call_noise": points["call_to_call_max_abs"],
             "cell_u": points[f"{mode}.cell_u"],
             "cell_h": points[f"{mode}.cell_h"], "refined_u": points[f"{mode}.refined_u"],
             "refined_h": points[f"{mode}.refined_h"], "score_u": points[f"{mode}.score_u"],
             "score_h": points[f"{mode}.score_h"], "dx_u": points[f"{mode}.dx_u"], "dy_u": points[f"{mode}.dy_u"],
             "dist_px": dist}
    g3_dist = points[f"{mode}.g3_dist"]
    g3_score = points[f"{mode}.g3_score_diff"]
    gt = np.asarray([not person["synthetic"] for person in persons])
    oks_all, oks_body = [], []
    if sigmas is not None:
        mask_all = c.sigma_mask(family, names)
        mask_body = c.body_mask(family, names)
        for row, person in enumerate(persons):
            area = float(person.get("area") or 0.0)
            if person["synthetic"] or area <= 0:
                continue
            oks_all.append(c.oks(points[f"{mode}.src_u"][row], points[f"{mode}.src_h"][row], area, sigmas, mask_all))
            oks_body.append(c.oks(points[f"{mode}.src_u"][row], points[f"{mode}.src_h"][row], area, sigmas, mask_body))
    confident = points[f"{mode}.score_up"] > SCORE_THRESHOLD
    record = {
        "points": int(dist.size),
        "G3_decode_only": {
            "bound_px": GATE3_PX,
            "source_px": stats(g3_dist),
            "points_above_bound": int(np.count_nonzero(g3_dist > GATE3_PX)),
            "score_max_abs": float(g3_score.max()),
            "points_score_differ": int(np.count_nonzero(g3_score)),
            "cells_differ_from_upstream_transform_preds_input": int(points[f"{mode}.g3_cells_differ"].sum()),
            "pass": bool(np.all(g3_dist <= GATE3_PX) and not np.any(g3_score)),
            "recorded_not_gated": {
                "current_text_composition_source_px": stats(points[f"{mode}.g3_dist_current_text"]),
                "upstream_geometry_source_px": stats(points[f"{mode}.g3_dist_upstream_geometry"]),
                "refinement_none_source_px": stats(points[f"{mode}.g3_dist_none"]),
                "legacy_source_px": stats(points[f"{mode}.g3_dist_legacy"]),
                "refinement_none_points_differ_by_more_than_bound": int(np.count_nonzero(
                    points[f"{mode}.g3_dist_none"] > GATE3_PX)),
                "legacy_points_differ_by_more_than_bound": int(np.count_nonzero(
                    points[f"{mode}.g3_dist_legacy"] > GATE3_PX)),
            },
            "self_check_dump_score_equals_decode_input_max_differ": int(points[f"{mode}.dump_score_is_max"].sum()),
        },
        "G4_full_path": {
            "E_of_crops": stats(points[f"{mode}.E"]),
            "subset_a_margin_above_2E": int(subset_a.sum()),
            "subset_a_cell_violations": int(violation_a.sum()),
            "subset_b_also_neighbours_above_2E": int(subset_b.sum()),
            "subset_b_violations": int(violation_b.sum()),
            "subset_b_source_px": stats(dist[subset_b]),
            "score_violations": int(violation_score.sum()),
            "score_max_abs": float(score_difference.max()),
            "score_max_over_E": float(np.max(score_difference / np.maximum(e, 1e-30))),
            "pass": bool(not violation_a.any() and not violation_b.any() and not violation_score.any()),
            "cause_analysis_not_gated": {
                "call_to_call_noise_of_crops": stats(points["call_to_call_max_abs"]),
                "call_to_call_noise_over_E": stats(points["call_to_call_max_abs"] / np.maximum(points[f"{mode}.E"],
                                                                                               1e-30)),
                "score_violations_within_E_plus_noise": int(within_score.sum()),
                "subset_a_violations_within_2_E_plus_noise": int(within_a.sum()),
                "subset_b_violations_within_2_E_plus_noise": int(within_b.sum()),
            },
            "listed": {
                "subset_a_cell_violations": listed_points(violation_a, persons, names, extra),
                "subset_b_violations": listed_points(violation_b, persons, names, extra),
                "score_violations": listed_points(violation_score, persons, names, extra),
            },
            "other_changes": {
                "cell_changes_outside_subset_a": int(other_cell.sum()),
                "location_changes_outside_subset_b": int(other_location.sum()),
                "points_above_bound_outside_subset_b": int(other_px.sum()),
                "minus_one_state_changes": int(np.count_nonzero(low_u != low_h)),
                "upstream_minus_one_points": int(low_u.sum()),
                "host_minus_one_points": int(low_h.sum()),
                "listed_location_changes": listed_points(other_location, persons, names, extra),
            },
        },
        "final_outputs_source_px": {
            "all_points": stats(dist),
            "gt_persons_all_points": stats(dist[gt]),
            "gt_persons_confident_points": (stats(dist[gt[:, None] & confident]) if np.any(gt[:, None] & confident)
                                            else {"count": 0}),
            "points_above_bound": int(np.count_nonzero(dist > GATE3_PX)),
            "oks_all_points_gt": stats(oks_all) if oks_all else {"count": 0},
            "oks_body_gt": stats(oks_body) if oks_body else {"count": 0},
            "decode_input_max_abs_per_crop": stats(points[f"{mode}.decode_input_max_abs"]),
            "decode_input_max_abs_over_E": stats(points[f"{mode}.decode_input_max_abs"]
                                                 / np.maximum(points[f"{mode}.E"], 1e-30)),
        },
    }
    return record


def aggregate_run(results: Path, work: Path, family_name: str, size: str, label: str, folders: list[Path],
                  started_utc: str, gates_path: Path, selection_path: Path | None, tag: str | None = None,
                  normalize: str = "host_f32") -> dict[str, Any]:
    family = c.FAMILIES[family_name]
    key = run_name(key_of(family_name, size, label), tag)
    hdr = host_folder(tag)
    chunks = []
    points: dict[str, list[np.ndarray]] = {}
    persons: list[dict[str, Any]] = []
    dump_persons: list[dict[str, Any]] = []
    job_persons: list[dict[str, Any]] = []
    names: list[str] = []
    sigmas = None
    meta: dict[str, Any] = {}
    for folder in folders:
        record = c.read_json(folder / "host" / hdr / "chunk.json")
        chunks.append({key_: record[key_] for key_ in ("run", "created_utc", "seconds", "onnx", "dump_json",
                                                       "job_json", "run_json", "points_npz",
                                                       "upstream_arrays_sha256")}
                      | {"E": record["export_error_same_session"]["E"]})
        with np.load(folder / "host" / hdr / "points.npz") as data:
            for name in data.files:
                points.setdefault(name, []).append(data[name])
        persons.extend(record["persons"])
        dump = c.Dump(folder)
        dump_persons.extend(dump.persons)
        job_persons.extend(dump.job["persons"])
        names = dump.keypoint_names()
        sigmas = dump.sigmas()
        meta = {"session": record["session"], "host": record["host"], "references": record["references"],
                "spec_flip": record["spec_flip"], "environment": dump.meta["environment"],
                "upstream_source": dump.meta["upstream_source"], "config": dump.meta["config"],
                "checkpoint": dump.meta["checkpoint"], "dataset_meta": {k: dump.meta["dataset_meta"][k] for k in
                                                                      ("dataset_name", "num_keypoints", "flip_pairs")},
                "modes": dump.meta["modes"], "box_rule": dump.meta["box_rule"], "save": dump.meta["save"]}
        self_checks = dump.meta.get("self_checks", {})
        chunks[-1]["dump_self_checks"] = self_checks
    data = {name: np.concatenate(values) for name, values in points.items()}
    gt = np.asarray([not person["synthetic"] for person in persons])
    # Row counts for each image.
    per_image: dict[int, int] = {}
    for person in persons:
        per_image[int(person["image_id"])] = per_image.get(int(person["image_id"]), 0) + 1
    row_counts = {"images": len(per_image), "boxes": len(persons), "upstream_poses": len(dump_persons),
                  "host_poses": int(data["flip.src_h"].shape[0]),
                  "pass": len(dump_persons) == len(persons) == int(data["flip.src_h"].shape[0])}
    # Gate 1 for each image.
    image_max: dict[int, float] = {}
    for row, person in enumerate(persons):
        image_id = int(person["image_id"])
        image_max[image_id] = max(image_max.get(image_id, 0.0), float(data["tensor_max_abs"][row]))
    gate1 = {
        "per_crop_max_abs": stats(data["tensor_max_abs"]),
        "per_image_max_abs": stats(list(image_max.values())),
        "crops_tensor_equal": int(np.count_nonzero(data["tensor_max_abs"] == 0)),
        "crops": int(data["tensor_max_abs"].size),
        "crop_equal": int(np.count_nonzero(data["crop_equal"])),
        "crop_max_abs": stats(data["crop_max_abs"]),
        "crop_equals_container_reference_crop": int(np.count_nonzero(data["crop_reference_equal"])),
        "geometry_equal": int(np.count_nonzero(data["geometry_equal"])),
        "images_largest": sorted(({"image_id": image_id, "max_abs": value} for image_id, value in image_max.items()),
                                 key=lambda item: -item["max_abs"])[:10],
        "image_cache_sha256_ok": int(np.count_nonzero(data["image_sha_ok"])),
    }
    dependency = {"flip_test_only_max_abs": stats(data["flip_only_max_abs"]),
                  "crops_equal": int(np.count_nonzero(data["flip_only_max_abs"] == 0)),
                  "note": "post.pose.flip_test alone: the reference flip test (flip_back_heatmap with shift_heatmap, "
                          "flip_average) on the upstream head outputs of pass 1 and pass 2, against the upstream "
                          "averaged heatmap (output_heatmap). Recorded, not a gate of this proposal."}
    gate2 = {"flip": stats(data["E_flip"]), "noflip_pass1": stats(data["E_noflip"]),
             "call_to_call_noise_not_gated": stats(data["call_to_call_max_abs"]),
             "call_to_call_noise_note": "the largest heatmap difference of two calls of the same session on the same "
                                        "host tensor (pass 1 of the flip run and the pass of the noflip run)"}
    modes = {mode: evaluate_mode(data, mode, persons, names, sigmas, family) for mode in MODES}
    # COCO keypoint results of gate 5 (the 17 body points, ground-truth persons only).
    coco_dir = results / "coco" / key
    coco_files = {}
    for mode in MODES:
        variants = {"upstream": (data[f"{mode}.src_u"], data[f"{mode}.score_up"]),
                    "host_quarter_offset": (data[f"{mode}.src_h"], data[f"{mode}.score_host_decode"]),
                    "host_none": (data[f"{mode}.src_h_none"], data[f"{mode}.score_h_none"]),
                    "host_legacy": (data[f"{mode}.src_h_legacy"], data[f"{mode}.score_h_legacy"])}
        for variant, (keypoints, scores) in variants.items():
            path = coco_dir / f"{mode}-{variant}.json"
            c.write_json(path, c.coco_results(dump_persons, job_persons, keypoints, scores, family))
            coco_files[f"{mode}-{variant}"] = file_record(path, results)
    image_ids = sorted({int(person["image_id"]) for person in persons if not person["synthetic"]})
    gates_pass = {
        "row_count": row_counts["pass"],
        "G3_flip": modes["flip"]["G3_decode_only"]["pass"],
        "G3_noflip": modes["noflip"]["G3_decode_only"]["pass"],
        "G4_flip": modes["flip"]["G4_full_path"]["pass"],
        "G4_noflip": modes["noflip"]["G4_full_path"]["pass"],
    }
    payload = {
        "format": RUN_FORMAT,
        "created_utc": c.utc_now(),
        "run_started_utc": started_utc,
        "family": family_name,
        "size": size,
        "label": label,
        "tag": tag,
        "name": key,
        "normalize": normalize,
        "persons": len(persons),
        "gt_persons": int(gt.sum()),
        "synthetic_persons": int((~gt).sum()),
        "keypoints": len(names),
        "gates_json": file_record(gates_path, results) | {"created_utc": c.read_json(gates_path)["created_utc"]},
        "selection_json": None if selection_path is None else (
            file_record(selection_path, results) | {"created_utc": c.read_json(selection_path)["created_utc"]}),
        "sidecar_path": {
            "crop": "pixel_std_200 (reference file of affine-crop-arithmetic), host box of the box rule coco_xywh",
            "normalize": ("host_f32 (onnx_runtime.preprocess.make_normalizer, imagenet_rgb)" if normalize == "host_f32"
                          else f"{normalize} (cause analysis, not the gated run)"),
            "flip_test": "reference file of pose-decode-flip-test: flip_input, flip_back_heatmap (shift_heatmap true), "
                         "flip_average; flip pairs from the name pairs of the upstream metainfo",
            "decode": "reference file of this proposal: heatmap_decode(refinement='quarter_offset')",
            "unprojection": "closed form of the affine-crop-arithmetic reference (unproject)",
        },
        "row_counts": row_counts,
        "G1_preprocessed_input": gate1,
        "G2_export_error": gate2,
        "dependency_flip_test_only": dependency,
        "modes": modes,
        "gates_pass": gates_pass,
        "coco_results": {"files": coco_files, "image_ids": image_ids,
                         "note": "The 17 body points of each ground-truth person; synthetic boxes are left out. "
                                 "Variants none and legacy are recorded, not gated."},
        "chunks": chunks,
        "upstream": meta,
        "image_cache_index": file_record(work / "images" / "index.json", results),
        "repo": scripts_record(),
    }
    c.write_json(results / f"run-{key}.json", payload)
    c.log(f"run {key}: gates {gates_pass}")
    return payload


# ---------------------------------------------------------------------------
# ap (gate 5)
# ---------------------------------------------------------------------------


def command_ap(args: argparse.Namespace) -> None:
    results = results_dir(args)
    key = run_name(key_of(args.family, args.size, args.label), args.tag)
    run_path = results / f"run-{key}.json"
    if not run_path.is_file():
        raise SystemExit(f"run the subcommand run first (missing run-{key}.json)")
    run = c.read_json(run_path)
    annotations = Path(args.coco_root) / "annotations"
    annotation = annotations / c.COCO_ANN_NAME
    folder = results / "ap"
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: "/job/" + record["path"] for name, record in run["coco_results"]["files"].items()}
    job = {"annotation": "/ann/" + c.COCO_ANN_NAME, "annotation_sha256": c.sha256_file(annotation),
           "image_ids": run["coco_results"]["image_ids"], "files": files}
    job_path = folder / f"{key}.job.json"
    c.write_json(job_path, job)
    mounts = [(c.REPO, "/repo", True), (annotations, "/ann", True), (results, "/job", False)]
    worker = "/repo/" + SCORER.relative_to(c.REPO).as_posix()
    command = c.docker_command(SCORER_IMAGE, mounts, worker,
                               ["--job", f"/job/ap/{key}.job.json", "--out", f"/job/ap/{key}.scores.json"], gpus=False)
    outcome = c.run_container(command, folder / f"{key}.log")
    if outcome["exit_code"] != 0:
        raise SystemExit("the scorer failed:\n" + "\n".join(outcome["tail"]))
    scores = c.read_json(folder / f"{key}.scores.json")
    gate: dict[str, Any] = {}
    for mode in MODES:
        upstream = scores["files"][f"{mode}-upstream"]["stats"]
        entry: dict[str, Any] = {"upstream": upstream}
        for variant in ("host_quarter_offset", "host_none", "host_legacy"):
            host = scores["files"][f"{mode}-{variant}"]["stats"]
            entry[variant] = host
            entry[f"{variant}_delta_ap"] = host["AP"] - upstream["AP"]
            entry[f"{variant}_delta_ar"] = host["AR"] - upstream["AR"]
        entry["pass"] = bool(abs(entry["host_quarter_offset_delta_ap"]) <= GATE5_AP)
        gate[mode] = entry
    # Gate 5 is the AP of the full image set. A run on another box set (for example the recorded 318-person set)
    # records its AP, but it is not gate 5.
    first_job = c.read_json(results / run["chunks"][0]["job_json"]["path"])
    boxset_set = (first_job.get("boxset") or {}).get("set")
    payload = {
        "format": "heatmap-decode-refinement-ap-gate-1",
        "created_utc": c.utc_now(),
        "family": args.family,
        "size": args.size,
        "label": args.label,
        "tag": args.tag,
        "name": key,
        "normalize": run.get("normalize", "host_f32"),
        "boxset": boxset_set,
        "gate5_applies": boxset_set == "full" and not args.tag,
        "bound_ap": GATE5_AP,
        "gate": gate,
        "scorer": {"image": c.image_record(SCORER_IMAGE), "environment": scores["environment"],
                   "annotation": scores["annotation"], "params": scores["params"],
                   "docker_run": "docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 "
                                 f"-w /tmp -v <repo>:/repo:ro -v <ann>:/ann:ro -v <results>:/job {SCORER_IMAGE} "
                                 "-I -u -B <scorer> --job /job/ap/<key>.job.json --out /job/ap/<key>.scores.json",
                   "seconds": outcome["seconds"]},
        "scores_json": file_record(folder / f"{key}.scores.json", results),
        "run_json": file_record(run_path, results),
        "result_files": {name: {"sha256": item["sha256"], "results": item["results"], "images": item["images"]}
                         for name, item in scores["files"].items()},
        "repo": scripts_record(),
    }
    c.write_json(results / f"ap-{key}.json", payload)
    for mode in MODES:
        c.log(f"ap {key} {mode}: upstream AP {gate[mode]['upstream']['AP']:.6f}, host AP "
              f"{gate[mode]['host_quarter_offset']['AP']:.6f}, delta {gate[mode]['host_quarter_offset_delta_ap']:+.6f}"
              f" ({'pass' if gate[mode]['pass'] else 'fail'})")


# ---------------------------------------------------------------------------
# repeat (cause analysis, not a gate)
# ---------------------------------------------------------------------------


def command_repeat(args: argparse.Namespace) -> None:
    """The call-to-call noise of one ONNX Runtime session on the same input tensor (cause analysis only).

    For the first ``--persons`` persons of one dump chunk, the script gives the upstream input tensor
    ``--calls`` times to one session. It compares each output with the first output (the call-to-call noise)
    and with the upstream head output of pass 1 (``E`` of each call).
    """
    results = results_dir(args)
    work = work_dir(results)
    key = key_of(args.family, args.size, args.label)
    all_folders = chunk_folders(work, args.family, args.size, args.label)
    wanted_ids = [item for item in (args.person_ids or "").split(",") if item]
    if wanted_ids:
        selected = []
        for folder_ in all_folders:
            dump_ = c.Dump(folder_)
            for index_, person_ in enumerate(dump_.persons):
                if person_["person_id"] in wanted_ids:
                    selected.append((folder_, dump_, index_))
        if not selected:
            raise SystemExit("no person of --person-ids is in the dumps of the run")
    else:
        folder_ = all_folders[args.chunk]
        dump_ = c.Dump(folder_)
        selected = [(folder_, dump_, index_) for index_ in range(min(args.persons, len(dump_.persons)))]
    folder, dump = selected[0][0], selected[0][1]
    interim = c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False)
    weights = c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False)
    run = c.resolve_run(dump.job["family"], dump.job["size_key"], interim, weights)
    onnx = check_onnx(run)
    lock = c.folder_from(args.gpu_lock, c.ENV_GPU_LOCK, "--gpu-lock", required=args.provider == "cuda")
    context = c.gpu_lock(lock) if args.provider == "cuda" else contextlib.nullcontext()
    persons = []
    with context:
        runner = c.OnnxRunner(run.onnx_path, args.provider)
        for folder_, dump_, index in selected:
            tensor = np.asarray(dump_.array("input")[index])[None]
            upstream = np.asarray(dump_.outputs("flip", index, "raw")[0], dtype=np.float64)
            outputs = [np.asarray(runner.run_outputs(tensor, "heatmap")[0][0], dtype=np.float64)
                       for _ in range(args.calls)]
            peaks = [np.argmax(output.reshape(output.shape[0], -1), axis=-1) for output in outputs]
            persons.append({
                "person_id": dump_.persons[index]["person_id"], "run": folder_.name,
                "call_to_call_max_abs": max(float(np.max(np.abs(output - outputs[0]))) for output in outputs[1:]),
                "E_per_call": [float(np.max(np.abs(output - upstream))) for output in outputs],
                "argmax_rows_differ_from_call_1": [int(np.count_nonzero(peak != peaks[0])) for peak in peaks[1:]],
            })
        session = runner.record()
    noise = [person["call_to_call_max_abs"] for person in persons]
    spread = [max(person["E_per_call"]) - min(person["E_per_call"]) for person in persons]
    payload = {
        "format": "heatmap-decode-refinement-repeat-1",
        "created_utc": c.utc_now(),
        "purpose": "Cause analysis, not a gate: one session, the same upstream input tensor, several calls.",
        "family": args.family, "size": args.size, "label": args.label, "chunk": folder.name,
        "provider": args.provider, "calls": args.calls, "persons_checked": len(persons),
        "call_to_call_max_abs": stats(noise),
        "E_spread_over_calls": stats(spread),
        "persons_with_noise": int(sum(1 for value in noise if value > 0)),
        "persons": persons,
        "onnx": onnx, "session": session, "host": c.host_record(),
        "dump_json": file_record(folder / "upstream" / "dump.json", results),
        "repo": scripts_record(),
    }
    scope = "persons" if wanted_ids else f"c{args.chunk:02d}"
    c.write_json(results / f"repeat-{key}-{scope}-{args.provider}.json", payload)
    c.log(f"repeat {key} chunk {args.chunk} {args.provider}: call-to-call max {payload['call_to_call_max_abs']}")


# ---------------------------------------------------------------------------
# prune and summary
# ---------------------------------------------------------------------------


def command_prune(args: argparse.Namespace) -> None:
    results = results_dir(args)
    work = work_dir(results)
    for folder in chunk_folders(work, args.family, args.size, args.label):
        if not (folder / "host" / "hdr" / "chunk.json").is_file():
            c.log(f"prune runs/{folder.name}: no chunk.json (run first), skipped")
            continue
        dump = c.read_json(folder / "upstream" / "dump.json")
        removed = []
        for name in LARGE_ARRAYS:
            record = dump["arrays"].get(name)
            if record is None:
                continue
            path = folder / "upstream" / record["file"]
            if path.is_file():
                path.unlink()
                removed.append(name)
        c.write_json(folder / "host" / "hdr" / "prune.json", {"created_utc": c.utc_now(), "removed": removed,
                                                               "note": "The SHA-256 of each array is in chunk.json."})
        c.log(f"prune runs/{folder.name}: removed {removed}")


def command_summary(args: argparse.Namespace) -> None:
    results = results_dir(args)
    gates_path = results / "gates.json"
    runs = {}
    for path in sorted(results.glob("run-*.json")):
        run = c.read_json(path)
        key = run.get("name") or key_of(run["family"], run["size"], run["label"])
        ap_path = results / f"ap-{key}.json"
        ap = c.read_json(ap_path) if ap_path.is_file() else None
        selection_path = results / f"selection-{key_of(run['family'], run['size'], run['label'])}.json"
        selection = c.read_json(selection_path) if selection_path.is_file() else None
        entry = {
            "family": run["family"], "size": run["size"], "label": run["label"], "tag": run.get("tag"),
            "normalize": run.get("normalize", "host_f32"),
            "role": "gated run" if not run.get("tag") else "cause analysis (not gated)",
            "persons": run["persons"], "gt_persons": run["gt_persons"], "row_counts": run["row_counts"],
            "G1_preprocessed_input": {k: run["G1_preprocessed_input"][k] for k in
                                      ("per_crop_max_abs", "per_image_max_abs", "crop_equal", "crops",
                                       "geometry_equal")},
            "G2_export_error": run["G2_export_error"],
            "gates_pass": dict(run["gates_pass"]),
            "modes": {mode: {"G3": {k: run["modes"][mode]["G3_decode_only"][k] for k in
                                    ("source_px", "points_above_bound", "score_max_abs", "pass")},
                             "G4": {k: run["modes"][mode]["G4_full_path"][k] for k in
                                    ("subset_a_margin_above_2E", "subset_a_cell_violations",
                                     "subset_b_also_neighbours_above_2E", "subset_b_violations", "subset_b_source_px",
                                     "score_violations", "score_max_over_E", "other_changes", "pass")},
                             "final_outputs_source_px": {k: run["modes"][mode]["final_outputs_source_px"][k] for k in
                                                         ("all_points", "gt_persons_confident_points",
                                                          "oks_all_points_gt", "oks_body_gt")}}
                      for mode in MODES},
            "run_json": file_record(path, results),
        }
        for mode in MODES:
            entry["modes"][mode]["G4"]["other_changes"] = {
                k: v for k, v in entry["modes"][mode]["G4"]["other_changes"].items() if not k.startswith("listed")}
        if ap is not None:
            entry["G5_body_oks_ap"] = {mode: {"upstream_AP": ap["gate"][mode]["upstream"]["AP"],
                                              "host_AP": ap["gate"][mode]["host_quarter_offset"]["AP"],
                                              "delta_AP": ap["gate"][mode]["host_quarter_offset_delta_ap"],
                                              "host_none_delta_AP": ap["gate"][mode]["host_none_delta_ap"],
                                              "host_legacy_delta_AP": ap["gate"][mode]["host_legacy_delta_ap"],
                                              "pass": ap["gate"][mode]["pass"]} for mode in MODES}
            entry["G5_body_oks_ap"]["applies"] = bool(ap.get("gate5_applies"))
            if ap.get("gate5_applies"):
                entry["gates_pass"]["G5_flip"] = ap["gate"]["flip"]["pass"]
                entry["gates_pass"]["G5_noflip"] = ap["gate"]["noflip"]["pass"]
            entry["ap_json"] = file_record(ap_path, results)
        if selection is not None:
            entry["selection"] = {"json": file_record(selection_path, results),
                                  "created_utc": selection["created_utc"], "deviations": selection["deviations"]}
        entry["pass"] = all(entry["gates_pass"].values())
        runs[key] = entry
    payload = {"format": "heatmap-decode-refinement-results-1", "created_utc": c.utc_now(), "slug": SLUG,
               "gates_json": file_record(gates_path, results) if gates_path.is_file() else None,
               "runs": runs, "repo": scripts_record()}
    c.write_json(results / "results.json", payload)
    for key, entry in runs.items():
        c.log(f"summary {key}: {'pass' if entry['pass'] else 'fail'} {entry['gates_pass']}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results", default=None, help=f"results folder outside the repository (or {ENV_RESULTS})")
    parser.add_argument("--interim", default=None, help=f"interim export folder (or {c.ENV_INTERIM})")
    parser.add_argument("--weights", default=None, help=f"weights folder (or {c.ENV_WEIGHTS})")
    parser.add_argument("--gpu-lock", default=None, help=f"GPU lock folder (or {c.ENV_GPU_LOCK})")
    parser.add_argument("--coco-root", type=Path, default=c.COCO_ROOT_DEFAULT)


def add_run_key(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--size", required=True)
    parser.add_argument("--label", required=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gates = sub.add_parser("gates", help="write gates.json before the run")
    add_common(gates)
    gates.add_argument("--force", action="store_true")
    dump = sub.add_parser("dump", help="upstream dumps (ViTAE worker, CPU)")
    add_common(dump)
    add_run_key(dump)
    dump.add_argument("--set", default="cpu", help="cpu (the recorded set) or the path of a box-set file")
    dump.add_argument("--limit", type=int, default=None)
    dump.add_argument("--chunk-size", type=int, default=None)
    dump.add_argument("--chunks", default="all", help="all, or chunk numbers separated by commas")
    dump.add_argument("--save", choices=c.SAVE_LEVELS, default="standard")
    dump.add_argument("--threads", type=int, default=None,
                      help="torch threads in the container (OMP_NUM_THREADS); none: the harness run_dump unchanged")
    dump.add_argument("--force", action="store_true")
    select = sub.add_parser("select", help="the selection pass (decode branches of the upstream outputs)")
    add_common(select)
    add_run_key(select)
    run = sub.add_parser("run", help="the gated run (gates 1 to 4) and the COCO results")
    add_common(run)
    add_run_key(run)
    run.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--force", action="store_true")
    run.add_argument("--no-selection", action="store_true", help="allow a run without a selection file (development)")
    run.add_argument("--normalize", choices=c.NORMALIZE_MODES, default="host_f32",
                     help="host_f32 for the gated run; another value only for a cause analysis (needs --tag)")
    run.add_argument("--tag", default=None, help="name of a cause-analysis run (host/hdr-<tag>, run-<key>-<tag>.json)")
    run.add_argument("--chunks", default="all", help="all (the gated run), or chunk numbers (a cause analysis)")
    repeat = sub.add_parser("repeat", help="cause analysis: call-to-call noise of one ONNX Runtime session")
    add_common(repeat)
    add_run_key(repeat)
    repeat.add_argument("--chunk", type=int, default=0)
    repeat.add_argument("--persons", type=int, default=50)
    repeat.add_argument("--calls", type=int, default=6)
    repeat.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    repeat.add_argument("--person-ids", default=None, help="person ids separated by commas (in place of --chunk)")
    cache = sub.add_parser("cache", help="decode the images of a box set into the image cache (one process)")
    add_common(cache)
    cache.add_argument("--set", default="cpu", help="cpu (the recorded set) or the path of a box-set file")
    ap = sub.add_parser("ap", help="gate 5 (scorer container)")
    add_common(ap)
    add_run_key(ap)
    ap.add_argument("--tag", default=None)
    prune = sub.add_parser("prune", help="remove the large upstream arrays after the run")
    add_common(prune)
    add_run_key(prune)
    summary = sub.add_parser("summary", help="collect the results in results.json")
    add_common(summary)
    args = parser.parse_args()
    if getattr(args, "coco_root", None) is not None:
        args.coco_root = Path(args.coco_root).resolve()
    {"gates": command_gates, "cache": command_cache, "dump": command_dump, "select": command_select,
     "run": command_run, "ap": command_ap, "repeat": command_repeat, "prune": command_prune,
     "summary": command_summary}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
