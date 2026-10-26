"""Command line of the top-down pose parity harness (upstream dumps, host sidecar path, comparisons).

This file uses ASD-STE100 Simplified Technical English.

The harness serves the part 5 plans of the change proposals ``affine-crop-arithmetic``,
``normalize-arithmetic``, ``simcc-score-rule``, ``pose-decode-flip-test`` and
``heatmap-decode-refinement``. It does not run their gates and it does not decide pass or fail. It
gives the dumps and the numbers that a gate script reads. The library is ``pose_parity_common.py``;
the person-box set is ``pose_parity_boxes.json`` (``pose_parity_boxes.py`` builds it).

The scratch folders come from options or from environment variables (the scripts hold no host path):
``--work`` or ``POSE_PARITY_WORK`` (dumps, image cache, results; outside the repository),
``--interim`` or ``POSE_PARITY_INTERIM`` (the interim export folders with ``manifest.json``),
``--weights`` or ``POSE_PARITY_WEIGHTS`` (``mmpose/`` and ``vitpose/`` checkpoints) and ``--gpu-lock`` or
``POSE_PARITY_GPU_LOCK`` (the GPU lock folder; a GPU job takes it with an atomic ``mkdir``).

The default person set is the recorded CPU set (about 300 persons and 18 synthetic boxes). For the
GPU families and the AP gates, build the full set (``pose_parity_boxes.py --set full --out <file>``,
6352 persons in 2346 images) and give ``--set <file>``. The image cache holds about 0.95 MB for each
image (about 2.2 GB for the full set). Use ``--save minimal`` (keypoints and scores only) or
``--save standard`` for the full set: ``--save all`` keeps every tensor and output. The smoke runs of
2026-10-25 measured these sizes for each person with ``--save all``: 1.4 MB (Halpe26), 3.3 MB (DWPose,
RTMW), 2.4 MB (ViTPose 25 points) and 9.1 MB (ViTPose++ wholebody).

Subcommands (run from the repository root with ``uv run python``):

- ``dump``: write the job of a family and size, decode the images into the cache, and run the upstream
  worker container (``--device cpu``, or ``cuda`` for mmpose 1.x with the GPU lock). The result is
  ``<work>/runs/<family>-<size>-<label>/`` with ``job.json``, ``run.json`` and ``upstream/``.
- ``export-error``: parity step 3. The upstream input tensors into the ONNX file (the CUDA provider by
  default, with the GPU lock), against the upstream outputs of each pass. Writes ``host/export_error.json``.
- ``host``: the sidecar path on the host for each person of a dump, with ``--spec proposed`` or
  ``--spec current`` and switches for each value. Compares the crop, ``M``, the tensor, the outputs, the
  decode input and the keypoints with the upstream values. Writes ``host/<label>/summary.json`` and the
  host keypoints and scores. ``--export-error`` also measures ``E`` with the same session: a CUDA
  session with TF32 can give other outputs for the same input than another session, so a gate must
  compare with the ``E`` of its own session. ``--crop-source upstream`` or ``container-reference`` starts
  the path from the upstream crop or from the reference crop of the container (to remove the OpenCV
  version of the host as a cause).
- ``checks``: the checks without ONNX: the decode of the upstream decode input, the Inverse of the
  upstream crop-space keypoints and the normalization sweep. Writes ``host/checks.json``.
- ``branches``: the decode branches in the upstream outputs (the selection pass). Writes
  ``host/branches-<mode>-<outputs>.json``.
- ``smoke``: each piece on a few persons for one size of each of the five families. Writes
  ``<work>/smoke/summary.json``.

usage::

    uv run python notes/decisions/scripts/pose_parity.py dump --family rtmpose-halpe26 --size m-256 --limit 20
    uv run python notes/decisions/scripts/pose_parity.py export-error --run <work>/runs/rtmpose-halpe26-m-256-cpu
    uv run python notes/decisions/scripts/pose_parity.py host --run <run> --spec proposed
    uv run python notes/decisions/scripts/pose_parity.py host --run <run> --spec current --label current
    uv run python notes/decisions/scripts/pose_parity.py checks --run <run>
    uv run python notes/decisions/scripts/pose_parity.py branches --run <run> --mode flip
    uv run python notes/decisions/scripts/pose_parity.py smoke --persons 5
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as common  # noqa: E402
from pose_parity_common import (  # noqa: E402
    BOXSET_CPU,
    COCO_ROOT_DEFAULT,
    ENV_GPU_LOCK,
    ENV_INTERIM,
    ENV_WEIGHTS,
    ENV_WORK,
    FAMILIES,
    Dump,
    ImageCache,
    OnnxRunner,
    build_job,
    folder_from,
    gpu_lock,
    log,
    read_json,
    resolve_run,
    run_dump,
    utc_now,
    write_json,
)

SMOKE_SIZES = {
    "rtmpose-halpe26": "m-256",
    "dwpose-wholebody133-ubody": "m",
    "rtmw-wholebody133": "m",
    "vitpose-coco25": "s",
    "vitposepp-wholebody133": "s",
}
SMOKE_PERSONS = ["a448609", "a521392", "a188312", "a2205356", "s-float32-box-landscape"]
"""Five persons for the smoke test: the border crop, the portrait box and the wide box of the flip-test
plan, a SimCC -1 rule person of the score-rule plan, and the synthetic float32-box case."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def run_context(provider: str, lock: Path | None) -> Any:
    return gpu_lock(lock) if provider == "cuda" else contextlib.nullcontext()


def work_of(run_dir: Path) -> Path:
    return Path(run_dir).resolve().parents[1]


def runspec_for(dump: Dump, args: argparse.Namespace) -> common.RunSpec:
    interim = folder_from(getattr(args, "interim", None), ENV_INTERIM, "--interim", required=False)
    weights = folder_from(getattr(args, "weights", None), ENV_WEIGHTS, "--weights", required=False)
    return resolve_run(dump.job["family"], dump.job["size_key"], interim, weights)


def check_onnx(run: common.RunSpec) -> dict[str, Any]:
    actual = common.sha256_file(run.onnx_path)
    if run.onnx_sha256 and actual != run.onnx_sha256:
        raise SystemExit(f"{run.onnx_label}: SHA-256 {actual} is not the recorded {run.onnx_sha256}")
    return {"onnx": run.onnx_label, "sha256": actual, "recorded_sha256": run.onnx_sha256}


def spec_from_args(args: argparse.Namespace, family: common.FamilyInfo) -> common.SidecarSpec:
    spec = common.proposed_spec(family) if args.spec == "proposed" else common.current_spec(family)
    overrides: dict[str, Any] = {}
    for name in ("crop", "inverse", "normalize", "score_rule", "refinement"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    if getattr(args, "flip_test", None) is not None:
        overrides["flip_test"] = args.flip_test == "on"
    if getattr(args, "low_score_rule", None) is not None:
        overrides["low_score_rule"] = args.low_score_rule == "on"
    if getattr(args, "shift_heatmap", None) is not None:
        overrides["shift_heatmap"] = args.shift_heatmap == "on"
    spec = replace(spec, **overrides)
    spec.check()
    return spec


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


def command_dump(args: argparse.Namespace) -> Path:
    work = folder_from(args.work, ENV_WORK, "--work")
    common.check_outside_repo(work, "--work")
    interim = folder_from(args.interim, ENV_INTERIM, "--interim", required=False)
    weights = folder_from(args.weights, ENV_WEIGHTS, "--weights", required=False)
    lock = folder_from(args.gpu_lock, ENV_GPU_LOCK, "--gpu-lock", required=False)
    run = resolve_run(args.family, args.size, interim, weights)
    boxset_path = BOXSET_CPU if args.set == "cpu" else Path(args.set)
    boxset = common.load_boxset(boxset_path)
    persons = common.select_persons(boxset, limit=args.limit, person_ids=args.persons, classes=args.classes,
                                    synthetic=not args.no_synthetic)
    if not persons:
        raise SystemExit("no person selected")
    cache = ImageCache(work, args.coco_root)
    images = cache.ensure({int(person["image_id"]): person["file_name"] for person in persons})
    try:
        shown = boxset_path.resolve().relative_to(common.REPO).as_posix()
    except ValueError:
        shown = boxset_path.name
    boxset_record = {"file": shown, "sha256": common.sha256_file(boxset_path), "set": boxset.get("set"),
                     "selection": {"limit": args.limit, "persons": args.persons, "classes": args.classes,
                                   "synthetic": not args.no_synthetic}}
    job = build_job(run, persons, images, box_rule=args.box_rule, device=args.device, modes=args.modes,
                    save=args.save, decode_check=not args.no_decode_check, sweep=args.sweep,
                    boxset_record=boxset_record)
    for job_person, person in zip(job["persons"], persons):
        job_person["area"] = float(person.get("area") or 0.0)
        job_person["num_keypoints"] = int(person.get("num_keypoints") or 0)
        job_person["classes"] = list(person.get("classes", []))
    label = args.label or f"{args.device}-{args.box_rule}-n{len(persons)}"
    folder = common.run_folder(work, run, label)
    log(f"dump {run.key}: {len(persons)} persons, device {args.device}, modes {args.modes}, folder runs/{folder.name}")
    dump = run_dump(run, job, folder, coco_root=args.coco_root, work=work, gpu_lock_path=lock)
    log(f"dump {run.key}: {len(dump['persons'])} persons in {dump['seconds']} s")
    return folder


# ---------------------------------------------------------------------------
# export-error
# ---------------------------------------------------------------------------


def command_export_error(args: argparse.Namespace) -> dict[str, Any]:
    dump = Dump(args.run)
    run = runspec_for(dump, args)
    onnx = check_onnx(run)
    lock = folder_from(args.gpu_lock, ENV_GPU_LOCK, "--gpu-lock", required=False)
    with run_context(args.provider, lock):
        runner = OnnxRunner(run.onnx_path, args.provider)
        started = time.perf_counter()
        result = common.export_error(dump, runner)
        result["seconds"] = round(time.perf_counter() - started, 2)
        result["session"] = runner.record()
    result.update({"created_utc": utc_now(), "onnx": onnx, "host": common.host_record(),
                   "repo": common.repo_record(), "dump": dump.meta["format"], "family": dump.job["family"],
                   "size": dump.job["size_key"]})
    np.save(_host_dir(args.run) / "export_error_E.npy", np.asarray([item["E"] for item in result["per_crop"]]))
    write_json(_host_dir(args.run) / "export_error.json", result)
    log(f"export error {run.key}: E max {result['E'].get('max')}, p99 over crops {result['E'].get('p99')} "
        f"({args.provider})")
    return result


def _host_dir(run_dir: Path) -> Path:
    folder = Path(run_dir) / "host"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------------------
# host
# ---------------------------------------------------------------------------


def command_host(args: argparse.Namespace) -> dict[str, Any]:
    dump = Dump(args.run)
    family = FAMILIES[dump.job["family"]]
    run = runspec_for(dump, args)
    onnx = check_onnx(run)
    spec = spec_from_args(args, family)
    refs = common.load_references()
    mode = "flip" if spec.flip_test else "noflip"
    if mode not in dump.modes:
        raise SystemExit(f"the dump has no mode {mode}")
    perm = common.flip_permutation_for(dump, refs)
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    cache = ImageCache(work_of(args.run), COCO_ROOT_DEFAULT)
    names = dump.keypoint_names()
    sigmas = dump.sigmas()
    mask_all = common.sigma_mask(family, names)
    mask_body = common.body_mask(family, names)
    lock = folder_from(args.gpu_lock, ENV_GPU_LOCK, "--gpu-lock", required=False)
    crop_names = {"host": None, "upstream": "crop", "container-reference": "crop_reference"}
    crop_name = crop_names[args.crop_source]
    if crop_name is not None and not dump.has(crop_name):
        raise SystemExit(f"the dump has no array {crop_name} for --crop-source {args.crop_source}")
    source_tag = "" if args.crop_source == "host" else f"-crop_{args.crop_source}"
    label = args.label or f"{args.spec}-{spec.label()}{source_tag}-{args.provider}"
    out = _host_dir(args.run) / label
    out.mkdir(parents=True, exist_ok=True)
    persons = []
    arrays: dict[str, list[np.ndarray]] = {"kpt_src": [], "kpt_crop": [], "score": []}
    if args.save_arrays == "all":
        arrays.update({"crop": [], "tensor": [], "decode_input_0": []})
    started = time.perf_counter()
    with run_context(args.provider, lock):
        runner = OnnxRunner(run.onnx_path, args.provider)
        session = runner.record()
        same_session = common.export_error(dump, runner) if args.export_error else None
        for index, job_person in enumerate(dump.job["persons"]):
            image = cache.load(job_person["image_id"])
            override = None if crop_name is None else dump.crop_bgr(index, crop_name)
            result = common.run_sidecar(image, job_person["host_xyxy"], target_hw, spec, family, refs, runner, perm,
                                        crop_override=override)
            persons.append(compare_person(dump, index, job_person, result, spec, family, refs, mode, target_hw,
                                          sigmas, mask_all, mask_body))
            if same_session is not None:
                persons[-1]["E_same_session"] = same_session["per_crop"][index]["E"]
            arrays["kpt_src"].append(result["kpt_src"])
            arrays["kpt_crop"].append(result["kpt_crop"])
            arrays["score"].append(result["score"])
            if args.save_arrays == "all":
                arrays["crop"].append(result["crop"])
                arrays["tensor"].append(result["tensor"])
                arrays["decode_input_0"].append(result["decode_input"][0])
    seconds = round(time.perf_counter() - started, 2)
    for name, values in arrays.items():
        np.save(out / f"{name}.npy", np.stack(values))
    summary = summarize_persons(persons)
    gt_rows = [index for index, job_person in enumerate(dump.job["persons"]) if not job_person["synthetic"]]
    if gt_rows:
        upstream_all = np.asarray(dump.array(f"{mode}.kpt_src"), dtype=np.float64)[gt_rows]
        host_all = np.stack(arrays["kpt_src"])[gt_rows]
        distances = common.point_distances(upstream_all, host_all).ravel()
        summary["kpt_src_all_points_gt_px"] = common.summarize(distances)
        upstream_scores = np.asarray(dump.array(f"{mode}.score"), dtype=np.float64)[gt_rows].ravel()
        confident = upstream_scores > 0.2
        summary["kpt_src_all_points_gt_confident_px"] = common.summarize(distances[confident])
    payload = {
        "created_utc": utc_now(),
        "family": dump.job["family"],
        "size": dump.job["size_key"],
        "spec_name": args.spec,
        "spec": asdict(spec),
        "upstream_mode": mode,
        "crop_source": args.crop_source,
        "crop_source_note": {
            "host": "the host warps with the reference arithmetic and the host OpenCV",
            "upstream": "the host path starts from the upstream crop pixels (the geometry stays the host geometry)",
            "container-reference": "the host path starts from the reference crop that the worker made with the "
                                   "OpenCV of the container"}[args.crop_source],
        "opencv": {"host": common.host_record()["opencv"], "upstream": dump.meta["environment"].get("opencv")},
        "box_rule": dump.job["box_rule"],
        "onnx": onnx,
        "session": session,
        "references": common.references_record(refs),
        "host": common.host_record(),
        "repo": common.repo_record(),
        "flip_permutation_source": "reference flip_permutation of the name pairs of the upstream metainfo "
                                   "(equal to the upstream flip indices)",
        "oks": {"sigmas": "the sigmas of the upstream dataset metainfo (dump.json)",
                "area": "the COCO area of the person (the box area for a synthetic box)",
                "all_points_exclude": list(family.oks_exclude), "body_points": list(family.body_indices)},
        "seconds": seconds,
        "summary": summary,
        "arrays": {name: f"{name}.npy" for name in arrays},
        "persons": persons,
    }
    if same_session is not None:
        np.save(out / "export_error_E.npy", np.asarray([item["E"] for item in same_session["per_crop"]]))
        payload["export_error_same_session"] = {
            key: same_session[key] for key in ("definition", "mode", "E", "largest_by_output", "argmax")}
        payload["export_error_same_session"]["note"] = (
            "Measured with the same ONNX Runtime session as the host path. A CUDA session with TF32 can give other "
            "outputs for the same input than another session, so the gates compare with this E.")
    if args.coco_results:
        host_results = common.coco_results(dump.persons, dump.job["persons"], np.stack(arrays["kpt_src"]),
                                           np.stack(arrays["score"]), family)
        upstream_results = common.coco_results(dump.persons, dump.job["persons"],
                                               np.asarray(dump.array(f"{mode}.kpt_src")),
                                               np.asarray(dump.array(f"{mode}.score")), family)
        write_json(out / "coco_results_host.json", host_results)
        write_json(out / "coco_results_upstream.json", upstream_results)
        payload["coco_results"] = {"host": "coco_results_host.json", "upstream": "coco_results_upstream.json",
                                   "note": "COCO keypoint results of the 17 body points (synthetic boxes left out) for "
                                           "an AP scorer. The harness does not score them."}
    write_json(out / "summary.json", payload)
    log(f"host {dump.job['family']} {dump.job['size_key']} {label}: crops equal {summary['crop_equal']}, "
        f"tensors equal {summary['tensor_equal']}, keypoint max px {summary['kpt_src_max_px'].get('max')}")
    return payload


def compare_person(dump: Dump, index: int, job_person: dict[str, Any], result: dict[str, Any],
                   spec: common.SidecarSpec, family: common.FamilyInfo, refs: dict[str, Any], mode: str,
                   target_hw: tuple[int, int], sigmas: np.ndarray | None, mask_all: np.ndarray,
                   mask_body: np.ndarray) -> dict[str, Any]:
    record: dict[str, Any] = {"index": index, "person_id": job_person["person_id"],
                              "image_id": job_person["image_id"], "synthetic": job_person["synthetic"]}
    upstream_geometry = dump.geometry(index)
    geometry = result["geometry"]
    record["geometry"] = {
        "center_equal": [float(value) for value in geometry.center] == upstream_geometry["center"],
        "crop_w_equal": float(geometry.crop_w) == upstream_geometry["crop_w"],
        "crop_h_equal": float(geometry.crop_h) == upstream_geometry["crop_h"],
        "matrix_max_abs": float(np.max(np.abs(geometry.matrix - np.asarray(upstream_geometry["matrix"])))),
        "host": {"center": list(geometry.center), "crop_w": geometry.crop_w, "crop_h": geometry.crop_h},
        "upstream": {key: upstream_geometry[key] for key in ("center", "crop_w", "crop_h")},
    }
    if dump.has("crop"):
        record["crop"] = common.compare_crops(dump.crop_bgr(index), result["crop"])
    if dump.has("crop_reference"):
        record["crop_vs_container_reference"] = common.compare_crops(dump.crop_bgr(index, "crop_reference"),
                                                                     result["crop"])
    if dump.has("input"):
        upstream_tensor = np.asarray(dump.array("input")[index])
        record["tensor"] = common.compare_arrays(upstream_tensor, result["tensor"])
        normalize = refs["normalize"].module
        host_r = np.asarray(normalize.reference_values(result["crop"][..., ::-1], "imagenet_rgb", "rgb"),
                            np.float32).transpose(2, 0, 1)
        record["tensor"]["host_conforms_to_r"] = bool(normalize.conforms(result["tensor"], host_r))
        if dump.has("crop"):
            upstream_r = np.asarray(normalize.reference_values(dump.crop_bgr(index)[..., ::-1], "imagenet_rgb", "rgb"),
                                    np.float32).transpose(2, 0, 1)
            record["tensor"]["upstream_conforms_to_r"] = bool(normalize.conforms(upstream_tensor, upstream_r))
            if record["crop"]["equal"]:
                bound = normalize.accuracy_bound(upstream_r)
                difference = np.abs(upstream_tensor.astype(np.float64) - result["tensor"].astype(np.float64))
                record["tensor"]["max_over_bound"] = float(np.max(difference / bound))
    names = ("x", "y") if family.decode == "simcc" else ("heatmap",)
    if dump.has(f"{mode}.raw" if family.decode == "heatmap" else f"{mode}.raw_x"):
        upstream_raw = dump.outputs(mode, index, "raw")
        record["raw_pass1"] = {name: _short(common.compare_arrays(a, b)) for name, a, b in
                               zip(names, upstream_raw, result["raw"])}
        if spec.flip_test and result["raw_flip"] is not None:
            upstream_flip = dump.outputs(mode, index, "raw_flip")
            record["raw_pass2"] = {name: _short(common.compare_arrays(a, b)) for name, a, b in
                                   zip(names, upstream_flip, result["raw_flip"])}
        upstream_decode = dump.outputs(mode, index, "decode")
        record["decode_input"] = {name: _short(common.compare_arrays(a, b)) for name, a, b in
                                  zip(names, upstream_decode, result["decode_input"])}
        record["decode_input_argmax"] = {name: common.argmax_agreement(a, b, family.decode) for name, a, b in
                                         zip(names, upstream_decode, result["decode_input"])}
        record["decode_input_min_peak_margin"] = {name: float(np.min(common.peak_margin(a, family.decode)))
                                                  for name, a in zip(names, upstream_decode)}
    if family.decode == "simcc":
        upstream_crop = np.asarray(dump.array(f"{mode}.kpt_crop")[index], dtype=np.float64)
    else:
        cells = np.asarray(dump.array(f"{mode}.cells")[index], dtype=np.float64)
        heat_w, heat_h = dump.meta["config"]["heatmap_size_wh"]
        upstream_crop = np.stack([cells[:, 0] * target_hw[1] / heat_w, cells[:, 1] * target_hw[0] / heat_h], axis=-1)
    distances = common.point_distances(upstream_crop, result["kpt_crop"])
    upstream_src = np.asarray(dump.array(f"{mode}.kpt_src")[index], dtype=np.float64)
    upstream_score = np.asarray(dump.array(f"{mode}.score")[index], dtype=np.float64)
    confident = upstream_score > 0.2
    record["kpt_crop_max_px"] = float(distances.max())
    record["kpt_crop_points_differ"] = int(np.count_nonzero(distances))
    record["kpt_crop_confident_max_px"] = float(distances[confident].max()) if confident.any() else None
    area = float(job_person.get("area") or 0.0)
    report = common.keypoint_report(upstream_src, result["kpt_src"], scores_reference=upstream_score,
                                    scores_candidate=result["score"], area=area if sigmas is not None else None,
                                    sigmas=sigmas, oks_mask=mask_all, score_threshold=0.2)
    if sigmas is not None and area > 0:
        report["oks_body"] = common.oks(upstream_src, result["kpt_src"], area, sigmas, mask_body)
    record["kpt_src"] = report
    return record


def _short(comparison: dict[str, Any]) -> dict[str, Any]:
    return {key: comparison.get(key) for key in ("max_abs", "p99_abs", "elements_differ", "equal")}


def summarize_persons(persons: list[dict[str, Any]]) -> dict[str, Any]:
    def values(*keys: str) -> list[float]:
        out = []
        for person in persons:
            item: Any = person
            for key in keys:
                item = item.get(key) if isinstance(item, dict) else None
            if item is not None:
                out.append(float(item))
        return out

    gt = [person for person in persons if not person["synthetic"]]
    summary = {
        "persons": len(persons),
        "crop_equal": sum(1 for person in persons if person.get("crop", {}).get("equal")),
        "crop_max_abs": common.summarize(values("crop", "max_abs")),
        "crop_pixels_differ": common.summarize(values("crop", "pixels_differ")),
        "crop_vs_container_reference_equal": sum(1 for person in persons
                                                 if person.get("crop_vs_container_reference", {}).get("equal")),
        "crop_vs_container_reference_max_abs": common.summarize(values("crop_vs_container_reference", "max_abs")),
        "geometry_all_equal": sum(1 for person in persons if person["geometry"]["center_equal"]
                                  and person["geometry"]["crop_w_equal"] and person["geometry"]["crop_h_equal"]),
        "matrix_max_abs": common.summarize(values("geometry", "matrix_max_abs")),
        "tensor_equal": sum(1 for person in persons if person.get("tensor", {}).get("equal")),
        "tensor_max_abs": common.summarize(values("tensor", "max_abs")),
        "tensor_host_conforms_to_r": sum(1 for person in persons if person.get("tensor", {}).get("host_conforms_to_r")),
        "tensor_upstream_conforms_to_r": sum(1 for person in persons
                                             if person.get("tensor", {}).get("upstream_conforms_to_r")),
        "kpt_crop_max_px": common.summarize(values("kpt_crop_max_px")),
        "kpt_crop_confident_max_px": common.summarize(values("kpt_crop_confident_max_px")),
        "kpt_crop_points_differ": int(sum(values("kpt_crop_points_differ"))),
        "kpt_src_max_px": common.summarize(values("kpt_src", "max_px")),
        "kpt_src_max_px_gt_only": common.summarize(float(person["kpt_src"]["max_px"]) for person in gt),
        "kpt_src_confident_max_px": common.summarize(values("kpt_src", "confident_max_px")),
        "score_max_abs": common.summarize(values("kpt_src", "score_max_abs")),
        "oks_all_points_gt": common.summarize(person["kpt_src"].get("oks") for person in gt),
        "oks_body_gt": common.summarize(person["kpt_src"].get("oks_body") for person in gt),
    }
    rows = sum(item["rows"] for person in persons for item in person.get("decode_input_argmax", {}).values())
    equal = sum(item["rows_equal"] for person in persons for item in person.get("decode_input_argmax", {}).values())
    if rows:
        summary["decode_input_argmax"] = {"rows": rows, "rows_equal": equal}
    for key in ("raw_pass1", "raw_pass2", "decode_input"):
        maxima = []
        for person in persons:
            if key in person:
                maxima.append(max(item["max_abs"] for item in person[key].values()))
        if maxima:
            summary[f"{key}_max_abs"] = common.summarize(maxima)
    return summary


# ---------------------------------------------------------------------------
# checks and branches
# ---------------------------------------------------------------------------


def command_checks(args: argparse.Namespace) -> dict[str, Any]:
    dump = Dump(args.run)
    family = FAMILIES[dump.job["family"]]
    refs = common.load_references()
    spec = spec_from_args(args, family)
    result: dict[str, Any] = {"created_utc": utc_now(), "family": dump.job["family"], "size": dump.job["size_key"],
                              "references": common.references_record(refs), "repo": common.repo_record(),
                              "spec": asdict(spec)}
    decode_name = "raw_x" if family.decode == "simcc" else "raw"
    for mode in dump.modes:
        decode_spec = replace(spec, flip_test=mode == "flip")
        if dump.has(f"{mode}.{decode_name}"):
            result[f"decode_only_{mode}"] = common.decode_only_check(dump, decode_spec, refs, mode)
        else:
            result[f"decode_only_{mode}"] = {"mode": mode, "source_px_max_per_person": {},
                                             "result": "not run: the dump has no outputs (--save minimal)"}
        result[f"inverse_{mode}"] = common.inverse_check(dump, refs, mode)
    result["normalize_sweep"] = common.sweep_check(dump, refs)
    result["dump_self_checks"] = dump.meta.get("self_checks")
    write_json(_host_dir(args.run) / "checks.json", result)
    for mode in dump.modes:
        log(f"checks {dump.job['family']} {dump.job['size_key']} {mode}: decode-only max px "
            f"{result[f'decode_only_{mode}']['source_px_max_per_person'].get('max')}, inverse float32 values differ "
            f"{result[f'inverse_{mode}']['float32_values_differ']} of {result[f'inverse_{mode}']['values']}")
    return result


def command_branches(args: argparse.Namespace) -> dict[str, Any]:
    dump = Dump(args.run)
    result = common.decode_branches(dump, args.mode, args.outputs)
    result.update({"created_utc": utc_now(), "family": dump.job["family"], "size": dump.job["size_key"]})
    write_json(_host_dir(args.run) / f"branches-{args.mode}-{args.outputs}.json", result)
    log(f"branches {dump.job['family']} {dump.job['size_key']} {args.mode}: {result['counts']}")
    return result


# ---------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------


def command_smoke(args: argparse.Namespace) -> dict[str, Any]:
    work = folder_from(args.work, ENV_WORK, "--work")
    common.check_outside_repo(work, "--work")
    families = args.families or list(SMOKE_SIZES)
    persons = SMOKE_PERSONS[: args.persons]
    results: dict[str, Any] = {"created_utc": utc_now(), "persons": persons, "families": {},
                               "repo": common.repo_record(), "host": common.host_record()}
    for family in families:
        size = SMOKE_SIZES[family]
        log(f"smoke {family} {size}")
        dump_args = argparse.Namespace(
            work=str(work), interim=args.interim, weights=args.weights, gpu_lock=args.gpu_lock, family=family,
            size=size, set="cpu", limit=None, persons=persons, classes=None, no_synthetic=False,
            box_rule="f32_xyxy", device="cpu", modes=["flip", "noflip"], save="all", no_decode_check=False,
            sweep=True, label="smoke", coco_root=args.coco_root)
        folder = command_dump(dump_args)
        base = {"run": folder, "interim": args.interim, "weights": args.weights, "gpu_lock": args.gpu_lock}
        entry: dict[str, Any] = {"size": size, "run": f"runs/{folder.name}"}
        entry["checks"] = command_checks(argparse.Namespace(**base, spec="proposed", crop=None, inverse=None,
                                                            normalize=None, score_rule=None, refinement=None,
                                                            flip_test=None, low_score_rule=None, shift_heatmap=None))
        entry["branches"] = command_branches(argparse.Namespace(**base, mode="flip", outputs="decode"))["counts"]
        entry["export_error"] = command_export_error(argparse.Namespace(**base, provider=args.provider))
        for spec_name in ("proposed", "current"):
            for crop_source in ("host", "container-reference"):
                if spec_name == "current" and crop_source != "host":
                    continue
                tag = "" if crop_source == "host" else "-container_reference_crop"
                host_args = argparse.Namespace(**base, spec=spec_name, crop=None, inverse=None, normalize=None,
                                               score_rule=None, refinement=None, flip_test=None, low_score_rule=None,
                                               shift_heatmap=None, label=f"smoke-{spec_name}{tag}",
                                               provider=args.provider, save_arrays="standard", crop_source=crop_source,
                                               coco_results=spec_name == "proposed" and crop_source == "host",
                                               export_error=spec_name == "proposed")
                entry[f"host_{spec_name}{tag.replace('-', '_')}"] = command_host(host_args)["summary"]
        dump = read_json(folder / "upstream" / "dump.json")
        entry["upstream"] = {"environment": dump["environment"], "seconds": dump["seconds"],
                             "self_checks": dump["self_checks"], "dataset_meta_check":
                             dump["dataset_meta"].get("config_test_metainfo")}
        entry["export_error"] = {key: entry["export_error"][key] for key in ("E", "largest_by_output", "argmax",
                                                                               "session", "onnx")}
        results["families"][family] = entry
        write_json(work / "smoke" / "summary.json", results)
    log("smoke: done")
    return results


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def add_folders(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--interim", default=None, help=f"interim export folder (or {ENV_INTERIM})")
    parser.add_argument("--weights", default=None, help=f"weights folder with mmpose/ and vitpose/ (or {ENV_WEIGHTS})")
    parser.add_argument("--gpu-lock", default=None, help=f"GPU lock folder (or {ENV_GPU_LOCK})")


def add_spec(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spec", choices=("proposed", "current"), default="proposed")
    parser.add_argument("--crop", choices=common.CROP_MODES)
    parser.add_argument("--inverse", choices=common.INVERSE_MODES)
    parser.add_argument("--normalize", choices=common.NORMALIZE_MODES)
    parser.add_argument("--score-rule", dest="score_rule", choices=common.SCORE_RULES)
    parser.add_argument("--refinement", choices=common.REFINEMENTS)
    parser.add_argument("--flip-test", dest="flip_test", choices=("on", "off"))
    parser.add_argument("--low-score-rule", dest="low_score_rule", choices=("on", "off"))
    parser.add_argument("--shift-heatmap", dest="shift_heatmap", choices=("on", "off"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    dump = sub.add_parser("dump", help="run the upstream worker for one family and size")
    dump.add_argument("--family", required=True, choices=sorted(FAMILIES))
    dump.add_argument("--size", required=True)
    dump.add_argument("--work", default=None, help=f"work folder outside the repository (or {ENV_WORK})")
    add_folders(dump)
    dump.add_argument("--set", default="cpu", help="cpu (the recorded set) or the path of another box-set file")
    dump.add_argument("--limit", type=int, default=None)
    dump.add_argument("--persons", type=lambda text: [item for item in text.split(",") if item], default=None)
    dump.add_argument("--classes", type=lambda text: [item for item in text.split(",") if item], default=None)
    dump.add_argument("--no-synthetic", action="store_true")
    dump.add_argument("--box-rule", choices=common.BOX_RULES, default="f32_xyxy")
    dump.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    dump.add_argument("--modes", type=lambda text: [item for item in text.split(",") if item],
                      default=["flip", "noflip"])
    dump.add_argument("--save", choices=common.SAVE_LEVELS, default="all")
    dump.add_argument("--no-decode-check", action="store_true")
    dump.add_argument("--sweep", action="store_true", help="also run the normalization sweep image")
    dump.add_argument("--label", default=None)
    dump.add_argument("--coco-root", type=Path, default=COCO_ROOT_DEFAULT)

    export = sub.add_parser("export-error", help="parity step 3 on a dump")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    add_folders(export)

    host = sub.add_parser("host", help="the host sidecar path on a dump")
    host.add_argument("--run", type=Path, required=True)
    host.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    host.add_argument("--label", default=None)
    host.add_argument("--save-arrays", choices=("standard", "all"), default="standard")
    host.add_argument("--export-error", action="store_true",
                      help="also measure the export error with the same ONNX Runtime session (per-crop E)")
    host.add_argument("--coco-results", action="store_true",
                      help="also write COCO keypoint results (body points) of the host and the upstream path")
    host.add_argument("--crop-source", choices=("host", "upstream", "container-reference"), default="host",
                      help="host: the host warp; upstream: the upstream crop pixels; container-reference: the "
                           "reference crop with the OpenCV of the container")
    add_spec(host)
    add_folders(host)

    checks = sub.add_parser("checks", help="checks without ONNX on a dump")
    checks.add_argument("--run", type=Path, required=True)
    add_spec(checks)
    add_folders(checks)

    branches = sub.add_parser("branches", help="decode branch census of a dump")
    branches.add_argument("--run", type=Path, required=True)
    branches.add_argument("--mode", choices=("flip", "noflip"), default="flip")
    branches.add_argument("--outputs", choices=("decode", "raw"), default="decode")

    smoke = sub.add_parser("smoke", help="smoke test of each piece on a few persons")
    smoke.add_argument("--work", default=None)
    smoke.add_argument("--persons", type=int, default=5)
    smoke.add_argument("--families", type=lambda text: [item for item in text.split(",") if item], default=None)
    smoke.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    smoke.add_argument("--coco-root", type=Path, default=COCO_ROOT_DEFAULT)
    add_folders(smoke)

    args = parser.parse_args()
    if getattr(args, "coco_root", None) is not None:
        args.coco_root = Path(args.coco_root).resolve()
    if args.command == "dump":
        command_dump(args)
    elif args.command == "export-error":
        command_export_error(args)
    elif args.command == "host":
        command_host(args)
    elif args.command == "checks":
        command_checks(args)
    elif args.command == "branches":
        command_branches(args)
    elif args.command == "smoke":
        command_smoke(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
