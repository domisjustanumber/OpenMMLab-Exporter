"""Parity of the change proposal affine-crop-arithmetic (part 5): gates, upstream dumps, host runs, results.

This file uses ASD-STE100 Simplified Technical English.

Purpose. This script does the parity steps 2 to 5 of the skellytracker exporter guide
(``specs/exporter-guide/sidecars/workflow/parity.md``) for the change proposal
``plans/sidecar-proposal-affine-crop-arithmetic.md`` (part 5). The sidecar path uses the reference file
of part 3, ``plans/sidecar-reference-pre_resize_affine_person_crop.py``, in place of the missing spec
feature. The script compares the sidecar path with the upstream libraries on real COCO val2017 images
for the four families of part 5:

- ``rtmpose-halpe26`` and ``dwpose-wholebody133-ubody``: mmpose 1.3.2 in the exporter image
  (``crop_policy.arithmetic: direct``);
- ``vitpose-coco25`` and ``vitposepp-wholebody133``: ViTAE ``c050ed2`` (mmpose 0.24.0) in
  ``vitae-keycheck:scratch`` (``crop_policy.arithmetic: pixel_std_200``).

The script is a thin layer on the pose parity harness: ``pose_parity_common.py`` (library),
``pose_parity.py`` (the ``dump`` command) and the two container workers. The harness gives the person-box
set (``pose_parity_boxes.json``, 318 boxes), the upstream dumps, the sidecar path on the host
(``run_sidecar``), the export error and the Inverse check. This script adds the gates of part 5, the
export error in keypoint units, the variants of the sidecar path and the gate verdicts.

Gates. The gates were set before the run. The subcommand ``gates`` writes them to ``gates.json`` in the
output folder one time. When the file exists, the subcommand checks that its gates are the gates of this
script, and stops on a difference. The gates are:

- ``G-geom``: the centre, the crop size and ``M`` of the host equal the upstream values exactly.
- ``G4-crop`` and ``G4-tensor``: step 4. The maximum absolute difference of the crop (uint8) and of the
  tensor (float32) is 0 for each person box.
- ``G-inv-direct``: the Inverse without ONNX for ``direct``: 0 float32 values differ from mmpose.
- ``G-inv-pixel_std_200``: the Inverse without ONNX for ``pixel_std_200``: at most 3 ulp of float32 at
  ``m = |x_cell * w / W| + |c_x| + w / 2`` against ViTAE ``transform_preds``.
- ``G3``: step 3, the export error. It is measured. It has no gate.
- ``G5-kpt``, ``G5-score`` and ``G5-rows``: step 5. For each keypoint, ``D = |K_host - K_up|`` is not
  above ``E_px = |K_exp - K_up|``. ``K_exp`` is the upstream input tensor through the same ONNX Runtime
  session, with the same flip test, decode and Inverse as the sidecar path, and the upstream crop
  geometry. The same rule applies to the scores. The row count of each image is equal.

The sidecar path of the gated comparisons (decided before the run, ``gates.json``, ``sidecar_path``):

- the crop geometry and the warp of the reference file (``direct`` for mmpose 1.x, ``pixel_std_200`` for
  ViTAE), expand ratio 1.25, linear interpolation, pad value 0, the box rule ``f32_xyxy``;
- mmpose families: the crop pixels are the reference crop that the worker makes with the reference file
  and the OpenCV of the exporter image (4.5.4). The host has OpenCV 5.0.0. Two OpenCV versions are a cause
  outside both (``parity.md:30-32``), so the gate removes it. The host warp is a variant for information;
- ViTAE families: the host warp (OpenCV 5.0.0 on both sides). The normalization is the ViTAE order
  ``(p / 255 - m) / s`` in float32, which conforms to the proposal ``normalize-arithmetic``. The exporter
  host form (``host_f32``) is a variant for information: its cause is the normalize section;
- the flip test, the decode and the score of the reference files of the proposals
  ``pose-decode-flip-test``, ``simcc-score-rule`` and ``heatmap-decode-refinement``;
- the Inverse: the reference ``unproject`` (closed form) with the host forward values.

Variants for information (no gate): the current text of the section (``current_f64`` crop and the
inverse of ``M``), the host warp (mmpose), ``host_f32`` and the container reference crop (ViTAE), and an
extra dump of ``vitpose-coco25`` with the box rule ``f64_xyxy`` (the float64 box of ``pixel_std_200``).
The RTMW run (``rtmw-wholebody133`` m, old-id export) is information too. Other information (no gate):
the step-3 path a second time in the same session (``K_rep``; the floor of G5 when the session does not
give the same output for the same input), the cause of a host-warp difference (``warp_cause``), the
branches of the crop section (``branch_census``), the decode alone (harness ``decode_only_check``) and
the determinism of the session.

Rules (``AGENTS.md``). The host has no torch. Each ONNX Runtime session comes from
``onnx_runtime.session.create_session`` (``ort.preload_dlls()`` first, D13), with TF32 on (D14). The
script never sets ``CUDA_DEVICE_ORDER``. Before a CUDA session it takes the GPU lock (an atomic
``mkdir``, retried every 20 s, removed at the end, also on failure). The containers run with
``--pull never --network none`` and the repository read-only. The results hold no host path, no host
name and no user name: paths are relative to the output folder, or container paths.

Folders (options or environment variables; the script holds no host path):
``--out`` (the output folder, outside the repository), ``--interim`` or ``POSE_PARITY_INTERIM``,
``--weights`` or ``POSE_PARITY_WEIGHTS`` and ``--gpu-lock`` or ``POSE_PARITY_GPU_LOCK``. The harness work
folder is ``<out>/work``.

Subcommands (run from the repository root with ``uv run python``):

- ``gates``: write ``gates.json``, or check it.
- ``dump``: run the upstream dumps of the planned runs (the harness command ``dump``; CPU containers).
- ``host``: for each dump, one CUDA session for step 3 and step 5, and the checks without ONNX.
  Writes ``host/<run>.json`` and ``host/<run>.npz``.
- ``analyze``: apply the gates and write ``results.json`` with the input hashes.
- ``all``: ``gates``, ``dump``, ``host`` and ``analyze``.

usage::

    uv run python notes/decisions/scripts/affine_crop_arithmetic_parity.py all --out <folder>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity as cli  # noqa: E402
import pose_parity_common as c  # noqa: E402

SLUG = "affine-crop-arithmetic"
PROPOSAL = "plans/sidecar-proposal-affine-crop-arithmetic.md"
REFERENCE = "plans/sidecar-reference-pre_resize_affine_person_crop.py"
GATES_FORMAT = "aca-parity-gates-1"
RESULTS_FORMAT = "aca-parity-results-1"
HOST_FORMAT = "aca-parity-host-1"
CONFIDENT = 0.2
"""Upstream score above which a keypoint counts as confident (information only, as in the harness)."""
ULP_LIMIT = 3.0
"""G-inv-pixel_std_200: the limit in ulp of float32 at m (part 5)."""


# ---------------------------------------------------------------------------
# Gates (set before the run; gates.json holds the same values)
# ---------------------------------------------------------------------------

GATES = [
    {
        "id": "G-geom",
        "quantity": "crop geometry of each person box: the centre (2 values), crop_w and crop_h (float32), and M",
        "rule": "the host values of the reference file (crop_geometry) equal the upstream values exactly: centre, "
                "crop_w and crop_h bit-equal as float32, and max abs(M_host - M_upstream) = 0",
        "source": "part 5 gives no gate for this quantity, so it is stated here (parity.md step 1). Source: part 2.3, "
                  "heading Arithmetic: 'A host must give the same float32 values for the centre, the crop size and "
                  "the six warp points', and M = cv2.getAffineTransform of these points",
        "upstream_values": "mmpose 1.x: metainfo input_center and input_scale, and the M of get_warp_matrix. ViTAE: "
                           "img_metas center and scale (crop size = float32(scale) * float32(200)), and the M of "
                           "get_affine_transform",
    },
    {
        "id": "G4-crop",
        "quantity": "the warped uint8 crop of each person box (HWC, channel order of the upstream compared as BGR)",
        "rule": "max abs(crop_sidecar - crop_upstream) = 0 for each person box",
        "source": "part 5, row 'Gates': step 4 (exporter-guide/sidecars/workflow/parity.md:28-32; user rule T2)",
    },
    {
        "id": "G4-tensor",
        "quantity": "the normalized float32 model input of each person box (CHW, RGB)",
        "rule": "max abs(tensor_sidecar - tensor_upstream) = 0 for each person box",
        "source": "part 5, row 'Gates': step 4 (parity.md:28-32; user rule T2)",
    },
    {
        "id": "G-inv-direct",
        "quantity": "the Inverse alone, without ONNX, for crop_policy.arithmetic direct (mmpose 1.x families)",
        "rule": "for each person and each mode: the reference unproject of the upstream decoded keypoints "
                "(model-input pixels) with the upstream metainfo (input_center, input_scale, input_size), stored as "
                "float32, equals the upstream final keypoints: 0 float32 values differ",
        "source": "part 5, row 'Gates': exact check without ONNX for direct (mmpose topdown.py:154-156)",
    },
    {
        "id": "G-inv-pixel_std_200",
        "quantity": "the Inverse alone, without ONNX, for crop_policy.arithmetic pixel_std_200 (ViTAE families)",
        "rule": "for each person, each keypoint, each axis and each mode: abs(unproject(T_w / W * x_cell) - "
                "transform_preds(x_cell)) <= 3 ulp of float32 at m = abs(x_cell * w / W) + abs(c_x) + w / 2 (the "
                "y axis with y_cell, h, H and c_y). x_cell are the upstream heatmap cells after the default "
                "refinement (the input of transform_preds)",
        "source": "part 5, row 'Gates': ViTAE transform_preds against unproject on 4 x the cells, at most 3 ulp at m",
    },
    {
        "id": "G3",
        "quantity": "export error: the ONNX file on the upstream input tensor (pass 1, and pass 2 on the "
                    "width-reversed tensor in the mode flip) against the upstream outputs of the same pass",
        "rule": "measured, no gate. E of a crop = max abs difference over its outputs and passes (SimCC x and y, or "
                "the heatmap). Report max and p99 over crops and the argmax agreement. E_px (keypoint units): "
                "K_exp - K_upstream in source pixels, where K_exp is the upstream input tensor through the same "
                "ONNX Runtime session, then the same flip test, decode and Inverse as the sidecar path, with the "
                "upstream crop geometry",
        "source": "part 5, row 'Export error' (metric and value); parity.md:26-27",
    },
    {
        "id": "G5-kpt",
        "quantity": "the final keypoints in source-image pixels of each person box (sidecar path K_host, upstream "
                    "K_up)",
        "rule": "for every keypoint p of every person box and each mode: D(p) = |K_host(p) - K_up(p)| <= "
                "E_px(p) = |K_exp(p) - K_up(p)| (Euclidean distance; K_exp of G3, from the same ONNX Runtime "
                "session). The error above the export error, max(0, D - E_px), must be 0",
        "source": "part 5, row 'Gates': step 5, 'the difference must not be above the export error of step 3' "
                  "(parity.md:33-42). Part 5 gives the export error in step-3 units; the keypoint units of E_px "
                  "are stated here (parity.md step 1)",
    },
    {
        "id": "G5-score",
        "quantity": "the keypoint scores of each person box",
        "rule": "for every keypoint and each mode: |s_host - s_up| <= |s_exp - s_up| (s_exp of the K_exp path)",
        "source": "part 5, row 'Gates': step 5 (parity.md:37-38: the keypoints and the keypoint scores)",
    },
    {
        "id": "G5-rows",
        "quantity": "row count of each image",
        "rule": "the sidecar path and the upstream give the same number of rows for each image (one pose for each "
                "box)",
        "source": "part 5, row 'Row count for each image'; parity.md:34",
    },
]

SIDECAR_PATH = {
    "crop_geometry_and_warp": "the reference file plans/sidecar-reference-pre_resize_affine_person_crop.py: "
                              "crop_geometry and warp_image (linear, constant border, pad_value 0, expand_ratio 1.25, "
                              "maintain_aspect_ratio true); arithmetic direct for the mmpose 1.x families and "
                              "pixel_std_200 for the ViTAE families",
    "box_rule": "f32_xyxy: the GT box (x, y, x + w, y + h) as float32 xyxy for mmpose and the host; ViTAE gets "
                "[x1, y1, x2 - x1, y2 - y1] in float64 from the same float32 values (part 5, row 'Test images')",
    "crop_pixels_of_the_gate": {
        "mmpose1": "the reference crop that the worker makes with the reference file and the OpenCV of the exporter "
                   "image (4.5.4). Reason: the host OpenCV is 5.0.0; two OpenCV versions are a cause outside both "
                   "(parity.md:30-32), which the gate removes. The run also gives the host-warp maximum and its "
                   "cause (information)",
        "vitae": "the host warp (OpenCV 5.0.0 on the host and in vitae-keycheck:scratch). The container reference "
                 "crop is information",
    },
    "normalize_of_the_gate": {
        "mmpose1": "host_f32: onnx_runtime.preprocess.make_normalizer('imagenet_rgb') (the mmengine float32 form)",
        "vitae": "vitae_order_f32: (p / 255 - m) / s in float32 (the ViTAE order). It conforms to the accuracy rule "
                 "of the proposal normalize-arithmetic. The normalize section is not under test here. host_f32 on "
                 "the ViTAE families is information: its tensor difference has its cause in the normalize section",
    },
    "flip_test": "mode flip: the reference post.pose.flip_test (plans/sidecar-reference-post_pose_flip_test.py) with "
                 "the name pairs of the upstream metainfo; shift_heatmap true for the ViTAE families (config). Mode "
                 "noflip: one pass",
    "decode": "SimCC: plans/sidecar-reference-post_pose_decode_simcc.py simcc_decode(legacy=False). Heatmap: "
              "plans/sidecar-reference-post_pose_decode_heatmap.py heatmap_decode(refinement='quarter_offset')",
    "inverse": "the reference unproject (closed form) with the host forward values (centre, crop_w, crop_h)",
    "onnx": "the interim fp32 b1 exports of 2026-10-25, ONNX Runtime CUDA EP through "
            "onnx_runtime.session.create_session (preload_dlls first, D13), TF32 on (D14); one session for each run "
            "serves step 3 and step 5",
}

RUNS = {
    "gated": [
        {"family": "rtmpose-halpe26", "size": "m-256", "target_hw": [256, 192]},
        {"family": "rtmpose-halpe26", "size": "m-384", "target_hw": [384, 288]},
        {"family": "dwpose-wholebody133-ubody", "size": "m", "target_hw": [256, 192]},
        {"family": "dwpose-wholebody133-ubody", "size": "l-384", "target_hw": [384, 288]},
        {"family": "vitpose-coco25", "size": "s", "target_hw": [256, 192]},
        {"family": "vitposepp-wholebody133", "size": "s", "target_hw": [256, 192]},
    ],
    "modes": ["flip", "noflip"],
    "image_set": "notes/decisions/scripts/pose_parity_boxes.json (CPU set, 318 person boxes: 300 GT persons in 278 "
                 "COCO val2017 images and 18 synthetic boxes on images 311394 and 67315)",
    "information_only": [
        "vitpose-coco25 s with the box rule f64_xyxy (the float64 box of pixel_std_200), mode noflip: G-geom, G4 and "
        "G-inv as information",
        "the current text (crop current_f64, Inverse inverse_m) with the other sections as proposed: crops, M and "
        "keypoints as information",
        "the host warp on the mmpose families and host_f32 on the ViTAE families (above)",
    ],
}

RESULT_RULE = ("pass when every gate passes on every gated run and mode (G3 has no gate). fail when a gate fails "
               "on a gated run; then the cause is found and written. A gate is not loosened.")


@dataclass(frozen=True)
class PlannedRun:
    """One upstream dump and its host run."""

    family: str
    size: str
    box_rule: str
    modes: tuple[str, ...]
    label: str
    gated: bool

    @property
    def key(self) -> str:
        return f"{self.family}-{self.size}-{self.label}"


PLANNED = (
    PlannedRun("rtmpose-halpe26", "m-256", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("dwpose-wholebody133-ubody", "m", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("vitpose-coco25", "s", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("vitposepp-wholebody133", "s", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("rtmpose-halpe26", "m-384", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("dwpose-wholebody133-ubody", "l-384", "f32_xyxy", ("flip", "noflip"), "aca-f32", True),
    PlannedRun("vitpose-coco25", "s", "f64_xyxy", ("noflip",), "aca-f64", False),
    PlannedRun("rtmw-wholebody133", "m", "f32_xyxy", ("flip", "noflip"), "aca-f32", False),
)
"""The runs of the script. The gated runs are the runs of ``RUNS["gated"]`` (gates.json). The RTMW run was
added after the gates were set. It is information only: part 5 does not name the RTMW family, but part 7
names it as a ``direct`` family (the old-id RTMW export of 2026-10-21 and the checkpoint of the image)."""


@dataclass(frozen=True)
class Variant:
    """One sidecar path of a host run."""

    name: str
    crop: str
    inverse: str
    normalize: str
    crop_source: str
    """``host`` (the host warp) or ``container-reference`` (the reference crop of the worker)."""
    gated: bool
    note: str


def variants_for(family: c.FamilyInfo, gated_run: bool) -> list[Variant]:
    """The sidecar paths of one family. The first variant is the gated path."""
    proposed = family.proposed_crop
    if family.upstream == "mmpose1":
        variants = [
            Variant("gated", proposed, "closed_form", "host_f32", "container-reference", gated_run,
                    "reference crop with the OpenCV of the exporter image (cause removed), host_f32"),
            Variant("host_warp", proposed, "closed_form", "host_f32", "host", False,
                    "host warp with OpenCV 5.0.0 (cause: two OpenCV versions)"),
            Variant("current_text", "current_f64", "inverse_m", "host_f32", "host", False,
                    "current text of the section: exact-math crop in float64 and the inverse of M"),
        ]
    else:
        variants = [
            Variant("gated", proposed, "closed_form", "vitae_order_f32", "host", gated_run,
                    "host warp (OpenCV 5.0.0 on both sides), the ViTAE normalize order"),
            Variant("host_f32", proposed, "closed_form", "host_f32", "host", False,
                    "host warp, the exporter host normalize (cause of a tensor difference: the normalize section)"),
            Variant("container_reference", proposed, "closed_form", "vitae_order_f32", "container-reference", False,
                    "reference crop with the OpenCV of the ViTAE image"),
            Variant("current_text", "current_f64", "inverse_m", "vitae_order_f32", "host", False,
                    "current text of the section: exact-math crop in float64 and the inverse of M"),
        ]
    return variants


def spec_for(family: c.FamilyInfo, variant: Variant, mode: str) -> c.SidecarSpec:
    spec = replace(c.proposed_spec(family), crop=variant.crop, inverse=variant.inverse, normalize=variant.normalize,
                   flip_test=mode == "flip")
    spec.check()
    return spec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def outputs_sha(outputs: Any) -> str:
    """SHA-256 of a tuple of output arrays (dtype, shape and bytes of each)."""
    digest = hashlib.sha256()
    for item in outputs:
        array = np.ascontiguousarray(np.asarray(item))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def stats(values: Any) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        return {"count": 0}
    return {"count": int(data.size), "max": float(data.max()), "p99": float(np.percentile(data, 99)),
            "mean": float(data.mean()), "nonzero": int(np.count_nonzero(data))}


def relative(path: Path, base: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def folders(args: argparse.Namespace) -> dict[str, Path | None]:
    out = Path(args.out).resolve()
    c.check_outside_repo(out, "--out")
    return {
        "out": out,
        "work": out / "work",
        "interim": c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False),
        "weights": c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False),
        "lock": c.folder_from(args.gpu_lock, c.ENV_GPU_LOCK, "--gpu-lock", required=False),
        "coco": Path(args.coco_root).resolve(),
    }


def run_dir(work: Path, planned: PlannedRun) -> Path:
    return Path(work) / "runs" / planned.key


def dump_complete(folder: Path) -> bool:
    return (folder / "upstream" / "dump.json").is_file() and (folder / "run.json").is_file()


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------


def gates_payload() -> dict[str, Any]:
    return {"gates": GATES, "sidecar_path": SIDECAR_PATH, "runs": RUNS, "result_rule": RESULT_RULE}


def command_gates(args: argparse.Namespace) -> dict[str, Any]:
    """Write gates.json one time, or check that the file has the gates of this script."""
    out = folders(args)["out"]
    path = out / "gates.json"
    expected = gates_payload()
    if path.is_file():
        recorded = c.read_json(path)
        for key, value in expected.items():
            if recorded.get(key) != value:
                raise SystemExit(f"gates.json differs from this script in '{key}': the gates are set before the run")
        c.log(f"gates.json checked: written {recorded['created_utc']}, sha256 {c.sha256_file(path)}")
        return recorded
    payload = {
        "format": GATES_FORMAT,
        "created_utc": utc_now(),
        "note": "Set before the run (exporter-guide/sidecars/workflow/parity.md step 1).",
        "proposal": {"path": PROPOSAL, "sha256": c.sha256_file(c.REPO / PROPOSAL)},
        "reference": {"path": REFERENCE, "sha256": c.sha256_file(c.REPO / REFERENCE)},
        **expected,
    }
    out.mkdir(parents=True, exist_ok=True)
    c.write_json(path, payload)
    c.log(f"gates.json written: sha256 {c.sha256_file(path)}")
    return payload


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


def command_dump(args: argparse.Namespace) -> None:
    """Run the harness command ``dump`` for each planned run (CPU containers). Skip a complete dump."""
    paths = folders(args)
    for planned in PLANNED:
        folder = run_dir(paths["work"], planned)
        if dump_complete(folder):
            c.log(f"dump {planned.key}: complete, skipped")
            continue
        dump_args = argparse.Namespace(
            work=str(paths["work"]), interim=args.interim, weights=args.weights, gpu_lock=args.gpu_lock,
            family=planned.family, size=planned.size, set="cpu", limit=None, persons=None, classes=None,
            no_synthetic=False, box_rule=planned.box_rule, device="cpu", modes=list(planned.modes), save="standard",
            no_decode_check=False, sweep=False, label=planned.label, coco_root=paths["coco"])
        cli.command_dump(dump_args)


# ---------------------------------------------------------------------------
# host
# ---------------------------------------------------------------------------


def decode_tensor(tensor: np.ndarray, target_hw: tuple[int, int], spec: c.SidecarSpec, family: c.FamilyInfo,
                  refs: dict[str, c.Reference], runner: c.OnnxRunner,
                  perm: list[int]) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, ...]]]:
    """The sidecar path after the normalization, from a given tensor: ONNX, flip test and decode.

    The same steps as ``pose_parity_common.run_sidecar`` after ``normalize_crop``. Returns the keypoints in
    model-input pixels (K, 2), the scores (K,) and the raw outputs of each pass (with the batch axis).
    """
    batch = np.ascontiguousarray(tensor, dtype=np.float32)[None]
    flip = refs["flip"].module
    recorded: list[tuple[np.ndarray, ...]] = []

    def run(x: np.ndarray) -> Any:
        outputs = runner.run_outputs(x, family.decode)
        recorded.append(outputs)
        return outputs if family.decode == "simcc" else outputs[0]

    shift = bool(spec.shift_heatmap) if family.decode == "heatmap" else False
    if spec.flip_test:
        decoded = flip.flip_test(run, batch, family.decode, list(perm), shift)
        if family.decode == "heatmap":
            decoded = (decoded,)
    else:
        run(batch)
        decoded = recorded[0]
    if family.decode == "simcc":
        keypoints, score = c.decode_simcc(decoded[0], decoded[1], target_hw, spec, refs)
    else:
        keypoints, score = c.decode_heatmap(decoded[0], target_hw, spec, refs)
    return np.asarray(keypoints)[0], np.asarray(score)[0], recorded


def upstream_keypoints(dump: c.Dump, mode: str) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(dump.array(f"{mode}.kpt_src"), dtype=np.float64),
            np.asarray(dump.array(f"{mode}.score"), dtype=np.float64))


def export_path(dump: c.Dump, runner: c.OnnxRunner, family: c.FamilyInfo, refs: dict[str, c.Reference],
                perm: list[int], target_hw: tuple[int, int], mode: str) -> dict[str, Any]:
    """K_exp: the upstream input tensor through the session, the flip test, the decode and the Inverse.

    The Inverse uses the upstream crop geometry (the upstream metainfo). The function also gives the
    export error E of each crop from the same outputs (pass 1, and pass 2 in the mode flip).
    """
    spec = replace(c.proposed_spec(family), flip_test=mode == "flip")
    inputs = dump.array("input")
    count = len(dump.persons)
    names = ("x", "y") if family.decode == "simcc" else ("heatmap",)
    kpt_src = np.zeros((count, family.keypoints, 2), dtype=np.float64)
    score = np.zeros((count, family.keypoints), dtype=np.float64)
    errors = np.zeros(count, dtype=np.float64)
    pass1_sha = []
    rows = {"rows": 0, "rows_equal": 0}
    for index in range(count):
        tensor = np.asarray(inputs[index])
        keypoints, scores, recorded = decode_tensor(tensor, target_hw, spec, family, refs, runner, perm)
        kpt_src[index] = c.unproject_points(keypoints, dump.geometry(index), target_hw, "closed_form", refs)
        score[index] = scores
        passes = [("raw", recorded[0])]
        if mode == "flip":
            passes.append(("raw_flip", recorded[1]))
        crop_e = 0.0
        for which, onnx_outputs in passes:
            upstream = dump.outputs(mode, index, which)
            for name, reference, candidate in zip(names, upstream, onnx_outputs):
                difference = np.abs(np.asarray(reference, np.float64) - np.asarray(candidate[0], np.float64))
                crop_e = max(crop_e, float(difference.max()))
                agreement = c.argmax_agreement(reference, candidate[0], family.decode)
                rows["rows"] += agreement["rows"]
                rows["rows_equal"] += agreement["rows_equal"]
        errors[index] = crop_e
        pass1_sha.append(outputs_sha(tuple(np.asarray(item)[0] for item in recorded[0])))
    return {"kpt_src": kpt_src, "score": score, "E": errors, "argmax": rows, "pass1_sha": pass1_sha}


def repeat_record(dump: c.Dump, mode: str, exp: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any]:
    """The step-3 path run two times in the same session (K_exp and K_rep): the floor of G5 for the session.

    K_rep has no sidecar-path error by construction (the same tensor, the same steps). When the session gives
    the same output for the same input, K_rep equals K_exp. The record gives the same counts as G5 for
    K_rep in place of K_host.
    """
    k_up, s_up = upstream_keypoints(dump, mode)
    export_px = c.point_distances(k_up, exp["kpt_src"])
    repeat_px = c.point_distances(k_up, rep["kpt_src"])
    excess = np.maximum(0.0, repeat_px - export_px)
    return {
        "pass1_outputs_equal": sum(1 for a, b in zip(exp["pass1_sha"], rep["pass1_sha"]) if a == b),
        "persons": len(exp["pass1_sha"]),
        "E_equal": int(np.count_nonzero(exp["E"] == rep["E"])),
        "E_repeat_minus_E_max_abs": float(np.max(np.abs(exp["E"] - rep["E"]))),
        "rep_vs_exp_px": stats(c.point_distances(exp["kpt_src"], rep["kpt_src"])),
        "points": int(repeat_px.size),
        "points_rep_above_E_px": int(np.count_nonzero(repeat_px > export_px)),
        "points_rep_above_E_px_confident": int(np.count_nonzero((repeat_px > export_px) & (s_up > CONFIDENT))),
        "excess_px": stats(excess),
        "excess_px_confident": stats(excess[s_up > CONFIDENT]),
        "points_score_rep_above_exp": int(np.count_nonzero(np.abs(rep["score"] - s_up) > np.abs(exp["score"] - s_up))),
    }


def geometry_record(result_geometry: c.Geometry, upstream: dict[str, Any]) -> dict[str, Any]:
    host_center = [float(value) for value in result_geometry.center]
    return {
        "center_equal": host_center == [float(value) for value in upstream["center"]],
        "crop_w_equal": float(result_geometry.crop_w) == float(upstream["crop_w"]),
        "crop_h_equal": float(result_geometry.crop_h) == float(upstream["crop_h"]),
        "matrix_max_abs": float(np.max(np.abs(np.asarray(result_geometry.matrix, np.float64)
                                              - np.asarray(upstream["matrix"], np.float64)))),
    }


def run_variant(dump: c.Dump, cache: c.ImageCache, runner: c.OnnxRunner, family: c.FamilyInfo,
                refs: dict[str, c.Reference], perm: list[int], target_hw: tuple[int, int], variant: Variant,
                mode: str, exp: dict[str, Any]) -> dict[str, Any]:
    """One sidecar path on every person box of the dump, in one mode."""
    spec = spec_for(family, variant, mode)
    proposed_host = spec_for(family, replace(variant, crop=family.proposed_crop, inverse="closed_form",
                                             crop_source="host"), mode)
    count = len(dump.persons)
    kpt_src = np.zeros((count, family.keypoints, 2), dtype=np.float64)
    score = np.zeros((count, family.keypoints), dtype=np.float64)
    persons = []
    inputs = dump.array("input")
    for index, job_person in enumerate(dump.job["persons"]):
        image = cache.load(job_person["image_id"])
        override = None
        if variant.crop_source == "container-reference":
            override = dump.crop_bgr(index, "crop_reference")
        result = c.run_sidecar(image, job_person["host_xyxy"], target_hw, spec, family, refs, runner, perm,
                               crop_override=override)
        kpt_src[index] = result["kpt_src"]
        score[index] = result["score"]
        record: dict[str, Any] = {"person_id": job_person["person_id"], "image_id": int(job_person["image_id"])}
        record["geometry"] = geometry_record(result["geometry"], dump.geometry(index))
        record["crop"] = c.compare_crops(dump.crop_bgr(index), result["crop"])
        record["tensor"] = c.compare_arrays(np.asarray(inputs[index]), result["tensor"])
        record["tensor"] = {key: record["tensor"][key] for key in ("max_abs", "elements_differ", "equal")}
        record["pass1_equal_exp_pass1"] = outputs_sha(result["raw"]) == exp["pass1_sha"][index]
        if variant.name == "current_text":
            proposed_geometry = c.crop_geometry(job_person["host_xyxy"], target_hw, proposed_host, refs)
            proposed_crop = c.warp_crop(image, proposed_geometry, target_hw, proposed_host, refs)
            record["crop_vs_proposed_host_crop"] = c.compare_crops(proposed_crop, result["crop"])
            record["matrix_vs_proposed_max_abs"] = float(np.max(np.abs(result["geometry"].matrix
                                                                       - proposed_geometry.matrix)))
        persons.append(record)
    return {"kpt_src": kpt_src, "score": score, "persons": persons, "spec": asdict(spec)}


def compare_keypoints(dump: c.Dump, family: c.FamilyInfo, mode: str, host: dict[str, Any],
                      exp: dict[str, Any]) -> dict[str, Any]:
    """D, E_px, the error above the export error, the scores and the OKS of one variant and mode."""
    k_up, s_up = upstream_keypoints(dump, mode)
    distance = c.point_distances(k_up, host["kpt_src"])
    export_px = c.point_distances(k_up, exp["kpt_src"])
    to_exp = c.point_distances(exp["kpt_src"], host["kpt_src"])
    excess = np.maximum(0.0, distance - export_px)
    score_host = np.abs(host["score"] - s_up)
    score_exp = np.abs(exp["score"] - s_up)
    score_excess = np.maximum(0.0, score_host - score_exp)
    confident = s_up > CONFIDENT
    synthetic = np.asarray([bool(person["synthetic"]) for person in dump.job["persons"]])
    names = dump.keypoint_names()
    sigmas = dump.sigmas()
    mask_all = c.sigma_mask(family, names)
    mask_body = c.body_mask(family, names)
    oks = {"host_all": [], "host_body": [], "exp_all": [], "exp_body": []}
    if sigmas is not None:
        for index, job_person in enumerate(dump.job["persons"]):
            area = float(job_person.get("area") or 0.0)
            if job_person["synthetic"] or area <= 0:
                continue
            oks["host_all"].append(c.oks(k_up[index], host["kpt_src"][index], area, sigmas, mask_all))
            oks["host_body"].append(c.oks(k_up[index], host["kpt_src"][index], area, sigmas, mask_body))
            oks["exp_all"].append(c.oks(k_up[index], exp["kpt_src"][index], area, sigmas, mask_all))
            oks["exp_body"].append(c.oks(k_up[index], exp["kpt_src"][index], area, sigmas, mask_body))
    oks_summary = {name: ({"count": len(values), "min": float(np.min(values)), "mean": float(np.mean(values))}
                          if values else {"count": 0}) for name, values in oks.items()}
    worst = np.argsort(-excess.max(axis=1))[:10]
    return {
        "D_px": stats(distance),
        "D_px_confident": stats(distance[confident]),
        "D_px_gt_only": stats(distance[~synthetic]),
        "E_px": stats(export_px),
        "E_px_confident": stats(export_px[confident]),
        "host_vs_exp_px": stats(to_exp),
        "excess_px": stats(excess),
        "points": int(distance.size),
        "points_D_above_E_px": int(np.count_nonzero(distance > export_px)),
        "points_D_above_E_px_confident": int(np.count_nonzero((distance > export_px) & confident)),
        "excess_px_confident": stats(excess[confident]),
        "upstream_score_at_points_D_above_E_px": stats(s_up[distance > export_px]),
        "score_host_abs": stats(score_host),
        "score_exp_abs": stats(score_exp),
        "score_excess": stats(score_excess),
        "points_score_above_exp": int(np.count_nonzero(score_host > score_exp)),
        "oks_gt": oks_summary,
        "worst_persons_by_excess": [
            {"person_id": dump.job["persons"][int(index)]["person_id"],
             "image_id": int(dump.job["persons"][int(index)]["image_id"]),
             "excess_px_max": float(excess[int(index)].max()), "D_px_max": float(distance[int(index)].max()),
             "E_px_max": float(export_px[int(index)].max())} for index in worst if excess[int(index)].max() > 0],
        "arrays": {"D_px": distance, "E_px": export_px, "excess_px": excess, "score_excess": score_excess},
    }


def summarize_variant(persons: list[dict[str, Any]]) -> dict[str, Any]:
    geometry_equal = [p for p in persons if p["geometry"]["center_equal"] and p["geometry"]["crop_w_equal"]
                      and p["geometry"]["crop_h_equal"]]
    summary = {
        "persons": len(persons),
        "geometry_equal": len(geometry_equal),
        "matrix_max_abs": max(p["geometry"]["matrix_max_abs"] for p in persons),
        "matrix_nonzero": sum(1 for p in persons if p["geometry"]["matrix_max_abs"] != 0.0),
        "crop_equal": sum(1 for p in persons if p["crop"]["equal"]),
        "crop_max_abs": max(p["crop"]["max_abs"] for p in persons),
        "crop_pixels_differ_max": max(p["crop"]["pixels_differ"] for p in persons),
        "crop_pixels_differ_total": sum(p["crop"]["pixels_differ"] for p in persons),
        "crop_pixels_per_crop": persons[0]["crop"]["pixels"] if persons else None,
        "tensor_equal": sum(1 for p in persons if p["tensor"]["equal"]),
        "tensor_max_abs": max(p["tensor"]["max_abs"] for p in persons),
        "pass1_equal_exp_pass1": sum(1 for p in persons if p["pass1_equal_exp_pass1"]),
    }
    if persons and "crop_vs_proposed_host_crop" in persons[0]:
        versus = [p["crop_vs_proposed_host_crop"] for p in persons]
        summary["crop_vs_proposed_host_crop_equal"] = sum(1 for item in versus if item["equal"])
        summary["crop_vs_proposed_host_crop_max_abs"] = max(item["max_abs"] for item in versus)
        summary["matrix_vs_proposed_max_abs"] = max(p["matrix_vs_proposed_max_abs"] for p in persons)
    return summary


def branch_census(dump: c.Dump, refs: dict[str, c.Reference], target_hw: tuple[int, int],
                  cache: c.ImageCache) -> dict[str, Any]:
    """The branches of the crop section that each person box runs (parity step 2), from the formulas.

    direct: the h branch (w > h * a in float32) or the w branch; a tie (w == float32(h * a)). pixel_std_200:
    the h branch (bw > a * bh), the w branch (bw < a * bh) or neither (equal), in float64. The window (centre
    +- crop size / 2) outside the image on each side (border pixels), upscale or downscale (T_w / crop_w),
    and the image orientation. Up to 8 examples (person id, image id) for each branch.
    """
    affine = refs["affine"].module
    t_h, t_w = target_hw
    a32 = np.float32(t_w / t_h)
    branches: dict[str, list[list[Any]]] = {}

    def add(name: str, job_person: dict[str, Any]) -> None:
        branches.setdefault(name, []).append([job_person["person_id"], int(job_person["image_id"])])

    for job_person in dump.job["persons"]:
        box = job_person["host_xyxy"]
        x1, y1, x2, y2 = (np.float32(value) for value in box)
        e = np.float32(1.25)
        w = (x2 - x1) * e
        h = (y2 - y1) * e
        add("direct_h_branch" if w > h * a32 else "direct_w_branch", job_person)
        if w == np.float32(h * a32):
            add("direct_tie_w_equals_f32_h_times_a", job_person)
        bw = float(box[2]) - float(box[0])
        bh = float(box[3]) - float(box[1])
        a64 = t_w / t_h
        add("pixel_std_200_h_branch" if bw > a64 * bh else ("pixel_std_200_w_branch" if bw < a64 * bh
                                                            else "pixel_std_200_neither"), job_person)
        arithmetic = c.FAMILIES[dump.job["family"]].proposed_crop
        geometry = affine.crop_geometry(list(box), list(target_hw), 1.25, True, arithmetic)
        image = cache.load(job_person["image_id"])
        height, width = image.shape[:2]
        cx, cy = geometry["center"]
        left, right = cx - geometry["crop_w"] / 2, cx + geometry["crop_w"] / 2
        top, bottom = cy - geometry["crop_h"] / 2, cy + geometry["crop_h"] / 2
        for side, outside in (("left", left < 0), ("top", top < 0), ("right", right > width),
                              ("bottom", bottom > height)):
            if outside:
                add(f"window_outside_{side}", job_person)
        if not (left < 0 or top < 0 or right > width or bottom > height):
            add("window_inside", job_person)
        add("upscale" if t_w / geometry["crop_w"] > 1 else "downscale", job_person)
        add("portrait_image" if height > width else ("landscape_image" if width > height else "square_image"),
            job_person)
        if job_person.get("synthetic"):
            add("synthetic_box", job_person)
    return {"target_hw": list(target_hw), "arithmetic": c.FAMILIES[dump.job["family"]].proposed_crop,
            "counts": {name: len(items) for name, items in sorted(branches.items())},
            "examples": {name: items[:8] for name, items in sorted(branches.items())}}


def bilinear_float64(image: np.ndarray, matrix: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """A float64 bilinear warp in NumPy: the inverse map of each output pixel, constant border 0, rounding to
    the nearest integer (half to even). It is a yardstick for the cause check, not a reference."""
    import cv2

    width_out, height_out = size_wh
    inverse = cv2.invertAffineTransform(np.asarray(matrix, np.float64))
    ys, xs = np.mgrid[0:height_out, 0:width_out].astype(np.float64)
    sx = inverse[0, 0] * xs + inverse[0, 1] * ys + inverse[0, 2]
    sy = inverse[1, 0] * xs + inverse[1, 1] * ys + inverse[1, 2]
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    height, width = image.shape[:2]
    padded = np.zeros((height + 4, width + 4, image.shape[2]), dtype=np.float64)
    padded[2:-2, 2:-2] = image

    def pick(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return padded[np.clip(yy + 2, 0, height + 3), np.clip(xx + 2, 0, width + 3)]

    value = (pick(y0, x0) * (1 - fx) * (1 - fy) + pick(y0, x0 + 1) * fx * (1 - fy)
             + pick(y0 + 1, x0) * (1 - fx) * fy + pick(y0 + 1, x0 + 1) * fx * fy)
    return np.clip(np.rint(value), 0, 255).astype(np.uint8)


def warp_cause(dump: c.Dump, cache: c.ImageCache, target_hw: tuple[int, int]) -> dict[str, Any]:
    """Information for step 4: the cause of a host-warp difference (no gate).

    For each person box: the host ``cv2.warpAffine`` of the upstream ``M`` against the upstream crop, and
    both crops against the float64 bilinear warp of the same ``M`` (``bilinear_float64``).
    """
    import cv2

    t_h, t_w = target_hw
    names = ("host_vs_upstream", "host_vs_float64_bilinear", "upstream_vs_float64_bilinear")
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for index, job_person in enumerate(dump.job["persons"]):
        image = cache.load(job_person["image_id"])
        matrix = np.asarray(dump.persons[index]["warp"]["matrix"], np.float64)
        host = cv2.warpAffine(image, matrix, (t_w, t_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0, 0))
        upstream = dump.crop_bgr(index)
        exact = bilinear_float64(image, matrix, (t_w, t_h))
        for name, (first, second) in zip(names, ((host, upstream), (host, exact), (upstream, exact))):
            rows[name].append(c.compare_crops(first, second))
    return {
        "note": "host OpenCV against the upstream OpenCV on the same M and the same image, and each against a "
                "float64 bilinear warp in NumPy (information, no gate)",
        "host_opencv": c.host_record()["opencv"], "upstream_opencv": dump.meta["environment"].get("opencv"),
        **{name: {"equal": sum(1 for item in items if item["equal"]),
                  "max_abs": max(item["max_abs"] for item in items),
                  "values_differ_total": sum(item["values_differ"] for item in items),
                  "values_differ_max": max(item["values_differ"] for item in items),
                  "values_per_crop": int(t_h * t_w * 3)} for name, items in rows.items()},
    }


def dump_hashes(dump_dir: Path) -> dict[str, Any]:
    """SHA-256 of the job, the dump record and each upstream array file of a dump."""
    upstream = dump_dir / "upstream"
    meta = c.read_json(upstream / "dump.json")
    return {
        "job.json": c.sha256_file(dump_dir / "job.json"),
        "run.json": c.sha256_file(dump_dir / "run.json"),
        "dump.json": c.sha256_file(upstream / "dump.json"),
        "arrays": {name: c.sha256_file(upstream / record["file"]) for name, record in sorted(meta["arrays"].items())},
    }


def host_run(planned: PlannedRun, paths: dict[str, Path | None], provider: str) -> dict[str, Any]:
    folder = run_dir(paths["work"], planned)
    dump = c.Dump(folder)
    family = c.FAMILIES[dump.job["family"]]
    run = c.resolve_run(family.family, dump.job["size_key"], paths["interim"], paths["weights"])
    onnx = cli.check_onnx(run)
    refs = c.load_references()
    perm = c.flip_permutation_for(dump, refs)
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    cache = c.ImageCache(paths["work"], paths["coco"])
    modes = [mode for mode in ("flip", "noflip") if mode in dump.modes and mode in planned.modes]
    variants = variants_for(family, planned.gated)
    record: dict[str, Any] = {
        "format": HOST_FORMAT, "created_utc": utc_now(), "run": planned.key, "family": family.family,
        "size": dump.job["size_key"], "box_rule": dump.job["box_rule"], "gated": planned.gated, "modes": modes,
        "target_hw": list(target_hw), "onnx": onnx, "references": c.references_record(refs),
        "host": c.host_record(), "upstream_environment": dump.meta["environment"],
        "upstream_source": dump.meta["upstream_source"], "upstream_self_checks": dump.meta.get("self_checks"),
        "upstream_config": {key: dump.meta["config"].get(key) for key in ("path", "sha256", "expected_sha256")},
        "upstream_checkpoint": dump.meta["checkpoint"], "docker": c.read_json(folder / "run.json"),
        "dump": dump_hashes(folder), "boxset": dump.job["boxset"],
        "persons": len(dump.persons), "images": len({int(p["image_id"]) for p in dump.job["persons"]}),
        "synthetic_persons": sum(1 for p in dump.job["persons"] if p["synthetic"]),
        "variants": [asdict(variant) for variant in variants],
    }
    record["image_cache_sha256"] = {str(p["image_id"]): p["image_sha256"] for p in dump.job["persons"]}
    record["branches"] = branch_census(dump, refs, target_hw, cache)
    record["warp_cause"] = warp_cause(dump, cache, target_hw)
    rows_upstream: dict[int, int] = {}
    for person in dump.persons:
        rows_upstream[int(person["image_id"])] = rows_upstream.get(int(person["image_id"]), 0) + 1
    arrays: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    with c.gpu_lock(paths["lock"]):
        runner = c.OnnxRunner(run.onnx_path, provider)
        record["session"] = runner.record()
        step3_first = c.export_error(dump, runner)
        exp_by_mode = {mode: export_path(dump, runner, family, refs, perm, target_hw, mode) for mode in modes}
        results: dict[str, Any] = {}
        for variant in variants:
            for mode in modes:
                c.log(f"host {planned.key}: variant {variant.name}, mode {mode}")
                host = run_variant(dump, cache, runner, family, refs, perm, target_hw, variant, mode, exp_by_mode[mode])
                keypoints = compare_keypoints(dump, family, mode, host, exp_by_mode[mode])
                for name, values in keypoints.pop("arrays").items():
                    arrays[f"{variant.name}.{mode}.{name}"] = values
                arrays[f"{variant.name}.{mode}.kpt_src"] = host["kpt_src"]
                arrays[f"{variant.name}.{mode}.score"] = host["score"]
                rows_host: dict[int, int] = {}
                for person in host["persons"]:
                    rows_host[person["image_id"]] = rows_host.get(person["image_id"], 0) + 1
                results[f"{variant.name}.{mode}"] = {
                    "variant": variant.name, "mode": mode, "gated": variant.gated, "spec": host["spec"],
                    "crop_source": variant.crop_source, "summary": summarize_variant(host["persons"]),
                    "keypoints": keypoints,
                    "rows": {"images": len(rows_upstream), "rows_upstream": sum(rows_upstream.values()),
                             "rows_host": sum(rows_host.values()),
                             "images_equal": sum(1 for key, value in rows_upstream.items()
                                                 if rows_host.get(key) == value)},
                    "persons": host["persons"] if variant.gated or variant.name == "current_text" else None,
                }
        rep_by_mode = {mode: export_path(dump, runner, family, refs, perm, target_hw, mode) for mode in modes}
        step3_last = c.export_error(dump, runner)
    record["seconds_gpu"] = round(time.perf_counter() - started, 1)
    record["repeat"] = {mode: repeat_record(dump, mode, exp_by_mode[mode], rep_by_mode[mode]) for mode in modes}
    for mode, rep in rep_by_mode.items():
        arrays[f"rep.{mode}.kpt_src"] = rep["kpt_src"]
        arrays[f"rep.{mode}.score"] = rep["score"]
    for mode, exp in exp_by_mode.items():
        arrays[f"exp.{mode}.kpt_src"] = exp["kpt_src"]
        arrays[f"exp.{mode}.score"] = exp["score"]
        arrays[f"exp.{mode}.E"] = exp["E"]
    first_e = np.asarray([item["E"] for item in step3_first["per_crop"]])
    last_e = np.asarray([item["E"] for item in step3_last["per_crop"]])
    mode_e = "flip" if "flip" in exp_by_mode else modes[0]
    record["step3"] = {key: step3_first[key] for key in ("definition", "mode", "E", "largest_by_output", "argmax")}
    record["step3"]["E_px"] = {}
    record["determinism"] = {
        "export_error_first_equals_last": bool(np.array_equal(first_e, last_e)),
        "export_error_equals_exp_path_E": bool(np.array_equal(first_e, exp_by_mode[mode_e]["E"])),
        "note": "The same ONNX Runtime session runs the same upstream tensor again in each pass. Equal E values "
                "show equal outputs for the same input in this session.",
    }
    if "flip" in exp_by_mode and "noflip" in exp_by_mode:
        record["determinism"]["pass1_flip_equals_pass1_noflip"] = sum(
            1 for a, b in zip(exp_by_mode["flip"]["pass1_sha"], exp_by_mode["noflip"]["pass1_sha"]) if a == b)
    for mode, exp in exp_by_mode.items():
        k_up, s_up = upstream_keypoints(dump, mode)
        export_px = c.point_distances(k_up, exp["kpt_src"])
        record["step3"]["E_px"][mode] = {"all": stats(export_px), "confident": stats(export_px[s_up > CONFIDENT]),
                                         "E_this_mode": stats(exp["E"]), "argmax": exp["argmax"]}
    record["inverse"] = {mode: c.inverse_check(dump, refs, mode) for mode in modes}
    record["decode_only"] = {}
    for mode in modes:
        spec = replace(c.proposed_spec(family), flip_test=mode == "flip")
        record["decode_only"][mode] = c.decode_only_check(dump, spec, refs, mode)
    if family.upstream == "mmpose1":
        record["score_equals_score_src"] = {
            mode: bool(np.array_equal(np.asarray(dump.array(f"{mode}.score")),
                                      np.asarray(dump.array(f"{mode}.score_src")))) for mode in modes}
    record["results"] = results
    record["repo"] = c.repo_record([Path(__file__)])
    host_dir = paths["out"] / "host"
    host_dir.mkdir(parents=True, exist_ok=True)
    name = record_name(planned, provider)
    np.savez_compressed(host_dir / f"{name}.npz", **arrays)
    record["provider"] = provider
    record["arrays_file"] = f"host/{name}.npz"
    record["arrays_sha256"] = c.sha256_file(host_dir / f"{name}.npz")
    c.write_json(host_dir / f"{name}.json", record)
    return record


def record_name(planned: PlannedRun, provider: str) -> str:
    """The file name of a host record: the run key, and ``.cpu`` for a run with the CPU provider.

    The subcommand ``analyze`` reads only the CUDA records (AGENTS.md section 6: ONNX evaluations on the GPU).
    """
    return planned.key if provider == "cuda" else f"{planned.key}.{provider}"


def command_host(args: argparse.Namespace) -> None:
    paths = folders(args)
    command_gates(args)
    wanted = set(args.runs or [])
    for planned in PLANNED:
        if wanted and planned.key not in wanted:
            continue
        folder = run_dir(paths["work"], planned)
        if not dump_complete(folder):
            raise SystemExit(f"the dump {planned.key} is missing: run the subcommand dump first")
        c.log(f"host {planned.key}: start")
        record = host_run(planned, paths, args.provider)
        c.log(f"host {planned.key}: done in {record['seconds_gpu']} s")


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def gate_verdicts(record: dict[str, Any]) -> dict[str, Any]:
    """The verdict of each gate on the gated variant of one host run, for each mode."""
    family = c.FAMILIES[record["family"]]
    verdicts: dict[str, Any] = {}
    for mode in record["modes"]:
        gated = record["results"][f"gated.{mode}"]
        summary = gated["summary"]
        keypoints = gated["keypoints"]
        rows = gated["rows"]
        inverse = record["inverse"][mode]
        items = {
            "G-geom": {"pass": summary["geometry_equal"] == summary["persons"] and summary["matrix_max_abs"] == 0.0,
                       "value": f"{summary['geometry_equal']} of {summary['persons']} equal; M max abs "
                                f"{summary['matrix_max_abs']}"},
            "G4-crop": {"pass": summary["crop_equal"] == summary["persons"],
                        "value": f"{summary['crop_equal']} of {summary['persons']} equal; max abs "
                                 f"{summary['crop_max_abs']}"},
            "G4-tensor": {"pass": summary["tensor_equal"] == summary["persons"],
                          "value": f"{summary['tensor_equal']} of {summary['persons']} equal; max abs "
                                   f"{summary['tensor_max_abs']}"},
            "G5-kpt": {"pass": keypoints["points_D_above_E_px"] == 0,
                       "value": f"{keypoints['points_D_above_E_px']} of {keypoints['points']} points with D > E_px; "
                                f"excess max {keypoints['excess_px'].get('max')} px"},
            "G5-score": {"pass": keypoints["points_score_above_exp"] == 0,
                         "value": f"{keypoints['points_score_above_exp']} of {keypoints['points']} scores above the "
                                  f"export-error path"},
        }
        repeat = (record.get("repeat") or {}).get(mode)
        if repeat is not None:
            items["G5-kpt"]["repeat_floor"] = (
                f"the step-3 path again in the same session: {repeat['points_rep_above_E_px']} of {repeat['points']} "
                f"points above E_px, excess max {repeat['excess_px'].get('max')} px; pass-1 outputs equal "
                f"{repeat['pass1_outputs_equal']} of {repeat['persons']}")
            items["G5-score"]["repeat_floor"] = (
                f"the step-3 path again in the same session: {repeat['points_score_rep_above_exp']} of "
                f"{repeat['points']} scores above the export-error path")
        items["G5-rows"] = {
            "pass": rows["images_equal"] == rows["images"] and rows["rows_host"] == rows["rows_upstream"],
            "value": f"{rows['images_equal']} of {rows['images']} images; rows {rows['rows_host']} / "
                     f"{rows['rows_upstream']}"}
        if family.upstream == "mmpose1":
            items["G-inv-direct"] = {"pass": inverse["float32_values_differ"] == 0,
                                     "value": f"{inverse['float32_values_differ']} of {inverse['values']} float32 "
                                              f"values differ; max abs {inverse['max_abs_px']} px"}
        else:
            items["G-inv-pixel_std_200"] = {"pass": inverse["max_ulp_at_m"] <= ULP_LIMIT,
                                            "value": f"max {inverse['max_ulp_at_m']} ulp at m (limit {ULP_LIMIT}); "
                                                     f"{inverse['float32_values_differ']} of {inverse['values']} "
                                                     f"float32 values differ; max abs {inverse['max_abs_px']} px"}
        verdicts[mode] = items
    return verdicts


def input_hashes(paths: dict[str, Path | None]) -> dict[str, Any]:
    files = [PROPOSAL, REFERENCE, "notes/decisions/scripts/pose_parity_boxes.json"]
    return {name: c.sha256_file(c.REPO / name) for name in files}


def command_analyze(args: argparse.Namespace) -> dict[str, Any]:
    paths = folders(args)
    gates = command_gates(args)
    runs: dict[str, Any] = {}
    overall = True
    failures = []
    for planned in PLANNED:
        path = paths["out"] / "host" / f"{planned.key}.json"
        if not path.is_file():
            raise SystemExit(f"missing host/{planned.key}.json: run the subcommand host first")
        record = c.read_json(path)
        verdicts = gate_verdicts(record)
        if planned.gated:
            for mode, items in verdicts.items():
                for gate, item in items.items():
                    if not item["pass"]:
                        overall = False
                        failures.append(f"{planned.key} {mode} {gate}: {item['value']}")
        variants = {}
        for key, value in record["results"].items():
            variants[key] = {"gated": value["gated"], "crop_source": value["crop_source"],
                             "summary": value["summary"],
                             "keypoints": {name: item for name, item in value["keypoints"].items()},
                             "rows": value["rows"]}
        runs[planned.key] = {
            "gated": planned.gated, "family": record["family"], "size": record["size"], "box_rule": record["box_rule"],
            "target_hw": record["target_hw"], "persons": record["persons"], "images": record["images"],
            "synthetic_persons": record["synthetic_persons"], "verdicts": verdicts, "step3": record["step3"],
            "determinism": record["determinism"], "inverse": record["inverse"], "decode_only": {
                mode: {key: value for key, value in item.items() if key != "spec"}
                for mode, item in record["decode_only"].items()},
            "variants": variants, "branches": record["branches"], "warp_cause": record["warp_cause"],
            "onnx": record["onnx"],
            "upstream_environment": record["upstream_environment"], "upstream_source": record["upstream_source"],
            "upstream_self_checks": record["upstream_self_checks"], "upstream_config": record["upstream_config"],
            "upstream_checkpoint": record["upstream_checkpoint"], "docker_run": record["docker"]["docker_run"],
            "docker_image": record["docker"]["image"], "session": record["session"], "host": record["host"],
            "references": record["references"], "dump_hashes": record["dump"],
            "host_record": f"host/{planned.key}.json", "host_record_sha256": c.sha256_file(path),
            "arrays_file": record["arrays_file"],
            "arrays_sha256": record["arrays_sha256"], "seconds_gpu": record["seconds_gpu"],
            "score_equals_score_src": record.get("score_equals_score_src"), "repo": record["repo"],
            "repeat": record.get("repeat"),
        }
    payload = {
        "format": RESULTS_FORMAT,
        "created_utc": utc_now(),
        "proposal": PROPOSAL,
        "slug": SLUG,
        "result": "pass" if overall else "fail",
        "failures": failures,
        "gates_file": {"path": "gates.json", "sha256": c.sha256_file(paths["out"] / "gates.json"),
                       "created_utc": gates["created_utc"]},
        "inputs_sha256": input_hashes(paths),
        "script": {"path": relative(Path(__file__), c.REPO), "sha256": c.sha256_file(Path(__file__))},
        "repo": c.repo_record([Path(__file__)]),
        "runs": runs,
        "note": "The numbers are not evidence until the parity scripts are committed (parity.md steps 6 and 7).",
    }
    c.write_json(paths["out"] / "results.json", payload)
    c.log(f"results.json: result {payload['result']}; failures {len(failures)}")
    for line in failures:
        c.log("  " + line)
    return payload


def command_all(args: argparse.Namespace) -> None:
    command_gates(args)
    command_dump(args)
    command_host(args)
    command_analyze(args)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("gates", "dump", "host", "analyze", "all"):
        item = sub.add_parser(name)
        item.add_argument("--out", required=True, help="output folder outside the repository")
        item.add_argument("--interim", default=None, help=f"interim export folder (or {c.ENV_INTERIM})")
        item.add_argument("--weights", default=None, help=f"weights folder (or {c.ENV_WEIGHTS})")
        item.add_argument("--gpu-lock", default=None, help=f"GPU lock folder (or {c.ENV_GPU_LOCK})")
        item.add_argument("--coco-root", type=Path, default=c.COCO_ROOT_DEFAULT)
        item.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
        item.add_argument("--runs", type=lambda text: [value for value in text.split(",") if value], default=None,
                          help="host: only these run keys (<family>-<size>-<label>)")
    args = parser.parse_args()
    {"gates": command_gates, "dump": command_dump, "host": command_host, "analyze": command_analyze,
     "all": command_all}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
