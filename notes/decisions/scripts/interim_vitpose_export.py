"""Interim exports of ``vitpose-coco25`` and ``vitposepp-wholebody133`` for the sidecar parity.

This file uses ASD-STE100 Simplified Technical English.

The user decided on 2026-10-25: make interim exports of the planned pose families now, only to run the
sidecar parity of the spec change proposals. The real exports come after skellytracker merges the
proposals. Thus this script does not use ``export_all.py``, the Docker bridge
(``exporter.docker_runner``), ``exports/`` or ``build/``. It does not pull, build, tag or push an image.

Scope (plan ``plans/pose-models-PLAN.md`` steps 5.4 to 5.6, T7, T9, T13, O10): the sizes ``s``, ``b``
and ``l`` (no ``h``), batch 1, fp32, from the HF ``JunkyByte/easy_ViTPose`` ``.pth`` files at commit
``e838052``, in the local scratch image ``vitae-keycheck:scratch`` (Python 3.8, torch 1.9.0+cpu, mmcv
1.3.9, the ViTAE clone ``c050ed2`` at ``/vitae``).

For each model the script does these steps:

1. It checks the SHA-256 of the checkpoint against the HF LFS value (plan section 2.2).
2. ``vitposepp-wholebody133`` uses the ViTAE wholebody configs in place (plan 4.3; T3). The config
   SHA-256 values are pinned below. ``vitpose-coco25`` uses the created configs of plan 4.4 (pipeline
   B2, T9). They are not in the repository yet, so this script writes them as scratch files in
   ``<out-root>/vitpose-coco25/cfg/``.
3. It runs the worker ``interim_vitpose_export_worker.py`` two times in the image, with
   ``docker run --rm --pull never --network none`` (no ``--gpus``). The repository is read-only at
   ``/repo``, the weights are read-only at ``/weights``, the created configs are read-only at ``/cfg``
   and the family folder is at ``/out``. Run 1 writes ``<model_id>-<size>_dynamic_fp32.onnx``. Run 2
   writes the same graph to ``repeat/``.
4. It fixes the batch on the host with ``onnx_convert.batch.specialize_batch`` (as ``rtmw/export.py``
   does) and writes ``<model_id>-<size>_b1_fp32.onnx``. It does the same for run 2 and compares the
   SHA-256 of both graphs of both runs. Then it deletes the files of run 2 (``--keep-repeat`` keeps them).
5. It reads each graph back with ``onnx``: the opset, the inputs and the outputs (name, dtype, shape),
   the consumers of the input, the op counts and the checker result. For each b1 graph, it also clears
   the declared output shape in memory and runs ONNX shape inference again (intake row G5). It does not
   write that result to a file.
6. It runs ONNX Runtime on the CPU (``ort.preload_dlls()`` first, D13) on a probe batch: two seeded
   random tensors and, with ``--coco-root``, one COCO val2017 person crop. It compares the ONNX output
   with the PyTorch output of the worker (the export error). If an HF ONNX file of the same model is
   in ``--hf-onnx-dir``, it also compares with that file. This is a probe, not an evaluation.
7. It writes ``<out-root>/<model_id>/manifest.json``. The manifest has no host path and no host name.

usage (from the repository root)::

    uv run python -I notes/decisions/scripts/interim_vitpose_export.py
        --weights-dir <folder with the six vitpose-*.pth files>
        --out-root <scratch folder>/interim-exports
        [--coco-root <COCO root with annotations/ and images/val2017/>]
        [--hf-onnx-dir <folder with HF ONNX files>]
        [--models vitpose-coco25,vitposepp-wholebody133] [--sizes s,b,l]
        [--image vitae-keycheck:scratch] [--opset 11] [--keep-repeat]
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import onnx  # noqa: E402

from onnx_convert.batch import specialize_batch  # noqa: E402

WORKER = REPO / "notes" / "decisions" / "scripts" / "interim_vitpose_export_worker.py"
BATCH_MODULE = REPO / "onnx_convert" / "batch.py"
DEFAULT_IMAGE = "vitae-keycheck:scratch"
DEFAULT_OPSET = 11
"""easy_ViTPose ``export.py`` gives no opset, and the torch 1.9 default is 9. The HF ONNX files and the
mmdeploy exports of this repository have opset 11."""

VITAE_REPO = "ViTAE-Transformer/ViTPose"
VITAE_COMMIT = "c050ed29112da7704797cc1a65af0234b525010d"
VITAE_ROOT = "/vitae"
HF_REPO = "JunkyByte/easy_ViTPose"
HF_COMMIT = "e83805274e89428969355ec4afffcbc413e79188"
VITAE_SIZE = {"s": "small", "b": "base", "l": "large"}
COCO_BASE = "configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_{name}_coco_256x192.py"
WHOLEBODY = "configs/wholebody/2d_kpt_sview_rgb_img/topdown_heatmap/coco-wholebody/ViTPose_{name}_wholebody_256x192.py"
CREATED = "ViTPose_{name}_coco25_256x192.py"
"""The created config names of plan 4.4."""

VITAE_CONFIG_SHA256 = {
    COCO_BASE.format(name="small"): "d5f3f4a4036026774b442c3f9b1308050971f66c4b2ff0192fcbaaf1f719675d",
    COCO_BASE.format(name="base"): "4c1cfc13c6f73cb7522559085b543e40f075f644f1495b0b8986f43132008846",
    COCO_BASE.format(name="large"): "2b8476bf59cc82cd5b2737a8e536c7eef7fea8e2e2adf711f5a43ae67cb824c8",
    WHOLEBODY.format(name="small"): "110e76b5b7cdb0f4e5ba7fb7b0353a84699f32466572ecc05d4a7bb7d7dc7bb7",
    WHOLEBODY.format(name="base"): "187853917d4c80b545628b4f65aaa499b3e02dbc037348ce4146d2720e7341da",
    WHOLEBODY.format(name="large"): "b5a073812c7fa36b4d0f1b3ff72ecc2d5a9cdfe3b8d56c3eef287dc82eef2811",
}
"""SHA-256 of the clone files at ``c050ed2`` in the image (read on 2026-10-25 with ``sha256sum``)."""

HF_PTH = {
    ("vitpose-coco25", "s"): ("torch/coco_25/vitpose-s-coco_25.pth", 97235808,
                              "5af7cbeb123e2a60bf25d981d4b89dab281f3fca18b7956b49a7a685b6311bfe"),
    ("vitpose-coco25", "b"): ("torch/coco_25/vitpose-b-coco_25.pth", 360055210,
                              "50efc76c4baa6cfbed36d5833d75f9fc1484e023f6722cb5b64de420d015c4de"),
    ("vitpose-coco25", "l"): ("torch/coco_25/vitpose-l-coco_25.pth", 1234314298,
                              "64784fb36d6fd83787b03ed67a039004ac1271407a864dc08502b783c5bae6fb"),
    ("vitposepp-wholebody133", "s"): ("torch/wholebody/vitpose-s-wholebody.pth", 97337463,
                                      "ac816e8fdfdf167f6286a5c7f1a3877ddda14ea93fdef13da51e44cac048a574"),
    ("vitposepp-wholebody133", "b"): ("torch/wholebody/vitpose-b-wholebody.pth", 360153207,
                                      "3365f2f33cd11267e1f447fe22a1669f54dfbe8507651c88727d94287ab2522a"),
    ("vitposepp-wholebody133", "l"): ("torch/wholebody/vitpose-l-wholebody.pth", 1234400407,
                                      "7517a58e1b6a31186579e55e33a4d896a0bd4bfc7e3cd239d9b9381ea3824fff"),
}
"""HF path, bytes and LFS SHA-256 at ``e838052`` (plan section 2.2, the HF API tree listing)."""

HF_ONNX_SHA256 = {
    "vitpose-s-coco_25.onnx": "7c9afc0351b3183c1d71f0b48d52e8be453bc817f0a8ccbe1e43987510b0b05b",
    "vitpose-s-wholebody.onnx": "ccac893a8ad6da7d43f9655047acf48e482e66922db7f4273a3b615cea989127",
}
"""The HF ONNX files that the intakes read (``plans/sidecar-intake-vitpose-coco25.md``, ONNX files table;
``plans/sidecar-intake-vitposepp-wholebody133.md``, ONNX files table). Only these are compared."""

FAMILIES = {
    "vitpose-coco25": {"keypoints": 25, "hf_tag": "coco_25", "config": "created"},
    "vitposepp-wholebody133": {"keypoints": 133, "hf_tag": "wholebody", "config": "in_place"},
}

# --- The 25-point set (easy_ViTPose bb98603 easy_ViTPose/vit_utils/visualization.py:13-46) ---------

COCO25_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "neck", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]
COCO25_SKELETON = [
    [17, 15], [15, 12], [18, 16], [16, 13], [12, 14], [13, 14], [5, 14], [6, 5], [7, 5], [6, 8], [7, 9],
    [8, 10], [9, 11], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [17, 21], [18, 24], [19, 20], [22, 23],
    [19, 21], [22, 24], [5, 0],
]
COCO17_SIGMA = {
    "nose": 0.026, "left_eye": 0.025, "right_eye": 0.025, "left_ear": 0.035, "right_ear": 0.035,
    "left_shoulder": 0.079, "right_shoulder": 0.079, "left_elbow": 0.072, "right_elbow": 0.072,
    "left_wrist": 0.062, "right_wrist": 0.062, "left_hip": 0.107, "right_hip": 0.107, "left_knee": 0.087,
    "right_knee": 0.087, "left_ankle": 0.089, "right_ankle": 0.089,
}
"""ViTAE ``configs/_base_/datasets/coco.py:178-181``."""
FOOT_SIGMA = {
    "left_big_toe": 0.068, "left_small_toe": 0.066, "left_heel": 0.066, "right_big_toe": 0.092,
    "right_small_toe": 0.094, "right_heel": 0.094,
}
"""ViTAE ``configs/_base_/datasets/coco_wholebody.py``, ``sigmas`` values 18 to 23."""
PLACEHOLDER_SIGMA = {"neck": 0.079, "hip": 0.107}
"""No annotation source (plan O8). The values of the shoulder and the hip are placeholders."""
COCO17_JOINT_WEIGHT = {"left_elbow": 1.2, "right_elbow": 1.2, "left_wrist": 1.5, "right_wrist": 1.5,
                       "left_knee": 1.2, "right_knee": 1.2, "left_ankle": 1.5, "right_ankle": 1.5}
"""ViTAE ``coco.py:174-177``. Every other point has 1.0 (COCO-WholeBody gives 1.0 to the foot points)."""
CENTER, LEFT, RIGHT, FOOT = [51, 153, 255], [0, 255, 0], [255, 128, 0], [255, 128, 0]
EXPECTED_COCO25_FLIP = [
    ["left_eye", "right_eye"], ["left_ear", "right_ear"], ["left_shoulder", "right_shoulder"],
    ["left_elbow", "right_elbow"], ["left_wrist", "right_wrist"], ["left_hip", "right_hip"],
    ["left_knee", "right_knee"], ["left_ankle", "right_ankle"], ["left_big_toe", "right_big_toe"],
    ["left_small_toe", "right_small_toe"], ["left_heel", "right_heel"],
]
"""Intake row K4a of ``plans/sidecar-intake-vitpose-coco25.md``."""

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def log(message: str) -> None:
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


# --- Repository, image and host records ------------------------------------------------------------


def git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.rstrip() if result.returncode == 0 else ""


def repo_record() -> dict[str, Any]:
    status = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    scripts = {}
    for script in (Path(__file__).resolve(), WORKER):
        relative = script.relative_to(REPO).as_posix()
        scripts[relative] = {"sha256": sha256_file(script), "committed": bool(git("ls-files", relative))}
    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "tracked_changes": sorted(line[3:] for line in status if not line.startswith("??")),
        "scripts": scripts,
        "onnx_convert_batch_sha256": sha256_file(BATCH_MODULE),
    }


def image_record(image: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .Id}} {{json .RepoDigests}}", image],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"the image {image} is not available locally. This script does not pull an image.")
    image_id, digests = result.stdout.strip().split(" ", 1)
    return {"ref": image, "id": json.loads(image_id), "repo_digests": json.loads(digests)}


def host_record() -> dict[str, Any]:
    import cv2
    import onnxruntime as ort

    return {"python": platform.python_version(), "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "ort_provider": "CPUExecutionProvider"}


# --- The created configs (plan 4.4) -------------------------------------------------------------------


FACE = {"nose", "left_eye", "right_eye", "left_ear", "right_ear"}


def _side_color(names: list[str]) -> list[int]:
    if any(name in FACE for name in names):
        return CENTER
    if all(name.startswith("left_") for name in names):
        return LEFT
    if all(name.startswith("right_") for name in names):
        return RIGHT
    return CENTER


def dataset_info_text() -> str:
    """Return the ``dataset_info`` literal of the 25-point set."""
    lines = ["dataset_info = dict(", "    _delete_=True,", "    dataset_name='coco_25',", "    paper_info=dict(",
             "        author='',", "        title='easy_ViTPose coco_25 keypoint set (no paper)',",
             "        container='',", "        year='',", "        homepage='https://github.com/JunkyByte/easy_ViTPose'),",
             "    keypoint_info={"]
    for index, name in enumerate(COCO25_NAMES):
        if name.startswith("left_"):
            swap = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            swap = "left_" + name[len("right_"):]
        else:
            swap = ""
        if name in FOOT_SIGMA:
            color = FOOT
        elif name.startswith("left_") and index > 4:
            color = LEFT
        elif name.startswith("right_") and index > 4:
            color = RIGHT
        else:
            color = CENTER
        part = "lower" if index >= 12 else "upper"
        lines.append(f"        {index}: dict(name='{name}', id={index}, color={color}, type='{part}', swap='{swap}'),")
    lines.append("    },")
    lines.append("    skeleton_info={")
    for index, (first, second) in enumerate(COCO25_SKELETON):
        pair = (COCO25_NAMES[first], COCO25_NAMES[second])
        lines.append(f"        {index}: dict(link=('{pair[0]}', '{pair[1]}'), id={index}, "
                     f"color={_side_color(list(pair))}),")
    lines.append("    },")
    weights = [COCO17_JOINT_WEIGHT.get(name, 1.0) for name in COCO25_NAMES]
    lines.append(f"    joint_weights={weights},")
    sigmas = []
    for name in COCO25_NAMES:
        sigmas.append(COCO17_SIGMA.get(name, FOOT_SIGMA.get(name, PLACEHOLDER_SIGMA.get(name))))
    lines.append("    # neck (index 5) and hip (index 14): placeholders, no annotation source (plan O8).")
    lines.append(f"    sigmas={sigmas})")
    return "\n".join(lines)


CREATED_HEADER = """\
# Created config of OpenMMLab-Exporter (no upstream file): ViTPose-@SIZE@ with 25 keypoints, pipeline B2.
# Interim scratch file of 2026-10-25, written by notes/decisions/scripts/interim_vitpose_export.py.
# It is not in the repository. This file uses ASD-STE100 Simplified Technical English.
#
# Source of each value (plans/pose-models-PLAN.md section 4.4 and decision T9):
# - _base_: the ViTAE-Transformer/ViTPose c050ed2 COCO body config of this size, with the absolute
#   path of the clone in the scratch image (/vitae). mmcv 1.x joins an absolute _base_ path as it is.
# - 25 channels and joints: easy_ViTPose bb98603 easy_ViTPose/configs/ViTPose_coco_25.py:4-20.
# - B2 overrides (T9): test_cfg.use_udp=False and test_cfg.shift_heatmap=True; flip_test=True and
#   post_process='default' stay; a val_pipeline with TopDownAffine(use_udp=False), assigned again to
#   data.val and data.test, because the base binds them when it parses the file (base lines 159-161
#   and 166-168) and mmcv 1.x replaces a list as a whole.
# - Names and order: easy_ViTPose visualization.py:13-40. Skeleton: lines 41-46. Flip pairs: from the
#   left_/right_ names (no upstream list). Sigmas: COCO for the 17 COCO points, COCO-WholeBody for
#   the 6 foot points, placeholders for neck and hip (plan O8). Colors: a choice of this file.
# - The training-only parts of the base (train pipeline, data.train) do not change.
_base_ = ['@BASE@']

channel_cfg = dict(
    num_output_channels=25,
    dataset_joints=25,
    dataset_channel=[list(range(25))],
    inference_channel=list(range(25)))

model = dict(
    keypoint_head=dict(out_channels=25),
    test_cfg=dict(
        flip_test=True,
        post_process='default',
        shift_heatmap=True,
        use_udp=False))

data_cfg = dict(
    num_output_channels=25,
    num_joints=25,
    dataset_channel=[list(range(25))],
    inference_channel=list(range(25)))

"""

CREATED_FOOTER = """

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='TopDownAffine', use_udp=False),
    dict(type='ToTensor'),
    dict(
        type='NormalizeTensor',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='Collect',
        keys=['img'],
        meta_keys=[
            'image_file', 'center', 'scale', 'rotation', 'bbox_score',
            'flip_pairs'
        ]),
]

test_pipeline = val_pipeline

data = dict(
    val=dict(
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        dataset_info=dict(dataset_info, _delete_=True)),
    test=dict(
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        dataset_info=dict(dataset_info, _delete_=True)),
)
"""


def created_config_text(size: str) -> str:
    base = f"{VITAE_ROOT}/" + COCO_BASE.format(name=VITAE_SIZE[size])
    header = CREATED_HEADER.replace("@SIZE@", size.upper()).replace("@BASE@", base)
    return header + dataset_info_text() + CREATED_FOOTER


def write_created_configs(cfg_dir: Path, sizes: list[str]) -> dict[str, dict[str, Any]]:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for size in sizes:
        path = cfg_dir / CREATED.format(name=VITAE_SIZE[size])
        path.write_text(created_config_text(size), encoding="utf-8", newline="\n")
        base = COCO_BASE.format(name=VITAE_SIZE[size])
        records[size] = {
            "kind": "created (interim scratch file, plan 4.4; not in the repository)",
            "path": f"cfg/{path.name}",
            "container_path": f"/cfg/{path.name}",
            "sha256": sha256_file(path),
            "base": {"path": base, "container_path": f"{VITAE_ROOT}/{base}", "sha256": VITAE_CONFIG_SHA256[base],
                     "source": f"{VITAE_REPO}@{VITAE_COMMIT}"},
        }
    return records


def in_place_configs(sizes: list[str]) -> dict[str, dict[str, Any]]:
    records = {}
    for size in sizes:
        path = WHOLEBODY.format(name=VITAE_SIZE[size])
        records[size] = {"kind": f"in place (ViTAE clone {VITAE_COMMIT[:7]}, plan 4.3)", "path": path,
                         "container_path": f"{VITAE_ROOT}/{path}", "sha256": VITAE_CONFIG_SHA256[path],
                         "source": f"https://github.com/{VITAE_REPO}/blob/{VITAE_COMMIT}/{path}"}
    return records


# --- Probe batch ----------------------------------------------------------------------------------------


def coco_crop(coco_root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Return one normalized person crop (1, 3, 256, 192) and its source record.

    The person is the non-crowd annotation with at least 15 keypoints and the largest area (the input
    of the plan T7 check). The crop is the non-UDP affine crop (aspect 3:4, x 1.25) with
    ``cv2.warpAffine``. It is a probe input only.
    """
    import cv2

    annotation_file = coco_root / "annotations" / "person_keypoints_val2017.json"
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    candidates = [item for item in data["annotations"] if item["num_keypoints"] >= 15 and not item["iscrowd"]]
    chosen = max(candidates, key=lambda item: item["area"])
    image_path = coco_root / "images" / "val2017" / f"{chosen['image_id']:012d}.jpg"
    rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    x, y, w, h = chosen["bbox"]
    center = np.array([x + w / 2, y + h / 2])
    if w > 0.75 * h:
        h = w / 0.75
    else:
        w = h * 0.75
    w, h = w * 1.25, h * 1.25
    source = np.float32([center, center + [0, -h / 2], center + [-w / 2, -h / 2]])
    target = np.float32([[96, 128], [96, 0], [0, 0]])
    crop = cv2.warpAffine(rgb, cv2.getAffineTransform(source, target), (192, 256), flags=cv2.INTER_LINEAR)
    tensor = (crop.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    record = {"dataset": "COCO val2017", "image_id": int(chosen["image_id"]), "annotation_id": int(chosen["id"]),
              "image_sha256": sha256_file(image_path),
              "crop": "non-UDP affine crop, aspect 3:4, x 1.25, cv2.warpAffine INTER_LINEAR, ImageNet normalize"}
    return tensor.transpose(2, 0, 1)[None].astype(np.float32), record


def probe_batch(coco_root: Path | None) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(0)
    parts = [rng.standard_normal((2, 3, 256, 192)).astype(np.float32)]
    record: dict[str, Any] = {"rows": ["numpy default_rng(0) standard_normal", "the same generator, next draw"]}
    if coco_root is not None:
        crop, crop_record = coco_crop(coco_root)
        parts.append(crop)
        record["rows"].append("COCO person crop")
        record["coco"] = crop_record
    batch = np.ascontiguousarray(np.concatenate(parts, axis=0))
    record["shape"] = list(batch.shape)
    record["note"] = "A probe of the export error. It is not a parity input and not an evaluation."
    return batch, record


# --- Docker worker --------------------------------------------------------------------------------------


def run_worker(image: str, weights_dir: Path, family_dir: Path, cfg_dir: Path | None, arguments: list[str]) -> float:
    command = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--entrypoint", "python3",
               "-e", "TZ=UTC",
               "-v", f"{REPO}:/repo:ro",
               "-v", f"{weights_dir}:/weights:ro",
               "-v", f"{family_dir}:/out"]
    if cfg_dir is not None:
        command += ["-v", f"{cfg_dir}:/cfg:ro"]
    command += [image, "-I", "-u", "-B", "/repo/" + WORKER.relative_to(REPO).as_posix(), *arguments]
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        print("    " + line, end="", flush=True)
    code = process.wait()
    if code != 0:
        raise SystemExit(f"the worker failed (exit {code})")
    return time.perf_counter() - started


# --- ONNX read-back and ONNX Runtime probe -------------------------------------------------------------


def _dims(value: onnx.ValueInfoProto) -> list[Any]:
    return [dim.dim_value if dim.HasField("dim_value") else (dim.dim_param or None)
            for dim in value.type.tensor_type.shape.dim]


def _values(values: Any) -> list[dict[str, Any]]:
    out = []
    for value in values:
        elem = value.type.tensor_type.elem_type
        out.append({"name": value.name, "dtype": np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem)).name,
                    "shape": _dims(value)})
    return out


def read_graph(path: Path) -> dict[str, Any]:
    model = onnx.load(str(path))
    graph = model.graph
    initializers = {item.name for item in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    input_names = {value.name for value in inputs}
    consumers = [{"op_type": node.op_type, "name": node.name} for node in graph.node
                 if any(name in input_names for name in node.input)]
    ops = collections.Counter(node.op_type for node in graph.node)
    try:
        onnx.checker.check_model(str(path))
        checker = "ok"
    except onnx.checker.ValidationError as error:
        checker = f"failed: {str(error).splitlines()[0]}"
    return {
        "opset": [{"domain": item.domain or "ai.onnx", "version": item.version} for item in model.opset_import],
        "ir_version": model.ir_version,
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": _values(inputs),
        "outputs": _values(graph.output),
        "graph": {
            "nodes": len(graph.node),
            "initializers": len(graph.initializer),
            "input_consumers": consumers,
            "nms_or_topk_nodes": sum(ops[name] for name in ("NonMaxSuppression", "TopK")),
            "op_counts": dict(sorted(ops.items())),
            "checker": checker,
        },
    }


def output_dims_after_shape_inference(path: Path) -> list[Any] | None:
    """Clear the declared output shape and run ONNX shape inference again, in memory only.

    The result shows if shape inference alone can give static output dims (intake row G5). The script
    does not write the result to a file.
    """
    model = onnx.load(str(path))
    for value in model.graph.output:
        value.type.tensor_type.ClearField("shape")
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    output = inferred.graph.output[0]
    if not output.type.tensor_type.HasField("shape"):
        return None
    return _dims(output)


def ort_run(path: Path, batch: np.ndarray, one_by_one: bool) -> np.ndarray:
    import onnxruntime as ort

    ort.preload_dlls()
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    if one_by_one:
        return np.concatenate([session.run(None, {name: batch[index:index + 1]})[0] for index in range(len(batch))])
    return session.run(None, {name: batch})[0]


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        return {"shape_reference": list(reference.shape), "shape_candidate": list(candidate.shape), "equal_shape": False}
    difference = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    flat_reference = reference.reshape(reference.shape[0], reference.shape[1], -1).argmax(axis=-1)
    flat_candidate = candidate.reshape(candidate.shape[0], candidate.shape[1], -1).argmax(axis=-1)
    equal = flat_reference == flat_candidate
    return {
        "shape": list(candidate.shape),
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "max_abs_diff_per_row": [float(row.max()) for row in difference],
        "argmax_equal": f"{int(equal.sum())}/{equal.size}",
    }


# --- One model ------------------------------------------------------------------------------------------


def expected_config_check(model_id: str, resolved: dict[str, Any]) -> dict[str, Any]:
    """Check the resolved test values of the config against the plan (T3 for ViTPose++, T9 for 25 points)."""
    test_cfg = resolved["test_cfg"]
    problems = []
    if test_cfg.get("flip_test") is not True or test_cfg.get("post_process") != "default":
        problems.append(f"flip_test or post_process differ: {test_cfg}")
    if test_cfg.get("shift_heatmap") is not True:
        problems.append(f"shift_heatmap is {test_cfg.get('shift_heatmap')}, expected True")
    if bool(test_cfg.get("use_udp", False)):
        problems.append("test_cfg.use_udp is true, expected false")
    if resolved["test_affine_use_udp"] != [False] or resolved["val_affine_use_udp"] != [False]:
        problems.append(f"TopDownAffine use_udp test {resolved['test_affine_use_udp']}, "
                        f"val {resolved['val_affine_use_udp']}, expected [False]")
    if not resolved["val_pipeline_equals_test"] or resolved["val_dataset_name"] != resolved["test_dataset_name"]:
        problems.append("data.val and data.test differ")
    if resolved["data_cfg_image_size_wh"] != [192, 256] or resolved["data_cfg_heatmap_size_wh"] != [48, 64]:
        problems.append("image or heatmap size differ")
    if model_id == "vitpose-coco25":
        if resolved["test_keypoint_names"] != COCO25_NAMES:
            problems.append("the 25 names differ from the easy_ViTPose order")
        if resolved["test_flip_pairs"] != EXPECTED_COCO25_FLIP:
            problems.append(f"flip pairs differ: {resolved['test_flip_pairs']}")
    return {"result": "ok" if not problems else "failed", "problems": problems,
            "test_cfg": test_cfg, "test_affine_use_udp": resolved["test_affine_use_udp"],
            "keypoints": resolved["test_keypoint_count"], "flip_pair_count": len(resolved["test_flip_pairs"])}


def export_size(model_id: str, size: str, args: argparse.Namespace, image: dict[str, Any], family_dir: Path,
                config: dict[str, Any], probe_file: Path, probe: np.ndarray) -> tuple[list[dict[str, Any]], list[str]]:
    keypoints = FAMILIES[model_id]["keypoints"]
    hf_path, hf_bytes, hf_sha256 = HF_PTH[(model_id, size)]
    checkpoint_name = Path(hf_path).name
    stem = f"{model_id}-{size}"
    dynamic = family_dir / f"{stem}_dynamic_fp32.onnx"
    fixed = family_dir / f"{stem}_b1_fp32.onnx"
    repeat_dir = family_dir / "repeat"
    repeat_dynamic = repeat_dir / dynamic.name
    repeat_fixed = repeat_dir / fixed.name
    records_dir = family_dir / "records"
    probe_out = family_dir / "probe" / f"{stem}_torch.npy"
    problems: list[str] = []

    common = ["--config", config["container_path"], "--config-sha256", config["sha256"],
              "--checkpoint", f"/weights/{checkpoint_name}", "--checkpoint-sha256", hf_sha256,
              "--keypoints", str(keypoints), "--opset", str(args.opset)]
    if "base" in config:
        common += ["--base-config", config["base"]["container_path"], "--base-config-sha256", config["base"]["sha256"]]
    cfg_dir = family_dir / "cfg" if FAMILIES[model_id]["config"] == "created" else None
    runs = []
    for run, out, extra in (
        (1, dynamic, ["--probe-in", f"/out/probe/{probe_file.name}", "--probe-out", f"/out/probe/{probe_out.name}"]),
        (2, repeat_dynamic, []),
    ):
        record_path = records_dir / f"{stem}_worker_run{run}.json"
        relative_out = out.relative_to(family_dir).as_posix()
        log(f"{stem}: worker run {run}")
        seconds = run_worker(args.image, args.weights_dir, family_dir, cfg_dir,
                             common + ["--out", f"/out/{relative_out}",
                                       "--record", f"/out/records/{record_path.name}"] + extra)
        runs.append({"record": json.loads(record_path.read_text(encoding="utf-8")), "seconds": round(seconds, 1),
                     "record_file": f"records/{record_path.name}"})

    first, second = runs[0]["record"], runs[1]["record"]
    dynamic_sha = sha256_file(dynamic)
    repeat_dynamic_sha = sha256_file(repeat_dynamic)
    if dynamic_sha != first["export"]["out_sha256"]:
        problems.append(f"{stem}: the host SHA-256 of the dynamic graph is not the worker value")
    specialize_batch(dynamic, fixed, 1)
    specialize_batch(repeat_dynamic, repeat_fixed, 1)
    fixed_sha = sha256_file(fixed)
    repeat_fixed_sha = sha256_file(repeat_fixed)
    deterministic = {
        "dynamic": {"run1_sha256": dynamic_sha, "run2_sha256": repeat_dynamic_sha, "equal": dynamic_sha == repeat_dynamic_sha},
        "b1": {"run1_sha256": fixed_sha, "run2_sha256": repeat_fixed_sha, "equal": fixed_sha == repeat_fixed_sha},
        "key_check_equal": first["key_check"] == second["key_check"],
    }
    if not (deterministic["dynamic"]["equal"] and deterministic["b1"]["equal"]):
        problems.append(f"{stem}: the two exports differ")
    if not args.keep_repeat:
        repeat_dynamic.unlink(missing_ok=True)
        repeat_fixed.unlink(missing_ok=True)
        deterministic["run2_files"] = "deleted after the comparison"

    config_check = expected_config_check(model_id, first["resolved_config"])
    if config_check["result"] != "ok":
        problems.append(f"{stem}: config check: {config_check['problems']}")
    checkpoint = dict(first["checkpoint"])
    checkpoint.update({"hf_repo": HF_REPO, "hf_commit": HF_COMMIT, "hf_path": hf_path,
                       "expected_lfs_sha256": hf_sha256, "expected_bytes": hf_bytes})
    checkpoint.pop("path", None)
    key = first["key_check"]
    if key["strict_load"] != "ok" or key["missing"] or key["unexpected"] or key["shape_mismatch"]:
        problems.append(f"{stem}: key check {key}")

    log(f"{stem}: ONNX Runtime probe (CPU)")
    torch_out = np.load(probe_out)
    out_b1 = ort_run(fixed, probe, one_by_one=True)
    out_dynamic = ort_run(dynamic, probe, one_by_one=False)
    probe_result: dict[str, Any] = {
        "torch_output": f"probe/{probe_out.name}",
        "b1_onnx_vs_torch": compare(torch_out, out_b1),
        "dynamic_onnx_batch3_vs_torch": compare(torch_out, out_dynamic),
    }
    hf_name = f"vitpose-{size}-{FAMILIES[model_id]['hf_tag']}.onnx"
    hf_file = args.hf_onnx_dir / hf_name if args.hf_onnx_dir else None
    if hf_file is not None and hf_file.is_file():
        hf_actual = sha256_file(hf_file)
        hf_record: dict[str, Any] = {"file": hf_name, "sha256": hf_actual, "expected_sha256": HF_ONNX_SHA256.get(hf_name)}
        if hf_actual != HF_ONNX_SHA256.get(hf_name):
            hf_record["result"] = "skipped: the SHA-256 is not the intake value"
        else:
            hf_graph = read_graph(hf_file)
            out_hf = ort_run(hf_file, probe, one_by_one=False)
            hf_record.update({"opset": hf_graph["opset"], "producer": hf_graph["producer"],
                              "inputs": hf_graph["inputs"], "outputs": hf_graph["outputs"],
                              "nodes": hf_graph["graph"]["nodes"], "initializers": hf_graph["graph"]["initializers"],
                              "hf_vs_own_dynamic": compare(out_hf, out_dynamic),
                              "hf_vs_torch": compare(torch_out, out_hf)})
        probe_result["hf_onnx"] = hf_record
    else:
        probe_result["hf_onnx"] = {"file": hf_name, "result": "not on disk; not compared (no download)"}
    for label in ("b1_onnx_vs_torch", "dynamic_onnx_batch3_vs_torch"):
        result = probe_result[label]
        if result.get("max_abs_diff", 1.0) > 1e-3:
            problems.append(f"{stem}: {label} max abs diff {result.get('max_abs_diff')}")

    worker = {"worker_sha256": first["worker_sha256"], "vitae": first["vitae"], "versions": first["versions"],
              "export": first["export"], "runs": [{"record": run["record_file"], "seconds": run["seconds"]} for run in runs],
              "resolved_config": first["resolved_config"], "probe": first.get("probe")}
    steps = [
        {"step": "torch_onnx_export", "tool": "torch.onnx", "version": first["versions"]["torch"],
         "settings": {key_: first["export"][key_] for key_ in ("opset_version", "input_names", "output_names",
                                                              "dynamic_axes", "dummy_input", "other_arguments")},
         "input_sha256": checkpoint["sha256"], "output_sha256": dynamic_sha},
        {"step": "specialize_batch", "tool": "onnx_convert.batch", "version": onnx.__version__,
         "settings": {"batch_size": 1}, "input_sha256": dynamic_sha, "output_sha256": fixed_sha},
    ]
    run_time_shape = {"b1": [1, *out_b1.shape[1:]], "dynamic": list(out_dynamic.shape)}
    run_time_shape = {kind: [int(dim) for dim in shape] for kind, shape in run_time_shape.items()}
    entries = []
    for kind, path, batch, file_steps in (("dynamic", dynamic, None, steps[:1]), ("b1", fixed, 1, steps)):
        graph = read_graph(path)
        entry = {
            "file": path.name,
            "size": size,
            "size_id": stem,
            "kind": kind,
            "batch": batch,
            "precision": "fp32",
            "graph_sha256": dynamic_sha if kind == "dynamic" else fixed_sha,
            "bytes": path.stat().st_size,
            "config": config,
            "checkpoint": checkpoint,
            "docker_image_id": image["id"],
            "opset": graph["opset"],
            "ir_version": graph["ir_version"],
            "producer": graph["producer"],
            "inputs": graph["inputs"],
            "outputs": graph["outputs"],
            "output_shape_at_run_time": run_time_shape[kind],
            "output_shape_after_shape_inference": (output_dims_after_shape_inference(path) if kind == "b1"
                                                   else "not checked (dynamic graph)"),
            "key_check": key,
            "config_check": config_check,
            "deterministic": dict(deterministic[kind], key_check_equal=deterministic["key_check_equal"],
                                  run2_files=deterministic.get("run2_files", "kept in repeat/")),
            "graph": graph["graph"],
            "creation_steps": file_steps,
        }
        entries.append(entry)
    entries[0]["worker"] = worker
    entries[1]["probe"] = probe_result
    return entries, problems


def notes_for(files: list[dict[str, Any]]) -> list[str]:
    """Return the observations that are not failures."""
    notes = []
    symbolic = sorted({entry["file"] for entry in files
                       if any(isinstance(dim, str) for dim in entry["outputs"][0]["shape"][1:])})
    if symbolic:
        inferred = {entry["file"]: entry["output_shape_after_shape_inference"] for entry in files
                    if entry["kind"] == "b1"}
        notes.append("Intake row G5: the graph declares the output H and W as symbolic dims "
                     f"({sorted({dim for entry in files for dim in entry['outputs'][0]['shape'] if isinstance(dim, str) and dim != 'batch_size'})}), "
                     "as the HF ONNX files do. specialize_batch fixes only dim 0. The run-time shape is in "
                     "output_shape_at_run_time. ONNX shape inference with the declared output shape cleared "
                     f"(in memory, data_prop=True) gives: {inferred} (None: no shape). Files: " + ", ".join(symbolic))
    return notes


def export_family(model_id: str, args: argparse.Namespace, image: dict[str, Any], repo: dict[str, Any],
                  host: dict[str, Any], probe: np.ndarray, probe_record: dict[str, Any]) -> dict[str, Any]:
    family_dir = args.out_root / model_id
    for folder in ("records", "probe", "repeat"):
        (family_dir / folder).mkdir(parents=True, exist_ok=True)
    sizes = args.sizes
    for size in sizes:
        hf_path, hf_bytes, hf_sha256 = HF_PTH[(model_id, size)]
        local = args.weights_dir / Path(hf_path).name
        if not local.is_file():
            raise SystemExit(f"missing checkpoint {local.name} in --weights-dir")
        actual = sha256_file(local)
        if actual != hf_sha256 or local.stat().st_size != hf_bytes:
            raise SystemExit(f"{local.name}: SHA-256 {actual} or size is not the HF LFS value")
        log(f"{model_id}-{size}: checkpoint {local.name} matches the HF LFS SHA-256")
    if FAMILIES[model_id]["config"] == "created":
        configs = write_created_configs(family_dir / "cfg", sizes)
    else:
        configs = in_place_configs(sizes)
    probe_file = family_dir / "probe" / "probe_input.npy"
    np.save(probe_file, probe)
    probe_record = dict(probe_record, file=f"probe/{probe_file.name}", sha256=sha256_file(probe_file))

    files: list[dict[str, Any]] = []
    problems: list[str] = []
    started = time.perf_counter()
    for size in sizes:
        entries, size_problems = export_size(model_id, size, args, image, family_dir, configs[size], probe_file, probe)
        files += entries
        problems += size_problems
    try:
        (family_dir / "repeat").rmdir()
    except OSError:
        pass

    deviations = [
        "Interim export outside export_all.py, the Docker bridge, exports/ and build/ (user decision 2026-10-25).",
        "Scratch image vitae-keycheck:scratch (ViTAE clone at /vitae), not the /opt/vitae environment of the "
        "exporter image (plan O10, T12; not built yet).",
        f"Opset {args.opset} is pinned. easy_ViTPose export.py gives no opset, and the torch 1.9 default is 9. "
        "The HF ONNX files and the mmdeploy exports of this repository have opset 11.",
        "Choice: the input and output names are the easy_ViTPose names input_0 and output_0, with the axis name "
        "batch_size (the other families of this repository use the mmdeploy input name input).",
    ]
    if FAMILIES[model_id]["config"] == "created":
        deviations.append("The created configs of plan 4.4 are not in the repository yet. This script wrote them as "
                          "scratch files in cfg/, with _base_ at /vitae (the clone path of the scratch image) in "
                          "place of /root/workspace/vitae (plan step 5.5 b).")
    manifest = {
        "manifest_version": 1,
        "purpose": "Interim export for the sidecar parity of the spec change proposals only. Not a published "
                   "artifact. The real exports come after skellytracker merges the proposals.",
        "date": datetime.date.today().isoformat(),
        "model_id": model_id,
        "keypoint_count": FAMILIES[model_id]["keypoints"],
        "sizes": sizes,
        "batch": 1,
        "precision": "fp32",
        "upstream": {
            "vitae": {"repo": VITAE_REPO, "commit": VITAE_COMMIT, "clone_in_image": VITAE_ROOT},
            "weights": {"repo": f"huggingface.co/{HF_REPO}", "commit": HF_COMMIT},
            "export_reference": "easy_ViTPose bb98603 export.py (backbone and keypoint head, input_0, "
                                "output_0, dynamic axis batch_size)",
        },
        "docker_image": image,
        "docker_run": {"flags": "--rm --pull never --network none (no --gpus)",
                       "mounts": {"/repo": "repository, read-only", "/weights": "weights folder, read-only",
                                  "/cfg": "created configs, read-only (vitpose-coco25 only)",
                                  "/out": "family folder"},
                       "interpreter": "python3 -I -u -B"},
        "repo": repo,
        "host": host,
        "configs": configs,
        "probe": probe_record,
        "files": files,
        "deviations": deviations,
        "notes": notes_for(files),
        "problems": problems,
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(family_dir / "manifest.json", manifest)
    log(f"{model_id}: manifest written, {len(files)} files, {len(problems)} problems")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path)
    parser.add_argument("--hf-onnx-dir", type=Path)
    parser.add_argument("--models", default="vitpose-coco25,vitposepp-wholebody133")
    parser.add_argument("--sizes", default="s,b,l")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--keep-repeat", action="store_true")
    args = parser.parse_args()
    args.models = [item.strip() for item in args.models.split(",") if item.strip()]
    args.sizes = [item.strip() for item in args.sizes.split(",") if item.strip()]
    for model_id in args.models:
        if model_id not in FAMILIES:
            parser.error(f"unknown model {model_id}; known: {sorted(FAMILIES)}")
    for size in args.sizes:
        if size not in VITAE_SIZE:
            parser.error(f"unknown size {size}; known: {sorted(VITAE_SIZE)} (no h: plan T13)")
    args.weights_dir = args.weights_dir.resolve()
    args.out_root = args.out_root.resolve()
    for forbidden in (REPO / "exports", REPO / "build", REPO / "mmdeploy-convert" / "pth"):
        for path in (args.out_root, args.weights_dir):
            if path == forbidden.resolve() or forbidden.resolve() in path.parents:
                parser.error(f"do not use {forbidden.relative_to(REPO).as_posix()}/ for this script")
    if args.hf_onnx_dir is not None:
        args.hf_onnx_dir = args.hf_onnx_dir.resolve()
    return args


def main() -> int:
    args = parse_args()
    image = image_record(args.image)
    repo = repo_record()
    host = host_record()
    log(f"image {image['ref']} {image['id']}; repo {repo['commit'][:7]} ({repo['branch']})")
    probe, probe_record = probe_batch(args.coco_root.resolve() if args.coco_root else None)
    problems = []
    for model_id in args.models:
        manifest = export_family(model_id, args, image, repo, host, probe, probe_record)
        problems += manifest["problems"]
    for problem in problems:
        log(f"PROBLEM: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
