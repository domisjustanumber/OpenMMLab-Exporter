"""Shared host library of the top-down pose parity harness (sidecar change proposals, part 5).

This file uses ASD-STE100 Simplified Technical English.

Purpose. The parity runs of five change proposals use this library: ``affine-crop-arithmetic``,
``normalize-arithmetic``, ``simcc-score-rule``, ``pose-decode-flip-test`` and
``heatmap-decode-refinement`` (``plans/sidecar-proposal-<slug>.md``, part 5). The library does not run
the gates of the proposals. It gives the pieces that a gate script needs:

- the fixed image and person-box set (``pose_parity_boxes.json``, built by ``pose_parity_boxes.py``);
- the family table: the config, the checkpoint and the ONNX file of each family and size;
- the upstream dump: a job file, the image cache and the container run of
  ``pose_parity_mmpose_worker.py`` (mmpose 1.x, exporter image) or ``pose_parity_vitae_worker.py``
  (ViTAE mmpose 0.x, ``vitae-keycheck:scratch``), and a reader for the dump;
- the sidecar path on the host: the crop, the normalization, the ONNX run, the flip test, the decode
  and the unprojection, composed as a sidecar declares them. Switches select the current spec text or
  each proposed value. The proposed values come from the reference files
  ``plans/sidecar-reference-*.py``, which the library loads by path and records with their SHA-256;
- the export error: the upstream input tensor into the ONNX file, compared with the upstream outputs;
- checks without ONNX: the decode of the upstream decode input, the Inverse of the upstream crop-space
  keypoints, and the normalization sweep;
- comparison helpers: tensors (maximum, 99th percentile), crops, keypoints (per-point pixels in source
  coordinates) and OKS with the sigmas of the upstream dataset;
- a census of the decode branches in a dump (ties, the -1 rule, border cells), for the selection pass
  of the heatmap proposal.

Rules (``AGENTS.md``). The host has no torch. Each ONNX Runtime session comes from
``onnx_runtime.session.create_session`` (``ort.preload_dlls()`` first, D13). The library never sets
``CUDA_DEVICE_ORDER`` and it does not change the TF32 setting of the CUDA provider (D14). Before a
container with ``--gpus`` or a CUDA session, it takes the GPU lock: an atomic ``mkdir`` of the lock
folder, retried every 20 s, removed at the end (also on failure). The library writes no host path, no
host name and no user name into a result file. Paths in the results are relative to the work folder,
or container paths.

Python: the host interpreter of the repository (``uv run python``). The two workers are Python 3.8
files that run only in their containers.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCRIPTS = REPO / "notes" / "decisions" / "scripts"
PLANS = REPO / "plans"
BOXSET_CPU = SCRIPTS / "pose_parity_boxes.json"
"""The recorded default set (CPU size). ``pose_parity_boxes.py`` writes it."""

COCO_ROOT_DEFAULT = REPO.parent / "_datasets" / "coco_data" / "coco_val2017" / "coco"
WHOLEBODY_ANN_DEFAULT = REPO.parent / "_datasets" / "coco_wholebody" / "annotations" / "coco_wholebody_val_v1.0.json"
COCO_ANN_NAME = "person_keypoints_val2017.json"

MMPOSE_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
VITAE_IMAGE = "vitae-keycheck:scratch"
MMPOSE_WORKER = SCRIPTS / "pose_parity_mmpose_worker.py"
VITAE_WORKER = SCRIPTS / "pose_parity_vitae_worker.py"
JOB_FORMAT = "pose-parity-job-1"
DUMP_FORMAT = "pose-parity-dump-1"

ENV_INTERIM = "POSE_PARITY_INTERIM"
ENV_WEIGHTS = "POSE_PARITY_WEIGHTS"
ENV_WORK = "POSE_PARITY_WORK"
ENV_GPU_LOCK = "POSE_PARITY_GPU_LOCK"
"""Environment variables that can give the scratch folders. The scripts hold no host path."""

GPU_LOCK_POLL_SECONDS = 20.0

REFERENCE_FILES = {
    "affine": "sidecar-reference-pre_resize_affine_person_crop.py",
    "normalize": "sidecar-reference-pre_normalize.py",
    "simcc": "sidecar-reference-post_pose_decode_simcc.py",
    "heatmap": "sidecar-reference-post_pose_decode_heatmap.py",
    "flip": "sidecar-reference-post_pose_flip_test.py",
}
"""The reference files of the five proposals (part 3 of each proposal)."""

REFERENCE_AFFINE_REPO_PATH = "plans/" + REFERENCE_FILES["affine"]
"""The repository path of the affine crop reference file (the workers load it from ``/repo``)."""

BOX_RULES = ("f32_xyxy", "f64_xyxy", "coco_xywh")
"""How the person box goes to each side (see :func:`box_inputs`)."""

CROP_MODES = ("current_f64", "current_f32", "direct", "pixel_std_200")
INVERSE_MODES = ("closed_form", "inverse_m")
NORMALIZE_MODES = ("host_f32", "reference_r", "vitae_order_f32")
SCORE_RULES = ("min", "legacy_softmax_mean", "raw_mean")
REFINEMENTS = ("quarter_offset", "none", "legacy")
SAVE_LEVELS = ("all", "standard", "minimal")

IMAGENET_MEAN_UNIT = (0.485, 0.456, 0.406)
IMAGENET_STD_UNIT = (0.229, 0.224, 0.225)

COCO17_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    """SHA-256 of the dtype, the shape and the bytes of an array (the same rule as the workers)."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def to_plain(value: Any) -> Any:
    """Return *value* as plain JSON data."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(to_plain(payload), indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def folder_from(value: str | Path | None, env: str, label: str, required: bool = True) -> Path | None:
    """Return a folder from an argument or from an environment variable."""
    if value is None:
        value = os.environ.get(env)
    if value is None:
        if required:
            raise SystemExit(f"give {label} (option) or set the environment variable {env}")
        return None
    return Path(value).resolve()


def check_outside_repo(path: Path, label: str) -> None:
    """Stop when *path* is in the repository (``exports/``, ``build/`` and the source tree stay clean)."""
    resolved = Path(path).resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise SystemExit(f"{label} must be outside the repository: the harness writes only scratch files")


def git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def repo_record(files: Iterable[Path] = ()) -> dict[str, Any]:
    """The commit, the branch and the SHA-256 and git state of the harness files."""
    status = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    changed = {line[3:].strip() for line in status}
    record: dict[str, Any] = {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                              "files": {}}
    names = [Path(__file__), MMPOSE_WORKER, VITAE_WORKER, SCRIPTS / "pose_parity.py",
             SCRIPTS / "pose_parity_boxes.py", *files]
    for path in names:
        path = Path(path)
        if not path.is_file():
            continue
        relative = path.resolve().relative_to(REPO).as_posix()
        tracked = bool(git("ls-files", relative))
        state = "untracked" if not tracked else ("modified" if relative in changed else "committed")
        record["files"][relative] = {"sha256": sha256_file(path), "git": state}
    return record


def host_record() -> dict[str, Any]:
    import cv2
    import onnxruntime as ort

    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "onnxruntime": ort.__version__}


# ---------------------------------------------------------------------------
# Reference files
# ---------------------------------------------------------------------------


@dataclass
class Reference:
    """One reference file of a proposal, loaded by path."""

    name: str
    module: Any
    path: str
    sha256: str


def load_references(plans_dir: Path = PLANS) -> dict[str, Reference]:
    """Load the five reference files with ``importlib.util.spec_from_file_location``."""
    refs = {}
    for name, file_name in REFERENCE_FILES.items():
        path = Path(plans_dir) / file_name
        if not path.is_file():
            raise SystemExit(f"missing reference file {file_name} in {plans_dir.name}/")
        spec = importlib.util.spec_from_file_location(f"pose_parity_reference_{name}", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        try:
            relative = path.resolve().relative_to(REPO).as_posix()
        except ValueError:
            relative = path.name
        refs[name] = Reference(name, module, relative, sha256_file(path))
    return refs


def references_record(refs: Mapping[str, Reference]) -> dict[str, Any]:
    return {name: {"path": ref.path, "sha256": ref.sha256} for name, ref in refs.items()}


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilyInfo:
    """One pose family of the harness."""

    family: str
    upstream: str
    """``mmpose1`` (exporter image) or ``vitae`` (``vitae-keycheck:scratch``)."""
    decode: str
    """``simcc`` or ``heatmap``."""
    keypoints: int
    sizes: tuple[str, ...]
    onnx_source: str
    """``interim`` (the interim exports of 2026-10-25) or ``rtmw_old_id`` (the RTMW exports of 2026-10-21)."""
    proposed_crop: str
    """The ``crop_policy.arithmetic`` of the proposal: ``direct`` (mmpose 1.x) or ``pixel_std_200`` (ViTAE)."""
    shift_heatmap: bool | None
    """The proposed ``pose.decode.flip_test.shift_heatmap`` (heatmap only)."""
    body_indices: tuple[int, ...]
    """The model indices of the 17 COCO body points, in COCO order (for the body OKS)."""
    oks_exclude: tuple[str, ...] = ()
    """Point names with no published OKS sigma (the OKS leaves them out)."""
    interim_dir: str = ""

    @property
    def image(self) -> str:
        return MMPOSE_IMAGE if self.upstream == "mmpose1" else VITAE_IMAGE

    @property
    def worker(self) -> Path:
        return MMPOSE_WORKER if self.upstream == "mmpose1" else VITAE_WORKER


COCO25_BODY = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18)
"""The COCO-17 points of the 25-point set (easy_ViTPose order; index 5 is neck, index 14 is hip)."""

FAMILIES: dict[str, FamilyInfo] = {
    "rtmpose-halpe26": FamilyInfo(
        "rtmpose-halpe26", "mmpose1", "simcc", 26, ("t", "s", "m-256", "l-256", "m-384", "l-384", "x"),
        "interim", "direct", None, tuple(range(17)), interim_dir="rtmpose-halpe26"),
    "dwpose-wholebody133-ubody": FamilyInfo(
        "dwpose-wholebody133-ubody", "mmpose1", "simcc", 133, ("t", "s", "m", "l-256", "l-384"),
        "interim", "direct", None, tuple(range(17)), interim_dir="dwpose-wholebody133-ubody"),
    "rtmw-wholebody133": FamilyInfo(
        "rtmw-wholebody133", "mmpose1", "simcc", 133, ("m", "l-256", "x-256", "l-384", "x-384"),
        "rtmw_old_id", "direct", None, tuple(range(17))),
    "vitpose-coco25": FamilyInfo(
        "vitpose-coco25", "vitae", "heatmap", 25, ("s", "b", "l"), "interim", "pixel_std_200", True,
        COCO25_BODY, ("neck", "hip"), interim_dir="vitpose-coco25"),
    "vitposepp-wholebody133": FamilyInfo(
        "vitposepp-wholebody133", "vitae", "heatmap", 133, ("s", "b", "l"), "interim", "pixel_std_200", True,
        tuple(range(17)), interim_dir="vitposepp-wholebody133"),
}

RTMW_OLD_ID_ONNX = "exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody-{size}_b1_fp32.onnx"
RTMW_OLD_ID_CREATION = "build/raw/rtmw-wholebody-{size}_b1_fp32.creation.json"
"""The RTMW exports of 2026-10-21 (old id ``rtmw-wholebody``), read only. The creation record gives the
SHA-256 of the checkpoint, of the config and of the graph of each file."""


@dataclass
class RunSpec:
    """Everything that one upstream dump and one host run of a family and size need."""

    family: FamilyInfo
    size: str
    input_hw: tuple[int, int]
    config_container: str
    config_sha256: str | None
    config_repo: str | None
    checkpoint_container: str
    checkpoint_name: str
    checkpoint_sha256: str | None
    onnx_path: Path
    onnx_label: str
    onnx_sha256: str | None
    weights_dir: Path | None
    cfg_dir: Path | None = None
    base_config_container: str | None = None
    base_config_sha256: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.family.family}-{self.size}"

    def record(self) -> dict[str, Any]:
        return {
            "family": self.family.family,
            "size": self.size,
            "input_hw": list(self.input_hw),
            "upstream": self.family.upstream,
            "image": self.family.image,
            "config": self.config_container,
            "config_sha256": self.config_sha256,
            "config_repo": self.config_repo,
            "base_config": self.base_config_container,
            "base_config_sha256": self.base_config_sha256,
            "checkpoint": self.checkpoint_container,
            "checkpoint_sha256": self.checkpoint_sha256,
            "onnx": self.onnx_label,
            "onnx_sha256": self.onnx_sha256,
            "notes": self.notes,
        }


def resolve_run(family: str, size: str, interim_root: Path | None, weights_root: Path | None) -> RunSpec:
    """Return the run spec of one family and size.

    ``interim_root`` holds the interim export folders (one folder for each family, each with
    ``manifest.json``). ``weights_root`` holds ``mmpose/`` and ``vitpose/``. The RTMW family needs
    neither: its ONNX files are the old-id exports in ``exports/`` and its checkpoints are in the image.
    """
    if family not in FAMILIES:
        raise SystemExit(f"unknown family {family}; known: {sorted(FAMILIES)}")
    info = FAMILIES[family]
    if size not in info.sizes:
        raise SystemExit(f"unknown size {size} for {family}; known: {list(info.sizes)}")
    if info.onnx_source == "rtmw_old_id":
        from rtmw.identity import BY_SIZE

        identity = BY_SIZE[size]
        creation_path = REPO / RTMW_OLD_ID_CREATION.format(size=size)
        expected: dict[str, Any] = {}
        if creation_path.is_file():
            creation = read_json(creation_path)
            inputs = creation.get("export_key_inputs", {})
            expected = {"checkpoint": inputs.get("checkpoint_sha256"), "config": inputs.get("model_cfg_sha256"),
                        "graph": creation.get("raw_sha256")}
        config_repo = identity.model_cfg_path.resolve().relative_to(REPO).as_posix()
        config_now = sha256_file(identity.model_cfg_path)
        notes = ["ONNX: the RTMW export of 2026-10-21 with the old id rtmw-wholebody (read only).",
                 "Checkpoint: /data/pth in the exporter image (the image holds the RTMW weights)."]
        if expected.get("config") and expected["config"] != config_now:
            notes.append("The config SHA-256 of the creation record differs from the committed config.")
        onnx_path = REPO / RTMW_OLD_ID_ONNX.format(size=size)
        return RunSpec(
            family=info, size=size, input_hw=(identity.input_height, identity.input_width),
            config_container="/repo/" + config_repo, config_sha256=config_now, config_repo=config_repo,
            checkpoint_container="/data/pth/" + identity.weights, checkpoint_name=identity.weights,
            checkpoint_sha256=expected.get("checkpoint"), onnx_path=onnx_path,
            onnx_label=RTMW_OLD_ID_ONNX.format(size=size), onnx_sha256=expected.get("graph"), weights_dir=None,
            notes=notes)
    if interim_root is None:
        raise SystemExit(f"{family} needs the interim export folder (--interim or {ENV_INTERIM})")
    manifest_path = Path(interim_root) / info.interim_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing {info.interim_dir}/manifest.json in the interim export folder")
    manifest = read_json(manifest_path)
    if info.upstream == "mmpose1":
        entries = [item for item in manifest["files"] if item.get("size_key") == size and item.get("kind") == "b1"]
        if len(entries) != 1:
            raise SystemExit(f"{family} {size}: {len(entries)} b1 entries in the manifest")
        entry = entries[0]
        config_repo = entry["model_cfg"]["path"]
        checkpoint = entry["checkpoint"]
        weights_dir = Path(weights_root) / "mmpose" if weights_root else None
        if weights_dir is None:
            raise SystemExit(f"{family} needs the weights folder (--weights or {ENV_WEIGHTS})")
        return RunSpec(
            family=info, size=size, input_hw=tuple(entry["input_size_hw"]),
            config_container="/repo/" + config_repo, config_sha256=entry["model_cfg"]["sha256"],
            config_repo=config_repo, checkpoint_container="/weights/" + checkpoint["name"],
            checkpoint_name=checkpoint["name"], checkpoint_sha256=checkpoint["sha256"],
            onnx_path=Path(interim_root) / info.interim_dir / entry["file"],
            onnx_label=f"<interim>/{info.interim_dir}/{entry['file']}", onnx_sha256=entry["graph_sha256"],
            weights_dir=weights_dir,
            notes=["ONNX: the interim export of 2026-10-25 (fp32, batch 1, not a published artifact)."])
    entries = [item for item in manifest["files"] if item.get("size") == size and item.get("kind") == "b1"]
    if len(entries) != 1:
        raise SystemExit(f"{family} {size}: {len(entries)} b1 entries in the manifest")
    entry = entries[0]
    config = manifest["configs"][size]
    checkpoint = entry["checkpoint"]
    weights_dir = Path(weights_root) / "vitpose" if weights_root else None
    if weights_dir is None:
        raise SystemExit(f"{family} needs the weights folder (--weights or {ENV_WEIGHTS})")
    base = config.get("base") or {}
    cfg_dir = Path(interim_root) / info.interim_dir / "cfg" if base else None
    shape = entry["inputs"][0]["shape"]
    return RunSpec(
        family=info, size=size, input_hw=(int(shape[2]), int(shape[3])),
        config_container=config["container_path"], config_sha256=config["sha256"], config_repo=None,
        checkpoint_container="/weights/" + checkpoint["name"], checkpoint_name=checkpoint["name"],
        checkpoint_sha256=checkpoint["sha256"], onnx_path=Path(interim_root) / info.interim_dir / entry["file"],
        onnx_label=f"<interim>/{info.interim_dir}/{entry['file']}", onnx_sha256=entry["graph_sha256"],
        weights_dir=weights_dir, cfg_dir=cfg_dir, base_config_container=base.get("container_path"),
        base_config_sha256=base.get("sha256"),
        notes=["ONNX: the interim export of 2026-10-25 (fp32, batch 1, not a published artifact).",
               "Config: " + config.get("kind", "")])


# ---------------------------------------------------------------------------
# Box set and box rules
# ---------------------------------------------------------------------------


def load_boxset(path: Path = BOXSET_CPU) -> dict[str, Any]:
    data = read_json(path)
    if data.get("format") != "pose-parity-boxes-1":
        raise SystemExit(f"{Path(path).name} is not a pose-parity-boxes-1 file")
    return data


def select_persons(
    boxset: Mapping[str, Any],
    *,
    limit: int | None = None,
    person_ids: Sequence[str] | None = None,
    classes: Sequence[str] | None = None,
    synthetic: bool = True,
) -> list[dict[str, Any]]:
    """Select persons of a box set. The order is the order of the set."""
    persons = list(boxset["persons"])
    if person_ids:
        wanted = list(person_ids)
        by_id = {person["person_id"]: person for person in persons}
        missing = [pid for pid in wanted if pid not in by_id]
        if missing:
            raise SystemExit(f"unknown person ids: {missing}")
        persons = [by_id[pid] for pid in wanted]
    if classes:
        wanted_classes = set(classes)
        persons = [person for person in persons if wanted_classes & set(person["classes"])]
    if not synthetic:
        persons = [person for person in persons if not person.get("synthetic")]
    if limit is not None:
        persons = persons[:limit]
    return persons


def box_inputs(person: Mapping[str, Any], rule: str) -> dict[str, Any]:
    """Return the box that each side gets, for one person and one box rule.

    ``source_xyxy`` is the float64 source box: ``(x, y, x + w, y + h)`` of the COCO ``xywh`` box, or the
    decimal values of a synthetic box.

    - ``f32_xyxy`` (default; affine-crop-arithmetic part 5): the canonical box is
      ``float32(source_xyxy)``. mmpose gets it as a float32 array. ViTAE gets
      ``[x1, y1, x2 - x1, y2 - y1]`` in float64 from the float32 values (as its eval pipeline reads a
      detection file). The host gets the float32 values.
    - ``f64_xyxy``: mmpose gets ``float32(source_xyxy)``. ViTAE gets ``[x1, y1, x2 - x1, y2 - y1]`` in
      float64 from the float64 source values. The host gets the float64 source values (the ``direct``
      arithmetic rounds them to float32 itself; ``pixel_std_200`` keeps float64).
    - ``coco_xywh`` (heatmap-decode-refinement part 5): ViTAE gets the COCO ``xywh`` box unchanged. The
      host gets ``(x, y, x + w, y + h)`` in float64. mmpose gets ``float32`` of that box. A synthetic box
      has no COCO box: its ``xywh`` is ``[x1, y1, x2 - x1, y2 - y1]`` of the decimal values.
    """
    if rule not in BOX_RULES:
        raise SystemExit(f"unknown box rule {rule}; known: {BOX_RULES}")
    source = [float(value) for value in person["source_xyxy"]]
    f32 = [float(np.float32(value)) for value in source]
    if rule == "f32_xyxy":
        x1, y1, x2, y2 = f32
        return {"rule": rule, "mmpose_xyxy_f32": f32, "vitae_xywh_f64": [x1, y1, x2 - x1, y2 - y1], "host_xyxy": f32}
    if rule == "f64_xyxy":
        x1, y1, x2, y2 = source
        return {"rule": rule, "mmpose_xyxy_f32": f32, "vitae_xywh_f64": [x1, y1, x2 - x1, y2 - y1],
                "host_xyxy": source}
    xywh = person.get("bbox_xywh")
    if xywh is None:
        x1, y1, x2, y2 = source
        xywh = [x1, y1, x2 - x1, y2 - y1]
    x, y, w, h = (float(value) for value in xywh)
    host = [x, y, x + w, y + h]
    return {"rule": rule, "mmpose_xyxy_f32": [float(np.float32(value)) for value in host],
            "vitae_xywh_f64": [x, y, w, h], "host_xyxy": host}


# ---------------------------------------------------------------------------
# Image cache and sweep image
# ---------------------------------------------------------------------------


class ImageCache:
    """Host-decoded COCO images (``cv2.imread``, BGR uint8) as ``.npy`` files in ``<work>/images/``.

    The workers read the same arrays, so the JPEG decoder of the container is not a cause of a
    difference. The worker can also decode each JPEG itself and record if it is equal (decode check).
    """

    def __init__(self, work: Path, coco_root: Path):
        self.folder = Path(work) / "images"
        self.coco_root = Path(coco_root)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "index.json"
        self.index: dict[str, Any] = read_json(self.index_path) if self.index_path.is_file() else {}

    def path(self, image_id: int) -> Path:
        return self.folder / f"{int(image_id):012d}.npy"

    def ensure(self, images: Mapping[int, str]) -> dict[int, dict[str, Any]]:
        """Decode the missing images. Return ``{image_id: {"npy", "sha256", "shape"}}``."""
        import cv2

        result = {}
        changed = False
        for image_id, file_name in sorted(images.items()):
            key = str(int(image_id))
            path = self.path(image_id)
            if not path.is_file() or key not in self.index:
                source = self.coco_root / "images" / "val2017" / file_name
                image = cv2.imread(str(source), cv2.IMREAD_COLOR)
                if image is None:
                    raise SystemExit(f"cannot read COCO image {file_name}")
                np.save(path, image)
                self.index[key] = {"file_name": file_name, "sha256": sha256_array(image), "shape": list(image.shape),
                                   "decoder": f"cv2.imread (OpenCV {cv2.__version__}, host)"}
                changed = True
            result[int(image_id)] = {"npy": path.name, **self.index[key]}
        if changed:
            write_json(self.index_path, self.index)
        return result

    def load(self, image_id: int) -> np.ndarray:
        return np.load(self.path(image_id))


def sweep_image() -> np.ndarray:
    """The sweep image of normalize-arithmetic part 5 (gate 1): 16 x 16 x 3 uint8.

    Each channel holds each byte value 0 to 255 one time, in a different order: channel 0 in
    increasing order, channel 1 in decreasing order, channel 2 in the order ``(167 * k) mod 256``.
    """
    k = np.arange(256)
    channels = [k, 255 - k, (167 * k) % 256]
    image = np.stack([np.asarray(channel, dtype=np.uint8).reshape(16, 16) for channel in channels], axis=-1)
    for channel in range(3):
        assert np.array_equal(np.sort(image[..., channel].ravel()), np.arange(256, dtype=np.uint8))
    return np.ascontiguousarray(image)


# ---------------------------------------------------------------------------
# GPU lock and Docker
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def gpu_lock(path: Path | None, poll_seconds: float = GPU_LOCK_POLL_SECONDS) -> Iterator[None]:
    """Hold the GPU lock: an atomic ``mkdir`` of *path*, retried every *poll_seconds*.

    The lock folder stays empty. The context removes it at the end, also on an error.
    """
    if path is None:
        raise SystemExit(f"a GPU job needs the GPU lock folder (--gpu-lock or {ENV_GPU_LOCK})")
    lock = Path(path)
    waited = 0.0
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if waited == 0.0:
                log("GPU lock is held by another job; waiting")
            time.sleep(poll_seconds)
            waited += poll_seconds
    log(f"GPU lock taken (waited {waited:.0f} s)")
    try:
        yield
    finally:
        try:
            os.rmdir(lock)
            log("GPU lock released")
        except OSError as error:
            log(f"GPU lock: removal failed: {error}")


def image_record(image: str) -> dict[str, Any]:
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .Id}} {{json .RepoDigests}}", image],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"the image {image} is not available locally. This harness does not pull an image.")
    image_id, digests = result.stdout.strip().split(" ", 1)
    return {"ref": image, "id": json.loads(image_id), "repo_digests": json.loads(digests)}


def docker_command(image: str, mounts: Sequence[tuple[Path, str, bool]], worker: str, arguments: Sequence[str],
                   gpus: bool) -> list[str]:
    command = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--shm-size", "2g",
               "--entrypoint", "python3", "-w", "/tmp",
               "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    if gpus:
        command += ["--gpus", "all"]
    for host_path, container_path, read_only in mounts:
        command += ["-v", f"{Path(host_path).resolve()}:{container_path}" + (":ro" if read_only else "")]
    command += [image, "-I", "-u", "-B", worker, *arguments]
    return command


def command_record(image: str, mounts: Sequence[tuple[Path, str, bool]], gpus: bool) -> str:
    """The docker command with placeholders in place of the host paths."""
    parts = ["docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 -w /tmp"]
    if gpus:
        parts.append("--gpus all")
    for _, container_path, read_only in mounts:
        parts.append(f"-v <{container_path.strip('/')}>:{container_path}" + (":ro" if read_only else ""))
    parts.append(f"{image} -I -u -B <worker> --job /job/job.json --out /job/upstream")
    return " ".join(parts)


def run_container(command: Sequence[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        process = subprocess.Popen(list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            lines.append(line.rstrip("\n"))
            print("    " + line, end="", flush=True)
        code = process.wait()
    return {"exit_code": code, "seconds": round(time.perf_counter() - started, 1), "tail": lines[-40:]}


# ---------------------------------------------------------------------------
# Upstream dumps
# ---------------------------------------------------------------------------


def run_folder(work: Path, run: RunSpec, label: str) -> Path:
    return Path(work) / "runs" / f"{run.key}-{label}"


def build_job(run: RunSpec, persons: Sequence[Mapping[str, Any]], images: Mapping[int, Mapping[str, Any]], *,
              box_rule: str, device: str, modes: Sequence[str], save: str, decode_check: bool,
              sweep: bool, boxset_record: Mapping[str, Any], reference_crop: bool = True) -> dict[str, Any]:
    if save not in SAVE_LEVELS:
        raise SystemExit(f"unknown save level {save}")
    if device not in ("cpu", "cuda"):
        raise SystemExit("device must be cpu or cuda")
    if run.family.upstream == "vitae" and device != "cpu":
        raise SystemExit("the ViTAE image has torch 1.9.0+cpu: use --device cpu")
    job_persons = []
    for index, person in enumerate(persons):
        boxes = box_inputs(person, box_rule)
        image = images[int(person["image_id"])]
        job_persons.append({
            "index": index,
            "person_id": person["person_id"],
            "image_id": int(person["image_id"]),
            "annotation_id": person.get("annotation_id"),
            "file_name": image["file_name"],
            "image_npy": "/images/" + image["npy"],
            "image_sha256": image["sha256"],
            "bbox_xyxy_f32": boxes["mmpose_xyxy_f32"],
            "bbox_xywh_f64": boxes["vitae_xywh_f64"],
            "host_xyxy": boxes["host_xyxy"],
            "synthetic": bool(person.get("synthetic")),
        })
    return {
        "format": JOB_FORMAT,
        "created_utc": utc_now(),
        "family": run.family.family,
        "size_key": run.size,
        "upstream": run.family.upstream,
        "config": run.config_container,
        "config_sha256": run.config_sha256,
        "base_config": run.base_config_container,
        "base_config_sha256": run.base_config_sha256,
        "checkpoint": run.checkpoint_container,
        "checkpoint_sha256": run.checkpoint_sha256,
        "device": device,
        "modes": list(modes),
        "save": save,
        "box_rule": box_rule,
        "coco_images": "/coco" if decode_check else None,
        "sweep": "sweep.npy" if sweep else None,
        "check_image_sha256": True,
        "reference_crop": {
            "path": "/repo/" + REFERENCE_AFFINE_REPO_PATH, "arithmetic": run.family.proposed_crop,
            "target_hw": list(run.input_hw), "expand_ratio": 1.25,
            "purpose": "the reference crop with the OpenCV of the container (separates the arithmetic from "
                       "the OpenCV version of the host)"} if reference_crop else None,
        "boxset": dict(boxset_record),
        "run": run.record(),
        "persons": job_persons,
    }


def run_dump(run: RunSpec, job: Mapping[str, Any], folder: Path, *, coco_root: Path, work: Path,
             gpu_lock_path: Path | None) -> dict[str, Any]:
    """Write the job, run the worker container and check the dump. Return the dump record."""
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "job.json", job)
    if job.get("sweep"):
        np.save(folder / "sweep.npy", sweep_image())
    upstream = folder / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    mounts: list[tuple[Path, str, bool]] = [(REPO, "/repo", True), (Path(work) / "images", "/images", True),
                                            (folder, "/job", False)]
    if run.weights_dir is not None:
        mounts.append((run.weights_dir, "/weights", True))
    if run.cfg_dir is not None:
        mounts.append((run.cfg_dir, "/cfg", True))
    if job.get("coco_images"):
        mounts.append((Path(coco_root) / "images" / "val2017", "/coco", True))
    worker = "/repo/" + run.family.worker.relative_to(REPO).as_posix()
    gpus = job["device"] == "cuda"
    command = docker_command(run.family.image, mounts, worker, ["--job", "/job/job.json", "--out", "/job/upstream"],
                             gpus)
    context = gpu_lock(gpu_lock_path) if gpus else contextlib.nullcontext()
    with context:
        result = run_container(command, upstream / "worker.log")
    if result["exit_code"] != 0:
        raise SystemExit(f"the worker failed (exit {result['exit_code']}):\n" + "\n".join(result["tail"]))
    dump = read_json(upstream / "dump.json")
    write_json(folder / "run.json", {
        "created_utc": utc_now(),
        "docker_run": command_record(run.family.image, mounts, gpus),
        "image": image_record(run.family.image),
        "seconds": result["seconds"],
        "repo": repo_record(),
        "run": run.record(),
    })
    return dump


class Dump:
    """An upstream dump: ``dump.json`` and its arrays (read with ``mmap_mode='r'``)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.upstream = self.folder / "upstream"
        self.meta = read_json(self.upstream / "dump.json")
        if self.meta.get("format") != DUMP_FORMAT:
            raise SystemExit(f"{self.upstream.name}/dump.json is not a {DUMP_FORMAT} dump")
        self.job = read_json(self.folder / "job.json")
        self._cache: dict[str, np.ndarray] = {}

    @property
    def upstream_kind(self) -> str:
        return self.meta["upstream"]

    @property
    def persons(self) -> list[dict[str, Any]]:
        return self.meta["persons"]

    @property
    def modes(self) -> list[str]:
        return list(self.meta["modes"])

    def has(self, name: str) -> bool:
        return name in self.meta["arrays"]

    def array(self, name: str) -> np.ndarray:
        if name not in self._cache:
            record = self.meta["arrays"].get(name)
            if record is None:
                raise KeyError(f"the dump has no array {name} (save level {self.meta.get('save')})")
            self._cache[name] = np.load(self.upstream / record["file"], mmap_mode="r")
        return self._cache[name]

    def keypoint_names(self) -> list[str]:
        return list(self.meta["dataset_meta"]["keypoint_names"])

    def flip_pairs_named(self) -> list[list[str]]:
        """The flip pairs of the upstream metainfo, as name pairs (the sidecar form: each pair one time).

        mmpose 1.x gives ``flip_indices`` (and ``flip_pairs`` in both orders); ViTAE gives ``flip_pairs``
        one time and ``flip_index``. The pairs come from the indices when they exist.
        """
        names = self.keypoint_names()
        meta = self.meta["dataset_meta"]
        indices = meta.get("flip_indices")
        if indices is not None:
            pairs = [[index, int(partner)] for index, partner in enumerate(indices) if int(partner) > index]
        else:
            seen: set[tuple[int, int]] = set()
            pairs = []
            for a, b in meta.get("flip_pairs") or []:
                key = (min(int(a), int(b)), max(int(a), int(b)))
                if key not in seen:
                    seen.add(key)
                    pairs.append([key[0], key[1]])
        return [[names[int(a)], names[int(b)]] for a, b in pairs]

    def sigmas(self) -> np.ndarray | None:
        sigmas = self.meta["dataset_meta"].get("sigmas")
        return None if sigmas is None else np.asarray(sigmas, dtype=np.float64)

    def geometry(self, index: int) -> dict[str, Any]:
        """The upstream crop geometry of one person: centre, crop size in pixels, ``M``."""
        person = self.persons[index]
        if self.upstream_kind == "mmpose1":
            center = person["input_center"]
            scale = person["input_scale"]
        else:
            center = person["center"]
            scale = [float(np.float32(value) * np.float32(200.0)) for value in person["scale"]]
        return {"center": [float(value) for value in center], "crop_w": float(scale[0]), "crop_h": float(scale[1]),
                "matrix": person["warp"]["matrix"]}

    def crop_bgr(self, index: int, name: str = "crop") -> np.ndarray:
        """The upstream crop (``crop``) or the container reference crop (``crop_reference``) as HWC BGR."""
        crop = np.asarray(self.array(name)[index])
        return np.ascontiguousarray(crop[..., ::-1]) if self.upstream_kind == "vitae" else np.ascontiguousarray(crop)

    def outputs(self, mode: str, index: int, which: str = "raw") -> tuple[np.ndarray, ...]:
        """Upstream outputs of one person as a tuple: (simcc_x, simcc_y) or (heatmap,).

        ``which``: ``raw`` (pass 1), ``raw_flip`` (pass 2), ``back`` (flip-back of pass 2) or ``decode``
        (the decode input: the average with the flip test, pass 1 without it).
        """
        prefix = f"{mode}."
        if self.meta["family"] in FAMILIES and FAMILIES[self.meta["family"]].decode == "simcc":
            names = {"raw": ("raw_x", "raw_y"), "raw_flip": ("raw_x_flip", "raw_y_flip"),
                     "back": ("back_x", "back_y"), "decode": ("decode_x", "decode_y")}[which]
            if which == "decode" and mode == "noflip":
                names = ("raw_x", "raw_y")
        else:
            names = {"raw": ("raw",), "raw_flip": ("raw_flip",), "back": ("back",), "decode": ("decode_in",)}[which]
            if which == "decode" and mode == "noflip":
                names = ("raw",)
        return tuple(np.asarray(self.array(prefix + name)[index]) for name in names)


# ---------------------------------------------------------------------------
# Sidecar path on the host
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SidecarSpec:
    """The sidecar values of one host run. Each switch selects the current text or a proposed value.

    - ``crop``: ``current_f64`` and ``current_f32`` are the current pseudocode of
      ``pre.resize.affine_person_crop`` (exact math: ``h = w * (T_h / T_w)``, ``M`` from the ``(w, h)``
      box) in float64 or with float32 values. ``direct`` and ``pixel_std_200`` are the proposed
      ``crop_policy.arithmetic`` values (reference file).
    - ``inverse``: ``inverse_m`` is the current Inverse (the inverse of the ``M`` of the crop).
      ``closed_form`` is the proposed Inverse (reference ``unproject``).
    - ``normalize``: ``host_f32`` is the exporter host (``onnx_runtime.preprocess.make_normalizer``,
      the mmengine float32 form); ``reference_r`` is the proposed reference value (float64, then one
      rounding); ``vitae_order_f32`` is ``(p / 255 - m) / s`` in float32 (the ViTAE order). The current
      text has no arithmetic: ``host_f32`` is the reading of this exporter.
    - ``flip_test``: False is the current text (one pass). True is the proposed ``post.pose.flip_test``
      with the flip pairs of the upstream metainfo and ``shift_heatmap``.
    - ``score_rule`` (SimCC): ``min`` is the proposed vNEXT rule; ``legacy_softmax_mean`` is the legacy
      row (the skellytracker host); ``raw_mean`` is the rtmlib rule (for comparison only).
      ``low_score_rule`` switches the -1 rule (vNEXT) on or off.
    - ``refinement`` (heatmap): ``quarter_offset`` or ``none`` (proposed values), or ``legacy`` (the
      current text: the peak cell, no -1 rule, no refinement).
    """

    crop: str = "direct"
    inverse: str = "closed_form"
    normalize: str = "host_f32"
    flip_test: bool = True
    shift_heatmap: bool | None = None
    score_rule: str = "min"
    low_score_rule: bool = True
    refinement: str = "quarter_offset"
    expand_ratio: float = 1.25
    interpolation: str = "linear"
    pad_value: float = 0.0

    def check(self) -> None:
        for value, allowed, label in ((self.crop, CROP_MODES, "crop"), (self.inverse, INVERSE_MODES, "inverse"),
                                      (self.normalize, NORMALIZE_MODES, "normalize"),
                                      (self.score_rule, SCORE_RULES, "score_rule"),
                                      (self.refinement, REFINEMENTS, "refinement")):
            if value not in allowed:
                raise SystemExit(f"unknown {label} {value!r}; known: {allowed}")

    def label(self) -> str:
        parts = [self.crop, self.inverse, self.normalize, "flip" if self.flip_test else "noflip"]
        return "-".join(parts)


def proposed_spec(family: FamilyInfo) -> SidecarSpec:
    """The sidecar of the family under the five proposals (the target of the parity runs)."""
    return SidecarSpec(crop=family.proposed_crop, inverse="closed_form", normalize="host_f32", flip_test=True,
                       shift_heatmap=family.shift_heatmap, score_rule="min", low_score_rule=True,
                       refinement="quarter_offset")


def current_spec(family: FamilyInfo) -> SidecarSpec:
    """The sidecar of the family under the current spec text (skellytracker 9e6dc58)."""
    return SidecarSpec(crop="current_f64", inverse="inverse_m", normalize="host_f32", flip_test=False,
                       shift_heatmap=family.shift_heatmap, score_rule="legacy_softmax_mean", low_score_rule=False,
                       refinement="legacy")


@dataclass
class Geometry:
    """The crop geometry of the host: the float32 or float64 values of the forward step and ``M``."""

    mode: str
    center: tuple[float, float]
    crop_w: float
    crop_h: float
    matrix: np.ndarray
    raw: dict[str, Any]


def current_text_geometry(box_xyxy: Sequence[float], target_hw: Sequence[int], expand_ratio: float,
                          maintain_aspect_ratio: bool, dtype: Any) -> Geometry:
    """The current pseudocode of ``pre.resize.affine_person_crop`` (skellytracker 9e6dc58, lines 39-51).

    ``center = bbox center``; ``(w, h) = bbox size * expand_ratio``; the aspect fix multiplies,
    ``h = w * (T_h / T_w)``; ``M`` takes the ``(w, h)`` box around the centre onto ``[0, T_w] x [0, T_h]``.
    ``dtype`` float64 is the exact-math reading. float32 keeps the centre and the size in float32; ``M``
    is then made in float64 from those values.
    """
    t_h, t_w = (int(value) for value in target_hw)
    x1, y1, x2, y2 = (dtype(value) for value in box_xyxy)
    e = dtype(expand_ratio)
    two = dtype(2)
    c_x = (x1 + x2) / two
    c_y = (y1 + y2) / two
    w = (x2 - x1) * e
    h = (y2 - y1) * e
    if maintain_aspect_ratio:
        if w > h * dtype(t_w / t_h):
            h = w * dtype(t_h / t_w)
        else:
            w = h * dtype(t_w / t_h)
    s_x = t_w / float(w)
    s_y = t_h / float(h)
    matrix = np.array([[s_x, 0.0, t_w / 2.0 - float(c_x) * s_x], [0.0, s_y, t_h / 2.0 - float(c_y) * s_y]],
                      dtype=np.float64)
    mode = "current_f64" if dtype is np.float64 else "current_f32"
    return Geometry(mode, (float(c_x), float(c_y)), float(w), float(h), matrix,
                    {"center": [float(c_x), float(c_y)], "crop_w": float(w), "crop_h": float(h)})


def crop_geometry(box_xyxy: Sequence[float], target_hw: Sequence[int], spec: SidecarSpec,
                  refs: Mapping[str, Reference]) -> Geometry:
    if spec.crop == "current_f64":
        return current_text_geometry(box_xyxy, target_hw, spec.expand_ratio, True, np.float64)
    if spec.crop == "current_f32":
        return current_text_geometry(box_xyxy, target_hw, spec.expand_ratio, True, np.float32)
    affine = refs["affine"].module
    geometry = affine.crop_geometry(list(box_xyxy), list(target_hw), spec.expand_ratio, True, spec.crop)
    return Geometry(spec.crop, (geometry["center"][0], geometry["center"][1]), geometry["crop_w"], geometry["crop_h"],
                    np.asarray(geometry["matrix"], dtype=np.float64), geometry)


def warp_crop(image_bgr: np.ndarray, geometry: Geometry, target_hw: Sequence[int], spec: SidecarSpec,
              refs: Mapping[str, Reference]) -> np.ndarray:
    """The warp of the reference file (``cv2.warpAffine``, constant border, the pad value)."""
    return refs["affine"].module.warp_image(image_bgr, geometry.matrix.tolist(), list(target_hw), spec.interpolation,
                                            spec.pad_value)


def normalize_crop(crop_bgr: np.ndarray, mode: str, refs: Mapping[str, Reference]) -> np.ndarray:
    """Return the CHW float32 RGB tensor of one BGR uint8 crop (``imagenet_rgb``)."""
    if mode == "host_f32":
        from onnx_runtime.preprocess import make_normalizer

        return make_normalizer("imagenet_rgb")(crop_bgr)
    rgb = np.ascontiguousarray(crop_bgr[..., ::-1])
    if mode == "reference_r":
        values = refs["normalize"].module.reference_values(rgb, "imagenet_rgb", "rgb")
        return np.ascontiguousarray(np.asarray(values, dtype=np.float32).transpose(2, 0, 1))
    if mode == "vitae_order_f32":
        unit = rgb.astype(np.float32) / np.float32(255.0)
        mean = np.asarray(IMAGENET_MEAN_UNIT, dtype=np.float32)
        std = np.asarray(IMAGENET_STD_UNIT, dtype=np.float32)
        return np.ascontiguousarray(((unit - mean) / std).astype(np.float32).transpose(2, 0, 1))
    raise SystemExit(f"unknown normalize mode {mode}")


class OnnxRunner:
    """One ONNX Runtime session from ``onnx_runtime.session.create_session`` (``preload_dlls`` first)."""

    def __init__(self, path: Path, provider: str):
        from onnx_runtime.session import create_session

        self.path = Path(path)
        self.provider = provider
        self.bundle = create_session(self.path, provider=provider, batch_size=1)
        self.session = self.bundle.session
        self.input_name = self.bundle.input_name
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.input_shape = list(self.session.get_inputs()[0].shape)

    def run(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        values = self.session.run(None, {self.input_name: batch})
        return dict(zip(self.output_names, values))

    def run_outputs(self, batch: np.ndarray, decode: str) -> tuple[np.ndarray, ...]:
        """The outputs of one batch as a tuple: (simcc_x, simcc_y) or (heatmap,)."""
        outputs = self.run(batch)
        if decode == "simcc":
            return outputs["simcc_x"], outputs["simcc_y"]
        if len(outputs) != 1:
            raise SystemExit(f"a heatmap graph must have one output, not {list(outputs)}")
        return (next(iter(outputs.values())),)

    def record(self) -> dict[str, Any]:
        return {"provider": self.provider, "ep_name": self.bundle.ep_name, "providers": self.bundle.providers,
                "provider_options": self.bundle.provider_options, "input_name": self.input_name,
                "input_shape": self.input_shape, "output_names": self.output_names}


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, target_hw: Sequence[int], spec: SidecarSpec,
                 refs: Mapping[str, Reference]) -> tuple[np.ndarray, np.ndarray]:
    """SimCC decode of one batch with the reference functions. Returns (keypoints (N,K,2), score (N,K))."""
    ref = refs["simcc"].module
    t_h, t_w = (int(value) for value in target_hw)
    if spec.score_rule == "min" and spec.low_score_rule:
        return ref.simcc_decode(simcc_x, simcc_y, t_w, t_h, legacy=False)
    if spec.score_rule == "legacy_softmax_mean" and not spec.low_score_rule:
        return ref.simcc_decode(simcc_x, simcc_y, t_w, t_h, legacy=True)
    bin_x, peak_x = ref.simcc_peak(simcc_x)
    bin_y, peak_y = ref.simcc_peak(simcc_y)
    if spec.score_rule == "min":
        score = ref.simcc_score(peak_x, peak_y)
    elif spec.score_rule == "legacy_softmax_mean":
        score = ref.simcc_score_legacy(simcc_x, simcc_y)
    else:
        score = 0.5 * (np.asarray(peak_x) + np.asarray(peak_y))
    bins = np.stack([bin_x, bin_y], axis=-1).astype(np.float64)
    if spec.low_score_rule:
        bins = ref.mark_low_score(bins, score)
    keypoints = np.stack([ref.bin_to_pixel(bins[..., 0], t_w, np.shape(simcc_x)[-1]),
                          ref.bin_to_pixel(bins[..., 1], t_h, np.shape(simcc_y)[-1])], axis=-1)
    return keypoints, np.asarray(score)


def decode_heatmap(heatmap: np.ndarray, target_hw: Sequence[int], spec: SidecarSpec,
                   refs: Mapping[str, Reference]) -> tuple[np.ndarray, np.ndarray]:
    """Heatmap decode of one batch with the reference function. Returns (keypoints, score)."""
    ref = refs["heatmap"].module
    t_h, t_w = (int(value) for value in target_hw)
    if spec.refinement == "legacy":
        return ref.heatmap_decode(heatmap, t_w, t_h, refinement=None, legacy=True)
    return ref.heatmap_decode(heatmap, t_w, t_h, refinement=spec.refinement, legacy=False)


def unproject_points(points: np.ndarray, geometry: Geometry | Mapping[str, Any], target_hw: Sequence[int],
                     inverse: str, refs: Mapping[str, Reference]) -> np.ndarray:
    """Model-input pixels (K, 2) to source pixels (K, 2), float64.

    ``closed_form``: the reference ``unproject`` with the forward values (centre, crop size).
    ``inverse_m``: the inverse of ``M`` (``cv2.invertAffineTransform``), applied in float64.
    """
    if isinstance(geometry, Geometry):
        center, crop_w, crop_h, matrix = geometry.center, geometry.crop_w, geometry.crop_h, geometry.matrix
    else:
        center, crop_w, crop_h = geometry["center"], geometry["crop_w"], geometry["crop_h"]
        matrix = np.asarray(geometry["matrix"], dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if inverse == "closed_form":
        unproject = refs["affine"].module.unproject
        return np.asarray([unproject(point, center, crop_w, crop_h, list(target_hw)) for point in points],
                          dtype=np.float64)
    import cv2

    inverse_matrix = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
    return points @ inverse_matrix[:, :2].T + inverse_matrix[:, 2]


def flip_permutation_for(dump: Dump, refs: Mapping[str, Reference]) -> list[int]:
    """The permutation of the reference ``flip_permutation`` from the name pairs of the upstream metainfo."""
    perm = refs["flip"].module.flip_permutation(dump.keypoint_names(), dump.flip_pairs_named())
    indices = dump.meta["dataset_meta"].get("flip_indices")
    if indices is not None and list(indices) != list(perm):
        raise SystemExit("the reference flip permutation differs from the upstream flip indices")
    return perm


def run_sidecar(image_bgr: np.ndarray, box_xyxy: Sequence[float], target_hw: Sequence[int], spec: SidecarSpec,
                family: FamilyInfo, refs: Mapping[str, Reference], runner: OnnxRunner,
                perm: Sequence[int], crop_override: np.ndarray | None = None) -> dict[str, Any]:
    """The sidecar path for one person: crop, normalize, ONNX, flip test, decode and unprojection.

    *crop_override* (HWC BGR uint8) replaces the host warp, for example by the upstream crop or by the
    reference crop that the container made with its own OpenCV. The geometry of the unprojection is
    still the host geometry of *spec*. This separates a difference of the OpenCV version from the rest
    of the path.

    Returns a dict with the geometry, the crop (HWC BGR uint8), the tensor (CHW float32), the raw outputs
    of each pass, the decode input, the decoded keypoints in model-input pixels and in source pixels,
    and the scores.
    """
    spec.check()
    geometry = crop_geometry(box_xyxy, target_hw, spec, refs)
    if crop_override is None:
        crop = warp_crop(image_bgr, geometry, target_hw, spec, refs)
    else:
        crop = np.ascontiguousarray(crop_override)
    tensor = normalize_crop(crop, spec.normalize, refs)
    batch = tensor[None]
    flip = refs["flip"].module
    recorded: list[tuple[np.ndarray, ...]] = []

    def run(x: np.ndarray) -> Any:
        outputs = runner.run_outputs(x, family.decode)
        recorded.append(outputs)
        return outputs if family.decode == "simcc" else outputs[0]

    shift = bool(spec.shift_heatmap) if family.decode == "heatmap" else False
    if spec.flip_test:
        decoded_input = flip.flip_test(run, batch, family.decode, list(perm), shift)
        if family.decode == "heatmap":
            decoded_input = (decoded_input,)
        raw, raw_flip = recorded
        if family.decode == "simcc":
            back = flip.flip_back_simcc(raw_flip[0], raw_flip[1], list(perm))
        else:
            back = (flip.flip_back_heatmap(raw_flip[0], list(perm), shift),)
    else:
        run(batch)
        raw = recorded[0]
        raw_flip = back = None
        decoded_input = raw
    if family.decode == "simcc":
        keypoints, score = decode_simcc(decoded_input[0], decoded_input[1], target_hw, spec, refs)
    else:
        keypoints, score = decode_heatmap(decoded_input[0], target_hw, spec, refs)
    keypoints_src = unproject_points(keypoints[0], geometry, target_hw, spec.inverse, refs)
    return {
        "geometry": geometry,
        "crop": crop,
        "tensor": tensor,
        "raw": tuple(item[0] for item in raw),
        "raw_flip": None if raw_flip is None else tuple(item[0] for item in raw_flip),
        "back": None if back is None else tuple(item[0] for item in back),
        "decode_input": tuple(np.asarray(item)[0] for item in decoded_input),
        "kpt_crop": keypoints[0],
        "score": np.asarray(score)[0],
        "kpt_src": keypoints_src,
    }


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def compare_arrays(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Element differences of two arrays of one shape: maximum, 99th percentile, mean, counts."""
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        return {"equal_shape": False, "shape_reference": list(reference.shape),
                "shape_candidate": list(candidate.shape)}
    difference = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    return {
        "shape": list(reference.shape),
        "max_abs": float(difference.max()) if difference.size else 0.0,
        "p99_abs": float(np.percentile(difference, 99)) if difference.size else 0.0,
        "mean_abs": float(difference.mean()) if difference.size else 0.0,
        "elements_differ": int(np.count_nonzero(difference)),
        "elements": int(difference.size),
        "equal": bool(not np.any(difference)),
    }


def compare_crops(reference_bgr: np.ndarray, candidate_bgr: np.ndarray) -> dict[str, Any]:
    """Pixel differences of two uint8 crops (HWC)."""
    reference = np.asarray(reference_bgr).astype(np.int16)
    candidate = np.asarray(candidate_bgr).astype(np.int16)
    if reference.shape != candidate.shape:
        return {"equal_shape": False}
    difference = np.abs(reference - candidate)
    return {"max_abs": int(difference.max()), "pixels_differ": int(np.count_nonzero(difference.any(axis=-1))),
            "values_differ": int(np.count_nonzero(difference)),
            "pixels": int(difference.shape[0] * difference.shape[1]), "equal": bool(not difference.any())}


def argmax_agreement(reference: np.ndarray, candidate: np.ndarray, decode: str) -> dict[str, Any]:
    """The share of keypoint rows whose argmax bin (SimCC) or cell (heatmap) is the same."""
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if decode == "heatmap":
        reference = reference.reshape(reference.shape[0], -1)
        candidate = candidate.reshape(candidate.shape[0], -1)
    equal = np.argmax(reference, axis=-1) == np.argmax(candidate, axis=-1)
    return {"rows": int(equal.size), "rows_equal": int(equal.sum())}


def peak_margin(outputs: np.ndarray, decode: str) -> np.ndarray:
    """The peak value minus the second-largest value of each keypoint row (float64).

    SimCC: one row is one axis of one keypoint, shape (K, bins) gives (K,). Heatmap: one row is one
    keypoint channel, shape (K, H, W) gives (K,). A tie gives 0. The gates of simcc-score-rule (4) and
    heatmap-decode-refinement (4) compare this margin with ``2 * E``.
    """
    values = np.asarray(outputs, dtype=np.float64)
    if decode == "heatmap":
        values = values.reshape(values.shape[0], -1)
    top_two = -np.partition(-values, 1, axis=-1)[..., :2]
    return top_two[..., 0] - top_two[..., 1]


def point_distances(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Euclidean distance of each point, in pixels (float64)."""
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    return np.sqrt(np.sum(difference * difference, axis=-1))


def oks(reference: np.ndarray, candidate: np.ndarray, area: float, sigmas: np.ndarray,
        mask: np.ndarray | None = None) -> float | None:
    """OKS of two keypoint sets of one person: ``mean exp(-d^2 / (2 s^2 (2 sigma)^2))``, ``s^2 = area``.

    *mask* selects the points (for example the body points, or the points with a sigma).
    """
    sigmas = np.asarray(sigmas, dtype=np.float64)
    distance_sq = np.sum((np.asarray(reference, np.float64) - np.asarray(candidate, np.float64)) ** 2, axis=-1)
    if mask is None:
        mask = np.ones(distance_sq.shape, dtype=bool)
    if area <= 0 or not np.any(mask):
        return None
    variance = (2.0 * sigmas) ** 2
    values = np.exp(-distance_sq[mask] / (2.0 * area * variance[mask]))
    return float(values.mean())


def summarize(values: Iterable[float]) -> dict[str, Any]:
    data = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if data.size == 0:
        return {"count": 0}
    return {"count": int(data.size), "max": float(data.max()), "p99": float(np.percentile(data, 99)),
            "mean": float(data.mean()), "min": float(data.min())}


def keypoint_report(reference: np.ndarray, candidate: np.ndarray, *, scores_reference: np.ndarray | None = None,
                    scores_candidate: np.ndarray | None = None, area: float | None = None,
                    sigmas: np.ndarray | None = None, oks_mask: np.ndarray | None = None,
                    score_threshold: float | None = None) -> dict[str, Any]:
    """Per-point differences in source pixels for one person, and the OKS when *sigmas* and *area* are given."""
    distances = point_distances(reference, candidate)
    record: dict[str, Any] = {
        "max_px": float(distances.max()),
        "mean_px": float(distances.mean()),
        "max_abs_x": float(np.max(np.abs(np.asarray(reference)[..., 0] - np.asarray(candidate)[..., 0]))),
        "max_abs_y": float(np.max(np.abs(np.asarray(reference)[..., 1] - np.asarray(candidate)[..., 1]))),
    }
    if scores_reference is not None and scores_candidate is not None:
        score_difference = np.abs(np.asarray(scores_reference, np.float64) - np.asarray(scores_candidate, np.float64))
        record["score_max_abs"] = float(score_difference.max())
        if score_threshold is not None:
            confident = np.asarray(scores_reference) > score_threshold
            record["confident_points"] = int(confident.sum())
            record["confident_max_px"] = float(distances[confident].max()) if confident.any() else None
    if sigmas is not None and area is not None:
        record["oks"] = oks(reference, candidate, area, sigmas, oks_mask)
    return record


def body_mask(family: FamilyInfo, names: Sequence[str]) -> np.ndarray:
    mask = np.zeros(len(names), dtype=bool)
    mask[list(family.body_indices)] = True
    for index, name in enumerate(names):
        if name in family.oks_exclude:
            mask[index] = False
    return mask


def sigma_mask(family: FamilyInfo, names: Sequence[str]) -> np.ndarray:
    mask = np.ones(len(names), dtype=bool)
    for index, name in enumerate(names):
        if name in family.oks_exclude:
            mask[index] = False
    return mask


# ---------------------------------------------------------------------------
# Export error and checks without ONNX
# ---------------------------------------------------------------------------


def export_error(dump: Dump, runner: OnnxRunner) -> dict[str, Any]:
    """Parity step 3: the upstream input tensor into the ONNX file, against the upstream outputs.

    For each person: pass 1 (the tensor) against the raw outputs of pass 1, and, when the dump has the
    flip mode, pass 2 (the tensor with the width axis reversed, as ``inputs.flip(-1)`` and
    ``img.flip(3)``) against the raw outputs of pass 2. ``E`` of a crop is the largest absolute
    difference over its outputs and passes.
    """
    family = FAMILIES[dump.meta["family"]]
    if not dump.has("input"):
        raise SystemExit("the export error needs the input tensors: make the dump with --save all or standard")
    inputs = dump.array("input")
    modes = dump.modes
    mode = "flip" if "flip" in modes else modes[0]
    per_crop = []
    largest = {}
    rows = {"rows": 0, "rows_equal": 0}
    for index in range(len(dump.persons)):
        tensor = np.asarray(inputs[index])[None]
        record: dict[str, Any] = {"index": index, "person_id": dump.persons[index]["person_id"]}
        passes = [("pass1", tensor, dump.outputs(mode, index, "raw"))]
        if mode == "flip":
            passes.append(("pass2", np.ascontiguousarray(tensor[..., ::-1]), dump.outputs(mode, index, "raw_flip")))
        crop_e = 0.0
        for label, batch, upstream in passes:
            onnx_outputs = runner.run_outputs(batch, family.decode)
            for name, reference, candidate in zip(("x", "y") if family.decode == "simcc" else ("heatmap",),
                                                  upstream, onnx_outputs):
                comparison = compare_arrays(reference, candidate[0])
                record[f"{label}_{name}"] = {key: comparison[key] for key in ("max_abs", "p99_abs", "mean_abs")}
                crop_e = max(crop_e, comparison["max_abs"])
                largest[f"{label}_{name}"] = max(largest.get(f"{label}_{name}", 0.0), comparison["max_abs"])
                agreement = argmax_agreement(reference, candidate[0], family.decode)
                rows["rows"] += agreement["rows"]
                rows["rows_equal"] += agreement["rows_equal"]
        record["E"] = crop_e
        per_crop.append(record)
    errors = [item["E"] for item in per_crop]
    return {
        "definition": "E of a crop: the largest absolute difference between the ONNX outputs on the upstream "
                      "tensor and the upstream outputs of the same pass (pass 1, and pass 2 on the mirror tensor).",
        "mode": mode,
        "E": summarize(errors),
        "largest_by_output": largest,
        "argmax": rows,
        "per_crop": per_crop,
    }


def decode_only_check(dump: Dump, spec: SidecarSpec, refs: Mapping[str, Reference], mode: str) -> dict[str, Any]:
    """The decode of this section alone: the upstream decode input into the reference decode, then the
    unprojection with the upstream geometry, against the upstream final keypoints and scores.
    No ONNX run. The gate agents read the per-point differences."""
    family = FAMILIES[dump.meta["family"]]
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    distances = []
    score_max = 0.0
    crop_distances = []
    for index in range(len(dump.persons)):
        outputs = dump.outputs(mode, index, "decode")
        batch = tuple(np.asarray(item)[None] for item in outputs)
        if family.decode == "simcc":
            keypoints, score = decode_simcc(batch[0], batch[1], target_hw, spec, refs)
            upstream_crop = np.asarray(dump.array(f"{mode}.kpt_crop")[index], dtype=np.float64)
            upstream_score = np.asarray(dump.array(f"{mode}.score")[index])
        else:
            keypoints, score = decode_heatmap(batch[0], target_hw, spec, refs)
            h, w = batch[0].shape[-2:]
            cells = np.asarray(dump.array(f"{mode}.cells")[index], dtype=np.float64)
            upstream_crop = np.stack([cells[:, 0] * target_hw[1] / w, cells[:, 1] * target_hw[0] / h], axis=-1)
            upstream_score = np.asarray(dump.array(f"{mode}.score")[index])
        crop_distances.append(float(point_distances(upstream_crop, keypoints[0]).max()))
        source = unproject_points(keypoints[0], dump.geometry(index), target_hw, spec.inverse, refs)
        upstream_source = np.asarray(dump.array(f"{mode}.kpt_src")[index], dtype=np.float64)
        distances.append(float(point_distances(upstream_source, source).max()))
        score_max = max(score_max, float(np.max(np.abs(np.asarray(score)[0].astype(np.float64)
                                                       - upstream_score.astype(np.float64)))))
    return {"mode": mode, "spec": asdict(spec), "crop_px_max_per_person": summarize(crop_distances),
            "source_px_max_per_person": summarize(distances), "score_max_abs": score_max}


def inverse_check(dump: Dump, refs: Mapping[str, Reference], mode: str) -> dict[str, Any]:
    """The Inverse alone (affine-crop-arithmetic part 5, exact check without ONNX).

    mmpose 1.x: the upstream decoded keypoints in model-input pixels and the upstream metainfo into the
    reference ``unproject``; the float64 result is stored as float32 (as mmpose stores it) and compared
    with the upstream final keypoints: the count of float32 values that differ. ViTAE: the upstream
    heatmap cells ``x_cell`` (times ``T_w / W``) into ``unproject``, against ``transform_preds``, in ulp of
    float32 at ``m = |x_cell * w / W| + |c_x| + w / 2`` (and the same for y).
    """
    target_hw = tuple(int(value) for value in dump.job["run"]["input_hw"])
    t_h, t_w = target_hw
    unproject = refs["affine"].module.unproject
    differ = 0
    values = 0
    largest_px = 0.0
    largest_ulp = 0.0
    for index in range(len(dump.persons)):
        geometry = dump.geometry(index)
        final = np.asarray(dump.array(f"{mode}.kpt_src")[index])
        if dump.upstream_kind == "mmpose1":
            crop = np.asarray(dump.array(f"{mode}.kpt_crop")[index], dtype=np.float64)
            result = np.asarray([unproject(point, geometry["center"], geometry["crop_w"], geometry["crop_h"],
                                           list(target_hw)) for point in crop], dtype=np.float64)
            stored = result.astype(np.float32)
            differ += int(np.count_nonzero(stored != final.astype(np.float32)))
            values += int(stored.size)
            largest_px = max(largest_px, float(np.max(np.abs(result - final.astype(np.float64)))))
        else:
            cells = np.asarray(dump.array(f"{mode}.cells")[index], dtype=np.float64)
            heat_h, heat_w = dump.meta["config"]["heatmap_size_wh"][1], dump.meta["config"]["heatmap_size_wh"][0]
            model_xy = np.stack([cells[:, 0] * t_w / heat_w, cells[:, 1] * t_h / heat_h], axis=-1)
            result = np.asarray([unproject(point, geometry["center"], geometry["crop_w"], geometry["crop_h"],
                                           list(target_hw)) for point in model_xy], dtype=np.float64)
            difference = np.abs(result - final.astype(np.float64))
            c = np.asarray(geometry["center"], dtype=np.float64)
            size = np.asarray([geometry["crop_w"], geometry["crop_h"]], dtype=np.float64)
            m = np.abs(cells * size / np.asarray([heat_w, heat_h])) + np.abs(c) + size / 2.0
            ulp = np.spacing(m.astype(np.float32)).astype(np.float64)
            largest_ulp = max(largest_ulp, float(np.max(difference / ulp)))
            largest_px = max(largest_px, float(difference.max()))
            values += int(result.size)
            differ += int(np.count_nonzero(result.astype(np.float32) != final.astype(np.float32)))
    record = {"mode": mode, "values": values, "float32_values_differ": differ, "max_abs_px": largest_px}
    if dump.upstream_kind == "vitae":
        record["max_ulp_at_m"] = largest_ulp
    return record


def sweep_check(dump: Dump, refs: Mapping[str, Reference]) -> dict[str, Any] | None:
    """normalize-arithmetic gate 1: the upstream sweep tensor against the reference value ``r``."""
    sweep = dump.meta.get("sweep")
    if not sweep:
        return None
    ref = refs["normalize"].module
    image = sweep_image()
    rgb = image[..., ::-1] if sweep["input_channel_order"] == "bgr" else image
    reference = np.asarray(ref.reference_values(rgb, "imagenet_rgb", "rgb"), dtype=np.float32).transpose(2, 0, 1)
    upstream = np.load(dump.folder / sweep["output"])
    bound = ref.accuracy_bound(reference)
    bgr = np.ascontiguousarray(rgb[..., ::-1])

    def against_r(values: np.ndarray) -> dict[str, Any]:
        difference = np.abs(values.astype(np.float64) - reference.astype(np.float64))
        return {"max_abs": float(difference.max()), "max_over_bound": float((difference / bound).max()),
                "conforms": bool(ref.conforms(values, reference)), "values_differ": int(np.count_nonzero(difference))}

    record: dict[str, Any] = {"input_channel_order": sweep["input_channel_order"], "values": int(reference.size),
                              "upstream_vs_r": against_r(upstream)}
    for mode in NORMALIZE_MODES:
        host = normalize_crop(bgr, mode, refs)
        record[f"{mode}_vs_r"] = against_r(host)
        difference = np.abs(upstream.astype(np.float64) - host.astype(np.float64))
        record[f"upstream_vs_{mode}"] = {"max_abs": float(difference.max()),
                                         "values_differ": int(np.count_nonzero(difference))}
    return record


def decode_branches(dump: Dump, mode: str, which: str = "decode") -> dict[str, Any]:
    """Census of the decode branches in the upstream outputs of a dump (the selection pass).

    SimCC: argmax ties on each axis, the -1 rule (min peak ``<= 0``), the axis of the score (x or y).
    Heatmap: argmax ties, the -1 rule (maximum ``<= 0``), the border band (columns 0, 1, ``W - 1`` or
    rows 0, 1, ``H - 1``), a peak in row 1 or column 1, equal neighbours (a step of 0 on one axis), and
    a step on both axes. Each branch lists (person id, image id, annotation id, keypoint index), up to 50.
    """
    family = FAMILIES[dump.meta["family"]]
    branches: dict[str, list[list[Any]]] = {}

    def add(name: str, index: int, keypoint: int) -> None:
        person = dump.persons[index]
        job_person = dump.job["persons"][index]
        branches.setdefault(name, []).append([person["person_id"], person["image_id"],
                                              job_person.get("annotation_id"), int(keypoint)])

    for index in range(len(dump.persons)):
        outputs = dump.outputs(mode, index, which)
        if family.decode == "simcc":
            peaks = []
            for axis_name, values in zip(("x", "y"), outputs):
                maximum = values.max(axis=-1, keepdims=True)
                ties = np.count_nonzero(values == maximum, axis=-1) > 1
                for keypoint in np.flatnonzero(ties):
                    add(f"argmax_tie_{axis_name}", index, keypoint)
                peaks.append(maximum[..., 0])
            score = np.where(peaks[0] > peaks[1], peaks[1], peaks[0])
            for keypoint in np.flatnonzero(score <= 0):
                add("low_score_minus_one", index, keypoint)
            for keypoint in np.flatnonzero(peaks[0] > peaks[1]):
                add("score_from_y", index, keypoint)
            for keypoint in np.flatnonzero(~(peaks[0] > peaks[1])):
                add("score_from_x", index, keypoint)
        else:
            heatmap = outputs[0]
            k, h, w = heatmap.shape
            flat = heatmap.reshape(k, -1)
            peak = np.argmax(flat, axis=-1)
            maximum = flat.max(axis=-1)
            ties = np.count_nonzero(flat == maximum[:, None], axis=-1) > 1
            px, py = peak % w, peak // w
            for keypoint in range(k):
                if ties[keypoint]:
                    add("argmax_tie", index, keypoint)
                if maximum[keypoint] <= 0:
                    add("low_score_minus_one", index, keypoint)
                    continue
                x, y = int(px[keypoint]), int(py[keypoint])
                if x in (0, 1, w - 1) or y in (0, 1, h - 1):
                    add("border_band", index, keypoint)
                if x == 1 or y == 1:
                    add("row_or_column_1", index, keypoint)
                if 1 < x < w - 1 and 1 < y < h - 1:
                    channel = heatmap[keypoint]
                    dx = channel[y, x + 1] - channel[y, x - 1]
                    dy = channel[y + 1, x] - channel[y - 1, x]
                    if dx == 0 or dy == 0:
                        add("equal_neighbours", index, keypoint)
                    if dx != 0 and dy != 0:
                        add("step_both_axes", index, keypoint)
    return {"mode": mode, "outputs": which,
            "counts": {name: len(items) for name, items in sorted(branches.items())},
            "examples": {name: items[:50] for name, items in sorted(branches.items())}}


def coco_results(dump_persons: Sequence[Mapping[str, Any]], job_persons: Sequence[Mapping[str, Any]],
                 keypoints: np.ndarray, scores: np.ndarray, family: FamilyInfo) -> list[dict[str, Any]]:
    """COCO keypoint results (the 17 body points) for an AP scorer. Synthetic boxes are left out.

    The instance score is the mean of the body keypoint scores above 0.2 (mmpose ``CocoMetric``,
    ``score_mode='bbox_keypoint'`` with a box score of 1).
    """
    results = []
    body = list(family.body_indices)
    for index, person in enumerate(dump_persons):
        job_person = job_persons[index]
        if job_person.get("synthetic"):
            continue
        points = np.asarray(keypoints[index], dtype=np.float64)[body]
        point_scores = np.asarray(scores[index], dtype=np.float64)[body]
        confident = point_scores[point_scores > 0.2]
        instance = float(confident.mean()) if confident.size else 0.0
        flat = []
        for (x, y), value in zip(points, point_scores):
            flat += [float(x), float(y), float(value)]
        results.append({"image_id": int(person["image_id"]), "category_id": 1, "keypoints": flat, "score": instance,
                        "annotation_id": job_person.get("annotation_id")})
    return results
