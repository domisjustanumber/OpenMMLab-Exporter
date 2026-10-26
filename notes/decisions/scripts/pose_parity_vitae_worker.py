"""Container worker: upstream dumps of the ViTAE ViTPose models (mmpose 0.x) for the sidecar parity.

This file uses ASD-STE100 Simplified Technical English.

The host CLI ``notes/decisions/scripts/pose_parity.py`` (subcommand ``dump``) starts this worker in the
local scratch image ``vitae-keycheck:scratch`` (Python 3.8, torch 1.9.0+cpu, torchvision 0.10.0+cpu,
mmcv 1.3.9, OpenCV 5.0.0, the ViTAE-Transformer/ViTPose clone at ``/vitae``, commit ``c050ed2``,
installed as mmpose 0.24.0). Keep this file compatible with Python 3.8: no ``X | Y`` types, no type
hints and no import of a host package. The container has no network and no GPU.

Mounts: the repository read-only at ``/repo``, the weights read-only at ``/weights``, the created
configs read-only at ``/cfg`` (``vitpose-coco25`` only), the host image cache read-only at ``/images``,
the COCO val2017 image folder read-only at ``/coco`` (optional) and the run folder at ``/job``.

For each person and each mode, the worker calls the upstream API
``mmpose.apis.inference_top_down_pose_model`` with one box in the ``xywh`` format (float64 values, as
the eval pipeline reads a detection file), ``dataset_info`` from ``cfg.data.test.dataset_info`` and
``return_heatmap=True``. The API applies ``_box2cs`` (the same arithmetic as the dataset ``_xywh2cs``;
the worker checks this for each box), the config ``test_pipeline`` (``LoadImageFromFile``, the non-UDP
``TopDownAffine``, ``ToTensor``, ``NormalizeTensor``, ``Collect``) and ``TopDown.forward_test``. The
modes are ``flip`` (the config ``test_cfg``, ``flip_test=True``) and ``noflip`` (``flip_test=False``).

The worker does not change the upstream code. It wraps some upstream functions and methods with
pass-through wrappers that copy their inputs and outputs:

- ``ToTensor.__call__`` (class attribute): the warped uint8 crop (HWC, RGB) before ``ToTensor``.
- ``mmpose.datasets.pipelines.top_down_transform.get_affine_transform``: the warp matrix and its
  arguments (the non-UDP ``TopDownAffine``).
- ``model.forward_test`` (instance attribute): the model input tensor and ``img_metas``.
- ``model.keypoint_head.forward`` (instance attribute): the raw heatmap of each pass.
  ``inference_model`` calls ``self.forward`` directly, so a forward hook on the head does not run.
- ``model.keypoint_head.inference_model`` (instance attribute): the flipped-back heatmap of the mirror
  pass (``flip_back``, then the shift when ``shift_heatmap``).
- ``model.keypoint_head.decode`` (instance attribute): the decode input (the average with the flip
  test).
- ``mmpose.core.evaluation.top_down_eval.transform_preds``: the decoded keypoints in heatmap cells
  (after the ``default`` refinement), before the unprojection.

The final keypoints and scores in source-image coordinates come from the ``pose_results`` of the API.
The images come from the host cache as BGR uint8 arrays. ``LoadImageFromFile`` converts an array with
``mmcv.bgr2rgb``, as it converts a decoded file. With ``/coco`` the worker also decodes each JPEG with
``mmcv.imread`` and records if the two decodes are equal.

Reference crop. When the job has ``reference_crop``, the worker also loads the affine crop reference file
(``/repo/plans/sidecar-reference-pre_resize_affine_person_crop.py``) by path and makes the reference crop
of the host box with the OpenCV of this container. It records if that crop and its ``M`` are equal to
the upstream crop and ``M``. The host warps with its own OpenCV, so this check separates the arithmetic
of the crop from the OpenCV version.

Outputs: ``/job/upstream/dump.json`` and one ``.npy`` file for each array in ``/job/upstream/arrays/``
(axis 0 is the person index of the job). The dump has no host path and no host name.

usage (in the container)::

    python3 -I -u -B pose_parity_vitae_worker.py --job /job/job.json --out /job/upstream
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

WORKER = "notes/decisions/scripts/pose_parity_vitae_worker.py"
VITAE_ROOT = "/vitae"
VITAE_COMMIT = "c050ed29112da7704797cc1a65af0234b525010d"
DUMP_FORMAT = "pose-parity-dump-1"
JOB_FORMAT = "pose-parity-job-1"
SAVE_LEVELS = ("all", "standard", "minimal")
MINIMAL_ARRAYS = ("cells", "kpt_src", "score")
"""The per-mode arrays that the save level ``minimal`` keeps (no crop, no tensor, no heatmap)."""


def log(message):
    print("[vitae-worker] " + message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def plain(value):
    """Return *value* as plain JSON data (arrays, tensors, tuples and ConfigDict values)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.array(value, copy=True)


def write_json(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temporary, path)


class ArrayStore(object):
    """Write one ``.npy`` file for each array name, with the person index on axis 0."""

    def __init__(self, folder, count, keep):
        self.folder = folder
        self.count = count
        self.keep = keep
        self.arrays = {}
        self.records = {}
        if not os.path.isdir(folder):
            os.makedirs(folder)

    def put(self, name, index, value, layout):
        if not self.keep(name):
            return
        value = np.ascontiguousarray(np.asarray(value))
        if name not in self.arrays:
            file_name = name.replace(".", "__") + ".npy"
            path = os.path.join(self.folder, file_name)
            shape = (self.count,) + tuple(value.shape)
            self.arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=value.dtype, shape=shape)
            self.records[name] = {"file": "arrays/" + file_name, "dtype": str(value.dtype),
                                  "shape": list(shape), "layout": layout}
        target = self.arrays[name]
        if tuple(target.shape[1:]) != tuple(value.shape) or target.dtype != value.dtype:
            raise ValueError("array {} of person {} has shape {} and dtype {}, expected {} and {}".format(
                name, index, value.shape, value.dtype, target.shape[1:], target.dtype))
        target[index] = value

    def close(self):
        for array in self.arrays.values():
            array.flush()
        self.arrays = {}


class Capture(object):
    """The values that the wrappers copy during one call of the inference API."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.crops = []
        self.warp = []
        self.inputs = None
        self.img_metas = None
        self.head_out = []
        self.inference_out = []
        self.decode_in = None
        self.transform = []


def install_wrappers(model, capture):
    """Install the pass-through wrappers. Return the names of the wrapped objects."""
    from mmpose.core.evaluation import top_down_eval
    from mmpose.datasets.pipelines import shared_transform, top_down_transform

    wrapped = []
    original_to_tensor = shared_transform.ToTensor.__call__

    def to_tensor_wrapper(self, results):
        capture.crops.append(np.array(results["img"], copy=True))
        return original_to_tensor(self, results)

    shared_transform.ToTensor.__call__ = to_tensor_wrapper
    wrapped.append("mmpose.datasets.pipelines.shared_transform.ToTensor.__call__ (class attribute)")

    original_affine = top_down_transform.get_affine_transform

    def affine_wrapper(*args, **kwargs):
        matrix = original_affine(*args, **kwargs)
        names = ("center", "scale", "rot", "output_size")
        record = {}
        for name, value in zip(names, args):
            record[name] = plain(value)
        for name, value in kwargs.items():
            record[name] = plain(value)
        record["center_dtype"] = str(np.asarray(args[0]).dtype) if args else None
        record["scale_dtype"] = str(np.asarray(args[1]).dtype) if len(args) > 1 else None
        record["matrix"] = np.array(matrix, dtype=np.float64, copy=True)
        capture.warp.append(record)
        return matrix

    top_down_transform.get_affine_transform = affine_wrapper
    wrapped.append("mmpose.datasets.pipelines.top_down_transform.get_affine_transform")

    original_forward_test = model.forward_test

    def forward_test_wrapper(img, img_metas, *args, **kwargs):
        capture.inputs = to_numpy(img)
        capture.img_metas = img_metas
        return original_forward_test(img, img_metas, *args, **kwargs)

    model.forward_test = forward_test_wrapper
    wrapped.append("model.forward_test (instance attribute)")

    head = model.keypoint_head
    original_head_forward = head.forward

    def head_forward_wrapper(*args, **kwargs):
        output = original_head_forward(*args, **kwargs)
        capture.head_out.append(to_numpy(output))
        return output

    head.forward = head_forward_wrapper
    wrapped.append("model.keypoint_head.forward (instance attribute)")

    original_inference = head.inference_model

    def inference_wrapper(x, flip_pairs=None):
        output = original_inference(x, flip_pairs=flip_pairs)
        capture.inference_out.append({"flip_pairs": flip_pairs is not None, "output": np.array(output, copy=True)})
        return output

    head.inference_model = inference_wrapper
    wrapped.append("model.keypoint_head.inference_model (instance attribute)")

    original_decode = head.decode

    def decode_wrapper(img_metas, output, **kwargs):
        capture.decode_in = np.array(output, copy=True)
        return original_decode(img_metas, output, **kwargs)

    head.decode = decode_wrapper
    wrapped.append("model.keypoint_head.decode (instance attribute)")

    original_transform = top_down_eval.transform_preds

    def transform_wrapper(coords, center, scale, output_size, use_udp=False):
        result = original_transform(coords, center, scale, output_size, use_udp=use_udp)
        capture.transform.append({
            "coords": np.array(coords, copy=True),
            "center": plain(center), "scale": plain(scale), "output_size": plain(output_size),
            "use_udp": bool(use_udp), "result": np.array(result, copy=True),
        })
        return result

    top_down_eval.transform_preds = transform_wrapper
    wrapped.append("mmpose.core.evaluation.top_down_eval.transform_preds")
    return wrapped


def vitae_state():
    def run(*args):
        result = subprocess.run(["git", "-C", VITAE_ROOT] + list(args), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    changes = [line for line in (status or "").splitlines() if line.strip()]
    if commit != VITAE_COMMIT:
        raise SystemExit("the ViTAE clone is at {}, expected {}".format(commit, VITAE_COMMIT))
    if changes:
        raise SystemExit("the ViTAE clone has tracked changes: {}".format(changes))
    return {"repo": "ViTAE-Transformer/ViTPose", "clone": VITAE_ROOT, "commit": commit, "tracked_changes": changes}


def environment():
    import cv2
    import mmcv
    import mmpose
    import torch
    import torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "mmpose": mmpose.__version__,
        "mmcv": mmcv.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
    }


def check_hash(label, path, expected):
    actual = sha256_file(path)
    if expected and actual != expected.lower():
        raise SystemExit("{}: SHA-256 {} is not the expected {}".format(label, actual, expected))
    return actual


def dataset_meta_record(info):
    names = [info.keypoint_id2name[index] for index in range(info.keypoint_num)]
    return {
        "dataset_name": info.dataset_name,
        "num_keypoints": info.keypoint_num,
        "keypoint_names": names,
        "flip_pairs": plain(info.flip_pairs),
        "flip_indices": plain(info.flip_index),
        "sigmas": plain(info.sigmas),
        "source": "mmpose.datasets.DatasetInfo(cfg.data.test.dataset_info)",
    }


def config_record(cfg, job, sha):
    model = cfg.model
    return {
        "path": job["config"],
        "sha256": sha,
        "expected_sha256": job.get("config_sha256"),
        "input_size_wh": plain(cfg.data_cfg["image_size"]),
        "heatmap_size_wh": plain(cfg.data_cfg["heatmap_size"]),
        "test_cfg": plain(dict(model.test_cfg)),
        "head_type": plain(model.keypoint_head.get("type")),
        "test_pipeline_api": plain([dict(step) for step in cfg.test_pipeline]),
        "test_pipeline_dataset": plain([dict(step) for step in cfg.data.test.pipeline]),
    }


def decode_check(person, image, coco_root):
    import mmcv

    path = os.path.join(coco_root, person["file_name"])
    if not os.path.isfile(path):
        return {"result": "no file"}
    decoded = mmcv.imread(path, "color", "bgr")
    if decoded.shape != image.shape:
        return {"result": "shape differs", "shape": list(decoded.shape)}
    difference = np.abs(decoded.astype(np.int16) - image.astype(np.int16))
    return {"result": "equal" if not difference.any() else "differs",
            "max_abs": int(difference.max()), "pixels_differ": int(np.count_nonzero(difference.any(axis=-1)))}


def xywh2cs_check(cfg, box, center, scale):
    """Run the dataset method ``_xywh2cs`` (eval path) on the same box and compare with the API values."""
    from mmpose.datasets.datasets.base.kpt_2d_sview_rgb_img_top_down_dataset import \
        Kpt2dSviewRgbImgTopDownDataset

    class Holder(object):
        pass

    holder = Holder()
    holder.ann_info = {"image_size": np.array(cfg.data_cfg["image_size"])}
    holder.test_mode = True
    dataset_center, dataset_scale = Kpt2dSviewRgbImgTopDownDataset._xywh2cs(holder, *box[:4])
    return {
        "center_equal": bool(np.array_equal(np.asarray(dataset_center), np.asarray(center))),
        "scale_equal": bool(np.array_equal(np.asarray(dataset_scale), np.asarray(scale))),
        "dataset_center": plain(dataset_center), "dataset_scale": plain(dataset_scale),
    }


def reference_crop(job, person, image):
    """The crop of the reference file of affine-crop-arithmetic, with the OpenCV of this container.

    The job gives the path of the reference file (``/repo/plans/...``) and the arithmetic. The worker
    loads the file by path and runs ``affine_person_crop`` on the same image and the host box. The
    result separates the arithmetic from the OpenCV version: the host warps with its own OpenCV.
    Returns (record, crop) or (None, None).
    """
    import importlib.util

    import cv2

    spec = job.get("reference_crop")
    if not spec:
        return None, None
    module = REFERENCE_MODULES.get(spec["path"])
    if module is None:
        loader_spec = importlib.util.spec_from_file_location("pose_parity_reference_affine", spec["path"])
        module = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(module)
        REFERENCE_MODULES[spec["path"]] = module
    policy = {"expand_ratio": spec.get("expand_ratio", 1.25), "maintain_aspect_ratio": True,
              "arithmetic": spec["arithmetic"]}
    crop, geometry = module.affine_person_crop(image, person["host_xyxy"], spec["target_hw"], policy, "linear")
    return {"arithmetic": spec["arithmetic"], "opencv": cv2.__version__, "matrix": geometry["matrix"],
            "center": geometry["center"], "crop_w": geometry["crop_w"], "crop_h": geometry["crop_h"]}, crop


def compare_crop(upstream, candidate):
    difference = np.abs(upstream.astype(np.int16) - candidate.astype(np.int16))
    return {"equal": bool(not difference.any()), "max_abs": int(difference.max()),
            "pixels_differ": int(np.count_nonzero(difference.any(axis=-1)))}


REFERENCE_MODULES = {}


def keep_function(level):
    if level == "all":
        return lambda name: True
    if level == "standard":
        return lambda name: name.split(".")[-1] != "back"
    return lambda name: "." in name and name.split(".")[-1] in MINIMAL_ARRAYS


def run_mode(model, capture, image, box, mode, flip_config, dataset_info):
    from mmpose.apis import inference_top_down_pose_model

    model.test_cfg["flip_test"] = bool(flip_config) if mode == "flip" else False
    capture.reset()
    started = time.time()
    pose_results, returned_outputs = inference_top_down_pose_model(
        model, image, person_results=[{"bbox": np.array(box, dtype=np.float64)}], format="xywh",
        dataset_info=dataset_info, return_heatmap=True)
    seconds = time.time() - started
    if len(pose_results) != 1:
        raise RuntimeError("the API gave {} results for one box".format(len(pose_results)))
    passes = 2 if mode == "flip" else 1
    if len(capture.head_out) != passes or len(capture.inference_out) != passes:
        raise RuntimeError("mode {}: {} head passes, expected {}".format(mode, len(capture.head_out), passes))
    if len(capture.crops) != 1 or len(capture.warp) != 1 or len(capture.transform) != 1:
        raise RuntimeError("mode {}: a wrapper did not capture its value".format(mode))
    if capture.inputs is None or capture.decode_in is None:
        raise RuntimeError("mode {}: the model input or the decode input is missing".format(mode))
    keypoints = np.array(pose_results[0]["keypoints"], copy=True)
    heatmap = returned_outputs[0].get("heatmap") if returned_outputs else None
    return {"keypoints": keypoints, "heatmap": heatmap, "seconds": seconds}


def store_mode(store, index, mode, capture, result):
    prefix = mode + "."
    store.put(prefix + "raw", index, capture.head_out[0][0], "N,K,H,W: head output of the crop (pass 1)")
    if mode == "flip":
        store.put(prefix + "raw_flip", index, capture.head_out[1][0],
                  "N,K,H,W: head output of the mirror input (pass 2, before flip_back)")
        back = capture.inference_out[1]["output"][0]
        store.put(prefix + "back", index, back, "N,K,H,W: inference_model output of pass 2 (flip_back, shift)")
        store.put(prefix + "decode_in", index, capture.decode_in[0], "N,K,H,W: decode input (average)")
    transform = capture.transform[0]
    store.put(prefix + "cells", index, transform["coords"][:, :2],
              "N,K,2: decoded keypoints in heatmap cells (transform_preds input)")
    store.put(prefix + "kpt_src", index, result["keypoints"][:, :2].astype(np.float32),
              "N,K,2: final keypoints, source-image pixels")
    store.put(prefix + "score", index, result["keypoints"][:, 2].astype(np.float32), "N,K: final keypoint scores")


def person_record(person, capture, cfg, box):
    metas = capture.img_metas[0]
    warp = dict(capture.warp[0])
    warp["matrix"] = warp["matrix"].tolist()
    transform = capture.transform[0]
    record = {
        "index": person["index"],
        "person_id": person["person_id"],
        "image_id": person["image_id"],
        "bbox_input_xywh_f64": [float(value) for value in box],
        "center": plain(metas["center"]),
        "scale": plain(metas["scale"]),
        "center_dtype": str(np.asarray(metas["center"]).dtype),
        "scale_dtype": str(np.asarray(metas["scale"]).dtype),
        "rotation": plain(metas.get("rotation")),
        "warp": warp,
        "transform_preds": {"center": transform["center"], "scale": transform["scale"],
                            "output_size": transform["output_size"], "use_udp": transform["use_udp"]},
        "crop_channel_order": "rgb",
    }
    record["xywh2cs_check"] = xywh2cs_check(cfg, box, metas["center"], metas["scale"])
    return record


def sweep(cfg, job_dir, sweep_name):
    """Run ToTensor and NormalizeTensor of the config on the sweep image, as the data loader does."""
    from mmpose.datasets.pipelines.shared_transform import NormalizeTensor, ToTensor

    normalize = [dict(step) for step in cfg.test_pipeline if step.get("type") == "NormalizeTensor"]
    if len(normalize) != 1:
        raise SystemExit("the test pipeline has {} NormalizeTensor steps".format(len(normalize)))
    image = np.load(os.path.join(job_dir, sweep_name))
    results = ToTensor()({"img": np.array(image, copy=True)})
    results = NormalizeTensor(mean=normalize[0]["mean"], std=normalize[0]["std"])(results)
    values = to_numpy(results["img"]).astype(np.float32)
    np.save(os.path.join(job_dir, "upstream", "sweep_out.npy"), values)
    return {
        "input": sweep_name,
        "input_sha256": sha256_array(image),
        "input_channel_order": "rgb",
        "note": "ToTensor and NormalizeTensor read the sweep image as RGB (the image after LoadImageFromFile).",
        "mean": normalize[0]["mean"],
        "std": normalize[0]["std"],
        "output": "upstream/sweep_out.npy",
        "output_shape": list(values.shape),
        "output_dtype": str(values.dtype),
        "function": "mmpose.datasets.pipelines.shared_transform.ToTensor, NormalizeTensor (torchvision)",
    }


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    started = time.time()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    if job.get("format") != JOB_FORMAT or job.get("upstream") != "vitae":
        raise SystemExit("this worker reads {} jobs with upstream vitae".format(JOB_FORMAT))
    if job.get("save", "all") not in SAVE_LEVELS:
        raise SystemExit("unknown save level {}".format(job.get("save")))
    job_dir = os.path.dirname(os.path.abspath(args.job))
    out_dir = args.out
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    record = {
        "format": DUMP_FORMAT,
        "worker": WORKER,
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "family": job["family"],
        "size_key": job["size_key"],
        "upstream": "vitae",
        "upstream_source": vitae_state(),
        "environment": environment(),
        "job_sha256": sha256_file(args.job),
        "box_rule": job.get("box_rule"),
        "save": job.get("save", "all"),
    }
    config_sha = check_hash("config", job["config"], job.get("config_sha256"))
    if job.get("base_config"):
        record["base_config"] = {"path": job["base_config"],
                                 "sha256": check_hash("base config", job["base_config"], job.get("base_config_sha256"))}
    checkpoint_sha = check_hash("checkpoint", job["checkpoint"], job.get("checkpoint_sha256"))
    log("config and checkpoint hashes ok")

    from mmcv import Config
    from mmpose.apis import init_pose_model
    from mmpose.datasets import DatasetInfo

    cfg = Config.fromfile(job["config"])
    record["config"] = config_record(cfg, job, config_sha)
    record["checkpoint"] = {"path": job["checkpoint"], "sha256": checkpoint_sha,
                            "bytes": os.path.getsize(job["checkpoint"])}
    flip_config = bool(cfg.model.test_cfg.get("flip_test", False))
    model = init_pose_model(cfg, job["checkpoint"], device="cpu")
    dataset_info = DatasetInfo(cfg.data.test.dataset_info)
    record["dataset_meta"] = dataset_meta_record(dataset_info)
    capture = Capture()
    record["wrapped"] = install_wrappers(model, capture)

    modes = [mode for mode in job.get("modes", ["flip", "noflip"]) if mode in ("flip", "noflip")]
    if not flip_config and "flip" in modes:
        modes = [mode for mode in modes if mode != "flip"]
        record["note_modes"] = "The config sets no flip test, so the worker runs only the mode noflip."
    record["modes"] = {}
    for mode in modes:
        test_cfg = dict(plain(dict(model.test_cfg)))
        test_cfg["flip_test"] = flip_config if mode == "flip" else False
        record["modes"][mode] = {"test_cfg": test_cfg,
                                 "head_shift_heatmap": bool(model.keypoint_head.test_cfg.get("shift_heatmap", False))}

    persons = job["persons"]
    store = ArrayStore(os.path.join(out_dir, "arrays"), len(persons), keep_function(job.get("save", "all")))
    person_records = []
    noflip_vs_flip = []
    coco_root = job.get("coco_images")
    for person in persons:
        index = person["index"]
        image = np.load(person["image_npy"])
        if job.get("check_image_sha256", True):
            if person.get("image_sha256") and sha256_array(image) != person["image_sha256"]:
                raise SystemExit("image {}: SHA-256 differs from the job".format(person["image_id"]))
        box = [float(value) for value in person["bbox_xywh_f64"]]
        item = None
        seconds = {}
        pass_one = {}
        for mode in modes:
            result = run_mode(model, capture, image, box, mode, flip_config, dataset_info)
            seconds[mode] = round(result["seconds"], 4)
            if item is None:
                item = person_record(person, capture, cfg, box)
                store.put("crop", index, capture.crops[0], "N,H,W,3 uint8, RGB: the TopDownAffine output")
                store.put("input", index, capture.inputs[0], "N,3,H,W float32, RGB: the NormalizeTensor output")
                reference, reference_pixels = reference_crop(job, person, image)
                if reference is not None:
                    reference_rgb = np.ascontiguousarray(reference_pixels[..., ::-1])
                    reference.update(compare_crop(capture.crops[0], reference_rgb))
                    reference["matrix_max_abs"] = float(np.max(np.abs(np.asarray(reference["matrix"])
                                                                      - np.asarray(item["warp"]["matrix"]))))
                    reference["note"] = "The reference warps the BGR image; the worker swaps the result to RGB."
                    item["reference_crop"] = reference
                    store.put("crop_reference", index, reference_rgb,
                              "N,H,W,3 uint8, RGB: the reference-file crop with the OpenCV of the container")
            store_mode(store, index, mode, capture, result)
            pass_one[mode] = capture.head_out[0]
        if "flip" in pass_one and "noflip" in pass_one:
            noflip_vs_flip.append(float(np.max(np.abs(pass_one["flip"].astype(np.float64)
                                                       - pass_one["noflip"].astype(np.float64)))))
        if coco_root:
            item["decode_check"] = decode_check(person, image, coco_root)
        item["seconds"] = seconds
        person_records.append(item)
        if index % 25 == 0 or index == len(persons) - 1:
            log("person {} of {} ({})".format(index + 1, len(persons), person["person_id"]))
    store.close()
    record["arrays"] = store.records
    record["persons"] = person_records
    references = [item["reference_crop"] for item in person_records if "reference_crop" in item]
    record["self_checks"] = {
        "noflip_pass_equals_flip_pass_one_max_abs": max(noflip_vs_flip) if noflip_vs_flip else None,
        "reference_crop": None if not references else {
            "equal": sum(1 for item in references if item["equal"]), "persons": len(references),
            "max_abs": max(item["max_abs"] for item in references),
            "matrix_max_abs": max(item["matrix_max_abs"] for item in references)},
        "xywh2cs_equal_for_all": all(item["xywh2cs_check"]["center_equal"] and item["xywh2cs_check"]["scale_equal"]
                                     for item in person_records),
        "decode_check": None if not coco_root else {
            "equal": sum(1 for item in person_records if item["decode_check"].get("result") == "equal"),
            "persons": len(person_records)},
    }
    if job.get("sweep"):
        record["sweep"] = sweep(cfg, job_dir, job["sweep"])
    record["seconds"] = round(time.time() - started, 1)
    write_json(os.path.join(out_dir, "dump.json"), record)
    log("wrote dump.json: {} persons, modes {}, {} s".format(len(persons), modes, record["seconds"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
