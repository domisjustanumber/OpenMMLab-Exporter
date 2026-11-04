"""Container worker: upstream dumps of the mmpose 1.x top-down pose models for the sidecar parity.

This file uses ASD-STE100 Simplified Technical English.

The host CLI ``notes/decisions/scripts/pose_parity.py`` (subcommand ``dump``) starts this worker in the
exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8, torch 2.0.0, mmpose 1.3.2,
mmengine 0.10.3, mmcv 2.1.0). Keep this file compatible with Python 3.8: no ``X | Y`` types, no type
hints and no import of a host package. The container has no network. It has a GPU only when the host
gives ``--gpus`` (the host takes the GPU lock first).

Mounts: the repository read-only at ``/repo``, the weights read-only at ``/weights``, the host image cache
read-only at ``/images``, the COCO val2017 image folder read-only at ``/coco`` (optional) and the run
folder at ``/job``. The job file ``/job/job.json`` gives the config, the checkpoint, the device, the
modes and the persons.

For each person and each mode, the worker calls the upstream API ``mmpose.apis.inference_topdown``
with one float32 ``xyxy`` box (batch 1, as the b1 ONNX files). The modes are ``flip`` (the
``test_cfg`` of the config, ``flip_test=True``) and ``noflip`` (``flip_test=False``). The worker does
not change the upstream code. It wraps some upstream functions and methods with pass-through wrappers
that copy their inputs and outputs:

- ``mmpose.datasets.transforms.topdown_transforms.get_warp_matrix``: the warp matrix ``M`` and its
  arguments (``TopdownAffine``).
- ``model.data_preprocessor``: a forward pre-hook (the warped uint8 crop, CHW BGR) and a forward hook
  (the model input tensor after ``bgr_to_rgb`` and the normalization).
- ``model.head.forward`` (instance attribute): the raw ``simcc_x`` and ``simcc_y`` of each pass. The
  head ``predict`` calls ``self.forward`` directly, so a forward hook on the head does not run.
- ``flip_vectors`` in the module of the head: the flipped-back outputs of the mirror pass.
- ``model.head.decode`` (instance attribute): the decode input (the average of the two passes with the
  flip test) and the decoded keypoints and scores in model-input pixels. The worker copies them before
  ``add_pred_to_datasample`` changes the keypoints in place.

The final keypoints and scores in source-image coordinates come from the ``PoseDataSample`` results of
``inference_topdown``. The images come from the host cache as BGR uint8 arrays, so that the host and the
upstream use the same decoded pixels. With ``/coco`` the worker also decodes each JPEG file with
``mmcv.imread`` and records if the two decodes are equal.

Reference crop. When the job has ``reference_crop``, the worker also loads the affine crop reference file
(``/repo/plans/sidecar-reference-pre_resize_affine_person_crop.py``) by path and makes the reference crop
of the host box with the OpenCV of this container. It records if that crop and its ``M`` are equal to
the upstream crop and ``M``. The host warps with its own OpenCV, so this check separates the arithmetic
of the crop from the OpenCV version.

Outputs: ``/job/upstream/dump.json`` and one ``.npy`` file for each array in ``/job/upstream/arrays/``
(axis 0 is the person index of the job). The dump has no host path and no host name.

usage (in the container)::

    python3 -I -u -B pose_parity_mmpose_worker.py --job /job/job.json --out /job/upstream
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

WORKER = "notes/decisions/scripts/pose_parity_mmpose_worker.py"
MMPOSE_CLONE = "/root/workspace/mmpose"
DUMP_FORMAT = "pose-parity-dump-1"
JOB_FORMAT = "pose-parity-job-1"
SAVE_LEVELS = ("all", "standard", "minimal")
MINIMAL_ARRAYS = ("kpt_crop", "score", "kpt_src", "score_src", "visible")
"""The per-mode arrays that the save level ``minimal`` keeps (no crop, no tensor, no raw output)."""


def log(message):
    print("[mmpose-worker] " + message, flush=True)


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
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def to_numpy(value):
    """Return a NumPy copy of a tensor or an array."""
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
    """The values that the wrappers copy during one call of ``inference_topdown``."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.warp = []
        self.crops = None
        self.inputs = None
        self.head_out = []
        self.flip_back = []
        self.decode_in = None
        self.decode_out = None


def install_wrappers(model, capture):
    """Install the pass-through wrappers. Return the names of the wrapped objects."""
    from mmpose.datasets.transforms import topdown_transforms

    wrapped = []
    original_warp = topdown_transforms.get_warp_matrix

    def warp_wrapper(*args, **kwargs):
        matrix = original_warp(*args, **kwargs)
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

    topdown_transforms.get_warp_matrix = warp_wrapper
    wrapped.append("mmpose.datasets.transforms.topdown_transforms.get_warp_matrix")

    def pre_hook(module, args):
        data = args[0]
        capture.crops = [to_numpy(item) for item in data["inputs"]]

    def post_hook(module, args, output):
        capture.inputs = to_numpy(output["inputs"])

    model.data_preprocessor.register_forward_pre_hook(pre_hook)
    model.data_preprocessor.register_forward_hook(post_hook)
    wrapped.append("model.data_preprocessor (forward pre-hook and forward hook)")

    head = model.head
    original_forward = head.forward

    def forward_wrapper(*args, **kwargs):
        outputs = original_forward(*args, **kwargs)
        capture.head_out.append(tuple(to_numpy(item) for item in outputs))
        return outputs

    head.forward = forward_wrapper
    wrapped.append("model.head.forward (instance attribute)")

    head_module = sys.modules[type(head).__module__]
    if hasattr(head_module, "flip_vectors"):
        original_flip = head_module.flip_vectors

        def flip_wrapper(*args, **kwargs):
            outputs = original_flip(*args, **kwargs)
            capture.flip_back.append(tuple(to_numpy(item) for item in outputs))
            return outputs

        head_module.flip_vectors = flip_wrapper
        wrapped.append(type(head).__module__ + ".flip_vectors")

    original_decode = head.decode

    def decode_wrapper(batch_outputs):
        if isinstance(batch_outputs, tuple):
            capture.decode_in = tuple(to_numpy(item) for item in batch_outputs)
        else:
            capture.decode_in = (to_numpy(batch_outputs),)
        preds = original_decode(batch_outputs)
        copies = []
        for instance in preds:
            item = {"keypoints": np.array(instance.keypoints, copy=True),
                    "keypoint_scores": np.array(instance.keypoint_scores, copy=True)}
            if "keypoints_visible" in instance:
                item["keypoints_visible"] = np.array(instance.keypoints_visible, copy=True)
            copies.append(item)
        capture.decode_out = copies
        return preds

    head.decode = decode_wrapper
    wrapped.append("model.head.decode (instance attribute)")
    return wrapped


SOURCE_FILES = (
    "apis/inference.py",
    "models/pose_estimators/topdown.py",
    "models/heads/coord_cls_heads/rtmcc_head.py",
    "models/heads/coord_cls_heads/rtmw_head.py",
    "models/heads/base_head.py",
    "models/utils/tta.py",
    "models/data_preprocessors/data_preprocessor.py",
    "datasets/transforms/loading.py",
    "datasets/transforms/common_transforms.py",
    "datasets/transforms/topdown_transforms.py",
    "datasets/transforms/formatting.py",
    "structures/bbox/transforms.py",
    "codecs/simcc_label.py",
    "codecs/utils/post_processing.py",
)
"""The mmpose files of the dump path. The worker compares the installed package with the clone."""


def git_state(root):
    """The commit of the mmpose clone, and the files of the installed package against the clone.

    The image installs mmpose 1.3.2 with pip (``dist-packages``) and clones the tag ``v1.3.2`` to
    ``/root/workspace/mmpose`` (``mmdeploy-convert/Dockerfile.exporter``). The worker imports the installed
    package, so it records that the files of the dump path are equal to the clone.
    """
    import mmpose

    def run(*args):
        result = subprocess.run(["git", "-C", root] + list(args), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain", "--untracked-files=no")
    package = os.path.dirname(os.path.abspath(mmpose.__file__))
    files = {}
    for name in SOURCE_FILES:
        installed = os.path.join(package, name)
        cloned = os.path.join(root, "mmpose", name)
        files[name] = {
            "installed_sha256": sha256_file(installed) if os.path.isfile(installed) else None,
            "clone_sha256": sha256_file(cloned) if os.path.isfile(cloned) else None,
        }
        files[name]["equal"] = files[name]["installed_sha256"] == files[name]["clone_sha256"]
    return {"repo": "open-mmlab/mmpose", "clone": root, "commit": run("rev-parse", "HEAD"),
            "tracked_changes": [line for line in (status or "").splitlines() if line.strip()],
            "installed_package": package, "installed_version": mmpose.__version__,
            "installed_files_equal_clone": all(item["equal"] for item in files.values()), "files": files}


def environment(device):
    import cv2
    import mmcv
    import mmengine
    import mmpose
    import torch

    record = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "mmpose": mmpose.__version__,
        "mmengine": mmengine.__version__,
        "mmcv": mmcv.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "device": device,
        "torch_num_threads": torch.get_num_threads(),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }
    if device.startswith("cuda"):
        record["gpu_name"] = torch.cuda.get_device_name(0)
    return record


def dataset_meta_record(model, cfg):
    """Return the dataset metainfo of the model (from the checkpoint or the config) and a check."""
    from mmpose.apis.inference import dataset_meta_from_config

    meta = model.dataset_meta or {}
    names = meta.get("keypoint_id2name") or {}
    keypoint_names = [names[index] for index in range(len(names))] if names else None
    record = {
        "dataset_name": meta.get("dataset_name"),
        "num_keypoints": meta.get("num_keypoints"),
        "keypoint_names": keypoint_names,
        "flip_indices": plain(meta.get("flip_indices")),
        "flip_pairs": plain(meta.get("flip_pairs")),
        "sigmas": plain(meta.get("sigmas")),
    }
    try:
        config_meta = dataset_meta_from_config(cfg, dataset_mode="test") or {}
    except Exception as error:  # the config may not give a test metainfo
        config_meta = {}
        record["config_metainfo_error"] = "{}: {}".format(type(error).__name__, error)
    if config_meta:
        config_names = config_meta.get("keypoint_id2name") or {}
        record["config_test_metainfo"] = {
            "dataset_name": config_meta.get("dataset_name"),
            "flip_indices_equal": plain(config_meta.get("flip_indices")) == record["flip_indices"],
            "sigmas_equal": plain(config_meta.get("sigmas")) == record["sigmas"],
            "names_equal": [config_names[i] for i in range(len(config_names))] == keypoint_names,
        }
    return record


def config_record(cfg, job):
    model = cfg.model
    return {
        "path": job["config"],
        "sha256": sha256_file(job["config"]),
        "expected_sha256": job.get("config_sha256"),
        "input_size_wh": plain(cfg.codec["input_size"]) if "codec" in cfg else None,
        "codec": plain(cfg.get("codec")),
        "test_cfg": plain(model.get("test_cfg")),
        "data_preprocessor": plain(model.get("data_preprocessor")),
        "head_type": plain(model.head.get("type")),
        "test_pipeline": plain(cfg.test_dataloader.dataset.pipeline),
        "test_dataset_type": plain(cfg.test_dataloader.dataset.get("type")),
    }


def check_hash(label, path, expected):
    actual = sha256_file(path)
    if expected and actual != expected.lower():
        raise SystemExit("{}: SHA-256 {} is not the expected {}".format(label, actual, expected))
    return actual


def decode_check(person, image, coco_root):
    """Decode the JPEG file with mmcv.imread and compare it with the host array."""
    import mmcv

    path = os.path.join(coco_root, person["file_name"])
    if not os.path.isfile(path):
        return {"result": "no file"}
    decoded = mmcv.imread(path)
    if decoded.shape != image.shape:
        return {"result": "shape differs", "shape": list(decoded.shape)}
    difference = np.abs(decoded.astype(np.int16) - image.astype(np.int16))
    return {"result": "equal" if not difference.any() else "differs",
            "max_abs": int(difference.max()), "pixels_differ": int(np.count_nonzero(difference.any(axis=-1)))}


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
        return lambda name: not name.split(".")[-1].startswith("back_")
    return lambda name: "." in name and name.split(".")[-1] in MINIMAL_ARRAYS


def run_mode(model, capture, image, box, mode, flip_config):
    from mmpose.apis import inference_topdown

    model.test_cfg["flip_test"] = bool(flip_config) if mode == "flip" else False
    capture.reset()
    started = time.time()
    results = inference_topdown(model, image, bboxes=box, bbox_format="xyxy")
    seconds = time.time() - started
    if len(results) != 1:
        raise RuntimeError("inference_topdown gave {} results for one box".format(len(results)))
    sample = results[0]
    instances = sample.pred_instances
    expected_passes = 2 if mode == "flip" else 1
    if len(capture.head_out) != expected_passes:
        raise RuntimeError("mode {}: {} head passes, expected {}".format(mode, len(capture.head_out), expected_passes))
    if mode == "flip" and len(capture.flip_back) != 1:
        raise RuntimeError("mode flip: {} flip_vectors calls, expected 1".format(len(capture.flip_back)))
    if len(capture.warp) != 1 or capture.crops is None or capture.inputs is None or capture.decode_out is None:
        raise RuntimeError("mode {}: a wrapper did not capture its value".format(mode))
    return {
        "sample": sample,
        "keypoints": np.array(instances.keypoints, copy=True),
        "keypoint_scores": np.array(instances.keypoint_scores, copy=True),
        "seconds": seconds,
    }


def store_mode(store, index, mode, capture, result):
    prefix = mode + "."
    pass_one = capture.head_out[0]
    store.put(prefix + "raw_x", index, pass_one[0][0], "N,K,X_bins: head output of the crop (pass 1)")
    store.put(prefix + "raw_y", index, pass_one[1][0], "N,K,Y_bins: head output of the crop (pass 1)")
    if mode == "flip":
        pass_two = capture.head_out[1]
        store.put(prefix + "raw_x_flip", index, pass_two[0][0], "N,K,X_bins: head output of the mirror input (pass 2)")
        store.put(prefix + "raw_y_flip", index, pass_two[1][0], "N,K,Y_bins: head output of the mirror input (pass 2)")
        back = capture.flip_back[0]
        store.put(prefix + "back_x", index, back[0][0], "N,K,X_bins: flip_vectors output of pass 2")
        store.put(prefix + "back_y", index, back[1][0], "N,K,Y_bins: flip_vectors output of pass 2")
        store.put(prefix + "decode_x", index, capture.decode_in[0][0], "N,K,X_bins: decode input (average)")
        store.put(prefix + "decode_y", index, capture.decode_in[1][0], "N,K,Y_bins: decode input (average)")
    decoded = capture.decode_out[0]
    store.put(prefix + "kpt_crop", index, decoded["keypoints"][0], "N,K,2: decoded keypoints, model-input pixels")
    store.put(prefix + "score", index, decoded["keypoint_scores"][0], "N,K: decoded keypoint scores")
    if "keypoints_visible" in decoded:
        store.put(prefix + "visible", index, decoded["keypoints_visible"][0], "N,K: decoded keypoints_visible")
    store.put(prefix + "kpt_src", index, result["keypoints"][0], "N,K,2: final keypoints, source-image pixels")
    store.put(prefix + "score_src", index, result["keypoint_scores"][0], "N,K: final keypoint scores")


def person_record(person, capture, result):
    sample = result["sample"]
    meta = sample.metainfo
    warp = dict(capture.warp[0])
    warp["matrix"] = warp["matrix"].tolist()
    return {
        "index": person["index"],
        "person_id": person["person_id"],
        "image_id": person["image_id"],
        "bbox_input_xyxy_f32": person["bbox_xyxy_f32"],
        "input_center": plain(meta.get("input_center")),
        "input_scale": plain(meta.get("input_scale")),
        "input_center_dtype": str(np.asarray(meta.get("input_center")).dtype),
        "input_scale_dtype": str(np.asarray(meta.get("input_scale")).dtype),
        "input_size": plain(meta.get("input_size")),
        "flip_indices": plain(meta.get("flip_indices")),
        "warp": warp,
    }


def sweep(model, job_dir, sweep_name):
    """Run the data preprocessor of the model on the sweep image (each byte value in each channel)."""
    import torch
    from mmpose.structures import PoseDataSample

    image = np.load(os.path.join(job_dir, sweep_name))
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
    with torch.no_grad():
        output = model.data_preprocessor({"inputs": [tensor], "data_samples": [PoseDataSample()]}, False)
    values = to_numpy(output["inputs"][0]).astype(np.float32)
    path = os.path.join(job_dir, "upstream", "sweep_out.npy")
    np.save(path, values)
    return {
        "input": sweep_name,
        "input_sha256": sha256_array(image),
        "input_channel_order": "bgr",
        "note": "The data preprocessor reads the sweep image as BGR (bgr_to_rgb=True). Output channel c is "
                "input channel 2 - c.",
        "output": "upstream/sweep_out.npy",
        "output_shape": list(values.shape),
        "output_dtype": str(values.dtype),
        "function": "model.data_preprocessor (PoseDataPreprocessor, mmengine ImgDataPreprocessor.forward)",
    }


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    started = time.time()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    if job.get("format") != JOB_FORMAT or job.get("upstream") != "mmpose1":
        raise SystemExit("this worker reads {} jobs with upstream mmpose1".format(JOB_FORMAT))
    if job.get("save", "all") not in SAVE_LEVELS:
        raise SystemExit("unknown save level {}".format(job.get("save")))
    job_dir = os.path.dirname(os.path.abspath(args.job))
    out_dir = args.out
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    device = job.get("device", "cpu")
    torch_device = "cuda:0" if device == "cuda" else "cpu"

    from mmengine import Config
    from mmpose.apis import init_model

    record = {
        "format": DUMP_FORMAT,
        "worker": WORKER,
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "family": job["family"],
        "size_key": job["size_key"],
        "upstream": "mmpose1",
        "upstream_source": git_state(MMPOSE_CLONE),
        "environment": environment(torch_device),
        "job_sha256": sha256_file(args.job),
        "box_rule": job.get("box_rule"),
        "save": job.get("save", "all"),
    }
    config_sha = check_hash("config", job["config"], job.get("config_sha256"))
    checkpoint_sha = check_hash("checkpoint", job["checkpoint"], job.get("checkpoint_sha256"))
    log("config and checkpoint hashes ok")
    cfg = Config.fromfile(job["config"])
    record["config"] = config_record(cfg, job)
    record["config"]["sha256"] = config_sha
    record["checkpoint"] = {"path": job["checkpoint"], "sha256": checkpoint_sha,
                            "bytes": os.path.getsize(job["checkpoint"])}
    flip_config = bool((cfg.model.get("test_cfg") or {}).get("flip_test", False))
    model = init_model(job["config"], job["checkpoint"], device=torch_device)
    record["dataset_meta"] = dataset_meta_record(model, cfg)
    record["dataset_meta"]["source"] = "model.dataset_meta after mmpose.apis.init_model (checkpoint, then config)"
    capture = Capture()
    record["wrapped"] = install_wrappers(model, capture)

    modes = [mode for mode in job.get("modes", ["flip", "noflip"]) if mode in ("flip", "noflip")]
    if not flip_config and "flip" in modes:
        modes = [mode for mode in modes if mode != "flip"]
        record["note_modes"] = "The config sets no flip test, so the worker runs only the mode noflip."
    record["modes"] = {}
    for mode in modes:
        test_cfg = dict(plain(model.test_cfg))
        test_cfg["flip_test"] = flip_config if mode == "flip" else False
        record["modes"][mode] = {"test_cfg": test_cfg}

    persons = job["persons"]
    store = ArrayStore(os.path.join(out_dir, "arrays"), len(persons), keep_function(job.get("save", "all")))
    person_records = []
    noflip_vs_flip = []
    coco_root = job.get("coco_images")
    for person in persons:
        index = person["index"]
        image = np.load(person["image_npy"])
        if job.get("check_image_sha256", True):
            actual = sha256_array(image)
            if person.get("image_sha256") and actual != person["image_sha256"]:
                raise SystemExit("image {}: SHA-256 differs from the job".format(person["image_id"]))
        box = np.array([person["bbox_xyxy_f32"]], dtype=np.float32)
        item = None
        seconds = {}
        pass_one = {}
        for mode in modes:
            result = run_mode(model, capture, image, box, mode, flip_config)
            seconds[mode] = round(result["seconds"], 4)
            if item is None:
                item = person_record(person, capture, result)
                crop = capture.crops[0].transpose(1, 2, 0)
                store.put("crop", index, crop, "N,H,W,3 uint8, BGR: the TopdownAffine output (PackPoseInputs)")
                store.put("input", index, capture.inputs[0], "N,3,H,W float32, RGB: data_preprocessor output")
                reference, reference_pixels = reference_crop(job, person, image)
                if reference is not None:
                    reference.update(compare_crop(crop, reference_pixels))
                    reference["matrix_max_abs"] = float(np.max(np.abs(np.asarray(reference["matrix"])
                                                                      - np.asarray(item["warp"]["matrix"]))))
                    item["reference_crop"] = reference
                    store.put("crop_reference", index, reference_pixels,
                              "N,H,W,3 uint8, BGR: the reference-file crop with the OpenCV of the container")
            store_mode(store, index, mode, capture, result)
            pass_one[mode] = capture.head_out[0]
        if "flip" in pass_one and "noflip" in pass_one:
            difference = max(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                             for a, b in zip(pass_one["flip"], pass_one["noflip"]))
            noflip_vs_flip.append(difference)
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
        "decode_check": None if not coco_root else {
            "equal": sum(1 for item in person_records if item["decode_check"].get("result") == "equal"),
            "persons": len(person_records)},
    }
    if job.get("sweep"):
        record["sweep"] = sweep(model, job_dir, job["sweep"])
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
