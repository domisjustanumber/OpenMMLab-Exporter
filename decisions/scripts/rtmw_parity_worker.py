"""Container worker of the ``rtmw-wholebody133`` sidecar parity check (the upstream side).

This file uses ASD-STE100 Simplified Technical English.

The host script ``decisions/scripts/rtmw_parity.py`` (subcommand ``container``) starts this worker in
the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8, mmpose 1.3.2, mmcv
2.1.0, mmengine 0.10.3, torch 2.0.0, NumPy 1.24.4, OpenCV 4.5.4). Keep this file compatible with
Python 3.8. Do not import a host package. The host mounts the repository read-only at ``/repo``,
COCO val2017 read-only at ``/coco`` and the output folder at ``/out``. The container has no network.
The weights come from the image (``/data/pth``), not from the checkout.

For each size of the job, the worker loads the model with ``mmpose.apis.init_model`` from the
upstream config and its weights (decision 0007: the configs are not changed). The config sets
``test_cfg=dict(flip_test=True)``. The flip test is out of scope (ADR-8QD0 item 4, intake row K4a),
so the worker sets ``model.test_cfg["flip_test"] = False`` before the first call. It records the
config value (a copy that it makes before ``init_model``, because the model shares the config
object) and the value of the run.

For each image of the job, in that order, the worker does these steps:

1. It decodes the image with the first transform of the test pipeline (``LoadImage``, mmcv
   ``imfrombytes`` with the cv2 backend, BGR). This decoded image is the source image of the
   sidecar contract. The host uses it, so that a JPEG decoder difference is not in the comparison.
2. It calls the upstream API ``mmpose.apis.inference_topdown(model, image, bboxes, "xyxy")`` once,
   with all person boxes of the image as one float32 ``(N, 4)`` array. With an array, ``LoadImage``
   keeps the image. The other transforms are ``GetBBoxCenterScale``, ``TopdownAffine`` and
   ``PackPoseInputs``. The call runs ``model.test_step`` on the batch of N crops.
3. Pass-through wrappers copy these values during the call. They do not change a value:

   - ``get_warp_matrix`` in ``mmpose.datasets.transforms.topdown_transforms``: the warp matrix ``M``
     of each person (``TopdownAffine``);
   - a forward pre-hook on ``model.data_preprocessor``: the warped uint8 crops (CHW, BGR);
   - a forward hook on ``model.data_preprocessor``: the model input tensor (after ``bgr_to_rgb``
     and the normalization). This is the upstream preprocessed tensor;
   - ``model.head.forward`` (instance attribute): the raw ``simcc_x`` and ``simcc_y`` of the batch;
   - ``model.head.decode`` (instance attribute): the decode input and mmpose's own decode of it
     (``SimCCLabel.decode``: the keypoints in model-input pixels and the scores). The worker copies
     them before ``add_pred_to_datasample`` changes the keypoints in place.

   The final keypoints and scores in source pixels come from the ``PoseDataSample`` results of
   ``inference_topdown`` (``add_pred_to_datasample``), with the ``input_center`` and
   ``input_scale`` of each sample.
4. The container re-warp: ``cv2.warpAffine(image, M, (W, H), flags=cv2.INTER_LINEAR)`` with the
   OpenCV of this container must give the upstream crop. This shows that the upstream crop is the
   plain warp of ``M`` with the default border (``BORDER_CONSTANT``, value 0).
5. The TF32 diagnostic of parity step 3. The torch defaults stay for the call (cuDNN TF32 on,
   decision 0012). The worker stops when cuDNN TF32 is off at the start. After the call, the worker
   runs ``extract_feat`` and the original ``head.forward`` again on the captured tensor: one time
   with the defaults (a repeat check) and one time with ``torch.backends.cudnn.allow_tf32`` and
   ``torch.backends.cuda.matmul.allow_tf32`` set to False (``*_off``). Then it sets the flags back.

After the images, for each size, the worker makes the crafted decode input (``crafted_rows``):
the raw rows of the first person of the job, with one change in each of the first
``len(CRAFTED_CASES)`` keypoint rows (a score below 0, a score of exactly 0 and -0.0, a tie of the
argmax, NaN values and other branches of ``post.pose.decode.simcc``). It gives this input to the
original ``model.head.decode`` (the upstream ``SimCCLabel.decode``). The real model output can have
no such row, so this is the only way to run these branches on the upstream code. The host compares
``decode_simcc`` with this upstream result (G4).

Outputs in ``--out``: ``upstream_<size>.npz`` for each size (keys ``<person key>__<name>`` and
``crafted__<name>``), ``decoded.npz`` (the decoded image of each image, from the first size; the
other sizes must give the same SHA-256) and ``worker.json`` (the SHA-256 of this file, versions,
torch flags, the SHA-256 of the weights, of the configs and of the upstream source files, the row
count of each image and the results of the checks). The output has no host path.

usage (in the container)::

    python3 /repo/decisions/scripts/rtmw_parity_worker.py --job /out/job.json --out /out/worker
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import inspect
import json
import os
import platform
import sys
import time

EXPECTED_TRANSFORMS = ["LoadImage", "GetBBoxCenterScale", "TopdownAffine", "PackPoseInputs"]
"""The transforms of the test pipeline, in order."""
UPSTREAM_MODULES = [
    "mmpose.apis.inference",
    "mmpose.models.pose_estimators.topdown",
    "mmpose.models.pose_estimators.base",
    "mmpose.models.heads.coord_cls_heads.rtmw_head",
    "mmpose.models.heads.base_head",
    "mmpose.models.data_preprocessors.data_preprocessor",
    "mmpose.datasets.transforms.loading",
    "mmpose.datasets.transforms.common_transforms",
    "mmpose.datasets.transforms.topdown_transforms",
    "mmpose.datasets.transforms.formatting",
    "mmpose.structures.bbox.transforms",
    "mmpose.codecs.simcc_label",
    "mmpose.codecs.utils.post_processing",
    "mmcv.transforms.loading",
    "mmcv.image.io",
    "mmengine.model.base_model.data_preprocessor",
]


def log(message):
    print("[rtmw-worker] " + message, flush=True)


def sha256_file(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_files():
    """Return ``{package-relative path: SHA-256}`` of the upstream code that this worker uses."""
    result = {}
    for name in UPSTREAM_MODULES:
        module = importlib.import_module(name)
        top = importlib.import_module(name.split(".")[0])
        root = os.path.dirname(os.path.dirname(top.__file__))
        result[os.path.relpath(module.__file__, root).replace(os.sep, "/")] = sha256_file(module.__file__)
    return result


def plain(value):
    """Return *value* as plain JSON data."""
    import numpy as np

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
    import numpy as np

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.array(value, copy=True)


class Capture(object):
    """The values that the wrappers copy during one call of ``inference_topdown``."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.warp = []
        self.crops = None
        self.inputs = None
        self.head_out = []
        self.decode_in = None
        self.decode_out = None


def wrap_warp_matrix(capture):
    """Wrap ``get_warp_matrix`` of the topdown transforms module (one time for the process)."""
    import numpy as np
    from mmpose.datasets.transforms import topdown_transforms

    original = topdown_transforms.get_warp_matrix

    def warp_wrapper(*args, **kwargs):
        matrix = original(*args, **kwargs)
        capture.warp.append({
            "matrix": np.array(matrix, dtype=np.float64, copy=True),
            "center": np.array(args[0], copy=True) if args else None,
            "scale": np.array(args[1], copy=True) if len(args) > 1 else None,
            "rot": float(args[2]) if len(args) > 2 else float(kwargs.get("rot", 0.0)),
        })
        return matrix

    topdown_transforms.get_warp_matrix = warp_wrapper
    return "mmpose.datasets.transforms.topdown_transforms.get_warp_matrix"


def install_model_wrappers(model, capture):
    """Install the hooks and the instance-attribute wrappers of one model. Return the original forward."""
    import numpy as np

    def pre_hook(module, args):
        capture.crops = [to_numpy(item) for item in args[0]["inputs"]]

    def post_hook(module, args, output):
        capture.inputs = to_numpy(output["inputs"])

    model.data_preprocessor.register_forward_pre_hook(pre_hook)
    model.data_preprocessor.register_forward_hook(post_hook)

    head = model.head
    original_forward = head.forward

    def forward_wrapper(*args, **kwargs):
        outputs = original_forward(*args, **kwargs)
        capture.head_out.append(tuple(to_numpy(item) for item in outputs))
        return outputs

    head.forward = forward_wrapper
    original_decode = head.decode

    def decode_wrapper(batch_outputs):
        items = batch_outputs if isinstance(batch_outputs, tuple) else (batch_outputs,)
        capture.decode_in = tuple(to_numpy(item) for item in items)
        preds = original_decode(batch_outputs)
        capture.decode_out = [{"keypoints": np.array(item.keypoints, copy=True),
                               "keypoint_scores": np.array(item.keypoint_scores, copy=True)} for item in preds]
        return preds

    head.decode = decode_wrapper
    return original_forward, original_decode, [
        "model.data_preprocessor (forward pre-hook and forward hook)",
        "model.head.forward (instance attribute)",
        "model.head.decode (instance attribute)",
    ]


CRAFTED_CASES = [
    "unchanged",
    "score < 0 (both rows shifted below 0)",
    "score == 0 (the smaller peak shifted to exactly 0)",
    "score == -0.0",
    "score tiny positive (1e-30)",
    "peak_x > peak_y",
    "peak_x < peak_y",
    "peak_x == peak_y",
    "argmax tie in simcc_x, second maximum at a lower bin",
    "argmax tie in simcc_y, second maximum at a higher bin",
    "constant simcc_x row (tie over all bins)",
    "peak at bin 0 of simcc_x",
    "peak at the last bin of simcc_y",
    "NaN in simcc_x",
    "NaN only in simcc_y",
    "NaN only in simcc_y, peak_x <= 0",
    "NaN in both rows",
]
"""The rows of the crafted decode input (G4). Row ``k`` gets the change ``CRAFTED_CASES[k]``."""


def crafted_rows(raw_x, raw_y):
    """Make the crafted decode input from the captured rows of one person (G4, the decode branches).

    The input is ``(K, X_bins)`` and ``(K, Y_bins)`` float32. The result is ``(1, K, bins)``
    float32. Row ``k < len(CRAFTED_CASES)`` gets the change ``CRAFTED_CASES[k]``. The other rows do
    not change. The worker gives this input to the upstream decode. The host gives it to
    ``decode_simcc``.
    """
    import numpy as np

    f32 = np.float32
    x = np.array(raw_x, dtype=f32, copy=True)
    y = np.array(raw_y, dtype=f32, copy=True)
    if x.shape[0] < len(CRAFTED_CASES):
        raise SystemExit("too few keypoints for the crafted decode input")
    for k, case in enumerate(CRAFTED_CASES):
        px, py = f32(x[k].max()), f32(y[k].max())
        if case.startswith("score < 0"):
            shift = f32(max(px, py) + f32(0.5))
            x[k] = x[k] - shift
            y[k] = y[k] - shift
        elif case.startswith("score == 0 "):
            low = f32(min(px, py))
            x[k] = x[k] - low
            y[k] = y[k] - low
        elif case == "score == -0.0":
            x[k] = f32(-1.0)
            x[k, 7] = f32(-0.0)
            y[k] = np.abs(y[k]) + f32(1.0)
        elif case.startswith("score tiny positive"):
            x[k] = f32(-1.0)
            x[k, 11] = f32(1e-30)
            y[k] = np.abs(y[k]) + f32(1.0)
        elif case == "peak_x > peak_y":
            x[k] = x[k] + (np.abs(py - px) + f32(1.0))
        elif case == "peak_x < peak_y":
            y[k] = y[k] + (np.abs(py - px) + f32(1.0))
        elif case == "peak_x == peak_y":
            bin_y = int(np.argmax(y[k]))
            y[k] = np.minimum(y[k], px)
            y[k, bin_y] = px
        elif case.startswith("argmax tie in simcc_x"):
            bin_x = int(np.argmax(x[k]))
            if bin_x < 9:
                x[k, bin_x] = f32(px - f32(1.0))
                x[k, bin_x + 9] = px
                x[k, bin_x + 3] = px
            else:
                x[k, bin_x - 9] = px
        elif case.startswith("argmax tie in simcc_y"):
            bin_y = int(np.argmax(y[k]))
            y[k, min(bin_y + 9, y.shape[1] - 1)] = py
        elif case.startswith("constant simcc_x"):
            x[k] = np.abs(px) + f32(0.25)
        elif case == "peak at bin 0 of simcc_x":
            x[k, 0] = px + f32(1.0)
        elif case == "peak at the last bin of simcc_y":
            y[k, -1] = py + f32(1.0)
        elif case == "NaN in simcc_x":
            x[k, 5] = np.nan
        elif case == "NaN only in simcc_y":
            x[k] = np.abs(x[k]) + f32(0.5)
            y[k, 13] = np.nan
        elif case.startswith("NaN only in simcc_y, peak_x <= 0"):
            x[k] = -np.abs(x[k]) - f32(0.5)
            y[k, 13] = np.nan
        elif case == "NaN in both rows":
            x[k, 3] = np.nan
            y[k, 17] = np.nan
    return x[None], y[None]


def topdown_affine_call():
    """Read the ``cv2.warpAffine`` call of ``TopdownAffine.transform`` in the installed source."""
    from mmpose.datasets.transforms.topdown_transforms import TopdownAffine

    source = inspect.getsource(TopdownAffine.transform)
    return {
        "flags_inter_linear": "flags=cv2.INTER_LINEAR" in source,
        "border_mode_given": "borderMode" in source,
        "border_value_given": "borderValue" in source,
        "use_udp_branch": "get_udp_warp_matrix" in source,
    }


def main():
    parser = argparse.ArgumentParser(description="rtmw-wholebody133 parity worker (container)")
    parser.add_argument("--job", required=True, help="container path of the job JSON")
    parser.add_argument("--out", required=True, help="container output folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import cv2
    import mmcv
    import mmengine
    import mmpose
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.apis import inference_topdown, init_model
    from mmpose.registry import TRANSFORMS

    started = time.time()
    with open(args.job, "r", encoding="utf-8") as handle:
        job = json.load(handle)
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.out):
        if name.endswith(".npz") or name == "worker.json":
            os.remove(os.path.join(args.out, name))

    tf32_start = {"cudnn": bool(torch.backends.cudnn.allow_tf32),
                  "matmul": bool(torch.backends.cuda.matmul.allow_tf32)}
    if not tf32_start["cudnn"]:
        raise SystemExit("cuDNN TF32 is off at the start. The run needs the torch default (decision 0012).")

    capture = Capture()
    wrapped = [wrap_warp_matrix(capture)]
    affine_call = topdown_affine_call()
    decoded_images = {}
    decoded_sha = {}
    sizes_info = {}
    device = torch.device(args.device)

    for size_job in job["sizes"]:
        size = size_job["size"]
        model_cfg = size_job["model_cfg"]
        weights = size_job["weights"]
        cfg = Config.fromfile(model_cfg)
        flip_config = bool((cfg.model.get("test_cfg") or {}).get("flip_test", False))
        test_cfg_config = plain(copy.deepcopy(cfg.model.get("test_cfg")))
        model = init_model(cfg, weights, device=args.device)
        model.eval()
        model.test_cfg["flip_test"] = False
        original_forward, original_decode, model_wrapped = install_model_wrappers(model, capture)
        init_default_scope(cfg.get("default_scope", "mmpose"))
        pipeline_cfg = cfg.test_dataloader.dataset.pipeline
        names = [item["type"] for item in pipeline_cfg]
        if names != EXPECTED_TRANSFORMS:
            raise SystemExit("unexpected test pipeline: {}".format(names))
        load_image = TRANSFORMS.build(pipeline_cfg[0])
        affine_cfg = plain(pipeline_cfg[2])
        center_cfg = plain(pipeline_cfg[1])
        input_w, input_h = (int(v) for v in cfg.codec["input_size"])
        if [input_h, input_w] != [int(v) for v in size_job["input_hw"]]:
            raise SystemExit("{}: the codec input size is not the job input size".format(size))

        def forward_again(tensor_np, tf32, model=model, original_forward=original_forward):
            tensor = torch.from_numpy(tensor_np).to(device)
            torch.backends.cudnn.allow_tf32 = tf32
            torch.backends.cuda.matmul.allow_tf32 = tf32 and tf32_start["matmul"]
            try:
                with torch.no_grad():
                    feats = model.extract_feat(tensor)
                    out_x, out_y = original_forward(feats)
                return to_numpy(out_x), to_numpy(out_y)
            finally:
                torch.backends.cudnn.allow_tf32 = tf32_start["cudnn"]
                torch.backends.cuda.matmul.allow_tf32 = tf32_start["matmul"]

        arrays = {}
        checks = {"images": 0, "persons": 0, "rewarp_equal": 0, "decode_input_is_head_output": 0,
                  "box_equal": 0, "repeat_max_abs": 0.0, "mmpose_coordinates_at_minus_half": 0}
        rows = {}
        for item in job["images"]:
            key = item["key"]
            loaded = load_image({"img_path": item["path"]})
            image = np.ascontiguousarray(loaded["img"])
            sha = hashlib.sha256(image.tobytes()).hexdigest()
            if key not in decoded_sha:
                decoded_sha[key] = sha
                decoded_images[key] = image
            elif decoded_sha[key] != sha:
                raise SystemExit("the decoded image of {} changed between sizes".format(key))
            boxes = np.asarray(item["boxes"], dtype=np.float32).reshape(-1, 4)
            persons = item["persons"]
            if len(persons) != boxes.shape[0]:
                raise SystemExit("{}: {} person keys for {} boxes".format(key, len(persons), boxes.shape[0]))
            capture.reset()
            results = inference_topdown(model, image, bboxes=boxes, bbox_format="xyxy")
            rows[key] = len(results)
            count = boxes.shape[0]
            if len(results) != count or len(capture.warp) != count or capture.crops is None \
                    or capture.inputs is None or len(capture.head_out) != 1 or capture.decode_out is None \
                    or len(capture.crops) != count or len(capture.decode_out) != count:
                raise SystemExit("{}: a wrapper did not capture its value".format(key))
            raw_x, raw_y = capture.head_out[0]
            decode_same = (len(capture.decode_in) == 2 and np.array_equal(capture.decode_in[0], raw_x)
                           and np.array_equal(capture.decode_in[1], raw_y))
            checks["decode_input_is_head_output"] += int(decode_same)
            repeat_x, repeat_y = forward_again(capture.inputs, True)
            off_x, off_y = forward_again(capture.inputs, False)
            checks["repeat_max_abs"] = max(checks["repeat_max_abs"],
                                           float(np.abs(repeat_x - raw_x).max()), float(np.abs(repeat_y - raw_y).max()))
            for index, person in enumerate(persons):
                warp = capture.warp[index]
                if warp["rot"] != 0.0:
                    raise SystemExit("{}: rotation {} is not 0".format(person, warp["rot"]))
                sample = results[index]
                meta = sample.metainfo
                crop = capture.crops[index].transpose(1, 2, 0)
                rewarp = cv2.warpAffine(image, warp["matrix"], (input_w, input_h), flags=cv2.INTER_LINEAR)
                rewarp_equal = bool(np.array_equal(rewarp, crop))
                checks["rewarp_equal"] += int(rewarp_equal)
                gt_box = to_numpy(sample.gt_instances.bboxes).reshape(-1, 4)[0]
                checks["box_equal"] += int(np.array_equal(gt_box.astype(np.float32), boxes[index]))
                instances = sample.pred_instances
                decoded = capture.decode_out[index]
                checks["mmpose_coordinates_at_minus_half"] += int(np.count_nonzero(decoded["keypoints"][0] == -0.5))
                entry = {
                    "matrix": warp["matrix"],
                    "input_center": np.asarray(meta["input_center"]),
                    "input_scale": np.asarray(meta["input_scale"]),
                    "crop": np.ascontiguousarray(crop),
                    "rewarp_equal": np.asarray(rewarp_equal),
                    "tensor": np.ascontiguousarray(capture.inputs[index]),
                    "raw_x": np.ascontiguousarray(raw_x[index]),
                    "raw_y": np.ascontiguousarray(raw_y[index]),
                    "raw_x_off": np.ascontiguousarray(off_x[index]),
                    "raw_y_off": np.ascontiguousarray(off_y[index]),
                    "kpt_crop": np.asarray(decoded["keypoints"][0]),
                    "score": np.asarray(decoded["keypoint_scores"][0]),
                    "kpt_src": np.asarray(instances.keypoints[0]),
                    "score_src": np.asarray(instances.keypoint_scores[0]),
                    "box": gt_box,
                }
                for name, value in entry.items():
                    arrays["{}__{}".format(person, name)] = value
                checks["persons"] += 1
            checks["images"] += 1
        # G4, the decode branches: the upstream decode (the original ``head.decode``, which calls
        # ``SimCCLabel.decode``) on crafted rows made from the rows of the first person.
        first = job["images"][0]["persons"][0]
        crafted_x, crafted_y = crafted_rows(arrays["{}__raw_x".format(first)], arrays["{}__raw_y".format(first)])
        crafted_preds = original_decode((torch.from_numpy(crafted_x), torch.from_numpy(crafted_y)))
        if len(crafted_preds) != 1:
            raise SystemExit("{}: the crafted decode gave {} samples".format(size, len(crafted_preds)))
        arrays["crafted__raw_x"] = crafted_x[0]
        arrays["crafted__raw_y"] = crafted_y[0]
        arrays["crafted__kpt_crop"] = np.array(crafted_preds[0].keypoints, copy=True)[0]
        arrays["crafted__score"] = np.array(crafted_preds[0].keypoint_scores, copy=True)[0]
        path = os.path.join(args.out, "upstream_{}.npz".format(size))
        with open(path + ".tmp", "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(path + ".tmp", path)
        preprocessor = model.data_preprocessor
        sizes_info[size] = {
            "model_cfg": model_cfg,
            "weights": weights,
            "sha256": {"weights": sha256_file(weights), "model_cfg": sha256_file(model_cfg)},
            "transforms": names,
            "get_bbox_center_scale": center_cfg,
            "topdown_affine": affine_cfg,
            "codec": plain(cfg.codec),
            "test_cfg_config": test_cfg_config,
            "flip_test_config": flip_config,
            "test_cfg_run": plain(model.test_cfg),
            "rows": rows,
            "crafted": {"source_person": first, "cases": CRAFTED_CASES},
            "head_type": type(model.head).__name__,
            "data_preprocessor": {
                "type": type(preprocessor).__name__,
                "mean": [float(v) for v in preprocessor.mean.view(-1).tolist()],
                "std": [float(v) for v in preprocessor.std.view(-1).tolist()],
                "bgr_to_rgb": bool(getattr(preprocessor, "_channel_conversion", False)),
            },
            "wrapped": wrapped + model_wrapped,
            "checks": checks,
        }
        log("{}: {} images, {} persons, re-warp equal {}, decode input is head output {}, box equal {}, "
            "repeat max {:.3g}, {:.0f} s".format(size, checks["images"], checks["persons"], checks["rewarp_equal"],
                                                checks["decode_input_is_head_output"], checks["box_equal"],
                                                checks["repeat_max_abs"], time.time() - started))
        del model
        torch.cuda.empty_cache()

    decoded_path = os.path.join(args.out, "decoded.npz")
    with open(decoded_path + ".tmp", "wb") as handle:
        np.savez_compressed(handle, **decoded_images)
    os.replace(decoded_path + ".tmp", decoded_path)

    info = {
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "sizes": sizes_info,
        "decoded_sha256": decoded_sha,
        "topdown_affine_call": affine_call,
        "upstream_files": upstream_files(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "mmpose": mmpose.__version__,
            "mmcv": mmcv.__version__,
            "mmengine": mmengine.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "torch_flags_at_start": {"cudnn_allow_tf32": tf32_start["cudnn"],
                                 "cuda_matmul_allow_tf32": tf32_start["matmul"],
                                 "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                                 "cudnn_deterministic": bool(torch.backends.cudnn.deterministic)},
        "device_name": torch.cuda.get_device_name(device),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(args.out, "worker.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    log("done in {:.0f} s".format(time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
