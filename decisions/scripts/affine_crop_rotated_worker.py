"""Container worker of ``affine_crop_rotated_check.py``: the mmpose side of the rotated crop.

This file uses ASD-STE100 Simplified Technical English.

The worker runs in the exporter image (mmpose 1.3.2, Python 3.8). The host script writes the job
(``rotated_job.json``) and the box file (``g2_boxes.npy``). The worker does three steps:

1. G2. For each box of the box file, each target size, each value of ``maintain_aspect_ratio`` and
   each rotation of the job, it computes the upstream ``M``: ``bbox_xyxy2cs(box, padding)``, then
   ``TopdownAffine._fix_aspect_ratio`` when ``maintain_aspect_ratio`` is true, then
   ``get_warp_matrix(center, scale, rot_deg, (T_w, T_h), fix_aspect_ratio=maintain)``. ``rot_deg`` is
   the float64 value of the job (the host computes ``math.degrees(r)``). It also computes the ``M``,
   the centre and the crop size of the bundle reference file (``/bundle``) for the ROI of the box with
   the rotation ``r``, in this container. It writes both to ``g2.npz``.
2. G3. For each size of the job, each image, each rotation and each person, it runs the upstream test
   pipeline (``LoadImage``, ``GetBBoxCenterScale``, ``TopdownAffine``, ``PackPoseInputs``) with
   ``bbox_rotation`` in degrees, and ``model.test_step`` with the flip test off. The pipeline is the
   pipeline of ``inference_topdown`` with one more key in the data info: ``bbox_rotation``
   (``TopdownAffine.transform`` reads it). The wrappers of ``rtmw_parity_worker.py`` copy the upstream
   ``M`` of each person, the warped uint8 crops, the model input tensor, the raw ``simcc_x`` and
   ``simcc_y`` and mmpose's decode in model-input pixels. The worker makes the bundle crop
   (``affine_crop`` of the reference file) of the same decoded image and the same ROI, and compares
   it with the upstream crop in this container (one OpenCV build).
3. G4 data. It writes the upstream tensor, the raw rows, the decode and mmpose's own final keypoints
   of each crop to ``upstream_<size>.npz``. The host runs the ONNX files on the tensors.

Outputs in ``--out``: ``g2.npz``, ``upstream_<size>.npz`` (keys ``<person>__r<k>__<name>``) and
``worker.json`` (the SHA-256 of this file, of the bundle reference file and of the upstream source
files, the versions and the G3 counts). The output has no host path.

usage (in the container)::

    python3 /repo/decisions/scripts/affine_crop_rotated_worker.py --job /out/rotated_job.json --out /out/worker
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rtmw_parity_worker as rpw  # noqa: E402  (the capture wrappers; decided script, imported unchanged)

EXPECTED_TRANSFORMS = ["LoadImage", "GetBBoxCenterScale", "TopdownAffine", "PackPoseInputs"]
UPSTREAM_MODULES = [
    "mmpose.apis.inference",
    "mmpose.models.pose_estimators.topdown",
    "mmpose.datasets.transforms.common_transforms",
    "mmpose.datasets.transforms.topdown_transforms",
    "mmpose.structures.bbox.transforms",
    "mmpose.codecs.simcc_label",
]


def log(message):
    print("[rotated-worker] " + message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_files():
    import importlib

    result = {}
    for name in UPSTREAM_MODULES:
        module = importlib.import_module(name)
        top = importlib.import_module(name.split(".")[0])
        root = os.path.dirname(os.path.dirname(top.__file__))
        result[os.path.relpath(module.__file__, root).replace(os.sep, "/")] = sha256_file(module.__file__)
    return result


def run_g2(job, out_dir, ref):
    """G2: the upstream M and the bundle M of each box, target, aspect value and rotation."""
    import numpy as np
    from mmpose.datasets.transforms.topdown_transforms import TopdownAffine
    from mmpose.structures.bbox import bbox_xyxy2cs, get_warp_matrix

    boxes = np.load(os.path.join(out_dir, "..", "g2_boxes.npy"))
    if boxes.dtype != np.float32 or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise SystemExit("g2_boxes.npy must be a float32 (N, 4) array")
    padding = float(job["expand_ratio"])
    targets = job["targets"]
    rotations = job["rotations"]
    degrees = job["rotations_deg"]
    shape = (len(targets), 2, len(rotations), boxes.shape[0])
    up_m = np.zeros(shape + (2, 3), np.float64)
    bu_m = np.zeros(shape + (2, 3), np.float64)
    up_cs = np.zeros(shape[:2] + (boxes.shape[0], 4), np.float64)
    bu_cs = np.zeros(shape + (4,), np.float64)
    center, scale = bbox_xyxy2cs(boxes, padding=padding)
    if center.dtype != np.float32 or scale.dtype != np.float32:
        raise SystemExit("bbox_xyxy2cs did not keep the float32 dtype of the boxes")
    started = time.time()
    for t, (t_h, t_w) in enumerate(targets):
        fixed = TopdownAffine._fix_aspect_ratio(scale, aspect_ratio=t_w / t_h)
        for a, maintain in enumerate((True, False)):
            used = fixed if maintain else scale
            up_cs[t, a] = np.concatenate([center, used], axis=1)
            policy = {"expand_ratio": padding, "maintain_aspect_ratio": maintain}
            for k, (r, deg) in enumerate(zip(rotations, degrees)):
                for n in range(boxes.shape[0]):
                    up_m[t, a, k, n] = get_warp_matrix(center[n], used[n], float(deg), output_size=(t_w, t_h),
                                                       fix_aspect_ratio=maintain)
                    c_x, c_y, w, h, _ = ref.roi_from_box(boxes[n])
                    geo = ref.crop_geometry((c_x, c_y, w, h, float(r)), (t_h, t_w), policy)
                    bu_m[t, a, k, n] = geo["matrix"]
                    bu_cs[t, a, k, n] = geo["center"] + [geo["crop_w"], geo["crop_h"]]
        log("G2 target {}x{}: done, {:.0f} s".format(t_h, t_w, time.time() - started))
    path = os.path.join(out_dir, "g2.npz")
    np.savez(path, upstream_matrix=up_m, bundle_matrix=bu_m, upstream_center_scale=up_cs,
             bundle_center_size=bu_cs)
    equal = int(np.count_nonzero(np.all(up_m == bu_m, axis=(-2, -1))))
    return {"rois": int(np.prod(shape)), "matrix_equal": equal,
            "max_abs_diff": float(np.abs(up_m - bu_m).max())}


def main():
    parser = argparse.ArgumentParser(description="rotated affine crop worker (container)")
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import cv2
    import mmcv
    import mmengine
    import mmpose
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.dataset import Compose, pseudo_collate
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model

    started = time.time()
    with open(args.job, "r", encoding="utf-8") as handle:
        job = json.load(handle)
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.out):
        if name.endswith(".npz") or name == "worker.json":
            os.remove(os.path.join(args.out, name))
    sys.path[:0] = ["/bundle", "/landed"]
    import pre_resize_affine_crop as ref

    reference_sha = sha256_file(ref.__file__)
    if reference_sha != job["reference_sha256"]:
        raise SystemExit("the bundle reference file in /bundle is not the file of the job")

    g2 = run_g2(job, args.out, ref)
    log("G2: {} of {} M equal, max abs diff {:.3g}".format(g2["matrix_equal"], g2["rois"], g2["max_abs_diff"]))

    tf32_start = {"cudnn": bool(torch.backends.cudnn.allow_tf32),
                  "matmul": bool(torch.backends.cuda.matmul.allow_tf32)}
    capture = rpw.Capture()
    wrapped = [rpw.wrap_warp_matrix(capture)]
    affine_call = rpw.topdown_affine_call()
    rotations = job["rotations"]
    degrees = job["rotations_deg"]
    padding = float(job["expand_ratio"])
    sizes_info = {}
    decoded_sha = {}
    for size_job in job["sizes"]:
        size = size_job["size"]
        cfg = Config.fromfile(size_job["model_cfg"])
        model = init_model(cfg, size_job["weights"], device=args.device)
        model.eval()
        model.test_cfg["flip_test"] = False
        rpw.install_model_wrappers(model, capture)
        init_default_scope(cfg.get("default_scope", "mmpose"))
        pipeline_cfg = cfg.test_dataloader.dataset.pipeline
        names = [item["type"] for item in pipeline_cfg]
        if names != EXPECTED_TRANSFORMS:
            raise SystemExit("unexpected test pipeline: {}".format(names))
        pipeline = Compose(pipeline_cfg)
        input_w, input_h = (int(v) for v in cfg.codec["input_size"])
        if [input_h, input_w] != [int(v) for v in size_job["input_hw"]]:
            raise SystemExit("{}: the codec input size is not the job input size".format(size))
        resize = {"method": ref.METHOD, "target_size": [input_h, input_w], "interpolation": "linear",
                  "crop_policy": {"expand_ratio": padding, "maintain_aspect_ratio": True}}
        g3 = {"crops": 0, "crops_equal": 0, "max_abs_diff": 0, "matrix_equal": 0, "rewarp_equal": 0,
              "rot_equal": 0, "pixels_differ": 0}
        arrays = {}
        for item in job["images"]:
            image = np.ascontiguousarray(mmcv.imread(item["path"], channel_order="bgr"))
            sha = hashlib.sha256(image.tobytes()).hexdigest()
            if decoded_sha.setdefault(item["key"], sha) != sha:
                raise SystemExit("the decoded image of {} changed between sizes".format(item["key"]))
            boxes = np.asarray(item["boxes"], dtype=np.float32).reshape(-1, 4)
            for k, (r, deg) in enumerate(zip(rotations, degrees)):
                capture.reset()
                data_list = []
                for box in boxes:
                    info = {"img": image, "bbox": box[None], "bbox_score": np.ones(1, dtype=np.float32),
                            "bbox_rotation": np.array([deg], dtype=np.float64)}
                    info.update(model.dataset_meta)
                    data_list.append(pipeline(info))
                batch = pseudo_collate(data_list)
                with torch.no_grad():
                    results = model.test_step(batch)
                count = boxes.shape[0]
                if (len(results) != count or len(capture.warp) != count or capture.crops is None
                        or len(capture.crops) != count or capture.decode_out is None or len(capture.head_out) != 1):
                    raise SystemExit("{} r{}: a wrapper did not capture its value".format(item["key"], k))
                raw_x, raw_y = capture.head_out[0]
                for index, person in enumerate(item["persons"]):
                    warp = capture.warp[index]
                    up_crop = capture.crops[index].transpose(1, 2, 0)
                    c_x, c_y, w, h, _ = ref.roi_from_box(boxes[index])
                    bundle_crop, geo = ref.affine_crop(image, (c_x, c_y, w, h, float(r)), resize)
                    diff = np.abs(bundle_crop.astype(np.int16) - up_crop.astype(np.int16))
                    rewarp = cv2.warpAffine(image, warp["matrix"], (input_w, input_h), flags=cv2.INTER_LINEAR)
                    g3["crops"] += 1
                    g3["crops_equal"] += int(diff.max() == 0)
                    g3["max_abs_diff"] = max(g3["max_abs_diff"], int(diff.max()))
                    g3["pixels_differ"] += int(np.count_nonzero(diff.any(-1)))
                    g3["matrix_equal"] += int(np.array_equal(np.asarray(geo["matrix"]), warp["matrix"]))
                    g3["rewarp_equal"] += int(np.array_equal(rewarp, up_crop))
                    g3["rot_equal"] += int(warp["rot"] == float(deg))
                    sample = results[index]
                    decoded = capture.decode_out[index]
                    prefix = "{}__r{}__".format(person, k)
                    entry = {
                        "upstream_matrix": warp["matrix"],
                        "bundle_matrix": np.asarray(geo["matrix"], np.float64),
                        "bundle_center_size": np.asarray(geo["center"] + [geo["crop_w"], geo["crop_h"]]),
                        "tensor": np.ascontiguousarray(capture.inputs[index]),
                        "raw_x": np.ascontiguousarray(raw_x[index]),
                        "raw_y": np.ascontiguousarray(raw_y[index]),
                        "kpt_crop": np.asarray(decoded["keypoints"][0]),
                        "score": np.asarray(decoded["keypoint_scores"][0]),
                        "kpt_src_mmpose": np.asarray(sample.pred_instances.keypoints[0]),
                    }
                    for name, value in entry.items():
                        arrays[prefix + name] = value
        path = os.path.join(args.out, "upstream_{}.npz".format(size))
        with open(path + ".tmp", "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(path + ".tmp", path)
        sizes_info[size] = {
            "model_cfg": size_job["model_cfg"], "weights": size_job["weights"],
            "sha256": {"weights": sha256_file(size_job["weights"]), "model_cfg": sha256_file(size_job["model_cfg"])},
            "transforms": names, "codec_input_size": [input_w, input_h], "test_cfg_run": rpw.plain(model.test_cfg),
            "G3": g3,
        }
        log("{}: G3 {} of {} crops equal, max abs diff {}, M equal {}, re-warp equal {}, {:.0f} s".format(
            size, g3["crops_equal"], g3["crops"], g3["max_abs_diff"], g3["matrix_equal"], g3["rewarp_equal"],
            time.time() - started))
        del model
        torch.cuda.empty_cache()

    info = {
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "capture_module_sha256": sha256_file(rpw.__file__),
        "reference_sha256": reference_sha,
        "G2": g2,
        "sizes": sizes_info,
        "decoded_sha256": decoded_sha,
        "topdown_affine_call": affine_call,
        "wrapped": wrapped,
        "upstream_files": upstream_files(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "mmpose": mmpose.__version__, "mmcv": mmcv.__version__, "mmengine": mmengine.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__},
        "torch_flags_at_start": {"cudnn_allow_tf32": tf32_start["cudnn"],
                                 "cuda_matmul_allow_tf32": tf32_start["matmul"]},
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(args.out, "worker.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    log("done in {:.0f} s".format(time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
