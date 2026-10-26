"""Container worker of the pose-decode-flip-test parity: flip-test captures and the COCO keypoint AP.

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/pose_decode_flip_test_parity.py`` starts this worker with
``docker run --rm --pull never --network none``. Keep this file compatible with Python 3.8: no
``X | Y`` types, no type hints and no import of a host package.

Subcommand ``dump`` (exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` for mmpose 1.x, or
``vitae-keycheck:scratch`` for ViTAE). The worker loads the harness worker of the job by path
(``/repo/notes/decisions/scripts/pose_parity_mmpose_worker.py`` or ``pose_parity_vitae_worker.py``) and
runs its ``main`` with the same job. The harness code does not change. The worker adds these
pass-through captures and checks for the flip test (proposed section ``post.pose.flip_test``):

- A forward pre-hook on ``model.backbone`` copies the model input of each pass. For the mode ``flip``,
  the worker compares the pass-2 input with the pass-1 input with the width axis reversed (mmpose v1.3.2
  ``inputs.flip(-1)``, ``models/pose_estimators/topdown.py:104``; ViTAE ``img.flip(3)``,
  ``mmpose/models/detectors/top_down.py:180``). It also compares the pass-1 input with the input tensor
  of the harness capture. With the save level ``all`` or ``standard``, it stores the pass-2 input as
  ``flip.input_pass2``.
- The vectors of part 4 of the proposal go through the upstream flip-back code. mmpose:
  ``mmpose.models.utils.tta.flip_vectors`` (case ``simcc-back``). ViTAE: the class method
  ``inference_model`` of the keypoint head (``flip_back``, then the shift line) with a head forward that
  returns the vector for this call only (cases ``heatmap-back-shift-false`` and ``heatmap-back-shift-true``;
  the worker sets ``shift_heatmap`` of the head ``test_cfg`` for each case and restores it).
- The save level ``crops``: the arrays of the level ``minimal`` and the two crops ``crop`` and
  ``crop_reference`` (for the large image set).

The worker adds the block ``flip_test_extension`` to ``dump.json``.

Subcommand ``score`` (exporter image; pycocotools). The job file gives the COCO keypoint annotation file,
the annotation IDs of each GT subset and the result files. For each result file, the worker runs
``COCOeval`` with ``iouType='keypoints'`` (the 17 COCO points, the default COCO sigmas) and writes the ten
statistics. A subset GT holds only the listed annotations and their images. The subset ``null`` uses the
unchanged annotation file with the images of the result file.

usage (in the container)::

    python3 -I -u -B pose_decode_flip_test_parity_worker.py dump --job /job/job.json --out /job/upstream
    python3 -I -u -B pose_decode_flip_test_parity_worker.py score --job /job/score_job.json --out /job/ap.json
"""

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import traceback

import numpy as np

SCRIPTS = "/repo/notes/decisions/scripts"
HARNESS = {"mmpose1": "pose_parity_mmpose_worker.py", "vitae": "pose_parity_vitae_worker.py"}
EXTENSION_FORMAT = "pose-decode-flip-test-extension-1"
SCORE_FORMAT = "pose-decode-flip-test-ap-1"

VECTORS = {
    "simcc-back": {
        "params": {"perm": [0, 2, 1]},
        "input": {"simcc_x_flip": [[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]]],
                  "simcc_y_flip": [[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]]},
        "expect": {"simcc_x_back": [[[3.0, 2.0, 1.0, 0.0], [11.0, 10.0, 9.0, 8.0], [7.0, 6.0, 5.0, 4.0]]],
                   "simcc_y_back": [[[0.0, 1.0], [4.0, 5.0], [2.0, 3.0]]]},
    },
    "heatmap-back-shift-false": {
        "params": {"perm": [1, 0], "shift_heatmap": False},
        "input": {"heatmap_flip": [[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]]},
        "expect": {"heatmap_back": [[[[6.0, 5.0, 4.0]], [[3.0, 2.0, 1.0]]]]},
    },
    "heatmap-back-shift-true": {
        "params": {"perm": [1, 0], "shift_heatmap": True},
        "input": {"heatmap_flip": [[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]]},
        "expect": {"heatmap_back": [[[[6.0, 6.0, 5.0]], [[3.0, 3.0, 2.0]]]]},
    },
}
"""Copies of the part 4 cases of the proposal with the same IDs (the YAML block of part 4)."""


def log(message):
    print("[flip-test-worker] " + message, flush=True)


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


def load_harness(upstream):
    """Load the harness worker of the upstream by path. Return (module, path)."""
    path = os.path.join(SCRIPTS, HARNESS[upstream])
    spec = importlib.util.spec_from_file_location("pose_parity_harness_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------


class State(object):
    """The values of the flip-test captures."""

    def __init__(self):
        self.model = None
        self.inputs = []
        self.records = []
        self.mode_counts = {}


def patch_harness(hw, state):
    """Install the flip-test captures into the harness worker module (pass-through wrappers)."""
    original_install = hw.install_wrappers

    def install_wrappers(model, capture):
        wrapped = original_install(model, capture)

        def pre_hook(module, args):
            state.inputs.append(to_numpy(args[0]))

        model.backbone.register_forward_pre_hook(pre_hook)
        state.model = model
        wrapped.append("model.backbone (forward pre-hook, flip-test extension): the model input of each pass")
        return wrapped

    hw.install_wrappers = install_wrappers

    original_run_mode = hw.run_mode

    def run_mode(*args, **kwargs):
        del state.inputs[:]
        return original_run_mode(*args, **kwargs)

    hw.run_mode = run_mode

    original_store_mode = hw.store_mode

    def store_mode(store, index, mode, capture, result):
        original_store_mode(store, index, mode, capture, result)
        inputs = list(state.inputs)
        expected = 2 if mode == "flip" else 1
        if len(inputs) != expected:
            raise RuntimeError("mode {}: {} backbone inputs, expected {}".format(mode, len(inputs), expected))
        reference = np.asarray(capture.inputs)
        record = {"index": index, "mode": mode, "passes": len(inputs),
                  "pass1_equals_input": bool(inputs[0].shape == reference.shape and np.array_equal(inputs[0],
                                                                                                   reference))}
        if mode == "flip":
            mirror = np.ascontiguousarray(inputs[0][..., ::-1])
            difference = np.abs(inputs[1].astype(np.float64) - mirror.astype(np.float64))
            record["pass2_equals_mirror_of_pass1"] = bool(not difference.any())
            record["pass2_max_abs"] = float(difference.max())
            record["pass2_sha256"] = sha256_array(inputs[1][0])
            store.put("flip.input_pass2", index, inputs[1][0],
                      "N,3,H,W float32: the model input of pass 2 (backbone forward pre-hook)")
        state.mode_counts[mode] = state.mode_counts.get(mode, 0) + 1
        state.records.append(record)

    hw.store_mode = store_mode

    hw.SAVE_LEVELS = tuple(hw.SAVE_LEVELS) + ("crops",)
    original_keep = hw.keep_function

    def keep_function(level):
        if level == "crops":
            minimal = original_keep("minimal")
            return lambda name: name in ("crop", "crop_reference") or minimal(name)
        return original_keep(level)

    hw.keep_function = keep_function


def compare_vector(name, actual, expect):
    actual = np.asarray(actual)
    expect = np.asarray(expect, dtype=np.float32)
    return {"output": name, "dtype": str(actual.dtype), "shape": list(actual.shape),
            "equal": bool(actual.dtype == np.float32 and actual.shape == expect.shape and np.array_equal(actual,
                                                                                                         expect)),
            "actual": actual.tolist()}


def vector_checks(upstream, model):
    """Run the part 4 vectors through the upstream flip-back code. Return the records."""
    import torch

    records = []
    if upstream == "mmpose1":
        from mmpose.models.utils.tta import flip_vectors

        case = VECTORS["simcc-back"]
        simcc_x = torch.tensor(case["input"]["simcc_x_flip"], dtype=torch.float32)
        simcc_y = torch.tensor(case["input"]["simcc_y_flip"], dtype=torch.float32)
        back_x, back_y = flip_vectors(simcc_x, simcc_y, flip_indices=case["params"]["perm"])
        records.append({"id": "simcc-back", "function": "mmpose.models.utils.tta.flip_vectors (v1.3.2)",
                        "results": [compare_vector("simcc_x_back", to_numpy(back_x), case["expect"]["simcc_x_back"]),
                                    compare_vector("simcc_y_back", to_numpy(back_y), case["expect"]["simcc_y_back"])]})
        return records
    head = model.keypoint_head
    head_class = type(head)
    saved_forward = head.__dict__.get("forward")
    saved_shift = head.test_cfg.get("shift_heatmap", None)
    try:
        for case_id in ("heatmap-back-shift-false", "heatmap-back-shift-true"):
            case = VECTORS[case_id]
            tensor = torch.tensor(case["input"]["heatmap_flip"], dtype=torch.float32)
            head.forward = lambda x, value=tensor: value
            head.test_cfg["shift_heatmap"] = case["params"]["shift_heatmap"]
            perm = case["params"]["perm"]
            pairs = [[a, b] for a, b in enumerate(perm) if b > a]
            output = head_class.inference_model(head, torch.zeros(1), flip_pairs=pairs)
            records.append({"id": case_id, "function": "{}.inference_model (ViTAE c050ed2: flip_back, then the "
                                                         "shift when shift_heatmap)".format(head_class.__name__),
                            "flip_pairs": pairs, "shift_heatmap": case["params"]["shift_heatmap"],
                            "results": [compare_vector("heatmap_back", output, case["expect"]["heatmap_back"])]})
    finally:
        if saved_forward is not None:
            head.forward = saved_forward
        else:
            del head.forward
        if saved_shift is None:
            head.test_cfg.pop("shift_heatmap", None)
        else:
            head.test_cfg["shift_heatmap"] = saved_shift
    return records


def command_dump(args):
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    upstream = job.get("upstream")
    if upstream not in HARNESS:
        raise SystemExit("unknown upstream {}".format(upstream))
    hw, harness_path = load_harness(upstream)
    state = State()
    patch_harness(hw, state)
    log("harness worker {} loaded; flip-test captures installed".format(HARNESS[upstream]))
    code = hw.main(["--job", args.job, "--out", args.out])
    if code:
        return code
    vectors = vector_checks(upstream, state.model)
    flip_records = [record for record in state.records if record["mode"] == "flip"]
    all_records = list(state.records)
    path = os.path.join(args.out, "dump.json")
    with open(path, encoding="utf-8") as handle:
        dump = json.load(handle)
    dump["flip_test_extension"] = {
        "format": EXTENSION_FORMAT,
        "worker": "notes/decisions/scripts/pose_decode_flip_test_parity_worker.py",
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "harness_worker": "notes/decisions/scripts/" + HARNESS[upstream],
        "harness_worker_sha256": sha256_file(harness_path),
        "mode_counts": state.mode_counts,
        "mirror_input": {
            "definition": "pass-2 backbone input against the pass-1 backbone input with the width axis reversed",
            "crops": len(flip_records),
            "equal": sum(1 for record in flip_records if record["pass2_equals_mirror_of_pass1"]),
            "max_abs": max([record["pass2_max_abs"] for record in flip_records] or [None]) if flip_records else None,
        },
        "pass1_equals_input": {"calls": len(all_records),
                               "equal": sum(1 for record in all_records if record["pass1_equals_input"])},
        "vectors": vectors,
        "vectors_all_equal": all(result["equal"] for record in vectors for result in record["results"]),
        "per_call": all_records,
    }
    write_json(path, dump)
    log("flip-test extension: mirror input equal {} of {}; vectors all equal {}".format(
        dump["flip_test_extension"]["mirror_input"]["equal"], len(flip_records),
        dump["flip_test_extension"]["vectors_all_equal"]))
    return 0


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def package_version(name, module):
    """The installed version of a package (importlib.metadata), or the module attribute."""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return getattr(module, "__version__", "unknown")


def subset_gt(dataset, annotation_ids):
    """A COCO dataset dict with only the listed annotations and their images."""
    wanted = set(int(value) for value in annotation_ids)
    annotations = [copy.deepcopy(item) for item in dataset["annotations"] if int(item["id"]) in wanted]
    if len(annotations) != len(wanted):
        raise SystemExit("subset: {} of {} annotation IDs found".format(len(annotations), len(wanted)))
    image_ids = set(int(item["image_id"]) for item in annotations)
    images = [copy.deepcopy(item) for item in dataset["images"] if int(item["id"]) in image_ids]
    return {"info": dataset.get("info", {}), "licenses": dataset.get("licenses", []), "images": images,
            "annotations": annotations, "categories": copy.deepcopy(dataset["categories"])}


def command_score(args):
    import pycocotools
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    started = time.time()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    gt_path = job["gt"]
    gt_sha256 = sha256_file(gt_path)
    if job.get("gt_sha256") and job["gt_sha256"] != gt_sha256:
        raise SystemExit("GT SHA-256 {} is not the expected {}".format(gt_sha256, job["gt_sha256"]))
    with open(gt_path, encoding="utf-8") as handle:
        dataset = json.load(handle)
    gts = {}
    for name, ids in job["subsets"].items():
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO()
            coco.dataset = dataset if ids is None else subset_gt(dataset, ids)
            coco.createIndex()
        gts[name] = coco
    results = {}
    for entry in job["results"]:
        with open(entry["file"], encoding="utf-8") as handle:
            records = json.load(handle)
        coco_gt = gts[entry["subset"]]
        record = {"file": entry["file"], "file_sha256": sha256_file(entry["file"]), "subset": entry["subset"],
                  "results": len(records)}
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            coco_dt = coco_gt.loadRes(records)
            evaluator = COCOeval(coco_gt, coco_dt, "keypoints")
            evaluator.params.imgIds = sorted(set(int(item["image_id"]) for item in records))
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        names = ("AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl")
        record["stats"] = {name: float(value) for name, value in zip(names, evaluator.stats)}
        record["images"] = len(evaluator.params.imgIds)
        record["gt_annotations"] = len(coco_gt.getAnnIds(imgIds=evaluator.params.imgIds))
        record["sigmas"] = [float(value) for value in evaluator.params.kpt_oks_sigmas]
        record["summary_text"] = buffer.getvalue().splitlines()[-12:]
        results[entry["name"]] = record
        log("{}: AP {:.6f} ({} results, {} images)".format(entry["name"], record["stats"]["AP"], len(records),
                                                         record["images"]))
    payload = {"format": SCORE_FORMAT, "worker": "notes/decisions/scripts/pose_decode_flip_test_parity_worker.py",
               "worker_sha256": sha256_file(os.path.abspath(__file__)), "gt": gt_path, "gt_sha256": gt_sha256,
               "pycocotools": package_version("pycocotools", pycocotools),
               "pycocotools_file_sha256": sha256_file(sys.modules["pycocotools.cocoeval"].__file__),
               "python": sys.version.split()[0], "numpy": np.__version__,
               "subsets": {name: (None if ids is None else len(ids)) for name, ids in job["subsets"].items()},
               "results": results, "seconds": round(time.time() - started, 1)}
    write_json(args.out, payload)
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    dump = sub.add_parser("dump")
    dump.add_argument("--job", required=True)
    dump.add_argument("--out", required=True)
    score = sub.add_parser("score")
    score.add_argument("--job", required=True)
    score.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "dump":
        return command_dump(args)
    if args.command == "score":
        return command_score(args)
    parser.error("give a subcommand: dump or score")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
