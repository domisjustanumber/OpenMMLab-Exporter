"""Container worker: the easy_ViTPose ``pre_img`` on the sweep image (normalize-arithmetic part 5, gate 1).

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/normalize_arithmetic_parity.py`` (subcommand ``easy-sweep``)
starts this worker in the local image ``vitae-keycheck:scratch`` (Python 3.8, NumPy and OpenCV of that
image) with no network and no GPU. Keep this file compatible with Python 3.8: no ``X | Y`` types and no
import of a host package.

Mounts: the easy_ViTPose clone read-only at ``/easy`` (JunkyByte/easy_ViTPose, the commit that the job
gives) and the run folder at ``/job``.

Why the worker does not import the module. ``easy_ViTPose/inference.py`` imports ``torch``,
``ultralytics`` and other packages at module level, and it uses ``dict[...]`` annotations that Python
3.8 cannot evaluate. ``pre_img`` itself uses only ``cv2``, ``numpy``, ``MEAN``, ``STD`` and
``self.target_size``. Thus the worker parses the upstream file with ``ast``, takes these nodes without a
change (the ``import cv2`` and ``import numpy as np`` statements, the ``MEAN`` and ``STD`` assignments and
the ``VitInference.pre_img`` function) and compiles them with the file name of the upstream file. The
code that runs is the upstream text. It is not a copy that this worker wrote. ``self.target_size`` comes
from ``data_cfg['image_size']`` of ``easy_ViTPose/configs/ViTPose_common.py`` (``VitInference.__init__``
sets it from there), read with ``ast.literal_eval``.

The input. ``VitInference.inference`` gives ``pre_img`` an RGB crop. The worker tiles the 16 x 16 x 3
sweep image to the target size (256 rows, 192 columns), so that ``cv2.resize`` keeps the size and copies
the pixels. It checks that every 16 x 16 tile of the output is equal, and it saves the first tile.

Outputs: ``/job/out/easy_vitpose.json``, ``/job/out/sweep_out.npy`` (3 x 16 x 16 float32) and
``/job/out/full_out.npy`` (1 x 3 x 256 x 192 float32).

usage (in the container)::

    python3 -I -u -B normalize_arithmetic_easy_vitpose_worker.py --job /job/job.json --out /job/out
"""

import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import traceback

import numpy as np

WORKER = "notes/decisions/scripts/normalize_arithmetic_easy_vitpose_worker.py"
SOURCE_ROOT = "/easy"
INFERENCE = "easy_ViTPose/inference.py"
COMMON_CONFIG = "easy_ViTPose/configs/ViTPose_common.py"


def log(message):
    print("[easy-vitpose-worker] " + message, flush=True)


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


def write_json(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def upstream_nodes(tree):
    """Return the upstream nodes that pre_img needs, with their line numbers."""
    imports = []
    assignments = {}
    function = None
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [(alias.name, alias.asname) for alias in node.names]
            if names in ([("cv2", None)], [("numpy", "np")]):
                imports.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("MEAN", "STD"):
                assignments[node.targets[0].id] = node
        elif isinstance(node, ast.ClassDef) and node.name == "VitInference":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "pre_img":
                    function = item
    if len(imports) != 2 or set(assignments) != {"MEAN", "STD"} or function is None:
        raise SystemExit("the upstream file does not have the expected imports, MEAN, STD and VitInference.pre_img")
    lines = {
        "import_cv2_numpy": [node.lineno for node in imports],
        "MEAN": assignments["MEAN"].lineno,
        "STD": assignments["STD"].lineno,
        "pre_img": [function.lineno, getattr(function, "end_lineno", None)],
    }
    return imports + [assignments["MEAN"], assignments["STD"], function], lines


def image_size_from_config(path):
    """Return data_cfg['image_size'] of ViTPose_common.py (a dict(...) call with literal values)."""
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "data_cfg" and isinstance(node.value, ast.Call)):
            for keyword in node.value.keywords:
                if keyword.arg == "image_size":
                    return ast.literal_eval(keyword.value), node.lineno
    raise SystemExit("data_cfg['image_size'] not found in " + path)


class Holder(object):
    """The one attribute of VitInference that pre_img reads."""

    def __init__(self, target_size):
        self.target_size = target_size


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    out_dir = args.out
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    inference_path = os.path.join(SOURCE_ROOT, INFERENCE)
    config_path = os.path.join(SOURCE_ROOT, COMMON_CONFIG)
    inference_sha = sha256_file(inference_path)
    config_sha = sha256_file(config_path)
    if job.get("inference_sha256") and inference_sha != job["inference_sha256"]:
        raise SystemExit("inference.py SHA-256 {} is not the job value".format(inference_sha))
    if job.get("config_sha256") and config_sha != job["config_sha256"]:
        raise SystemExit("ViTPose_common.py SHA-256 {} is not the job value".format(config_sha))

    import cv2

    with open(inference_path, encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=inference_path)
    nodes, lines = upstream_nodes(tree)
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = {"__name__": "easy_vitpose_pre_img"}
    exec(compile(module, inference_path, "exec"), namespace)
    pre_img = namespace["pre_img"]
    image_size, image_size_line = image_size_from_config(config_path)
    log("pre_img compiled from {} lines {}; target_size {}".format(INFERENCE, lines["pre_img"], image_size))

    sweep = np.load(os.path.join(os.path.dirname(os.path.abspath(args.job)), job["sweep"]))
    if sweep.shape != (16, 16, 3) or sweep.dtype != np.uint8:
        raise SystemExit("the sweep image must be 16 x 16 x 3 uint8")
    width, height = int(image_size[0]), int(image_size[1])
    if height % 16 or width % 16:
        raise SystemExit("the target size must be a multiple of 16")
    image = np.ascontiguousarray(np.tile(sweep, (height // 16, width // 16, 1)))
    resized = cv2.resize(image, image_size, interpolation=cv2.INTER_LINEAR)
    resize_identity = bool(np.array_equal(resized, image))
    output, org_h, org_w = pre_img(Holder(image_size), image)
    output = np.asarray(output)
    tiles = output[0].reshape(3, height // 16, 16, width // 16, 16)
    first = np.ascontiguousarray(tiles[:, 0, :, 0, :])
    tiles_equal = bool(np.all(tiles == first[:, None, :, None, :]))
    np.save(os.path.join(out_dir, "sweep_out.npy"), first.astype(np.float32))
    np.save(os.path.join(out_dir, "full_out.npy"), output)
    record = {
        "format": "normalize-arithmetic-easy-vitpose-1",
        "worker": WORKER,
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "upstream": {"repo": "JunkyByte/easy_ViTPose", "commit": job.get("commit"), "file": INFERENCE,
                     "file_sha256": inference_sha, "lines": lines, "config": COMMON_CONFIG,
                     "config_sha256": config_sha, "image_size": image_size, "image_size_line": image_size_line,
                     "how": "ast nodes of the upstream file, compiled without a change (see the worker docstring)"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                        "image": "vitae-keycheck:scratch (not the easy_ViTPose requirements: numpy 1.26.0, "
                                 "opencv-python 4.8.0.76)"},
        "input": {"sweep": job["sweep"], "sweep_sha256": sha256_array(sweep), "tiled_shape": list(image.shape),
                  "channel_order": "rgb", "note": "VitInference.inference gives pre_img an RGB crop."},
        "checks": {"resize_keeps_pixels": resize_identity, "all_tiles_equal": tiles_equal,
                   "org_h": int(org_h), "org_w": int(org_w)},
        "output": {"dtype": str(output.dtype), "shape": list(output.shape), "sweep_out": "sweep_out.npy",
                   "sweep_out_sha256": sha256_array(first.astype(np.float32)), "full_out": "full_out.npy",
                   "full_out_sha256": sha256_array(output)},
    }
    write_json(os.path.join(out_dir, "easy_vitpose.json"), record)
    log("wrote easy_vitpose.json: resize keeps pixels {}, tiles equal {}".format(resize_identity, tiles_equal))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
