"""The confidence error of the fp16 file with more float32 nodes, for one RTMPose family (ADR-CQ20).

    PYTHONPATH=. uv run python decisions/scripts/fp16_node_check.py <family> <export root> <image folder> <annotation file> <score maps> <count> <eps> <size> [<name part>]

``<score maps>`` is a JSON output of ``topdown_score_map_fit.py`` that has the size. The script runs
the b3 files on ``<count>`` ground-truth persons, from images at equal steps of the fit set, on each EP
of the comma list ``<eps>``. It converts the fp32 file with only the ScaleNorm nodes in float32
(``scale_norm``) and with the settings of the export chain (``chain``). With ``<name part>``, for example ``backbone/stage1/``, it also
converts the file one time for each ``Sigmoid`` node whose name has that part, with that node
and the ScaleNorm nodes in float32. Each JSON line has the 99th percentile and the median of the
absolute difference of the confidence to the fp32 file on the same EP, for the points of the fit set.
"""

import importlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import rtmw_score_map_fit as f
import topdown_score_map_fit as t
from fp16_gpu_check import run
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.export import chain
from openmmlab_exporter.families import package_name


def main(family: str, root: Path, images: Path, annotations: Path, maps: Path, count: int, eps: str, size: str, part: str = "") -> None:
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(root / adapter.FOLDER / f"{family}.yaml", root, root)
    source = root / adapter.FOLDER / chain.file_name(family, size, 3, "fp32")
    t.configure(family)
    by_image = f.persons(json.loads(annotations.read_text(encoding="utf-8")))
    keys = sorted(by_image)
    people = [(key, a) for key in keys[:: max(1, 2 * len(keys) // count)] for a, _ in by_image[key]][: count // 3 * 3]
    labelled, tensors = np.zeros((len(people), len(f.SIGMAS)), bool), []
    for n, (key, a) in enumerate(people):
        for lo, hi, flag in f.GROUPS.values():
            labelled[n, lo:hi] = flag is None or a.get(flag, False)
        x, y, w, h = a["bbox"]
        frame = cv2.imread(str(images / f"{key:012d}.jpg"), cv2.IMREAD_COLOR)
        tensors.append(preprocess_image(frame, sidecar, size, "fp32", roi_from_box([x, y, x + w, y + h]))[0])
    tensors = np.stack(tensors)
    score_map = json.loads(maps.read_text(encoding="utf-8"))["sizes"][size]["score_map"]
    pairs = {"size": (score_map["a"], score_map["b"]), **{g: (v["a"], v["b"]) for g, v in score_map.get("groups", {}).items()}}

    def raw(path, ep):
        out, _ = run(path, ep, tensors)
        return np.minimum(out["simcc_x"].max(2), out["simcc_y"].max(2)).astype(np.float64)

    norms = adapter.FP16_NODE_BLOCK_LIST
    lists = {"scale_norm": norms, "chain": chain.fp16_settings(adapter, size)["node_block_list"]}
    if part:
        found = [n.name for n in onnx.load(source).graph.node if n.op_type == "Sigmoid" and part in n.name]
        assert found, f"no Sigmoid node has {part} in its name"
        lists |= {name: [*norms, name] for name in found}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        for ep in eps.split(","):
            full = raw(source, ep)
            for i, (name, blocked) in enumerate(lists.items()):
                path = Path(work) / f"{i}.onnx"
                chain.to_fp16(source, path, {**chain.FP16_SETTINGS, "node_block_list": blocked})
                half = raw(path, ep)
                used = labelled & (full > 0) & (half > 0)
                d = np.abs(f.mapped(half, pairs) - f.mapped(full, pairs))[used]
                print(json.dumps({"size": size, "ep": ep, "persons": len(people), "float32": name,
                                  "p99": round(float(np.percentile(d, 99)), 4), "median": round(float(np.median(d)), 5)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:6]), int(sys.argv[6]), *sys.argv[7:])
