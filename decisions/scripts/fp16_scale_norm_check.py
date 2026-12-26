"""The overflow test of the fp16 file with and without the float32 nodes, for one RTMPose family (ADR-CQ20).

    PYTHONPATH=. uv run python decisions/scripts/fp16_scale_norm_check.py <family> <export root> <coco folder> [<size> ...]

For each size it converts the b3 fp32 file two times: with the default settings, and with the
settings of the export chain. The second file must equal the exported fp16 file. It runs the fp32
file one time, on the CPU EP, and gives the largest value of each float16 tensor of the two files
(``fp16_handover_check.py``). It prints JSON lines.
"""

import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import parity_reference as p
from fp16_handover_check import LIMIT, largest, twins
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.detectors.processing.pre.resize_affine_crop import roi_from_box
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.export import chain
from openmmlab_exporter.families import package_name


def main(family: str, root: Path, coco: Path, *sizes: str) -> None:
    adapter = importlib.import_module(package_name(family))
    folder = root / adapter.FOLDER
    sidecar = load_sidecar(folder / f"{family}.yaml", root, root)
    images, by_key, _ = p.frames(coco)
    items = [(by_key[i.key], roi_from_box(box)) for i in images for _, box in i.persons]
    for size in sizes or adapter.SIZES:
        tensors = np.stack([preprocess_image(frame, sidecar, size, "fp32", roi)[0] for frame, roi in items])
        source, pairs = folder / chain.file_name(family, size, 3, "fp32"), {}
        full = onnx.load(source)
        with tempfile.TemporaryDirectory() as work:
            for name, settings in (("default", chain.FP16_SETTINGS), ("chain", chain.fp16_settings(adapter, size))):
                path = Path(work) / f"{name}.onnx"
                chain.to_fp16(source, path, settings)
                pairs[name] = twins(full, onnx.load(path))
            assert chain.sha256(path) == chain.sha256(folder / chain.file_name(family, size, 3, "fp16"))
        top = largest(full, tensors, {t for found in pairs.values() for t in found.values() if t})
        line = {"size": size, "items": len(items)}
        for name, found in pairs.items():
            tensor = max((t for t in found.values() if t), key=top.get)
            line[name] = {"largest": round(top[tensor], 1), "tensor": tensor, "passes": top[tensor] <= LIMIT,
                          "checked": len(found), "no_twin": [n for n, t in found.items() if t is None]}
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
