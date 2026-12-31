"""The parity run of each size of one family, and the reference files ``parity/`` of its payload.

    uv run python -m openmmlab_exporter.parity.run <family> <export root> <coco folder> <work folder> <handover folder>

The ONNX host is the skellytracker package on the CPU EP, with the export root as the user root. The
upstream side runs in the export container on the same host frames: the standard parity set and the made
images (MADE). The gates are those of ADR-0XHV. The command writes
``<handover>/model-<model_id>@openmmlab-exporter/parity/``, with one array file for each size and
precision, and prints the report as JSON. The new folder replaces the old one only when each size passes. When
a size does not pass a gate, the command exits with 1, the result is in ``<work folder>/parity/``, and the
folder of the payload does not change. It refuses to
run when the package differs from HEAD, because ``parity.yaml`` names the commit of the code that ran.
"""

from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from openmmlab_exporter.export import container
from openmmlab_exporter.host import HostModel
from openmmlab_exporter.parity import detector, topdown
from openmmlab_exporter.parity.common import array_sha, parity_frames
from openmmlab_exporter.repo import head_of_clean_code, replace_folder, sha256, write_text, yaml_text
from openmmlab_exporter.sidecar.inputs import bundle_folder

SEED = 0


def main(family: str, root: Path, coco: Path, work: Path, handover: Path) -> bool:
    commit, model = head_of_clean_code(), HostModel(root, family)
    side = topdown if model.top_down else detector
    images, frames, entries = parity_frames(coco)
    (work / "frames").mkdir(parents=True, exist_ok=True)
    for key, pixels in frames.items():
        np.save(work / "frames" / f"{key}.npy", pixels)

    with ThreadPoolExecutor(container.CONTAINERS) as pool:
        prepared = dict(zip(model.adapter.SIZES, pool.map(lambda size: side.prepare(model, size, images, frames, work), model.adapter.SIZES), strict=True))
    out = work / "parity"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    files, report, passed = [], {}, True
    for size, state in prepared.items():
        for precision in ("fp32", "fp16"):
            found = side.compare(model, size, precision, state, frames, np.random.default_rng(SEED))
            path = out / f"{size}.{precision}.npz"
            np.savez_compressed(path, **found.arrays)
            inputs = {key: array_sha(tensor) for key, tensor in zip(state.keys, state.tensors, strict=True)}
            files.append({"path": path.name, "sha256": sha256(path), "raw_limit": found.raw_limit, "final_limit": found.final_limit, "inputs": inputs})
            report[f"{size}/{precision}"] = {"passed": found.passed, "npz_bytes": path.stat().st_size, **found.report}
            passed &= found.passed
    used = files[0]["inputs"]
    library = model.adapter.LIBRARY
    write_text(out / "parity.yaml", yaml_text({
        "parity_format": 2, "exporter": "OpenMMLab-Exporter", "commit": commit, "script": "openmmlab_exporter/parity/run.py",
        "upstream": {"library": library["name"], "version": library["version"]}, "onnx_runtime": ort.__version__, "seed": SEED,
        # The key of an item is the key of its image, or for a person <image key>_<annotation id>.
        "images": [e for e in entries if e["key"] in used or any(k.startswith(e["key"] + "_") for k in used)],
        "files": files,
    }, width=200))
    if passed:
        payload = bundle_folder(handover, family) / "parity"
        new = payload.with_name("parity.new")
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(out, new)
        replace_folder(new, payload)
    print(json.dumps({"passed": passed, "commit": commit, "onnxruntime": ort.__version__, **report}, indent=1))
    return passed


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], *(Path(a) for a in sys.argv[2:6])))
