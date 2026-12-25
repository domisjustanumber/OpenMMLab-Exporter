"""Write the fields file of the ``model`` bundle of each family (ADR-XT22; hand-over.md, "Pack a version").

    uv run python -m openmmlab_exporter.sidecar.fields <export root> <handover folder> <verdict> <batch_conversion> [<family> ...]

The file is ``<handover>/model-<model_id>@openmmlab-exporter.fields.json``, beside the payload
folder. ``external`` lists each ONNX file of the lineage, with its ``published`` value. The path of
an ``external`` item starts at the skellytracker root of the checkout.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from openmmlab_exporter.families import FAMILIES, package_name
from openmmlab_exporter.sidecar import HOST, SPECS

COMMON = ["format.file_layout", "format.composition", "format.versioning", "common.identity",
          "common.sizes_and_artifacts", "common.batching", "common.batch_conversion", "common.input",
          "common.outputs", "common.license"]
TOP_DOWN_SIMCC = COMMON + ["pre.resize.affine_crop", "pre.resize.interpolation", "pre.normalize",
                           "post.keypoint.schema", "post.keypoint.landmark_schema",
                           "post.keypoint.canonical_mapping", "post.keypoint.decode.simcc",
                           "post.keypoint.score_map", "post.unprojection"]
SECTIONS = {
    "yolox-person": COMMON + ["pre.resize.letterbox", "pre.resize.interpolation", "pre.normalize",
                              "post.object.outputs", "post.object.decode", "post.object.selection.nms",
                              "post.unprojection"],
    "rtmw-wholebody133": TOP_DOWN_SIMCC,
    "rtmpose-coco17-body7": TOP_DOWN_SIMCC,
    "rtmpose-halpe26": TOP_DOWN_SIMCC,
}


def head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def fields(adapter, root: Path, verdict: str, batch_conversion: str) -> dict:
    folder = root / adapter.FOLDER
    repo = Path(os.path.relpath(".", HOST)).as_posix()
    records = json.loads((folder / "lineage.json").read_text(encoding="utf-8"))["files"]
    if any(r["published"] is None for r in records):
        raise ValueError(f"{folder}: a lineage record has published null")
    return {
        "bundle_format": 1,
        "kind": "model",
        "name": adapter.MODEL_ID,
        "contributor": "openmmlab-exporter",
        "source_commit": head(Path(".")),
        "spec_commit": head(SPECS),
        "sections": SECTIONS[adapter.MODEL_ID],
        "related": [],
        "verdict": verdict,
        "batch_conversion": batch_conversion,
        "batch_conversion_reason": None,
        "batch_forced": None,
        "batch_forced_reason": None,
        "no_static_reason": None,
        "external": [
            {"path": f"{repo}/{(folder / r['file']).as_posix()}", "role": "artifact",
             "size": r["size"], "batch": r["batch"], "precision": r["precision"], "published": r["published"]}
            for r in records
        ],
    }


def write(root: Path, handover: Path, verdict: str, batch_conversion: str, families=FAMILIES) -> list[Path]:
    paths = []
    for name in families:
        adapter = importlib.import_module(package_name(name))
        path = handover / f"model-{adapter.MODEL_ID}@openmmlab-exporter.fields.json"
        path.write_text(json.dumps(fields(adapter, root, verdict, batch_conversion), indent=2) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:] or FAMILIES):
        print(p)
