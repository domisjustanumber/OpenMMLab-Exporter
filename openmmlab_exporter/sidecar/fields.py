"""Write the fields file of the ``model`` bundle of each family (ADR-EJF8; hand-over.md, "Pack a version").

    uv run python -m openmmlab_exporter.sidecar.fields <export root> <handover folder> <verdict> <batch_conversion> [<family> ...]

The file is ``<handover>/model-<model_id>.fields.json``, beside the payload
folder. ``external`` lists each ONNX file of the lineage, with its ``published`` value. The path of
an ``external`` item starts at the skellytracker root of the checkout.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from openmmlab_exporter import lineage
from openmmlab_exporter.families import FAMILIES, adapter, sidecar_values
from openmmlab_exporter.repo import REPO, head, specs, write_json

# The skellytracker checkout that gets the bundles. The path of each external file starts there.
HOST = REPO / "../freemocap-project/worktrees/more-models/skellytracker"
COMMON = ["format.file_layout", "format.composition", "format.versioning", "common.identity",
          "common.sizes_and_artifacts", "common.batching", "common.batch_conversion", "common.input",
          "common.outputs", "common.license"]


def fields(values, sections: list[str], root: Path, verdict: str, batch_conversion: str) -> dict:
    """The fields of one family. ``sections`` are the sections of the spec after ``COMMON``."""
    folder = root / values.FOLDER
    return {
        "bundle_format": 1,
        "kind": "model",
        "name": values.MODEL_ID,
        "contributor": "openmmlab-exporter",
        "source_commit": head(),
        "spec_commit": head(specs()),
        "sections": COMMON + sections,
        "related": [],
        "verdict": verdict,
        "batch_conversion": batch_conversion,
        "batch_conversion_reason": None,
        "batch_forced": None,
        "batch_forced_reason": None,
        "no_static_reason": None,
        "external": [
            {"path": Path(os.path.relpath(folder / r["file"], HOST)).as_posix(), "role": "artifact",
             "size": r["size"], "batch": r["batch"], "precision": r["precision"], "published": r["published"]}
            for r in lineage.decided(folder)
        ],
    }


def write(root: Path, handover: Path, verdict: str, batch_conversion: str, families=FAMILIES) -> list[Path]:
    paths = []
    for name in families:
        values = adapter(name)
        path = handover / f"model-{values.MODEL_ID}.fields.json"
        write_json(path, fields(values, sidecar_values(name).SECTIONS, root, verdict, batch_conversion))
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:] or FAMILIES):
        print(p)
