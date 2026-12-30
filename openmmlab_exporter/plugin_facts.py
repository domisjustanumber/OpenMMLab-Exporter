"""Write ``plugin/openmmlab_plugin/vendor.json``: the facts of the published models that the plugin uses.

    uv run python -m openmmlab_exporter.plugin_facts exports

``schemas`` has the point names of each landmark schema that skellytracker has, so that a model of the user
with the same points gets the human skeleton of FreeMoCap. ``score_maps`` has the score map of each published size.
The plugin copies the nearest one when it has no validation images of the user.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from openmmlab_exporter.families import FAMILIES, adapter, sidecar_path
from openmmlab_exporter.repo import REPO, write_json

FILE = REPO / "plugin/openmmlab_plugin/vendor.json"
# The `widen_factor` of the CSPNeXt backbone of each size of RTMPose and RTMW.
WIDTHS = {"t": 0.375, "s": 0.5, "m": 0.75, "l": 1.0, "x": 1.25}


def build(root: Path) -> dict:
    schemas, maps = {}, []
    for family in FAMILIES:
        sidecar = yaml.safe_load(sidecar_path(root, adapter(family)).read_text(encoding="utf-8"))
        if "keypoint" not in sidecar:
            continue
        schema = sidecar["keypoint"]["landmark_schema"]
        schemas[schema] = sidecar["keypoint"]["point_names"]
        maps += [{"model": sidecar["model_id"], "size": name, "schema": schema, "input": size["input"]["shape"][2:],
                  "width": WIDTHS[name.partition("-")[0]], "map": size["score_map"]} for name, size in sidecar["sizes"].items()]
    return {"schemas": schemas, "score_maps": maps}


if __name__ == "__main__":
    write_json(FILE, build(Path(sys.argv[1])))
