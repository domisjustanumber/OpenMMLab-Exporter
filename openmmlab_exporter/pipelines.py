"""Write the pipeline file of each RTMPose family in ``<export root>/pipelines/`` (ADR-02KE).

    uv run python -m openmmlab_exporter.pipelines exports

Each file is the built-in pipeline ``yolox-rtmw-wholebody`` of the installed skellytracker with
another keypoint model. The output key stays ``wholebody``: the spec has no key for a body model.
"""

from __future__ import annotations

import sys
from importlib import resources
from pathlib import Path
from typing import NamedTuple

import yaml

from openmmlab_exporter.families import adapter, sidecar_path
from openmmlab_exporter.repo import Quoted, sha256, write_text, yaml_text
from openmmlab_exporter.sidecar.writer import SOURCE

SCHEMA_VERSION = "2.0.0-alpha.3"  # the current version of tracker-pipelines in formats.toml of skellyspecs
BUILT_IN = "core/model_zoo/pipelines/yolox-rtmw-wholebody.pipeline.yaml"
DETECTOR, DETECTOR_SIZE, KEYPOINT_SIZE = "yolox-person", "m", "m-256"


class Variant(NamedTuple):
    pipeline_id: str
    name: str
    points: str
    expand_ratio: float  # of the box around the points of the previous frame


PIPELINES = {
    "rtmpose-coco17-body7": Variant("yolox-rtmpose-coco17", "YOLOX+RTMPose 17", "17 body points", 1.33),
    "rtmpose-halpe26": Variant("yolox-rtmpose-halpe26", "YOLOX+RTMPose 26", "26 body and foot points", 1.21),
}
DESCRIPTION = """\
YOLOX person detector, then RTMPose body keypoints ({points}) for one person.

The built-in pipeline yolox-rtmw-wholebody with another keypoint model. RTMPose is the size m-256:
the medium model with an input of 256 x 192 pixels. The detector runs on the first frame, then on
the frame after a lost person, and at the latest after 150 frames. On each other frame, the box
comes from the points of the previous frame. A One Euro filter smooths the box on each frame."""


def _model(root: Path, family: str, size: str) -> dict:
    """The parameters of a node that name a model."""
    return {"key": f"{family}@{SOURCE['name']}", "sidecar_sha256": sha256(sidecar_path(root, adapter(family))), "size": size}


def build(root: Path, family: str) -> dict:
    """The pipeline mapping of one family, with the hashes of the sidecars in ``root``."""
    pipeline = yaml.safe_load((resources.files("skellytracker") / BUILT_IN).read_text(encoding="utf-8"))
    if pipeline["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"the built-in pipeline has schema_version {pipeline['schema_version']}, not {SCHEMA_VERSION}")
    variant = PIPELINES[family]
    pipeline |= {
        "schema_version": Quoted(SCHEMA_VERSION),
        "pipeline_id": variant.pipeline_id,
        "name": variant.name,
        "source": SOURCE,
        "description": DESCRIPTION.format(points=variant.points),
        "outputs": {"wholebody": "body.keypoints", "boxes": "crop.boxes"},
    }
    nodes = {node["id"]: node for node in pipeline["nodes"]}
    nodes["person"]["params"] |= _model(root, DETECTOR, DETECTOR_SIZE)
    nodes["wholebody"]["params"] |= _model(root, family, KEYPOINT_SIZE)
    # The node id is the group name of a one-group landmark schema, and the output needs the group ``body``.
    nodes["wholebody"]["id"] = "body"
    nodes["trigger"]["inputs"]["previous_keypoints"] = "body.keypoints@prev"
    nodes["points_box"]["inputs"]["keypoints"] = "body.keypoints@prev"
    nodes["points_box"]["params"]["expand_ratio"] = variant.expand_ratio
    nodes["crop"]["description"] = nodes["crop"]["description"].replace("RTMW", "RTMPose")
    return pipeline


def text(root: Path, family: str) -> str:
    return yaml_text(build(root, family), width=100)


def write(root: Path) -> list[Path]:
    paths = []
    for family, variant in PIPELINES.items():
        path = root / "pipelines" / f"{variant.pipeline_id}.pipeline.yaml"
        path.parent.mkdir(exist_ok=True)
        write_text(path, text(root, family))
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1])):
        print(p)
