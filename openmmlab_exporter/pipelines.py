"""Write the pipeline file of each RTMPose family in ``<export root>/pipelines/`` (ADR-02KE).

    uv run python -m openmmlab_exporter.pipelines exports

Each file is the built-in pipeline ``yolox-rtmw-wholebody`` of the installed skellytracker with
another keypoint model. The output key stays ``wholebody``: the spec has no key for a body model.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

import yaml

from openmmlab_exporter.families import package_name
from openmmlab_exporter.sidecar.writer import SOURCE, _Dumper, _Quoted

SCHEMA_VERSION = "2.0.0-alpha.3"  # the current version of tracker-pipelines in formats.toml of skellyspecs
BUILT_IN = "core/model_zoo/pipelines/yolox-rtmw-wholebody.pipeline.yaml"
DETECTOR = "yolox-person"
SIZES = {DETECTOR: "m", "keypoints": "m-256"}
# family: pipeline_id, name, points, expand_ratio of the box around the points of the previous frame
PIPELINES = {
    "rtmpose-coco17-body7": ("yolox-rtmpose-coco17", "YOLOX+RTMPose 17", "17 body points", 1.33),
    "rtmpose-halpe26": ("yolox-rtmpose-halpe26", "YOLOX+RTMPose 26", "26 body and foot points", 1.21),
}
DESCRIPTION = """\
YOLOX person detector, then RTMPose body keypoints ({points}) for one person.

The built-in pipeline yolox-rtmw-wholebody with another keypoint model. RTMPose is the size m-256:
the medium model with an input of 256 x 192 pixels. The detector runs on the first frame, then on
the frame after a lost person, and at the latest after 150 frames. On each other frame, the box
comes from the points of the previous frame. A One Euro filter smooths the box on each frame."""


class _PipelineDumper(_Dumper):
    """The sidecar style, with a text of two or more lines as a literal block."""


_PipelineDumper.add_representer(
    str, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="|" if "\n" in v else None)
)


def _model(node: dict, root: Path, family: str, size: str) -> None:
    adapter = importlib.import_module(package_name(family))
    sidecar = root / adapter.FOLDER / f"{adapter.MODEL_ID}.yaml"
    node["params"] |= {
        "key": f"{adapter.MODEL_ID}@{SOURCE['name']}",
        "sidecar_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        "size": size,
    }


def build(root: Path, family: str) -> dict:
    """The pipeline mapping of one family, with the hashes of the sidecars in ``root``."""
    package = Path(importlib.util.find_spec("skellytracker").origin).parent
    pipeline = yaml.safe_load((package / BUILT_IN).read_text(encoding="utf-8"))
    if pipeline["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"the built-in pipeline has schema_version {pipeline['schema_version']}, not {SCHEMA_VERSION}")
    pipeline_id, name, points, expand_ratio = PIPELINES[family]
    pipeline |= {
        "schema_version": _Quoted(SCHEMA_VERSION),
        "pipeline_id": pipeline_id,
        "name": name,
        "source": dict(SOURCE),
        "description": DESCRIPTION.format(points=points),
        "outputs": {"wholebody": "body.keypoints", "boxes": "crop.boxes"},
    }
    nodes = {node["id"]: node for node in pipeline["nodes"]}
    _model(nodes["person"], root, DETECTOR, SIZES[DETECTOR])
    _model(nodes["wholebody"], root, family, SIZES["keypoints"])
    # The node id is the group name of a one-group landmark schema, and the output needs the group ``body``.
    nodes["wholebody"]["id"] = "body"
    nodes["trigger"]["inputs"]["previous_keypoints"] = "body.keypoints@prev"
    nodes["points_box"]["inputs"]["keypoints"] = "body.keypoints@prev"
    nodes["points_box"]["params"]["expand_ratio"] = expand_ratio
    nodes["crop"]["description"] = nodes["crop"]["description"].replace("RTMW", "RTMPose")
    return pipeline


def text(root: Path, family: str) -> str:
    return yaml.dump(build(root, family), Dumper=_PipelineDumper, sort_keys=False, allow_unicode=True, width=100)


def write(root: Path) -> list[Path]:
    paths = []
    for family, (pipeline_id, *_) in PIPELINES.items():
        path = root / "pipelines" / f"{pipeline_id}.pipeline.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text(root, family), encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1])):
        print(p)
