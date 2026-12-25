"""The two RTMPose families agree with their landmark schema drafts, and their keypoint blocks are valid."""

import importlib
from pathlib import Path

import pytest
from skellytracker.core.model_spec.landmark_schemas import load_landmark_schema

from openmmlab_exporter.families import package_name

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(("model_id", "points", "links"), [("rtmpose-coco17-body7", 17, 19), ("rtmpose-halpe26", 26, 27)])
def test_the_family_agrees_with_its_schema(model_id: str, points: int, links: int) -> None:
    adapter = importlib.import_module(package_name(model_id))
    block = importlib.import_module(package_name(model_id) + ".sidecar").keypoint_block()
    folder = ROOT / "handover" / f"model-{model_id}@openmmlab-exporter" / "landmark_schemas"
    schema = load_landmark_schema(folder / f"{block['landmark_schema']}.yaml")
    assert list(schema.point_names) == block["point_names"] and len(block["point_names"]) == points
    edges = [tuple(e) for e in block["skeletons"][0]["edges"]]
    assert len(set(edges)) == links and {p for e in edges for p in e} <= set(block["point_names"])
    assert adapter.MODEL_ID == model_id and list(adapter.SIZES) == ["t", "s", "m-256", "l-256", "m-384", "l-384", "x"]


@pytest.mark.parametrize(("model_id", "pretraining"), [
    ("rtmpose-coco17-body7", ["ImageNet-1k (ILSVRC 2012)"]),
    ("rtmpose-halpe26", ["COCO 2017 (person keypoints)", "ImageNet-1k (ILSVRC 2012)"]),
])
def test_the_license_block_lists_seven_training_sets_and_the_start_chain(model_id: str, pretraining: list) -> None:
    data = importlib.import_module(package_name(model_id) + ".sidecar").LICENSE["training_data"]
    assert len([d for d in data if d["use"] == "training"]) == 7
    assert [d["name"] for d in data if d["use"] == "pretraining"] == pretraining
