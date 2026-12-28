"""Each family has the values of the adapter contract, and the RTMPose families agree with the landmark schemas of the package."""

import ast
from pathlib import Path

import pytest
from skellytracker.core.model_spec.landmark_schemas import PACKAGE_SIDECAR_ROOT, SCHEMA_FOLDER, load_landmark_schema

from openmmlab_exporter.families import ADAPTER_VALUES, FAMILIES, SIDECAR_VALUES, adapter, sidecar_values

PACKAGE = Path(__file__).parents[1] / "openmmlab_exporter"


@pytest.mark.parametrize("name", FAMILIES)
def test_the_adapter_has_each_value_of_the_contract(name: str) -> None:
    values, family = adapter(name), sidecar_values(name)
    assert not [v for v in ADAPTER_VALUES if not hasattr(values, v)] and not [v for v in SIDECAR_VALUES if not hasattr(family, v)]
    assert values.MODEL_ID == name and values.OUTPUTS and values.FOLDER.startswith("detectors/")
    assert all(len(entry) == 4 for entry in values.GRAPH_CHANGES)
    assert set(values.FP16_SIZE_BLOCK_LIST) <= set(values.SIZES)
    assert family.OUTPUT_SEMANTICS.keys() == set(values.OUTPUTS)
    assert all(size.keys() == {"config", "checkpoint", "sha256"} and len(size["sha256"]) == 64 for size in values.SIZES.values())
    if "simcc_x" in values.OUTPUTS:
        assert family.SCORE_MAPS.keys() == values.SIZES.keys()
        for score_map in family.SCORE_MAPS.values():
            assert score_map["method"] == "logistic" and score_map["a"] > 0
        assert set(family.SCORE_FIT) == {"dataset", "split", "recipe", "unannotated_points"}


@pytest.mark.parametrize("path", [*(PACKAGE / "families").rglob("*.py"), PACKAGE / "export/raw.py", PACKAGE / "parity/upstream.py"], ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_the_container_code_is_python_3_8(path: Path) -> None:
    ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))


@pytest.mark.parametrize(("name", "points", "links"), [("rtmpose-coco17-body7", 17, 19), ("rtmpose-halpe26", 26, 27)])
def test_an_rtmpose_family_agrees_with_its_schema(name: str, points: int, links: int) -> None:
    block = sidecar_values(name).BLOCKS["keypoint"]
    schema = load_landmark_schema(PACKAGE_SIDECAR_ROOT / SCHEMA_FOLDER / f"{block['landmark_schema']}.yaml")
    assert list(schema.point_names) == block["point_names"] and len(block["point_names"]) == points
    edges = [tuple(e) for e in block["skeletons"][0]["edges"]]
    assert len(set(edges)) == links and {p for e in edges for p in e} <= set(block["point_names"])
    assert list(adapter(name).SIZES) == ["t", "s", "m-256", "l-256", "m-384", "l-384", "x"]


@pytest.mark.parametrize(("name", "pretraining"), [
    ("rtmpose-coco17-body7", ["ImageNet-1k (ILSVRC 2012)"]),
    ("rtmpose-halpe26", ["COCO 2017 (person keypoints)", "ImageNet-1k (ILSVRC 2012)"]),
])
def test_the_license_block_lists_seven_training_sets_and_the_start_chain(name: str, pretraining: list) -> None:
    data = sidecar_values(name).LICENSE["training_data"]
    assert len([d for d in data if d["use"] == "training"]) == 7
    assert [d["name"] for d in data if d["use"] == "pretraining"] == pretraining


def test_the_rtmw_block_has_the_face_edges_and_the_overlay() -> None:
    """ADR-EJF8 item 5: 65 upstream links + 65 face edges; each overlay part edge is a skeleton edge."""
    family = sidecar_values("rtmw-wholebody133")
    block = family.BLOCKS["keypoint"]
    edges = [tuple(e) for e in block["skeletons"][0]["edges"]]
    assert len(edges) == 130 and len(set(edges)) == 130 and edges[:65] == list(family.LINKS)
    assert {p for e in edges for p in e} <= set(block["point_names"])
    parts = block["overlay"]["parts"]
    assert {k: len(v["edges"]) for k, v in parts.items()} == {"body": 25, "face": 65, "left_hand": 20, "right_hand": 20}
    assert sorted(tuple(e) for v in parts.values() for e in v["edges"]) == sorted(edges)
