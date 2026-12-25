"""Check the sidecar writer and the fields file (ADR-6HJD) on a tiny family with two batches."""

import json
from types import SimpleNamespace

import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from openmmlab_exporter.families.rtmpose_halpe26 import sidecar as halpe26
from openmmlab_exporter.families.rtmw_wholebody133 import sidecar as rtmw
from openmmlab_exporter.sidecar import fields, writer

ADAPTER = SimpleNamespace(MODEL_ID="tiny", FOLDER="detectors/object_detectors/tiny", SIZES={"m": {}})
FAMILY = SimpleNamespace(DISPLAY_NAME="Tiny", ROLE=["object_detector"], LICENSE={"model": {"id": "MIT"}},
                         INPUT={"color_format": "bgr", "normalization": "none"},
                         OUTPUT_SEMANTICS={"boxes": "boxes", "scores": "scores"}, OBJECT={"classes": ["person"]})


def _family_folder(tmp_path):
    folder = tmp_path / ADAPTER.FOLDER
    folder.mkdir(parents=True)
    records = []
    for batch in (1, 3):
        for precision in ("fp32", "fp16"):
            name = f"tiny-m_b{batch}_{precision}.onnx"
            graph = helper.make_graph(
                [helper.make_node("Identity", ["input"], ["boxes"]), helper.make_node("ReduceMax", ["input"], ["scores"], axes=[1, 2], keepdims=0)],
                "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, 8, 4])],
                [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [batch, 3, 8, 4]),
                 helper.make_tensor_value_info("scores", TensorProto.FLOAT, [batch, 4])])
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(folder / name))
            records.append({"size": "m", "batch": batch, "precision": precision, "file": name, "published": None})
    (folder / "lineage.json").write_text(json.dumps({"files": records}), encoding="utf-8")
    return folder


def test_writer_refuses_a_lineage_with_published_null(tmp_path) -> None:
    folder = _family_folder(tmp_path)
    with pytest.raises(ValueError, match="published null"):
        writer.build(ADAPTER, FAMILY, folder)


def test_writer_lists_only_the_published_batch_with_its_conversion(tmp_path) -> None:
    folder = _family_folder(tmp_path)
    writer.mark_published(folder, 3)
    sidecar = writer.build(ADAPTER, FAMILY, folder)
    assert sidecar["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    size = sidecar["sizes"]["m"]
    assert size["input"] == {"shape": [-1, 3, 8, 4], "resize": {"target_size": [8, 4]}}
    assert size["onnx"]["precision_artifacts"] == {"fp32": {"filename": "tiny-m_b3_fp32.onnx"}, "fp16": {"filename": "tiny-m_b3_fp16.onnx"}}
    assert size["onnx"]["output_shapes"] == [[3, 3, 8, 4], [3, 4]]
    assert sidecar["input"]["dtype"] == {"fp32": "float32", "fp16": "float32"}
    assert "score_map" not in size
    text = yaml.dump(sidecar, Dumper=writer._Dumper, sort_keys=False)
    assert text.startswith('schema_version: "2.0.0-alpha.1"\n')
    writer.mark_published(folder, 1)
    assert "batch_conversion" not in writer.build(ADAPTER, FAMILY, folder)["batching"]


def test_fields_file_lists_each_lineage_file_from_the_skellytracker_root(tmp_path, monkeypatch) -> None:
    folder = _family_folder(tmp_path)
    writer.mark_published(folder, 3)
    monkeypatch.setattr(fields, "head", lambda repo: "0" * 40)
    monkeypatch.setitem(fields.SECTIONS, "tiny", ["common.identity"])
    data = fields.fields(ADAPTER, tmp_path, "describes", "converts")
    assert [e["published"] for e in data["external"]] == [False, False, True, True]
    assert all(e["path"].startswith("../../../../OpenMMLab-Exporter/") and "sha256" not in e for e in data["external"])
    assert {"files", "version", "created", "spec_version"}.isdisjoint(data)


def test_rtmw_score_map_has_the_fit_record_keys() -> None:
    for values in rtmw.SCORE_MAPS.values():
        assert values["method"] == "logistic" and values["a"] > 0
        assert set(values.get("groups", {})) <= {"body", "feet", "face", "left_hand", "right_hand"}
    assert set(rtmw.SCORE_FIT) == {"dataset", "split", "recipe", "unannotated_points"}


def test_each_size_writes_its_own_list_of_unannotated_points() -> None:
    text = yaml.dump([{"fit": dict(halpe26.SCORE_FIT)}, {"fit": dict(halpe26.SCORE_FIT)}], Dumper=writer._Dumper)
    assert text.count("- neck") == 2 and "&" not in text


def test_rtmw_keypoint_block_has_the_face_edges_and_the_overlay() -> None:
    """ADR-6HJD item 5: 65 upstream links + 65 face edges; each overlay part edge is a skeleton edge."""
    block = rtmw.keypoint_block()
    edges = [tuple(e) for e in block["skeletons"][0]["edges"]]
    assert len(edges) == 130 and len(set(edges)) == 130 and edges[:65] == list(rtmw.LINKS)
    assert {p for e in edges for p in e} <= set(block["point_names"])
    parts = block["overlay"]["parts"]
    assert {k: len(v["edges"]) for k, v in parts.items()} == {"body": 25, "face": 65, "left_hand": 20, "right_hand": 20}
    assert sorted(tuple(e) for v in parts.values() for e in v["edges"]) == sorted(edges)
