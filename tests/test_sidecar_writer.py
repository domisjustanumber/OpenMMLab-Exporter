"""Check the sidecar writer and the fields file (ADR-EJF8) on a tiny family with two batches."""

import json
import subprocess
from types import SimpleNamespace

import onnx
import pytest
from onnx import TensorProto, helper

from openmmlab_exporter import lineage
from openmmlab_exporter.families import FAMILIES, adapter, sidecar_values
from openmmlab_exporter.repo import REPO, yaml_text
from openmmlab_exporter.sidecar import fields, writer

ADAPTER = SimpleNamespace(MODEL_ID="tiny", FOLDER="detectors/object_detectors/tiny", SIZES={"m": {}})
FAMILY = SimpleNamespace(DISPLAY_NAME="Tiny", ROLE=["object_detector"], LICENSE={"model": {"id": "MIT"}},
                         INPUT={"color_format": "bgr", "normalization": "none"},
                         OUTPUT_SEMANTICS={"boxes": "boxes", "scores": "scores"}, BLOCKS={"object": {"classes": ["person"]}}, SCORE_MAPS={})


def _family_folder(tmp_path, scores_of_fp16=TensorProto.FLOAT):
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
                 helper.make_tensor_value_info("scores", scores_of_fp16 if precision == "fp16" else TensorProto.FLOAT, [batch, 4])])
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(folder / name))
            records.append({"size": "m", "batch": batch, "precision": precision, "file": name, "published": None})
    (folder / "lineage.json").write_text(json.dumps({"files": records}), encoding="utf-8")
    return folder


def test_writer_lists_only_the_published_batch_with_its_conversion(tmp_path) -> None:
    folder = _family_folder(tmp_path)
    records = lineage.with_published(folder, 3)
    sidecar = writer.build(ADAPTER, FAMILY, folder, records)
    assert sidecar["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    size = sidecar["sizes"]["m"]
    assert size["input"] == {"shape": [-1, 3, 8, 4], "resize": {"target_size": [8, 4]}}
    assert size["onnx"]["precision_artifacts"] == {"fp32": {"filename": "tiny-m_b3_fp32.onnx"}, "fp16": {"filename": "tiny-m_b3_fp16.onnx"}}
    assert size["onnx"]["output_shapes"] == [[3, 3, 8, 4], [3, 4]]
    assert sidecar["input"]["dtype"] == {"fp32": "float32", "fp16": "float32"}
    assert "score_map" not in size
    text = yaml_text(sidecar, width=120)
    assert text.startswith('schema_version: "2.0.0-alpha.2"\n')
    records = lineage.with_published(folder, 1)
    assert "batch_conversion" not in writer.build(ADAPTER, FAMILY, folder, records)["batching"]


def test_each_size_writes_its_own_list_of_unannotated_points() -> None:
    text = yaml_text([{"fit": sidecar_values("rtmpose-halpe26").SCORE_FIT}] * 2, width=120)
    assert text.count("- neck") == 2 and "&" not in text


def test_the_dtype_of_each_precision_is_its_own_and_each_size_must_agree(tmp_path) -> None:
    folder = _family_folder(tmp_path, scores_of_fp16=TensorProto.FLOAT16)
    records = lineage.with_published(folder, 3)
    assert writer.build(ADAPTER, FAMILY, folder, records)["outputs"][1]["dtype"] == {"fp32": "float32", "fp16": "float16"}
    graph = onnx.load(str(folder / "tiny-m_b3_fp16.onnx")).graph
    other = onnx.load(str(folder / "tiny-m_b3_fp32.onnx")).graph
    with pytest.raises(ValueError, match="l fp16"):
        writer._signature({("m", "fp16"): graph, ("l", "fp16"): other})


def test_a_size_with_no_score_map_stops_the_writer(tmp_path) -> None:
    folder = _family_folder(tmp_path)
    records = lineage.with_published(folder, 3)
    with pytest.raises(ValueError, match="SCORE_MAPS"):
        writer.build(ADAPTER, SimpleNamespace(**{**vars(FAMILY), "SCORE_MAPS": {"s": {}}}), folder, records)


def test_a_batch_that_cannot_be_published_stops_before_the_first_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="not 2"):
        writer.write(tmp_path, 2)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_tracked_fields_file_is_the_output_of_the_code(name: str, monkeypatch) -> None:
    """The start of an external path names the folder of this clone, so the test compares the part from ``exports/``."""
    tracked = json.loads((REPO / f"handover/model-{name}.fields.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(fields, "head", lambda *_: "a commit")
    monkeypatch.setattr(fields, "specs", lambda: None)
    for item in tracked["external"]:
        item["path"] = item["path"][item["path"].index("exports/"):]
    data = fields.fields(adapter(name), sidecar_values(name).SECTIONS, REPO / "exports", "describes", "converts", REPO, "a commit")
    assert data == {**tracked, "source_commit": "a commit", "spec_commit": "a commit"}


def test_a_sidecar_that_fails_its_check_keeps_the_last_good_one(tmp_path, monkeypatch) -> None:
    folder = _family_folder(tmp_path)
    old = (folder / "lineage.json").read_bytes()
    (folder / "tiny.yaml").write_text("the last good sidecar", encoding="utf-8")
    monkeypatch.setattr(writer, "adapter", lambda name: ADAPTER)
    monkeypatch.setattr(writer, "sidecar_values", lambda name: FAMILY)
    monkeypatch.setattr(writer, "sidecar_path", lambda root, values: folder / "tiny.yaml")
    monkeypatch.setattr(writer, "specs", lambda: tmp_path)

    def run(command, check):
        if "--check" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(writer.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        writer.write(tmp_path, 3, ["tiny"])
    assert (folder / "tiny.yaml").read_text(encoding="utf-8") == "the last good sidecar"
    assert (folder / "lineage.json").read_bytes() == old and not list(folder.glob("*.new.yaml"))
    monkeypatch.setattr(writer.subprocess, "run", lambda command, check: None)
    writer.write(tmp_path, 3, ["tiny"])
    assert "model_id: tiny" in (folder / "tiny.yaml").read_text(encoding="utf-8") and lineage.decided(folder)
