"""Check the host part of the export chain: the file names, the container command, the fp16 file and the lineage."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from openmmlab_exporter import lineage
from openmmlab_exporter.export import chain, container
from openmmlab_exporter.families import FAMILIES, adapter
from openmmlab_exporter.repo import REPO


def test_file_name_follows_the_spec_form() -> None:
    assert chain.file_name("yolox-person", "m", 3, "fp16") == "yolox-person-m_b3_fp16.onnx"


def _tiny_model(path) -> None:
    weight = numpy_helper.from_array(np.ones((1, 3), np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("Add", ["input", "w"], ["out"])], "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])], [weight],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), str(path))


def test_fp16_keeps_float32_io_and_is_deterministic(tmp_path) -> None:
    src = tmp_path / "a_fp32.onnx"
    _tiny_model(src)
    chain.to_fp16(src, tmp_path / "a_fp16.onnx")
    chain.to_fp16(src, tmp_path / "b_fp16.onnx")
    model = onnx.load(str(tmp_path / "a_fp16.onnx"))
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert chain.sha256(tmp_path / "a_fp16.onnx") == chain.sha256(tmp_path / "b_fp16.onnx")


def test_lineage_record_reads_the_file_and_marks_fp16(tmp_path) -> None:
    values = adapter("yolox-person")
    src = tmp_path / "a_fp32.onnx"
    _tiny_model(src)
    chain.to_fp16(src, tmp_path / "a_fp16.onnx")
    fp32 = chain.lineage_record(values, "m", 3, "fp32", src)
    fp16 = chain.lineage_record(values, "m", 3, "fp16", tmp_path / "a_fp16.onnx")
    assert (fp32["opset"], fp32["batch"], fp32["fp16_conversion"]) == (18, 3, None)
    assert fp32["sha256"] == chain.sha256(src) and fp32["size_bytes"] == src.stat().st_size
    assert [c["entry"] for c in fp32["graph_changes"]] == ["NE8G", "CD9M"]
    assert fp32["config_library"]["name"] == "mmpose" and fp32["published"] is None
    assert fp16["fp16_conversion"]["settings"] == {"keep_io_types": True}


def test_a_checkpoint_with_another_hash_stops_the_export(tmp_path, monkeypatch) -> None:
    good = tmp_path / "weights/good.pth"
    good.parent.mkdir(), good.write_bytes(b"1"), (good.parent / "bad.pth").write_bytes(b"2")
    sizes = {s: {"checkpoint": f"{s}.pth", "sha256": chain.sha256(good)} for s in ("good", "bad")}
    monkeypatch.setattr(chain, "REPO", tmp_path)
    monkeypatch.setattr(chain.fam, "adapter", lambda name: SimpleNamespace(SIZES=sizes))
    assert chain.wrong_checkpoints(["f"]) == ["bad.pth"]
    with pytest.raises(SystemExit, match="bad.pth"):
        chain.main(tmp_path / "exports", tmp_path / "scratch", ["f"])


def test_differing_names_only_the_changed_files(tmp_path) -> None:
    a, b, c = (tmp_path / n for n in ("a", "b", "c"))
    a.write_bytes(b"1"), b.write_bytes(b"1"), c.write_bytes(b"2")
    assert chain.differing([a, a], [b, c]) == ["a"]


def test_fp16_has_no_value_info(tmp_path) -> None:
    """static-batch-v1 rejects the converter's value_info (ADR-5D61), so to_fp16 removes it."""
    graph = helper.make_graph(
        [helper.make_node("Add", ["input", "w"], ["mid"]), helper.make_node("Relu", ["mid"], ["out"])], "two",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 2])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [3, 2])],
        [numpy_helper.from_array(np.ones((3, 2), np.float32), "w")],
    )
    src = tmp_path / "two_fp32.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), str(src))
    chain.to_fp16(src, tmp_path / "two_fp16.onnx")
    assert len(onnx.load(str(tmp_path / "two_fp16.onnx")).graph.value_info) == 0


def test_only_the_rtmpose_families_keep_nodes_in_float32(tmp_path) -> None:
    nodes = {}
    for family in FAMILIES:
        values = adapter(family)
        nodes.update({(family, size): len(chain.fp16_settings(values, size).get("node_block_list", ())) for size in values.SIZES})
    assert {key for key, count in nodes.items() if count == 7} == {
        ("rtmpose-coco17-body7", "t"), ("rtmpose-halpe26", "t"), ("rtmpose-halpe26", "x")}
    assert all(count in (6, 7) if family.startswith("rtmpose") else count == 0 for (family, _), count in nodes.items())
    src = tmp_path / "a_fp32.onnx"
    _tiny_model(src)
    with pytest.raises(ValueError, match="ReduceSum"):  # the converter itself ignores an unknown name
        chain.to_fp16(src, tmp_path / "a_fp16.onnx", chain.fp16_settings(adapter("rtmpose-halpe26"), "t"))


def test_the_container_gets_paths_in_the_repository(monkeypatch) -> None:
    calls, streams = [], []
    monkeypatch.setattr(container.subprocess, "run", lambda command, check, stdout: calls.append(command) or streams.append(stdout))
    chain.raw_export("yolox-person", "m", 3, REPO / "temp" / "a.onnx")
    assert calls[0][-7:] == ["python3", "-m", "openmmlab_exporter.export.raw", "yolox-person", "m", "3", "/repo/temp/a.onnx"]
    assert streams == [sys.stderr]
    with pytest.raises(ValueError):
        container.run("a.module", REPO.parent / "outside")


def test_a_batch_that_the_lineage_does_not_have_is_refused(tmp_path) -> None:
    lineage.save(tmp_path, [{"batch": 1, "published": None}, {"batch": 3, "published": None}])
    with pytest.raises(ValueError, match="published null"):
        lineage.decided(tmp_path)
    with pytest.raises(ValueError, match="batch 4"):
        lineage.with_published(tmp_path, 4)
    lineage.save(tmp_path, lineage.with_published(tmp_path, 3))
    assert [r["published"] for r in lineage.decided(tmp_path)] == [False, True]


@pytest.fixture
def export_root(tmp_path, monkeypatch):
    """An export root with the files of an old export, and a container that writes a small model. ``changed`` changes one file of the second export."""
    folder = tmp_path / "exports" / adapter("yolox-person").FOLDER
    folder.mkdir(parents=True)
    for name in ("yolox-person-m_b3_fp32.onnx", "lineage.json", "yolox-person.yaml"):
        (folder / name).write_bytes(b"old")
    setup = SimpleNamespace(folder=folder, changed=False, scratch=tmp_path / "scratch")

    def raw_export(family, size, batch, path) -> None:
        assert setup.scratch in path.parents
        _tiny_model(path)
        if setup.changed and (size, batch) == ("m", 3) and "second" in path.parts:
            model = onnx.load(str(path))
            model.producer_name = "another run"
            onnx.save(model, str(path))

    monkeypatch.setattr(chain, "raw_export", raw_export)
    monkeypatch.setattr(chain, "wrong_checkpoints", lambda families: [])  # weights/ is not in git
    return setup


def test_two_exports_that_differ_leave_the_export_root_untouched(export_root) -> None:
    before = {p.name: p.read_bytes() for p in export_root.folder.iterdir()}
    export_root.changed = True
    with pytest.raises(SystemExit, match="yolox-person-m_b3_fp32.onnx"):
        chain.main(export_root.folder.parents[2], export_root.scratch, ["yolox-person"])
    assert {p.name: p.read_bytes() for p in export_root.folder.iterdir()} == before


def test_two_equal_exports_replace_the_files_and_the_lineage(export_root) -> None:
    chain.main(export_root.folder.parents[2], export_root.scratch, ["yolox-person"])
    records = json.loads((export_root.folder / "lineage.json").read_text(encoding="utf-8"))["files"]
    assert len(records) == len(adapter("yolox-person").SIZES) * 8 and all(r["published"] is None for r in records)
    assert all(chain.sha256(export_root.folder / r["file"]) == r["sha256"] for r in records)
    assert (export_root.folder / "yolox-person.yaml").read_bytes() == b"old"
