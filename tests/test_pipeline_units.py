"""Unit tests of the pipeline modules: devices, dataset, reuse, artifacts, sidecar, decoders, image."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from exporter import docker_runner
from pipeline import ImageWeights, devices
from pipeline import coco_dataset as cd
from pipeline import reuse
from pipeline.artifacts import ArtifactSpec, link_steps, publish_fp32, validate_artifact_file
from pipeline.decoders import UnknownDecoderError, build_decoder, decoder_provider
from pipeline.errors import ArtifactContractError, LineageError
from pipeline.family import check_adapter
from pipeline.sidecar import (
    PIPELINE_KEYS,
    SCHEMA_VERSION,
    SidecarError,
    assemble_sidecar,
    batch_conversion_verdict,
    batching_block,
    build_family_sidecar,
    check_sidecar_artifacts,
    discover_artifacts,
    graph_output_shapes,
    handover_dir,
    render_family_sidecar,
    render_sidecar,
    sidecar_source,
    write_family_sidecar,
)
from tests._graphs import bottom_up_pose_graph
from tests._pipeline_fakes import (
    GPU_UUID,
    OTHER_UUID,
    FakeAdapter,
    Settings,
    make_dataset,
    write_conversion_verdict,
    write_graph,
)

REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- devices


def _host(*uuids: str) -> dict:
    return {"gpus": [{"uuid": uuid, "name": "NVIDIA GeForce RTX 3070", "vendor": "nvidia"} for uuid in uuids]}


def test_cuda_device_maps_by_uuid_not_by_index() -> None:
    # CUDA order puts the fast GPU first; nvidia-smi (host.gpus) lists it second.
    cuda = [{"cuda_index": 0, "uuid": GPU_UUID}, {"cuda_index": 1, "uuid": OTHER_UUID}]
    host = _host(OTHER_UUID, GPU_UUID)
    assert devices.mapped_gpu_uuid(host, cuda, 0) == GPU_UUID
    assert devices.mapped_gpu_uuid(host, cuda, 1) == OTHER_UUID


def test_cuda_uuid_gets_the_gpu_prefix_and_unknown_devices_raise() -> None:
    assert devices.cuda_uuid([{"cuda_index": 0, "uuid": "23465ec5"}], 0) == "GPU-23465ec5"
    with pytest.raises(devices.DeviceMappingError):
        devices.cuda_uuid(None, 0)
    with pytest.raises(devices.DeviceMappingError):
        devices.mapped_gpu_uuid(_host(OTHER_UUID), [{"cuda_index": 0, "uuid": GPU_UUID}], 0)


def test_cuda_execution_names_the_host_gpu() -> None:
    host = {**_host(GPU_UUID), "cpu": {"name": "cpu"}}
    ort = SimpleNamespace(__version__="1.31.0", get_ep_devices=lambda: [])
    block = devices.ort_execution(host, [{"cuda_index": 0, "uuid": GPU_UUID}], "cuda", ort_module=ort, libraries={})
    assert block["device"]["host_gpu_uuid"] == GPU_UUID
    assert block["label"] == "CUDA (RTX 3070)"


def test_each_provider_lists_only_its_own_libraries(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(devices.local, "loaded_native_libraries", lambda patterns: seen.append(tuple(patterns)) or {})
    devices.loaded_libraries("cpu")
    devices.loaded_libraries("cuda")
    devices.loaded_libraries("openvino_gpu")
    assert seen == [("cudart", "cudnn", "cublas"), ("openvino",)]


def test_pipeline_never_sets_cuda_device_order() -> None:
    for source in (REPO / "pipeline").glob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "os.environ[\"CUDA_DEVICE_ORDER\"]" not in text and "putenv" not in text, source.name


def test_pipeline_creates_sessions_only_through_onnx_runtime_session() -> None:
    for source in (REPO / "pipeline").glob("*.py"):
        assert "InferenceSession(" not in source.read_text(encoding="utf-8"), source.name


# --------------------------------------------------------------------------- dataset


def test_dataset_root_lookup_order(tmp_path: Path) -> None:
    env = {cd.ENV_VAR: str(tmp_path / "env")}
    assert cd.resolve_dataset_root(tmp_path / "cli", environ=env) == (tmp_path / "cli").resolve()
    assert cd.resolve_dataset_root(None, environ=env) == (tmp_path / "env").resolve()
    assert cd.resolve_dataset_root(None, environ={}) == cd.DEFAULT_DATA_ROOT.resolve()
    assert cd.DEFAULT_DATA_ROOT.parts[-3:] == ("_datasets", "coco_data", "coco_val2017")


def test_missing_dataset_lists_every_problem(tmp_path: Path) -> None:
    with pytest.raises(cd.CocoDatasetError, match="images folder.*\n.*annotation file"):
        cd.ensure_validation_dataset(tmp_path)


def test_accuracy_images_use_complete_batches_and_annotation_ids(tmp_path: Path, monkeypatch) -> None:
    root = make_dataset(tmp_path, count=7)
    monkeypatch.setattr(cd, "EXPECTED_IMAGE_COUNT", 7)
    dataset = cd.ensure_validation_dataset(root)
    truth = cd.build_ground_truth(dataset.annotation_file)
    paths = cd.list_image_paths(dataset)
    images = cd.accuracy_images(paths, truth, batch_size=3, limit=None, annotation_sha="a" * 64)
    assert images.image_ids == (101, 102, 103, 104, 105, 106)
    assert images.dataset["images_used"] == 6 and images.dataset["images_available"] == 7
    assert images.full
    limited = cd.accuracy_images(paths, truth, batch_size=2, limit=4, annotation_sha="a" * 64)
    assert len(limited.paths) == 4 and not limited.full
    assert limited.dataset["limit"] == 4 and "stride" in limited.dataset["selection"]


def test_stride_subset_is_spread_and_deterministic() -> None:
    paths = [Path(f"{index:03d}.jpg") for index in range(10)]
    assert [path.name for path in cd.stride_subset(paths, 5)] == ["000.jpg", "002.jpg", "004.jpg", "006.jpg", "008.jpg"]
    assert cd.stride_subset(paths, 50) == paths
    with pytest.raises(ValueError):
        cd.complete_batches(paths[:2], 3)


# --------------------------------------------------------------------------- reuse


def test_key_hash_is_order_independent() -> None:
    assert reuse.key_hash({"a": 1, "b": [1, 2]}) == reuse.key_hash({"b": [1, 2], "a": 1})
    assert reuse.key_hash({"a": 1}) != reuse.key_hash({"a": 2})


def test_raw_export_lookup_needs_the_key_and_the_bytes(tmp_path: Path) -> None:
    raw = write_graph(tmp_path / "raw" / "m_b1_fp32.onnx", 1)
    from report_core import sha256_file

    blocks = {"run": {"run_id": "r"}, "host": {}, "environment": {}}
    reuse.write_raw_record(raw, export_key="k1", export_key_inputs={"x": 1}, raw_sha256=sha256_file(raw),
                           blocks=blocks, steps=[{"step": "s", "run_id": "r"}])
    assert reuse.creation_path(raw).name == "m_b1_fp32.creation.json"
    assert reuse.find_raw_export(raw, "k1").run_id == "r"
    assert reuse.find_raw_export(raw, "k2") is None
    write_graph(raw, 1, doc="changed bytes")
    assert reuse.find_raw_export(raw, "k1") is None
    raw.unlink()
    assert reuse.find_raw_export(raw, "k1") is None


# --------------------------------------------------------------------------- artifacts


def test_link_steps_keeps_only_the_parent_input() -> None:
    steps = [
        {"step": "a", "input_sha256": "p", "output_sha256": "x"},
        {"step": "b", "input_sha256": "x", "output_sha256": "y"},
        {"step": "c", "output_sha256": "z"},
    ]
    linked = link_steps(steps, parent_sha256="p")
    assert linked[0]["input_sha256"] == "p"
    assert "input_sha256" not in linked[1]
    with pytest.raises(LineageError):
        link_steps([{"step": "a", "input_sha256": "q", "output_sha256": "x"}], parent_sha256="p")
    with pytest.raises(LineageError):
        link_steps([steps[0], {"step": "b", "input_sha256": "other", "output_sha256": "y"}], parent_sha256="p")


def test_publish_fp32_is_byte_identical(tmp_path: Path) -> None:
    raw = write_graph(tmp_path / "raw.onnx", 1)
    target = tmp_path / "out" / "model.onnx"
    from report_core import sha256_file

    assert publish_fp32(raw, target) == sha256_file(raw)
    assert target.read_bytes() == raw.read_bytes()


def test_contract_failure_raises(tmp_path: Path) -> None:
    adapter = FakeAdapter(Settings())
    spec = ArtifactSpec(adapter, adapter.identities()[0], 2, "fp32")
    with pytest.raises(ArtifactContractError, match="input shape"):
        validate_artifact_file(spec, write_graph(tmp_path / "m.onnx", 1))


# --------------------------------------------------------------------------- sidecar


BATCHING = {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}


def test_graph_output_shapes_keep_numbers_and_give_minus_one_for_a_symbolic_dim(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    static = onnx.load(str(bottom_up_pose_graph(tmp_path / "static.onnx", batch=3)))
    assert graph_output_shapes(static) == [[3, -1, 5], [3, -1, 17, 3]]
    symbolic = onnx.load(str(bottom_up_pose_graph(tmp_path / "symbolic.onnx", batch="N")))
    assert graph_output_shapes(symbolic) == [[-1, -1, 5], [-1, -1, 17, 3]]
    graph = helper.make_graph(
        [], "g", [],
        [helper.make_tensor_value_info("unset", TensorProto.FLOAT, [3, None]),
         helper.make_tensor_value_info("no_shape", TensorProto.FLOAT, None)])
    assert graph_output_shapes(helper.make_model(graph)) == [[3, -1], []]


def test_sidecar_discovery_uses_the_adapter_stems_and_skips_blocked_and_invalid(tmp_path: Path) -> None:
    adapter = FakeAdapter(Settings())
    family = adapter.family_dir(tmp_path)
    write_graph(family / "fake-det-nano_b1_fp32.onnx", 1)
    write_graph(family / "fake-det-nano_b12_fp16.onnx", 12)
    write_graph(family / "fake-det-medium_b2_fp32.onnx", 3)  # wrong batch in the graph
    write_graph(family / "fake-det-nano_b3_fp32.onnx", 3)
    write_graph(family / "unrelated.onnx", 1)
    found = discover_artifacts(adapter, family, blocked={"fake-det-nano_b3_fp32.onnx": "failed"})
    assert sorted((entry["identity"].size_key, entry["batch"], entry["precision"]) for entry in found) == [
        ("nano", 1, "fp32"), ("nano", 12, "fp16")]
    by_batch = {entry["batch"]: entry for entry in found}
    assert by_batch[1]["output_shapes"] == [[1, 6, 4], [1, 6]]
    assert by_batch[12]["output_shapes"] == [[12, 6, 4], [12, 6]]


def test_sidecar_discovery_filters_by_batch(tmp_path: Path) -> None:
    adapter = FakeAdapter(Settings())
    family = adapter.family_dir(tmp_path)
    for batch in (1, 2, 3, 6):
        write_graph(family / f"fake-det-nano_b{batch}_fp32.onnx", batch)
    write_graph(family / "fake-det-medium_b3_fp16.onnx", 3)
    found = discover_artifacts(adapter, family, batch=3)
    assert sorted(Path(entry["path"]).name for entry in found) == [
        "fake-det-medium_b3_fp16.onnx", "fake-det-nano_b3_fp32.onnx"]
    assert {entry["batch"] for entry in found} == {3}
    assert len(discover_artifacts(adapter, family)) == 5


def test_sidecar_source_is_the_package_name_and_version() -> None:
    import importlib.metadata

    source = sidecar_source()
    assert source == {"name": "openmmlab-exporter", "version": importlib.metadata.version("openmmlab-exporter")}
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", source["name"])  # V-common.identity-6


def test_assemble_sidecar_writes_the_header_order_and_batching_after_input() -> None:
    document = assemble_sidecar(
        {"model_id": "m", "display_name": "M", "role": ["object_detector"], "input": {"name": "input"},
         "outputs": [{"name": "boxes"}], "decode": {}, "sizes": {}},
        batching=batching_block(batch_conversion=True))
    assert list(document) == ["schema_version", "source", "model_id", "display_name", "role", "input", "batching",
                              "outputs", "decode", "sizes"]
    assert document["schema_version"] == SCHEMA_VERSION == "2.0.0"
    assert document["source"] == sidecar_source()
    assert document["batching"] == BATCHING


@pytest.mark.parametrize("key", PIPELINE_KEYS)
def test_assemble_sidecar_refuses_a_key_that_the_pipeline_writes(key: str) -> None:
    with pytest.raises(SidecarError, match=f"must not write {key}"):
        assemble_sidecar({key: "x", "model_id": "m", "input": {"name": "input"}}, batching=BATCHING)


def test_assemble_sidecar_needs_an_input() -> None:
    with pytest.raises(SidecarError, match="no input"):
        assemble_sidecar({"model_id": "m"}, batching=BATCHING)


def test_batching_block_needs_the_converts_verdict() -> None:
    assert batching_block(batch_conversion=True) == BATCHING
    with pytest.raises(SidecarError, match="V-common.sizes_and_artifacts-12"):
        batching_block(batch_conversion=False)


def _family_with_b3(tmp_path: Path) -> tuple[FakeAdapter, list[dict]]:
    adapter = FakeAdapter(Settings())
    family = adapter.family_dir(tmp_path)
    write_graph(family / "fake-det-nano_b3_fp32.onnx", 3)
    write_graph(family / "fake-det-nano_b3_fp16.onnx", 3, doc="fp16")
    write_graph(family / "fake-det-nano_b1_fp32.onnx", 1)  # a verification batch
    return adapter, discover_artifacts(adapter, family, batch=3)


def _valid_document(adapter: FakeAdapter, artifacts: list[dict]) -> dict:
    return assemble_sidecar(adapter.sidecar(artifacts), batching=BATCHING)


def test_check_sidecar_artifacts_accepts_a_valid_document(tmp_path: Path) -> None:
    adapter, artifacts = _family_with_b3(tmp_path)
    document = _valid_document(adapter, artifacts)
    check_sidecar_artifacts(document, artifacts, 3)
    assert document["sizes"]["nano"]["onnx"]["output_shapes"] == [[3, 6, 4], [3, 6]]


def _nano(document: dict) -> dict:
    return document["sizes"]["nano"]


def _fp32(document: dict) -> dict:
    return _nano(document)["onnx"]["precision_artifacts"]["fp32"]


_BREAKS = {
    "no sizes": (lambda d: d.update(sizes={}), "V-common.sizes_and_artifacts-1"),
    "size key": (lambda d: _nano(d).update(outputs=[]), "V-common.sizes_and_artifacts-3"),
    "no size input": (lambda d: _nano(d).pop("input"), "V-common.sizes_and_artifacts-2"),
    "size input key": (lambda d: _nano(d)["input"].update(normalization="none"), "V-common.sizes_and_artifacts-3"),
    "size resize key": (lambda d: _nano(d)["input"]["resize"].update(method="letterbox"),
                        "V-common.sizes_and_artifacts-3"),
    "size batch axis": (lambda d: _nano(d)["input"]["shape"].__setitem__(0, 3), "V-common.sizes_and_artifacts-2"),
    "size target_size": (lambda d: _nano(d)["input"]["resize"].update(target_size=[32, 32]),
                         "V-common.sizes_and_artifacts-4"),
    "batch_artifacts": (lambda d: _nano(d)["onnx"].update(batch_artifacts={}), "removed key batch_artifacts"),
    "onnx key": (lambda d: _nano(d)["onnx"].update(dynamic=False), "V-format.composition-5"),
    "no precision": (lambda d: _nano(d)["onnx"].update(precision_artifacts={}), "V-common.sizes_and_artifacts-5"),
    "precision key": (lambda d: _nano(d)["onnx"]["precision_artifacts"].update(int8=dict(_fp32(d))),
                      "V-common.sizes_and_artifacts-6"),
    "no filename": (lambda d: _fp32(d).pop("filename"), "V-common.sizes_and_artifacts-7"),
    "url only": (lambda d: _fp32(d).update(url="https://example.invalid/a.zip"), "V-common.sizes_and_artifacts-7"),
    "batch segment": (lambda d: _fp32(d).update(filename="fake-det-nano_fp32.onnx"), "batch segment _b3_"),
    "not found": (lambda d: _fp32(d).update(filename="fake-det-medium_b3_fp32.onnx"), "not a valid artifact"),
    "verification batch": (lambda d: _fp32(d).update(filename="fake-det-nano_b1_fp32.onnx"), "batch segment _b3_"),
    "wrong precision": (lambda d: _fp32(d).update(filename="fake-det-nano_b3_fp16.onnx"), "not batch 3 fp32"),
    "no sha256": (lambda d: _fp32(d).pop("sha256"), "V-common.sizes_and_artifacts-9"),
    "upper hex": (lambda d: _fp32(d).update(sha256=_fp32(d)["sha256"].upper()), "V-common.sizes_and_artifacts-9"),
    "placeholder": (lambda d: _fp32(d).update(sha256="0" * 64), "V-common.sizes_and_artifacts-11"),
    "other hash": (lambda d: _fp32(d).update(sha256="1" * 64), "V-common.sizes_and_artifacts-10"),
    "no output_shapes": (lambda d: _nano(d)["onnx"].pop("output_shapes"), "V-common.sizes_and_artifacts-8"),
    "output count": (lambda d: _nano(d)["onnx"].update(output_shapes=[[3, 6, 4]]), "V-common.sizes_and_artifacts-8"),
    "dim 0": (lambda d: _nano(d)["onnx"].update(output_shapes=[[1, 6, 4], [1, 6]]), "dim 0 = 3"),
    "outputs shape": (lambda d: _nano(d)["onnx"].update(output_shapes=[[3, 6, 5], [3, 6]]), "does not fit"),
    "graph shapes": (lambda d: _nano(d)["onnx"].update(output_shapes=[[3, 7, 4], [3, 7]]), "the graph of"),
    "batching.batch": (lambda d: d["batching"].update(batch=1), "batching.batch is 1"),
}


@pytest.mark.parametrize("name", sorted(_BREAKS))
def test_check_sidecar_artifacts_refuses_each_broken_rule(tmp_path: Path, name: str) -> None:
    adapter, artifacts = _family_with_b3(tmp_path)
    document = _valid_document(adapter, artifacts)
    change, message = _BREAKS[name]
    change(document)
    with pytest.raises(SidecarError, match=re.escape(message)):
        check_sidecar_artifacts(document, artifacts, 3)


def test_check_sidecar_artifacts_refuses_precisions_with_different_output_shapes(tmp_path: Path) -> None:
    adapter, artifacts = _family_with_b3(tmp_path)
    document = _valid_document(adapter, artifacts)
    fp16 = next(entry for entry in artifacts if entry["precision"] == "fp16")
    fp16["output_shapes"] = [[3, -1, 4], [3, -1]]
    with pytest.raises(SidecarError, match=r"fp16: the graph of fake-det-nano_b3_fp16\.onnx"):
        check_sidecar_artifacts(document, artifacts, 3)


def test_check_sidecar_artifacts_refuses_files_of_another_size(tmp_path: Path) -> None:
    import copy

    adapter, _artifacts = _family_with_b3(tmp_path)
    family = adapter.family_dir(tmp_path)
    write_graph(family / "fake-det-medium_b3_fp32.onnx", 3)
    write_graph(family / "fake-det-medium_b3_fp16.onnx", 3, doc="fp16")
    artifacts = discover_artifacts(adapter, family, batch=3)
    document = _valid_document(adapter, artifacts)
    check_sidecar_artifacts(document, artifacts, 3)
    by_name = {Path(entry["path"]).name: entry for entry in artifacts}

    mixed = copy.deepcopy(document)
    mixed["sizes"]["nano"]["onnx"]["precision_artifacts"]["fp16"] = {
        "filename": "fake-det-medium_b3_fp16.onnx", "sha256": by_name["fake-det-medium_b3_fp16.onnx"]["sha256"]}
    with pytest.raises(SidecarError, match="another model size"):
        check_sidecar_artifacts(mixed, artifacts, 3)

    shared = copy.deepcopy(document)
    shared["sizes"]["medium"] = copy.deepcopy(shared["sizes"]["nano"])
    with pytest.raises(SidecarError, match=r"the model size of sizes\.nano"):
        check_sidecar_artifacts(shared, artifacts, 3)


def test_render_sidecar_quotes_the_schema_version_and_writes_no_aliases() -> None:
    import yaml

    shape = [3, 6]
    document = {"schema_version": SCHEMA_VERSION, "source": sidecar_source(), "a": shape, "b": shape}
    text = render_sidecar(document)
    assert text.startswith("---\n")
    assert 'schema_version: "2.0.0"' in text.splitlines()
    loaded = yaml.safe_load(text)
    assert loaded["schema_version"] == "2.0.0"
    assert isinstance(loaded["schema_version"], str)
    assert "&id" not in text and "*id" not in text
    assert list(loaded) == ["schema_version", "source", "a", "b"]


def test_write_family_sidecar_writes_lf_utf8_without_a_bom(tmp_path: Path) -> None:
    import yaml

    adapter, _artifacts = _family_with_b3(tmp_path)
    path, reason = write_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None
    assert path == adapter.family_dir(tmp_path) / "fake-det.yaml"
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in data
    assert b'\nschema_version: "2.0.0"\n' in data
    document = yaml.safe_load(data.decode("utf-8"))
    assert list(document)[:2] == ["schema_version", "source"]
    assert list(document).index("batching") == list(document).index("input") + 1
    assert sorted(document["sizes"]["nano"]["onnx"]["precision_artifacts"]) == ["fp16", "fp32"]
    text, reason = render_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None
    assert text.encode("utf-8") == data


def test_build_family_sidecar_without_the_verdict_writes_nothing_and_calls_no_writer(tmp_path: Path) -> None:
    adapter, _artifacts = _family_with_b3(tmp_path)
    adapter.sidecar = lambda _artifacts: pytest.fail("the writer must not run without the verdict")
    document, reason = build_family_sidecar(adapter, tmp_path, batch_conversion=False)
    assert document is None
    assert "converts" in reason
    path, reason = write_family_sidecar(adapter, tmp_path, batch_conversion=False)
    assert path is None
    assert "V-common.sizes_and_artifacts-12" in reason
    assert not (adapter.family_dir(tmp_path) / "fake-det.yaml").exists()


def test_build_family_sidecar_without_artifacts_returns_the_reason(tmp_path: Path) -> None:
    document, reason = build_family_sidecar(FakeAdapter(Settings()), tmp_path, batch_conversion=True)
    assert document is None
    assert reason == "no valid artifacts of batch 3"


def test_build_family_sidecar_refuses_a_draft_writer(tmp_path: Path) -> None:
    adapter, _artifacts = _family_with_b3(tmp_path)
    adapter.capabilities["sidecar_writer"] = False
    adapter.sidecar = lambda _artifacts: pytest.fail("the pipeline called a draft writer")
    with pytest.raises(ValueError, match="draft sidecar writer"):
        build_family_sidecar(adapter, tmp_path, batch_conversion=True)


@pytest.mark.parametrize("key", PIPELINE_KEYS)
def test_build_family_sidecar_refuses_an_adapter_that_writes_a_pipeline_key(tmp_path: Path, key: str) -> None:
    adapter, _artifacts = _family_with_b3(tmp_path)
    original = adapter.sidecar
    adapter.sidecar = lambda artifacts: {key: "x", **original(artifacts)}
    with pytest.raises(SidecarError, match=f"must not write {key}"):
        build_family_sidecar(adapter, tmp_path, batch_conversion=True)


def test_build_family_sidecar_refuses_a_null_and_a_wrong_model_id(tmp_path: Path) -> None:
    adapter, _artifacts = _family_with_b3(tmp_path)
    original = adapter.sidecar
    adapter.sidecar = lambda artifacts: {**original(artifacts), "decode": {"selection": None}}
    with pytest.raises(SidecarError, match=r"sidecar\.decode\.selection is null"):
        build_family_sidecar(adapter, tmp_path, batch_conversion=True)
    adapter.sidecar = lambda artifacts: {**original(artifacts), "model_id": "other"}
    with pytest.raises(SidecarError, match="V-common.identity-1"):
        build_family_sidecar(adapter, tmp_path, batch_conversion=True)


def test_batch_conversion_verdict_reads_the_batch_check_output(tmp_path: Path, monkeypatch) -> None:
    import pipeline.sidecar as sidecar_module

    assert batch_conversion_verdict("m", handover_root=tmp_path)[0] == "missing"
    write_conversion_verdict(tmp_path, "m")
    verdict, detail = batch_conversion_verdict("m", handover_root=tmp_path)
    assert verdict == "converts"
    assert "static-batch-v1" in detail
    monkeypatch.setattr(sidecar_module, "HANDOVER_ROOT", tmp_path)
    assert batch_conversion_verdict("m")[0] == "converts"
    assert handover_dir("m") == tmp_path / "model-m@openmmlab-exporter"

    folder = write_conversion_verdict(tmp_path, "n", "to run", "missing-verification-batch")
    verdict, detail = batch_conversion_verdict("n")
    assert verdict == "to run"
    assert "missing-verification-batch" in detail
    assert str(tmp_path) not in detail  # no local path in the run summary
    monkeypatch.setattr(sidecar_module, "HANDOVER_ROOT", REPO / "plans" / "handover")
    assert batch_conversion_verdict("no-such-model") == (
        "missing", "no batch-conversion check output in "
                   "plans/handover/model-no-such-model@openmmlab-exporter/payload/batch")
    monkeypatch.setattr(sidecar_module, "HANDOVER_ROOT", tmp_path)
    write_conversion_verdict(tmp_path, "d", "does not convert")
    assert batch_conversion_verdict("d")[0] == "does not convert"

    (folder / "conversion.yaml").write_text('{"batching": {"batch_conversion": {"profile_id": "other"}}}',
                                            encoding="utf-8")
    assert batch_conversion_verdict("n")[0] == "unreadable"
    (folder / "conversion.yaml").unlink()
    (folder / "report.json").write_text('{"batch_conversion": "converts"}', encoding="utf-8")
    verdict, detail = batch_conversion_verdict("n")
    assert verdict == "unreadable"
    assert "conversion.yaml is missing" in detail


def test_sidecar_skip_reason_checks_sidecar_then_the_writer_then_the_verdict(tmp_path: Path, monkeypatch) -> None:
    import pipeline.sidecar as sidecar_module
    from pipeline.orchestrator import sidecar_skip_reason

    monkeypatch.setattr(sidecar_module, "HANDOVER_ROOT", tmp_path)
    assert "decision 0050" in sidecar_skip_reason(FakeAdapter(Settings(), sidecar=False, sidecar_writer=False))
    assert "sidecar_writer" in sidecar_skip_reason(FakeAdapter(Settings(), sidecar_writer=False))
    assert "'missing'" in sidecar_skip_reason(FakeAdapter(Settings()))
    write_conversion_verdict(tmp_path, "fake-det")
    assert sidecar_skip_reason(FakeAdapter(Settings())) is None


# --------------------------------------------------------------------------- decoders, image, interface


def test_unknown_decoder_key_raises() -> None:
    with pytest.raises(UnknownDecoderError):
        build_decoder({"key": "simcc", "params": {}}, provider="cpu")
    assert decoder_provider("tensorrt_rtx") == "cuda"
    assert decoder_provider("openvino_gpu") == "cpu"


def test_nms_decoder_runs_on_cpu() -> None:
    import numpy as np

    decode = build_decoder(
        {"key": "nms_boxes_scores", "params": {"selection": "nms", "boxes_output": "boxes", "scores_output": "scores",
                                               "nms": {"iou_threshold": 0.6, "score_threshold": 0.05}}},
        provider="cpu", output_ranks={"boxes": 3, "scores": 2}, confidence_threshold=0.0,
    )
    boxes = np.array([[[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]]], np.float32)
    scores = np.array([[0.9, 0.8, 0.04]], np.float32)
    ((out_boxes, out_scores, classes),) = decode({"boxes": boxes, "scores": scores}, [(0, 0, 32, 32, 32, 32)])
    assert out_scores.tolist() == pytest.approx([0.9])
    assert classes.tolist() == [0]


def test_image_weights_provider_raises_until_set() -> None:
    provider = ImageWeights()
    with pytest.raises(RuntimeError):
        provider()
    provider.set({"a.pth": "1" * 64})
    assert provider() == {"a.pth": "1" * 64}


def test_lookup_weights_index_is_read_only(monkeypatch) -> None:
    calls = []
    label = json.dumps({"a.pth": "1" * 64})

    def fake_docker(args, **_kwargs):
        calls.append(args[:2])
        if args[:2] == ["image", "inspect"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout=json.dumps({docker_runner.WEIGHTS_LABEL: label}), stderr="")

    monkeypatch.setattr(docker_runner, "_docker", fake_docker)
    assert docker_runner.lookup_weights_index("repo:df-abc") == {"a.pth": "1" * 64}
    assert calls == [["image", "inspect"], ["buildx", "imagetools"]]


def test_fake_adapter_satisfies_the_interface() -> None:
    assert check_adapter(FakeAdapter(Settings())) == []
    assert check_adapter(FakeAdapter(Settings(), sidecar=False)) == []
    assert check_adapter(FakeAdapter(Settings(), sidecar=False, sidecar_writer=False)) == []


def test_check_adapter_reports_a_sidecar_with_a_draft_writer() -> None:
    message = ("capabilities['sidecar'] is True but capabilities['sidecar_writer'] is False: "
               "the run does not call a draft sidecar writer")
    assert check_adapter(FakeAdapter(Settings(), sidecar=True, sidecar_writer=False)) == [message]
    assert check_adapter(FakeAdapter(Settings(), sidecar_writer=None)) == [message]  # both take their defaults
    assert check_adapter(FakeAdapter(Settings(), sidecar=False, sidecar_writer=None)) == []


def test_has_takes_the_default_of_a_capability_that_the_adapter_does_not_declare() -> None:
    from pipeline.orchestrator import has

    assert has(SimpleNamespace(capabilities={"accuracy": True, "performance": True}), "sidecar") is True
    assert has(SimpleNamespace(capabilities={"accuracy": True, "performance": True, "sidecar": False}),
               "sidecar") is False
    assert has(SimpleNamespace(), "accuracy") is False
    assert has(SimpleNamespace(), "sidecar") is True
    assert has(SimpleNamespace(), "sidecar_writer") is False
    with pytest.raises(KeyError):
        has(SimpleNamespace(capabilities={}), "unknown")


def test_check_adapter_reports_an_unknown_capability_and_a_value_that_is_not_a_bool() -> None:
    misspelled = FakeAdapter(Settings())
    misspelled.capabilities["sidcar"] = False
    assert check_adapter(misspelled) == ["capabilities['sidcar']: unknown capability"]
    not_bool = FakeAdapter(Settings())
    not_bool.capabilities["sidecar"] = "no"
    assert check_adapter(not_bool) == ["capabilities['sidecar']: the value is not a bool"]


# --------------------------------------------------------------------------- the real rtmdet_person adapter


def test_real_rtmdet_adapter_plans_through_the_pipeline_without_docker(tmp_path: Path) -> None:
    from pipeline.orchestrator import plan_run, resolve_checkpoints
    from rtmdet_person import RtmdetPersonAdapter

    provider = ImageWeights()
    adapter = RtmdetPersonAdapter(image_weights=provider)
    index = {identity.weights: f"{number}" * 64 for number, identity in enumerate(adapter.identities())}
    provider.set(index)
    nano = adapter.identities()[0]
    specs = [ArtifactSpec(adapter, nano, 3, "fp32"), ArtifactSpec(adapter, nano, 3, "fp16")]
    checkpoints = resolve_checkpoints(specs, index)
    assert checkpoints[("rtmdet-person", "nano")].sha256 == "0" * 64
    plan = plan_run(specs, exports_root=tmp_path / "e", build_root=tmp_path / "b", checkpoints=checkpoints,
                    accuracy=None, force=False, limit=None)
    assert plan.exports[specs[0].key] == "export" and plan.needs_container
    assert plan.export_keys[specs[0].key]["checkpoint_sha256"] == "0" * 64
    assert specs[0].stem == "rtmdet-person-nano_b3_fp32"
    assert adapter.subject_block(nano, 3, None)["subject_id"] == "rtmdet-person-nano_source"


def test_real_rtmdet_source_data_builds_valid_skellybench_blocks() -> None:
    from pipeline.accuracy import normalize_metrics
    from rtmdet_person import source_validation
    from skellybench import blocks
    from skellybench.schema import validate_environment

    metrics = normalize_metrics(source_validation.stats_to_metrics([0.4] * 12))
    assert set(metrics) == {"ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large",
                            "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large"}
    environment = source_validation.environment_block(
        {"python_version": "3.8.20", "platform": "Linux", "all_packages": {"mmdet": "3.3.0", "torch": "2.0.0"}},
        {"image": "domscott/openmmlab-exporter", "tag": "df-abc", "digest": None, "dockerfile_sha256": "a" * 64,
         "published": False},
    )
    validate_environment(blocks.build_external_environment(**environment))


# --------------------------------------------------------------------------- benchmark stages


class _StageLog:
    """A stage timer that records the stage of each event. It measures nothing."""

    def __init__(self) -> None:
        self.current: str | None = None
        self.events: list[tuple[str | None, str]] = []

    @contextmanager
    def stage(self, name: str):
        self.current = name
        try:
            yield
        finally:
            self.current = None

    def log(self, event: str) -> None:
        self.events.append((self.current, event))


class _LoggedBinding:
    def __init__(self, timer: _StageLog, outputs: list[np.ndarray]) -> None:
        self.timer, self.outputs = timer, outputs

    def bind_ortvalue_input(self, name, value):
        self.timer.log(f"bind_input:{name}:{value.device}")

    def bind_output(self, name, device):
        self.timer.log(f"bind_output:{name}:{device}")

    def copy_outputs_to_cpu(self):
        self.timer.log("copy_outputs_to_cpu")
        return list(self.outputs)


class _LoggedSession:
    def __init__(self, timer: _StageLog) -> None:
        self.timer = timer
        self.outputs = [np.ones((1, 2, 4), np.float32), np.zeros((1, 2), np.float32)]

    def get_outputs(self):
        return [SimpleNamespace(name="boxes"), SimpleNamespace(name="scores")]

    def io_binding(self):
        self.timer.log("io_binding")
        return _LoggedBinding(self.timer, self.outputs)

    def run_with_iobinding(self, _binding):
        self.timer.log("run_with_iobinding")

    def run(self, _names, feeds):
        self.timer.log(f"run:{sorted(feeds)}")
        return list(self.outputs)


def _logged_ort(timer: _StageLog) -> SimpleNamespace:
    def ortvalue_from_numpy(array, device, device_id):
        timer.log(f"upload:{device}:{device_id}:{array.shape}")
        return SimpleNamespace(device=device, array=array)

    return SimpleNamespace(OrtValue=SimpleNamespace(ortvalue_from_numpy=ortvalue_from_numpy))


def _logged_runner(mode: str, timer: _StageLog, decoded: list):
    from pipeline.benchmark import LetterboxedBatch, _runner

    bundle = SimpleNamespace(session=_LoggedSession(timer), input_name="input", binding_device="cuda")
    batch = LetterboxedBatch((np.zeros((4, 4, 3), np.uint8),), ("meta",))

    def normalize(canvas):
        timer.log("normalize")
        return np.zeros((3, 4, 4), np.float32)

    def decode(outputs, metas):
        timer.log(f"decode:{sorted(outputs)}")
        decoded.append((outputs, metas))

    return _runner(_logged_ort(timer), bundle, [batch], mode=mode, normalize=normalize, decode=decode,
                   timer=timer, device_id=0)


def test_device_mode_uploads_in_preprocess_and_copies_back_in_postprocess() -> None:
    timer, decoded = _StageLog(), []
    _logged_runner("device", timer, decoded)(0)
    assert timer.events == [
        ("preprocess", "normalize"),
        ("preprocess", "io_binding"),
        ("preprocess", "upload:cuda:0:(1, 3, 4, 4)"),
        ("preprocess", "bind_input:input:cuda"),
        ("preprocess", "bind_output:boxes:cuda"),
        ("preprocess", "bind_output:scores:cuda"),
        ("inference", "run_with_iobinding"),
        ("postprocess", "copy_outputs_to_cpu"),
        ("postprocess", "decode:['boxes', 'scores']"),
    ]
    assert decoded[0][1] == ("meta",)


def test_host_mode_runs_the_session_alone_in_inference() -> None:
    timer, decoded = _StageLog(), []
    _logged_runner("host", timer, decoded)(0)
    assert timer.events == [
        ("preprocess", "normalize"),
        ("inference", "run:['input']"),
        ("postprocess", "decode:['boxes', 'scores']"),
    ]


def test_unknown_benchmark_mode_raises() -> None:
    with pytest.raises(ValueError, match="unknown benchmark mode"):
        _logged_runner("gpu", _StageLog(), [])


def test_letterbox_time_is_measured_without_the_image_load() -> None:
    from pipeline.benchmark import letterbox_batches, letterbox_ms_per_image

    now = [0.0]
    loads = []

    def load_image(path):
        now[0] += 1.0  # The load is not in the letterbox time.
        loads.append(path)
        return np.zeros((8, 8, 3), np.uint8)

    def clock():
        now[0] += 0.001  # Each clock read adds 1 ms, so one letterbox call measures 1 ms.
        return now[0]

    onnx_input = {"height": 4, "width": 4, "resize": None}
    batches = letterbox_batches([Path(f"{i}.jpg") for i in range(5)], batch_size=2, onnx_input=onnx_input,
                                load_image=load_image, clock=clock)
    assert len(batches) == 2 and len(loads) == 4
    assert all(batch.letterbox_seconds == pytest.approx(0.002) for batch in batches)
    assert letterbox_ms_per_image(batches) == pytest.approx(1.0)
    assert letterbox_ms_per_image([]) == 0.0


def test_stage_timing_writes_every_stage_and_rejects_unknown_names() -> None:
    from pipeline.benchmark import stage_timing

    providers = {"preprocess": None, "inference": "CUDAExecutionProvider", "postprocess": "CPUExecutionProvider"}
    timing = stage_timing({"images_per_second": 10.0, "stages_ms_per_image": {"inference": 1.5}},
                          stage_providers=providers, excluded_ms_per_image={"letterbox": 0.3})
    assert timing["stages_ms_per_image"] == {"preprocess": None, "inference": 1.5, "postprocess": None}
    assert timing["stage_providers"] == providers
    assert timing["excluded_ms_per_image"] == {"letterbox": 0.3}
    assert "excluded_ms_per_image" not in stage_timing({}, stage_providers=providers)
    with pytest.raises(ValueError, match="decode"):
        stage_timing({"stages_ms_per_image": {"decode": 1.0}}, stage_providers=providers)


def test_protocol_records_the_stage_definitions() -> None:
    from pipeline.benchmark import STAGE_DEFINITIONS, end_to_end_protocol

    block = end_to_end_protocol().block(batch_size=3)
    assert block["excluded_stages"] == ["letterbox"]
    assert block["stage_definitions"] == STAGE_DEFINITIONS
    assert set(STAGE_DEFINITIONS) == {"device", "host"}
    assert "host-to-device copy" in STAGE_DEFINITIONS["device"]["preprocess"]
    assert "device-to-host copy" in STAGE_DEFINITIONS["device"]["postprocess"]


# --------------------------------------------------------------------------- dataset blocks


def test_dataset_block_joins_the_adapter_description_and_the_images() -> None:
    from pipeline.accuracy import dataset_block

    adapter = FakeAdapter(Settings())
    identity = adapter.identities()[0]
    images = {"annotation_sha256": "a" * 64, "image_list_sha256": "b" * 64, "images_available": 6,
              "images_used": 6, "selection": "all", "limit": None}
    accuracy = dataset_block(adapter, identity, images, annotations=True)
    assert accuracy == {"name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
                        "categories": [{"id": 1, "name": "person"}], **images}
    performance = dataset_block(adapter, identity, {**images, "annotation_sha256": None}, annotations=False)
    assert (performance["name"], performance["split"]) == ("coco-val2017", "val2017")
    assert performance["annotation_file"] is None and performance["categories"] is None
    assert performance["annotation_sha256"] is None


def test_dataset_block_needs_the_full_description() -> None:
    from pipeline.accuracy import dataset_block

    adapter = FakeAdapter(Settings())
    adapter.dataset = lambda identity: {"name": "coco-val2017"}
    with pytest.raises(ValueError, match="split"):
        dataset_block(adapter, adapter.identities()[0], {}, annotations=True)


def test_image_selection_blocks_hold_no_dataset_name(tmp_path: Path, monkeypatch) -> None:
    root = make_dataset(tmp_path, count=6)
    monkeypatch.setattr(cd, "EXPECTED_IMAGE_COUNT", 6)
    dataset = cd.ensure_validation_dataset(root)
    paths = cd.list_image_paths(dataset)
    images = cd.accuracy_images(paths, cd.build_ground_truth(dataset.annotation_file), batch_size=3, limit=None,
                                annotation_sha="a" * 64)
    _, performance = cd.performance_images(paths, count=6, batch_size=3)
    assert "name" not in images.dataset and "name" not in performance
    assert performance["annotation_sha256"] is None

