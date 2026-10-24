"""Unit tests of the pipeline modules: devices, dataset, reuse, artifacts, sidecar, decoders, image."""

from __future__ import annotations

import json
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
from pipeline.sidecar import check_artifact_hashes, discover_artifacts, sidecar_source, with_source
from tests._pipeline_fakes import GPU_UUID, OTHER_UUID, FakeAdapter, Settings, make_dataset, write_graph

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


def test_sidecar_source_is_the_package_name_and_version() -> None:
    import importlib.metadata
    import re

    source = sidecar_source()
    assert source == {"name": "openmmlab-exporter", "version": importlib.metadata.version("openmmlab-exporter")}
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", source["name"])  # V-common.identity-6


def test_with_source_puts_source_after_the_schema_version() -> None:
    document = with_source({"schema_version": "vNEXT", "model_id": "m", "sizes": {}})
    assert list(document) == ["schema_version", "source", "model_id", "sizes"]
    assert document["source"] == sidecar_source()
    assert list(with_source({"model_id": "m"})) == ["source", "model_id"]
    with pytest.raises(ValueError, match="must not write source"):
        with_source({"schema_version": "vNEXT", "source": {"name": "x", "version": "1"}})


def _hash_document(**artifact) -> dict:
    group = {"precision_artifacts": {"fp32": artifact}}
    return {"sizes": {"nano": {"onnx": {"batch_artifacts": {"1": group}}}}}


def test_check_artifact_hashes_accepts_only_the_hash_of_the_found_file() -> None:
    artifacts = [{"path": Path("family") / "a.onnx", "sha256": "1" * 64}]
    check_artifact_hashes(_hash_document(filename="a.onnx", sha256="1" * 64), artifacts)
    check_artifact_hashes({"model_id": "m"}, artifacts)  # a document with no sizes lists no artifact
    for document in (_hash_document(filename="a.onnx"),  # no sha256
                     _hash_document(filename="a.onnx", sha256="0" * 64),  # the placeholder
                     _hash_document(filename="b.onnx", sha256="1" * 64)):  # a file that was not found
        with pytest.raises(ValueError, match="does not have the sha256 of its file"):
            check_artifact_hashes(document, artifacts)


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


def test_has_takes_the_default_of_a_capability_that_the_adapter_does_not_declare() -> None:
    from pipeline.orchestrator import has

    assert has(SimpleNamespace(capabilities={"accuracy": True, "performance": True}), "sidecar") is True
    assert has(SimpleNamespace(capabilities={"accuracy": True, "performance": True, "sidecar": False}),
               "sidecar") is False
    assert has(SimpleNamespace(), "accuracy") is False
    assert has(SimpleNamespace(), "sidecar") is True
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

