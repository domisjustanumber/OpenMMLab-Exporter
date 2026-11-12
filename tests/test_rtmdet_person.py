"""Hermetic tests for the rtmdet_person adapter.

No test runs Docker. The container workers are replaced with fakes that write the JSON and ONNX
files a real worker would write.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import yaml
from onnx import helper

from exporter import docker_runner
from onnx_convert import nms_cut
from onnx_runtime import preprocess as runtime_preprocess
from pipeline.family import check_adapter
from report_core.hashing import sha256_file
from rtmdet_person import ADAPTER, benchmark_contract, contract, export, model_report, source_validation
from rtmdet_person import preprocess as adapter_preprocess
from rtmdet_person.identity import BY_SIZE, IDENTITIES, MMDET_TEST_CFG, NMS
from tests._graphs import det_graph as _det_graph
from tests._graphs import make_detector_test_model

REPO = Path(__file__).resolve().parent.parent
NANO = BY_SIZE["nano"]
MEDIUM = BY_SIZE["medium"]
WEIGHTS = {
    NANO.weights: "a" * 64,
    MEDIUM.weights: "b" * 64,
}


@pytest.fixture
def adapter():
    from rtmdet_person import RtmdetPersonAdapter

    return RtmdetPersonAdapter(image_weights=lambda: WEIGHTS)


# --------------------------------------------------------------------------- interface and identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "rtmdet-person"
    assert ADAPTER.capabilities == {"accuracy": True, "performance": True, "sidecar": False}  # decision 0050
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_identities() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["nano", "medium"]
    for identity in IDENTITIES:
        assert identity.channel_order == "bgr"
        assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
        assert identity.model_id == f"rtmdet-person-{identity.size_key}"
    assert (NANO.input_height, NANO.input_width) == (320, 320)
    assert (MEDIUM.input_height, MEDIUM.input_width) == (640, 640)
    assert NANO.weights == "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth"
    assert MEDIUM.weights == "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth"
    # The init_cfg backbone checkpoints are not needed (decision 0032).
    assert MEDIUM.all_weights == (MEDIUM.weights,)
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == [0, 1]
    assert (NANO.published_ap, MEDIUM.published_ap) == (0.403, 0.625)


def test_anchor_counts() -> None:
    assert NANO.anchors == 2100
    assert MEDIUM.anchors == 8400


def test_nms_settings_match_the_configs() -> None:
    assert NMS == {"iou_threshold": 0.6, "score_threshold": 0.05, "post_nms_top_k": 100}
    for identity in IDENTITIES:
        text = identity.model_cfg_path.read_text(encoding="utf-8")
        assert f"nms_pre={MMDET_TEST_CFG['nms_pre']}" in text
        assert f"score_thr={MMDET_TEST_CFG['score_thr']}" in text
        assert f"iou_threshold={MMDET_TEST_CFG['nms']['iou_threshold']}" in text
        assert f"max_per_img={MMDET_TEST_CFG['max_per_img']}" in text


def test_layout_and_stems(tmp_path: Path) -> None:
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "object_detectors" / "rtmdet-person"
    assert ADAPTER.artifact_stem(NANO, 3, "fp32") == "rtmdet-person-nano_b3_fp32"
    assert ADAPTER.artifact_stem(MEDIUM, 1, "fp16") == "rtmdet-person-medium_b1_fp16"
    assert ADAPTER.sidecar_filename() == "rtmdet-person.yaml"


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url in sources


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(NANO, WEIGHTS)
    manifest = docker_runner.manifest_checkpoints()
    assert record["url"] == manifest[NANO.weights]
    assert record["filename"] == NANO.weights
    assert record["sha256"] == "a" * 64
    assert record["md5"] is None
    assert record["config_sidecar"]["url"] == NANO.config_url
    assert re.fullmatch(r"[0-9a-f]{64}", record["config_sidecar"]["sha256"])
    with pytest.raises(RuntimeError):
        adapter.checkpoint(NANO, {})


# --------------------------------------------------------------------------- export


def test_graph_version_matches_the_cut_module() -> None:
    assert export.GRAPH_VERSION == nms_cut.DETECTOR_GRAPH_VERSION


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(NANO, 3)
    assert base["checkpoint_sha256"] == "a" * 64
    assert base["batch"] == 3
    assert base["graph_version"] == nms_cut.DETECTOR_GRAPH_VERSION
    assert base["onnx_version"] == onnx.__version__
    assert base == adapter.export_key(NANO, 3)
    assert adapter.export_key(NANO, 2) != base
    assert adapter.export_key(MEDIUM, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "nmscut2")
    assert adapter.export_key(NANO, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "nmscut1")
    monkeypatch.setattr(onnx, "__version__", "0.0.1")
    assert adapter.export_key(NANO, 3) != base
    monkeypatch.undo()
    changed = lambda: {**WEIGHTS, NANO.weights: "c" * 64}  # noqa: E731
    from rtmdet_person import RtmdetPersonAdapter

    assert RtmdetPersonAdapter(image_weights=changed).export_key(NANO, 3) != base
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(NANO, 3) != base


def _fake_export_worker(tmp_path: Path, calls: list):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = dict(zip(args[::2], args[1::2]))
        make_detector_test_model(Path(options["--out"]), classes=1)
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    return fake


def test_export_raw_runs_the_worker_cuts_and_specializes(adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_export_worker(tmp_path, calls))
    result = adapter.export_raw(NANO, 3, tmp_path)

    assert result["path"] == tmp_path / "raw" / "rtmdet-person-nano_b3_fp32.onnx"
    script, args, _ = calls[0]
    options = dict(zip(args[::2], args[1::2]))
    assert script == "export_fp32.py"
    assert options["--weights"] == f"/data/pth/{NANO.weights}"
    assert (options["--img-h"], options["--img-w"]) == ("320", "320")

    model = onnx.load(str(result["path"]))
    assert [o.name for o in model.graph.output] == ["boxes", "scores"]
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 3
    assert not {"TopK", "NonMaxSuppression"} & {n.op_type for n in model.graph.node}

    dynamic, cut, batch = result["steps"]
    assert [s["step"] for s in result["steps"]] == ["mmdeploy_export", "nms_cut", "specialize_batch"]
    assert (dynamic["tool"], dynamic["version"]) == ("mmdeploy", "1.3.1")
    assert dynamic["settings"]["image"] == docker_runner.image_ref()
    assert dynamic["settings"]["checkpoint_sha256"] == "a" * 64
    assert dynamic["input_sha256"] == "a" * 64
    for key in ("model_cfg_sha256", "deploy_cfg_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", dynamic["settings"][key])
    assert cut["version"] == "nmscut1" and cut["settings"]["onnx_version"] == onnx.__version__
    assert batch["settings"] == {"batch_size": 3}
    # the steps link: each input is the output of the step before
    assert cut["input_sha256"] == dynamic["output_sha256"]
    assert batch["input_sha256"] == cut["output_sha256"]
    from report_core.hashing import sha256_file

    assert batch["output_sha256"] == sha256_file(result["path"])
    # the large intermediates are gone
    assert not list((tmp_path / "raw" / "work").rglob("*.onnx"))


def test_export_raw_needs_the_checkpoint_in_the_image(tmp_path: Path) -> None:
    from rtmdet_person import RtmdetPersonAdapter

    with pytest.raises(RuntimeError, match="does not hold"):
        RtmdetPersonAdapter(image_weights=lambda: {}).export_raw(NANO, 1, tmp_path)


# --------------------------------------------------------------------------- contract


def _artifact_graph(batch, identity=NANO, *, in_type=onnx.TensorProto.FLOAT, extra_nodes=(), outputs=None, in_batch=None):
    rows = identity.anchors
    out_names = outputs or ["boxes", "scores"]
    shapes = {"boxes": [batch, rows, 4], "scores": [batch, rows]}
    in_dims = [in_batch if in_batch is not None else batch, 3, identity.input_height, identity.input_width]
    infos = [helper.make_tensor_value_info(name, in_type, shapes.get(name, [batch, rows])) for name in out_names]
    nodes = []
    for name in out_names:
        nodes.append(
            helper.make_node(
                "ConstantOfShape", [f"{name}_shape"], [name],
                value=helper.make_tensor("v", in_type, [1], [0.0]),
            )
        )
    inits = [
        helper.make_tensor(f"{name}_shape", onnx.TensorProto.INT64, [len(shapes.get(name, [0, 0]))], shapes.get(name, [batch, rows]))
        for name in out_names
    ]
    graph = helper.make_graph(
        [*nodes, *extra_nodes], "artifact",
        [helper.make_tensor_value_info("input", in_type, in_dims)], infos, inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def test_contract_accepts_a_valid_artifact(adapter) -> None:
    for identity in IDENTITIES:
        assert adapter.validate_artifact(_artifact_graph(3, identity), identity, 3) == []
    assert adapter.output_names(NANO) == ["boxes", "scores"]


def test_contract_rejects_wrong_batch_size(adapter) -> None:
    problems = adapter.validate_artifact(_artifact_graph(2), NANO, 3)
    assert any("input" in p and "[2, 3, 320, 320]" in p for p in problems)


def test_contract_rejects_wrong_size(adapter) -> None:
    problems = adapter.validate_artifact(_artifact_graph(1, NANO), MEDIUM, 1)
    assert problems


def test_contract_rejects_dynamic_batch(adapter) -> None:
    model = _artifact_graph(1)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    problems = adapter.validate_artifact(model, NANO, 1)
    assert any("static" in p for p in problems)


def test_contract_rejects_other_outputs(adapter) -> None:
    problems = adapter.validate_artifact(_artifact_graph(1, outputs=["boxes", "class_logits"]), NANO, 1)
    assert any("outputs are" in p for p in problems)


def test_contract_rejects_non_float32_io(adapter) -> None:
    problems = adapter.validate_artifact(_artifact_graph(1, in_type=onnx.TensorProto.FLOAT16), NANO, 1)
    assert any("not FLOAT" in p for p in problems)


def test_contract_rejects_nms_nodes(adapter) -> None:
    extra = [helper.make_node("TopK", ["boxes", "k"], ["tv", "ti"])]
    model = _artifact_graph(1, extra_nodes=extra)
    model.graph.initializer.append(helper.make_tensor("k", onnx.TensorProto.INT64, [1], [1]))
    problems = adapter.validate_artifact(model, NANO, 1)
    assert any("TopK" in p for p in problems)


# --------------------------------------------------------------------------- preprocessing


@pytest.mark.parametrize("size", [(480, 640), (333, 517), (1080, 1920), (64, 48), (640, 480), (7, 900)])
@pytest.mark.parametrize("target", [320, 640])
def test_reference_preprocess_equals_runtime_preprocess(size, target: int) -> None:
    rng = np.random.default_rng(size[0] * 1000 + size[1])
    image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    tensor = adapter_preprocess.preprocess(image, target, target)
    batch, metas = runtime_preprocess.preprocess_batch(
        [image], (target, target),
        resize=model_report.onnx_input(NANO)["resize"], normalization="imagenet_bgr", color_format="bgr",
    )
    assert tensor.dtype == np.float32
    np.testing.assert_array_equal(tensor, batch[0])
    _, (left, top, new_w, new_h) = adapter_preprocess.letterbox(image, target, target)
    assert (left, top, new_w, new_h) == (metas[0].left, metas[0].top, metas[0].new_w, metas[0].new_h)


def test_letterbox_pads_bottom_right_with_114() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    canvas, (left, top, new_w, new_h) = adapter_preprocess.letterbox(image, 64, 64)
    assert (new_w, new_h) == (64, 32)
    assert (canvas[new_h:] == 114).all() and (canvas[:new_h] == 0).all()


# --------------------------------------------------------------------------- benchmark contract


def test_benchmark_contract_accepts_only_the_pinned_version() -> None:
    assert benchmark_contract.SUPPORTED_MMDET_VERSION == "3.3.0"
    assert benchmark_contract.DEVICE == "cuda:0"
    assert benchmark_contract.check_source_environment({"packages": {"mmdet": "3.3.0"}}) == "cuda:0"
    for packages in ({"mmdet": "3.2.0"}, {"mmdet": "3.4.0"}, {"mmdet": None}, {}):
        with pytest.raises(benchmark_contract.UnsupportedSourceLibraryError):
            benchmark_contract.check_source_environment({"packages": packages})
    with pytest.raises(benchmark_contract.UnsupportedSourceLibraryError):
        benchmark_contract.check_source_environment({})


# --------------------------------------------------------------------------- source validation

CONTAINER = {"image": "domscott/openmmlab-exporter", "tag": "df-abc", "digest": "sha256:1", "dockerfile_sha256": "e" * 64,
             "published": True, "weights": {"x": "y"}}


def _options(args: list) -> dict:
    """Parse worker arguments: ``--flag value`` pairs and bare ``--flag`` switches."""
    parsed: dict = {}
    index = 0
    while index < len(args):
        name = args[index]
        if index + 1 < len(args) and not str(args[index + 1]).startswith("--"):
            parsed[name] = args[index + 1]
            index += 2
        else:
            parsed[name] = True
            index += 1
    return parsed


def _fake_source_worker(calls: list, *, mmdet: str = "3.3.0"):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = _options(args)
        if script == "collect_env.py":
            Path(options["--out"]).write_text(json.dumps({
                "python_version": "3.8.10", "packages": {"mmdet": mmdet},
                "all_packages": {"mmdet": mmdet, "numpy": "1.24.4"}, "gpu_uuid": "GPU-1234", "cudnn_version": 8700,
            }), encoding="utf-8")
            return
        Path(options["--predictions-out"]).write_text(json.dumps({
            "image_ids": [7, 9],
            "detections": [
                {"image_id": 7, "bbox_xyxy": [10.0, 20.0, 40.0, 60.0], "score": 0.9, "label": 0},
                {"image_id": 9, "bbox_xyxy": [0.0, 0.0, 5.0, 5.5], "score": 0.3, "label": 0},
            ],
        }), encoding="utf-8")
        Path(options["--out"]).write_text(json.dumps({
            "ap": 0.40, "stats": [0.40, 0.6, 0.4, 0.2, 0.4, 0.6, 0.1, 0.3, 0.5, 0.3, 0.5, 0.7],
            "pycocotools_version": "2.0.7", "evaluated_image_count": 2, "timing": {"test_seconds": 1.5},
        }), encoding="utf-8")

    return fake


def test_run_source_validation_returns_plain_data(adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_source_worker(calls))
    monkeypatch.setattr(docker_runner, "image_record", lambda index=None: CONTAINER)
    result = adapter.run_source_validation(NANO, 3, [7, 9], tmp_path / "coco", tmp_path)

    env_call, eval_call = calls
    assert env_call[0] == "collect_env.py"
    assert "--all-packages" in env_call[1] and "--gpu-uuid" in env_call[1]
    assert eval_call[0] == "eval_pth.py"
    options = _options(eval_call[1])
    for flag in ("--image-ids", "--predictions-out", "--person-only"):
        assert flag in eval_call[1]
    assert options["--device"] == "cuda:0"
    assert options["--batch"] == "3"
    assert eval_call[2]["coco_cache"] == tmp_path / "coco"
    ids_file = tmp_path / "source" / "rtmdet-person-nano_b3" / "image_ids.json"
    assert json.loads(ids_file.read_text(encoding="utf-8")) == [7, 9]

    assert list(result["metrics"]) == list(source_validation.COCO_STAT_NAMES)
    assert result["metrics"]["AP"] == 0.40 and result["metrics"]["ARl"] == 0.7
    assert result["scorer"] == {"tool": "pycocotools", "version": "2.0.7"}
    assert result["decode"] == MMDET_TEST_CFG
    assert result["detections"][0] == {"image_id": 7, "category_id": 1, "bbox_xywh": (10.0, 20.0, 30.0, 40.0), "score": 0.9}
    assert result["detections"][1]["bbox_xywh"] == (0.0, 0.0, 5.0, 5.5)
    assert result["timing"]["test_seconds"] == 1.5 and "wall_seconds" in result["timing"]
    assert result["gpu_uuid"] == "GPU-1234"
    environment = result["environment"]
    # skellybench's environment schema needs a mapping with "version", not a bare string.
    assert environment["python"]["version"] == "3.8.10"
    assert environment["packages"] == {"mmdet": "3.3.0", "numpy": "1.24.4"}
    assert environment["collected_by"] == "exporter:docker"
    assert environment["container"] == {
        "image": "domscott/openmmlab-exporter", "tag": "df-abc", "digest": "sha256:1",
        "dockerfile_sha256": "e" * 64, "published": True,
    }
    assert environment["package_sources"]["mmdet"]["vcs"] == "git"
    json.dumps({k: v for k, v in result.items() if k != "detections"})  # plain data


def test_run_source_validation_fails_closed_on_another_mmdet(adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_source_worker(calls, mmdet="3.4.0"))
    monkeypatch.setattr(docker_runner, "image_record", lambda index=None: CONTAINER)
    with pytest.raises(benchmark_contract.UnsupportedSourceLibraryError):
        adapter.run_source_validation(NANO, 1, [7], tmp_path / "coco", tmp_path)
    assert [c[0] for c in calls] == ["collect_env.py"]  # the evaluation never ran


def test_source_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = {"annotation_sha256": "1" * 64, "image_list_sha256": "2" * 64, "gpu_uuid": "GPU-1"}
    base = adapter.source_key(NANO, 3, dataset)
    assert base == adapter.source_key(NANO, 3, dict(dataset))
    assert base["checkpoint_sha256"] == "a" * 64
    assert set(base["worker_sha256"]) == {"eval_pth.py", "_eval_common.py"}
    assert base["evaluation"] == model_report.evaluation()
    assert adapter.source_key(NANO, 1, dataset) != base
    assert adapter.source_key(MEDIUM, 3, dataset) != base
    assert adapter.source_key(NANO, 3, {**dataset, "gpu_uuid": "GPU-2"}) != base
    assert adapter.source_key(NANO, 3, {**dataset, "image_list_sha256": "3" * 64}) != base
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.source_key(NANO, 3, dataset) != base
    # the image digest does not matter, only the Dockerfile hash
    assert "digest" not in json.dumps(base)


# --------------------------------------------------------------------------- report data


def test_report_data(adapter) -> None:
    assert adapter.evaluation(NANO) == {
        "annotation": "instances_val2017.json", "category_ids": [1], "iou_type": "bbox", "max_dets": 100,
    }
    assert adapter.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert adapter.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}
    assert adapter.reference_ap(NANO) == 0.403 and adapter.reference_ap(MEDIUM) == 0.625
    assert adapter.category_map() == {0: 1}
    dataset = adapter.dataset(NANO)
    assert dataset == {"name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
                       "categories": [{"id": 1, "name": "person"}]}
    assert dataset["annotation_file"] == adapter.evaluation(NANO)["annotation"]
    assert [entry["id"] for entry in dataset["categories"]] == adapter.evaluation(NANO)["category_ids"]
    assert sorted(adapter.category_map().values()) == [1]
    onnx_input = adapter.onnx_input(MEDIUM)
    assert onnx_input["resize"] == {
        "method": "letterbox", "pad_position": "top_left", "rounding": "half_up", "pad_value": 114, "interpolation": "linear",
    }
    assert (onnx_input["normalization"], onnx_input["color_format"]) == ("imagenet_bgr", "bgr")
    assert (onnx_input["height"], onnx_input["width"]) == (640, 640)
    decode = adapter.onnx_decode(NANO)
    assert decode["key"] == "nms_boxes_scores"
    assert decode["params"]["nms"] == {**NMS, "class_agnostic": False}
    assert decode["params"]["selection"] == "nms"


def test_model_and_subject_blocks(adapter) -> None:
    model = adapter.model_block(NANO, 3, "fp16")
    assert model["variant"] == {"family": "rtmdet-person", "size": "nano", "size_rank": 0, "precision": "fp16", "batch_size": 3}
    assert [o["name"] for o in model["outputs"]] == ["boxes", "scores"]
    assert model["outputs"][0]["shape"] == [3, 2100, 4]
    source = adapter.model_block(MEDIUM, 3, None)
    assert source["variant"]["precision"] == "fp32" and source["variant"]["batch_size"] is None
    assert source["format"] == "pytorch_checkpoint" and source["outputs"] == []
    subject = adapter.subject_block(NANO, 3, "fp32")
    assert subject["subject_id"] == "rtmdet-person-nano_b3_fp32" and subject["batch_agnostic"] is False
    src_subject = adapter.subject_block(NANO, 3, None)
    assert src_subject["batch_agnostic"] is True and src_subject["subject_id"] == NANO.source_subject


def test_notes_have_only_measured_sentences(adapter) -> None:
    fp32 = adapter.notes(NANO, "fp32")
    assert set(fp32) == {"accuracy_notes", "performance_notes"}
    # fp32 vs the source: decode difference (0009) and scorer parity (measured 2026-10-21, 0029).
    assert "0.0002" in fp32["accuracy_notes"]
    assert "pycocotools" in fp32["accuracy_notes"] and "6 decimal places" in fp32["accuracy_notes"]
    assert "0.7" in fp32["performance_notes"] and "0.6 ms" in fp32["performance_notes"]
    # fp16 vs its fp32 parent: same decode and scorer, so the decode note does not apply.
    fp16 = adapter.notes(NANO, "fp16")
    assert "fp32 parent" in fp16["accuracy_notes"] and "0.0004" in fp16["accuracy_notes"]
    assert "mmdet decode" not in fp16["accuracy_notes"]
    for text in (*fp32.values(), *fp16.values()):
        assert "<" not in text  # no placeholder left from the plan draft


# --------------------------------------------------------------------------- sidecar


def _artifacts(root: Path, plan=None) -> list[dict]:
    plan = plan or [("nano", 1, "fp32"), ("nano", 1, "fp16"), ("nano", 3, "fp32"), ("nano", 3, "fp16"),
                    ("medium", 1, "fp32"), ("medium", 1, "fp16")]
    entries = []
    for size, batch, precision in plan:
        identity = BY_SIZE[size]
        path = ADAPTER.family_dir(root) / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        _det_graph(path, batch=batch, h=identity.input_height, w=identity.input_width, classes=1)
        entries.append({"identity": identity, "batch": batch, "precision": precision, "path": path, "sha256": sha256_file(path)})
    return entries


def test_sidecar_schema(adapter, tmp_path: Path) -> None:
    payload = adapter.sidecar(_artifacts(tmp_path))
    assert list(payload) == ["schema_version", "model_id", "display_name", "role", "input",
                             "batching", "outputs", "decode", "sizes"]
    assert payload["model_id"] == "rtmdet-person" and payload["display_name"] == "RTMDet Person"
    assert payload["role"] == ["object_detector"]
    assert payload["batching"] == {"batch_axis": 0}

    inp = payload["input"]
    assert inp["name"] == "input" and inp["layout"] == "NCHW" and inp["color_format"] == "bgr"
    assert inp["dtype"] == {"fp16": "float32", "fp32": "float32"}
    assert "shape" not in inp  # the shape is per size only
    # mmdet's test letterbox, not the stretch that mmdeploy's pipeline.json describes
    assert inp["resize"] == {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
                             "pad_value": 114, "interpolation": "linear"}

    assert payload["outputs"] == [
        {"name": "boxes", "dtype": {"fp16": "float32", "fp32": "float32"},
         "shape": [-1, -1, 4], "rank": 3, "semantic": "boxes"},
        {"name": "scores", "dtype": {"fp16": "float32", "fp32": "float32"},
         "shape": [-1, -1], "rank": 2, "semantic": "scores"},
    ]

    decode = payload["decode"]
    assert decode["selection"] == "nms"
    assert decode["boxes_output"] == "boxes" and decode["scores_output"] == "scores"
    assert "class_logits_output" not in decode
    assert decode["box_format"] == "xyxy" and decode["box_space"] == "pixel"
    # The host decoder reads this block, so it has the names of skellytracker ADR-88WQ. The model has
    # one class (index 0) and no class fields.
    assert not {"class_id_base", "person_class_id", "is_person_only"} & set(decode)
    assert decode["clamp_boxes"] is True
    assert decode["min_score"] == 0.7
    assert decode["nms"] == {"iou_threshold": 0.6, "score_threshold": 0.05,
                             "class_agnostic": False, "post_nms_top_k": 100}

    sizes = payload["sizes"]
    assert set(sizes) == {"nano", "medium"}
    assert sizes["medium"]["input"]["shape"] == [-1, 3, 640, 640]
    assert sizes["medium"]["input"]["resize"]["target_size"] == [640, 640]
    assert sizes["nano"]["input"]["resize"]["target_size"] == [320, 320]
    batches = sizes["nano"]["onnx"]["batch_artifacts"]
    assert set(batches) == {"1", "3"}  # string batch keys
    assert batches["3"]["output_shapes"] == [[3, 2100, 4], [3, 2100]]
    artifact = batches["1"]["precision_artifacts"]["fp32"]
    assert artifact == {"filename": "rtmdet-person-nano_b1_fp32.onnx",
                        "sha256": sha256_file(ADAPTER.family_dir(tmp_path) / artifact["filename"])}
    dump = yaml.safe_dump(payload, explicit_start=True, sort_keys=False, width=120)
    assert dump.startswith("---")


def test_sidecar_single_batch_has_no_output_shapes(adapter, tmp_path: Path) -> None:
    entries = [e for e in _artifacts(tmp_path) if e["batch"] == 1]
    actual = adapter.sidecar(entries)
    assert "output_shapes" not in actual["sizes"]["nano"]["onnx"]["batch_artifacts"]["1"]


def test_sidecar_rejects_empty_and_wrong_outputs(adapter, tmp_path: Path) -> None:
    from rtmdet_person.sidecar import SidecarError

    with pytest.raises(SidecarError):
        adapter.sidecar([])
    path = tmp_path / "bad.onnx"
    _det_graph(path, batch=1, h=320, w=320, classes=80)  # boxes + class_logits
    with pytest.raises(SidecarError, match="NMS-free layout"):
        adapter.sidecar([{"identity": NANO, "batch": 1, "precision": "fp32", "path": path, "sha256": sha256_file(path)}])


@pytest.mark.parametrize(
    ("graph_options", "error"),
    [
        ({"classes": 80}, "required NMS-free layout"),
        ({"classes": 1, "box_coordinates": 5}, "boxes must have shape"),
        ({"classes": 1, "score_rows": 2099}, "scores must match"),
    ],
)
def test_sidecar_rejects_inaccurate_output_contracts(adapter, tmp_path: Path, graph_options, error) -> None:
    from rtmdet_person.sidecar import SidecarError

    path = tmp_path / "bad.onnx"
    _det_graph(path, batch=1, h=NANO.input_height, w=NANO.input_width, **graph_options)
    with pytest.raises(SidecarError, match=error):
        adapter.sidecar([{"identity": NANO, "batch": 1, "precision": "fp32", "path": path, "sha256": sha256_file(path)}])
