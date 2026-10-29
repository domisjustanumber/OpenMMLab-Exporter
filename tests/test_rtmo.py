"""Hermetic tests for the rtmo adapter.

No test runs Docker. The container worker is replaced with a fake that writes the files a real
worker would write.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import onnx
import pytest
import yaml
from onnx import helper

from exporter import docker_runner
from pipeline.family import check_adapter
from report_core.hashing import sha256_file
from rtmo import ADAPTER, RtmoAdapter, contract, export, model_report
from rtmo import preprocess as adapter_preprocess
from rtmo.identity import BY_SIZE, IDENTITIES
from rtmo.keypoints import COCO17_EDGES, COCO17_TRACKED_POINTS
from tests._graphs import bottom_up_pose_graph as _bottom_up_pose_graph
from tests._graphs import make_masked_score_test_model

REPO = Path(__file__).resolve().parent.parent
UPSTREAM_YAML = REPO / "notes" / "decisions" / "rtmo-coco17-body7.yaml"
T = BY_SIZE["t"]
M = BY_SIZE["m"]
WEIGHTS = {identity.weights: f"{index}" * 64 for index, identity in enumerate(IDENTITIES)}


@pytest.fixture
def adapter():
    return RtmoAdapter(image_weights=lambda: WEIGHTS)


def _config_text(identity) -> str:
    return identity.model_cfg_path.read_text(encoding="utf-8")


def _config_value(identity, name: str):
    """Return a top-level literal assignment of the config, such as ``input_size``."""
    tree = ast.parse(_config_text(identity))
    for node in tree.body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{identity.model_cfg} has no {name}")


# --------------------------------------------------------------------------- interface, identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "rtmo-coco17-body7"
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False}
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_rtmo_writes_no_sidecar_for_now() -> None:
    """Decision 0050: the pipeline writes no RTMO sidecar. The sidecar methods stay for a later round."""
    from pipeline.orchestrator import has

    assert ADAPTER.capabilities["sidecar"] is False
    assert has(ADAPTER, "sidecar") is False
    assert ADAPTER.sidecar_filename() == "rtmo-coco17-body7.yaml"


def test_identities_and_sizes() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["t", "s", "m", "l"]
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == [0, 1, 2, 3]
    assert [(i.input_height, i.input_width) for i in IDENTITIES] == [(416, 416)] + [(640, 640)] * 3
    assert (M.model_id, M.display_name) == ("rtmo-coco17-body7-m", "RTMO Body7 M")
    assert M.weights == "rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.pth"
    assert len({i.size_key for i in IDENTITIES}) == 4


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.size_key)
def test_identity_matches_its_config(identity) -> None:
    assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
    assert _config_value(identity, "input_size") == (identity.input_height, identity.input_width)
    text = _config_text(identity)
    assert len(re.findall(r"num_keypoints=(\d+)", text.split("model = dict")[1])) >= 1
    assert set(re.findall(r"num_keypoints=(\d+)", text.split("model = dict")[1])) == {str(identity.keypoint_count)}
    assert identity.keypoint_count == 17
    # PoseDataPreprocessor: mean 0, std 1, and no bgr_to_rgb (default False), so BGR and no scaling.
    assert "mean=[0, 0, 0]" in text and "std=[1, 1, 1]" in text
    assert "bgr_to_rgb" not in text
    assert identity.channel_order == "bgr"
    assert adapter_preprocess.NORMALIZATION == "none" and adapter_preprocess.COLOR_FORMAT == "bgr"
    assert "BottomupResize" in text and "pad_val=(114, 114, 114)" in text
    assert str(identity.input_width) in identity.deploy_cfg and str(identity.input_height) in identity.deploy_cfg
    assert identity.model_cfg.startswith(f"rtmo-{identity.size_key}_")


def test_model_configs_differ_from_upstream_only_in_the_base_line() -> None:
    for identity in IDENTITIES:
        lines = _config_text(identity).splitlines()
        assert lines[0] == "_base_ = ['mmpose::_base_/default_runtime.py']"


def test_deploy_configs_use_the_mmdeploy_rtmo_config() -> None:
    for identity in IDENTITIES:
        text = identity.deploy_cfg_path.read_text(encoding="utf-8")
        assert "pose-detection_rtmo_onnxruntime_dynamic.py" in text
        assert f"input_shape=({identity.input_height}, {identity.input_width})" in text


def test_published_ap_matches_the_model_zoo_metafile() -> None:
    expected = {"t": 0.574, "s": 0.686, "m": 0.726, "l": 0.748}
    assert {i.size_key: i.published_ap for i in IDENTITIES} == expected
    assert ADAPTER.reference_ap(M) is None


def test_layout_and_stems(tmp_path: Path) -> None:
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "keypoint_detectors" / "rtmo" / "coco17"
    assert ADAPTER.artifact_stem(T, 3, "fp32") == "rtmo-coco17-body7-t_b3_fp32"
    assert ADAPTER.artifact_stem(M, 1, "fp16") == "rtmo-coco17-body7-m_b1_fp16"
    assert ADAPTER.sidecar_filename() == "rtmo-coco17-body7.yaml"


def test_model_id_is_family_keypoints_training(tmp_path: Path) -> None:
    """Decision 0039: ``{family}-{keypoints}-{training}``, with family and keypoints from the two folders.

    body7 is not the default COCO-17 model of RTMO (that is the COCO-only ``rtmo-coco17``), so the id
    has the training token.
    """
    family, keypoints = ADAPTER.family_dir(tmp_path).parts[-2:]
    assert (family, keypoints) == ("rtmo", "coco17")
    assert re.fullmatch(r"[a-z]+[0-9]+", keypoints)  # a set name, then its point count
    assert int(re.search(r"[0-9]+$", keypoints).group()) == len(COCO17_TRACKED_POINTS)
    assert ADAPTER.family == f"{family}-{keypoints}-body7"
    assert ADAPTER.sidecar_filename() == f"{ADAPTER.family}.yaml"
    assert all(i.model_id == f"{ADAPTER.family}-{i.size_key}" for i in IDENTITIES)


def test_keypoints_are_the_coco17_person_keypoints() -> None:
    assert len(COCO17_TRACKED_POINTS) == 17
    assert COCO17_TRACKED_POINTS[:3] == ("nose", "left_eye", "right_eye")
    assert all(a in COCO17_TRACKED_POINTS and b in COCO17_TRACKED_POINTS for a, b in COCO17_EDGES)


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url in sources
        assert identity.deploy_cfg in sources


# --------------------------------------------------------------------------- manifest


def test_manifest_entries_match_the_metafile_names() -> None:
    manifest = docker_runner.manifest_checkpoints()
    expected = {
        "t": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219.pth",
        "s": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.pth",
        "m": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.pth",
        "l": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.pth",
    }
    for identity in IDENTITIES:
        assert manifest[identity.weights] == expected[identity.size_key]
        assert manifest[identity.weights].endswith(identity.weights)
        assert docker_runner.embedded_hash_prefix(identity.weights) is not None
        # the filename starts with the config name (the metafile name) plus the hash prefix
        assert identity.weights.startswith(identity.model_cfg.removesuffix(".py"))


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(T, WEIGHTS)
    assert record["url"] == docker_runner.manifest_checkpoints()[T.weights]
    assert (record["filename"], record["md5"]) == (T.weights, None)
    assert record["sha256"] == WEIGHTS[T.weights]
    assert record["config_sidecar"]["url"] == T.config_url
    assert re.fullmatch(r"[0-9a-f]{64}", record["config_sidecar"]["sha256"])
    with pytest.raises(RuntimeError):
        adapter.checkpoint(T, {})


# --------------------------------------------------------------------------- export


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(T, 3)
    assert base["checkpoint_sha256"] == WEIGHTS[T.weights]
    assert base["batch"] == 3 and base["input_size"] == [416, 416]
    assert base["graph_version"] == export.GRAPH_VERSION == "rtmo2-mscore1"
    assert base["onnx_version"] == onnx.__version__
    assert base == adapter.export_key(T, 3)
    assert adapter.export_key(T, 2) != base
    assert adapter.export_key(M, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "rtmo3")
    assert adapter.export_key(T, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(onnx, "__version__", "0.0.1")
    assert adapter.export_key(T, 3) != base
    monkeypatch.undo()
    changed = {**WEIGHTS, T.weights: "f" * 64}
    assert RtmoAdapter(image_weights=lambda: changed).export_key(T, 3) != base
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(T, 3) != base


def _dynamic_rtmo_graph(path: Path, identity) -> Path:
    """A tiny graph with the NMS tail structure and the outputs of a real RTMO export (opset 11)."""
    return make_masked_score_test_model(
        path, height=identity.input_height, width=identity.input_width, stride=52, keypoint_count=17, opset=11
    )


def test_export_raw_runs_the_worker_adds_the_masked_score_and_specializes(adapter, tmp_path: Path, monkeypatch) -> None:
    calls: list = []

    def fake(script, args, **kwargs):
        calls.append((script, args))
        options = dict(zip(args[::2], args[1::2]))
        _dynamic_rtmo_graph(Path(options["--out"]), T)
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    monkeypatch.setattr(docker_runner, "run_worker", fake)
    result = adapter.export_raw(T, 3, tmp_path)

    assert result["path"] == tmp_path / "raw" / "rtmo-coco17-body7-t_b3_fp32.onnx"
    script, args = calls[0]
    options = dict(zip(args[::2], args[1::2]))
    assert script == "export_fp32.py"
    assert options["--weights"] == f"/data/pth/{T.weights}"
    assert (options["--img-h"], options["--img-w"]) == ("416", "416")
    assert options["--model-cfg"].endswith(T.model_cfg) and options["--deploy-cfg"].endswith(T.deploy_cfg)

    model = onnx.load(str(result["path"]))
    assert [o.name for o in model.graph.output] == ["dets", "keypoints"]
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 3
    assert adapter.validate_artifact(model, T, 3) == []

    dynamic, masked, batch = result["steps"]
    assert [s["step"] for s in result["steps"]] == ["mmdeploy_export", "masked_score", "specialize_batch"]
    assert (dynamic["tool"], dynamic["version"]) == ("mmdeploy", "1.3.1")
    assert dynamic["settings"]["checkpoint_sha256"] == WEIGHTS[T.weights]
    assert dynamic["input_sha256"] == WEIGHTS[T.weights]
    assert (masked["tool"], masked["version"]) == ("onnx_convert.masked_score", "mscore1")
    assert masked["settings"]["onnx_version"] == onnx.__version__
    assert masked["input_sha256"] == dynamic["output_sha256"]
    assert batch["settings"] == {"batch_size": 3}
    assert batch["input_sha256"] == masked["output_sha256"]
    assert batch["output_sha256"] == sha256_file(result["path"])
    assert not list((tmp_path / "raw" / "work").rglob("*.onnx"))


def test_export_raw_needs_the_checkpoint_in_the_image(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="does not hold"):
        RtmoAdapter(image_weights=lambda: {}).export_raw(T, 1, tmp_path)


def test_export_raw_checks_the_masked_score_version(adapter, tmp_path: Path, monkeypatch) -> None:
    from onnx_convert import masked_score

    monkeypatch.setattr(masked_score, "MASKED_SCORE_VERSION", "mscore2")
    with pytest.raises(RuntimeError, match="does not match onnx_convert.masked_score"):
        adapter.export_raw(T, 1, tmp_path)


# --------------------------------------------------------------------------- contract


def _artifact(batch, identity=T, *, dets=None, keypoints=None, in_type=onnx.TensorProto.FLOAT,
              outputs=("dets", "keypoints"), in_batch=None, in_size=None, masked=True):
    """A valid-by-the-checker graph; the shapes in the value infos are the ones under test.

    *masked* adds a ``Concat`` node with the name of the masked-score step (decision 0060).
    """
    dets = dets if dets is not None else [batch, "Q", 5]
    keypoints = keypoints if keypoints is not None else [batch, "Q", 17, 3]
    shapes = {"dets": dets, "keypoints": keypoints}
    infos, nodes, inits = [], [], []
    for name in outputs:
        shape = shapes.get(name, [batch, "Q"])
        infos.append(helper.make_tensor_value_info(name, in_type, shape))
        concrete = [d if isinstance(d, int) else 2 for d in shape]
        inits.append(helper.make_tensor(f"{name}_s", onnx.TensorProto.INT64, [len(concrete)], concrete))
        nodes.append(helper.make_node("ConstantOfShape", [f"{name}_s"], [name],
                                      value=helper.make_tensor("v", in_type, [1], [0.0])))
    if masked:
        inits.append(helper.make_tensor("m_s", onnx.TensorProto.INT64, [1], [1]))
        nodes.append(helper.make_node("Concat", ["m_s", "m_s"], ["m_c"], name=contract.MASKED_SCORE_NODE, axis=0))
    in_shape = [in_batch if in_batch is not None else batch, 3, *(in_size or (identity.input_height, identity.input_width))]
    graph = helper.make_graph(nodes, "a", [helper.make_tensor_value_info("input", in_type, in_shape)], infos, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def test_contract_accepts_valid_artifacts_with_dynamic_or_static_rows(adapter) -> None:
    for identity in IDENTITIES:
        assert adapter.validate_artifact(_artifact(3, identity), identity, 3) == []
    assert adapter.validate_artifact(_artifact(2, dets=[2, 7, 5], keypoints=[2, 7, 17, 3]), T, 2) == []
    # a graph straight from the exporter may leave the last dets axis and the keypoint axis unknown
    assert adapter.validate_artifact(_artifact(1, dets=[1, "Q", "F"], keypoints=[1, "Q", "K", 3]), T, 1) == []
    assert adapter.output_names(T) == ["dets", "keypoints"]


def test_contract_accepts_the_real_rtmo_m_graph_dims(adapter) -> None:
    """The exact boundary of the real RTMO-M b1 export (0020, sha256 0dbaad50…, checked 2026-10-21)."""
    m = next(identity for identity in IDENTITIES if identity.size_key == "m")
    model = _artifact(
        1, m,
        dets=[1, "Reshapedets_dim_1", "Reshapedets_dim_2"],
        keypoints=[1, "Concatkeypoints_dim_1", 17, 3],
    )
    assert adapter.validate_artifact(model, m, 1) == []


def test_contract_keeps_the_nms_node_legal(adapter) -> None:
    model = _artifact(1)
    model.graph.node.append(helper.make_node("Identity", ["dets"], ["dets_copy"]))
    # NonMaxSuppression is allowed in this family; only the outputs and shapes are checked
    assert adapter.validate_artifact(model, T, 1) == []


@pytest.mark.parametrize(
    ("kwargs", "batch", "fragment"),
    [
        ({"in_size": (640, 640)}, 1, "expected [1, 3, 416, 416]"),
        ({"in_batch": 2}, 1, "expected [1, 3, 416, 416]"),
        ({"in_type": onnx.TensorProto.FLOAT16}, 1, "not FLOAT"),
        ({"outputs": ("dets", "labels")}, 1, "outputs are"),
        ({"outputs": ("keypoints", "dets")}, 1, "outputs are"),
        ({"dets": ["batch", "Q", 5]}, 1, "batch axis"),
        ({"dets": [1, "Q", 6]}, 1, "axis 2 of 6"),
        ({"dets": [1, 5]}, 1, "rank 3"),
        ({"keypoints": [1, "Q", 16, 3]}, 1, "axis 2 of 16"),
        ({"keypoints": [1, "Q", 17, 2]}, 1, "axis 3 of 2"),
        ({"keypoints": [1, "Q", 17, "C"]}, 1, "axis 3"),
        ({"keypoints": [1, "Q", 3]}, 1, "rank 4"),
    ],
)
def test_contract_rejects_invalid_artifacts(adapter, kwargs, batch, fragment) -> None:
    problems = adapter.validate_artifact(_artifact(batch, **kwargs), T, batch)
    assert any(fragment in p for p in problems), problems


def test_contract_needs_the_masked_score_node(adapter) -> None:
    from onnx_convert import masked_score

    assert contract.MASKED_SCORE_NODE == masked_score.CONCAT_NODE
    problems = adapter.validate_artifact(_artifact(1, masked=False), T, 1)
    assert any("masked-score step is missing" in p for p in problems), problems


def test_contract_rejects_dynamic_input_batch(adapter) -> None:
    model = _artifact(1)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    assert any("static" in p for p in adapter.validate_artifact(model, T, 1))


def test_contract_rejects_the_wrong_batch_for_the_outputs(adapter) -> None:
    problems = adapter.validate_artifact(_artifact(3), T, 2)
    assert problems


# --------------------------------------------------------------------------- accuracy methods (D6)


def test_accuracy_methods_follow_d6(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="D6"):
        ADAPTER.run_source_validation(M, 3, [1], tmp_path, tmp_path)
    for call in (
        lambda: ADAPTER.source_key(M, 3, {}),
        lambda: ADAPTER.evaluation(M),
        lambda: ADAPTER.dataset(M),
        lambda: ADAPTER.onnx_decode(M),
    ):
        with pytest.raises(NotImplementedError, match="D6"):
            call()
    assert ADAPTER.reference_ap(M) is None
    assert ADAPTER.notes(M, "fp32") == {"accuracy_notes": None, "performance_notes": None}
    assert ADAPTER.category_map() == {0: 1}
    assert ADAPTER.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert ADAPTER.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}
    assert ADAPTER.onnx_input(T) == {
        "height": 416, "width": 416,
        "resize": {"method": "fit", "pad_value": 114, "interpolation": "linear"},
        "normalization": "none", "color_format": "bgr",
    }


def test_report_blocks() -> None:
    subject = ADAPTER.subject_block(T, 3, "fp16")
    assert subject["subject_id"] == "rtmo-coco17-body7-t_b3_fp16" == ADAPTER.artifact_stem(T, 3, "fp16")
    assert subject["format"] == "onnx" and subject["input"] == {"width": 416, "height": 416}
    source = ADAPTER.subject_block(T, None, None)
    assert source["subject_id"] == "rtmo-coco17-body7-t_source" and source["batch_agnostic"] is True
    block = ADAPTER.model_block(M, 3, "fp32")
    assert block["variant"] == {"family": "rtmo-coco17-body7", "size": "m", "size_rank": 2, "precision": "fp32", "batch_size": 3}
    assert [o["name"] for o in block["outputs"]] == ["dets", "keypoints"]
    assert block["outputs"][1]["shape"] == [3, None, 17, 3]
    assert block["decode"]["selection"] == "none"
    assert ADAPTER.model_block(M, None, None)["variant"]["batch_size"] is None


# --------------------------------------------------------------------------- sidecar


def _entries(tmp_path: Path, plan):
    """Plant artifacts in an exports tree. Return (exports_root, adapter entries)."""
    root = tmp_path / "exports"
    entries = []
    for batch, precision in plan:
        path = ADAPTER.family_dir(root) / f"{ADAPTER.artifact_stem(M, batch, precision)}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        _bottom_up_pose_graph(path, batch=batch)
        entries.append({"identity": M, "batch": batch, "precision": precision, "path": path, "sha256": "0" * 64})
    return root, entries


def test_sidecar_is_consistent_with_the_committed_example(tmp_path: Path) -> None:
    _, entries = _entries(tmp_path, [(1, "fp32")])
    built = ADAPTER.sidecar(entries)
    example = yaml.safe_load(UPSTREAM_YAML.read_text(encoding="utf-8"))
    assert built == example
    assert list(built) == list(example)


def test_sidecar_fields(tmp_path: Path) -> None:
    _, entries = _entries(tmp_path, [(1, "fp32"), (2, "fp16")])
    built = ADAPTER.sidecar(entries)
    assert built["role"] == ["object_detector", "pose_estimator"]
    assert built["input"]["normalization"] == "none" and built["input"]["color_format"] == "bgr"
    assert built["input"]["resize"] == {"method": "fit", "pad_value": 114, "interpolation": "linear"}
    assert built["decode"]["selection"] == "none"
    assert built["decode"]["confidence_threshold_default"] == 0.1
    assert "max_detections" not in built["decode"]
    assert built["sizes"]["m"]["input"]["shape"] == [-1, 3, 640, 640]
    assert built["sizes"]["m"]["onnx"]["batch_artifacts"]["2"]["output_shapes"] == [[2, -1, 5], [2, -1, 17, 3]]


def test_sidecar_declares_each_size(tmp_path: Path) -> None:
    root = tmp_path / "x"
    root.mkdir()
    entries = []
    for identity in (T, M):
        path = root / f"{identity.model_id}_b1_fp32.onnx"
        _bottom_up_pose_graph(path, batch=1)
        entries.append({"identity": identity, "batch": 1, "precision": "fp32", "path": path, "sha256": "0" * 64})
    built = ADAPTER.sidecar(entries)
    assert built["sizes"]["t"]["input"]["shape"] == [-1, 3, 416, 416]
    assert built["sizes"]["t"]["input"]["resize"]["target_size"] == [416, 416]
    assert built["sizes"]["m"]["input"]["resize"]["target_size"] == [640, 640]


def test_sidecar_rejects_wrong_outputs(tmp_path: Path) -> None:
    from rtmo.sidecar import SidecarError

    path = tmp_path / "bad.onnx"
    _bottom_up_pose_graph(path, include_keypoints=False)
    with pytest.raises(SidecarError, match="bottom-up layout"):
        ADAPTER.sidecar([{"identity": M, "batch": 1, "precision": "fp32", "path": path, "sha256": "0" * 64}])
    _bottom_up_pose_graph(path, keypoint_count=16)
    with pytest.raises(SidecarError, match="keypoints must have shape"):
        ADAPTER.sidecar([{"identity": M, "batch": 1, "precision": "fp32", "path": path, "sha256": "0" * 64}])
    with pytest.raises(SidecarError, match="no artifacts"):
        ADAPTER.sidecar([])


def test_model_report_decode_equals_the_sidecar_decode() -> None:
    from rtmo.sidecar import decode_params

    assert model_report.model_block(M, 1, "fp32")["decode"] == decode_params()
