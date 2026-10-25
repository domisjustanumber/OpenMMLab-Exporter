"""Hermetic tests for the rtmw adapter.

No test runs Docker. The container worker is replaced with a fake that writes the ONNX and JSON
files a real worker would write.
"""

from __future__ import annotations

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
from rtmw import ADAPTER, RtmwAdapter, contract, export, keypoints, model_report
from rtmw.identity import BY_SIZE, IDENTITIES
from rtmw.sidecar import SidecarError

REPO = Path(__file__).resolve().parent.parent
M = BY_SIZE["m"]
X384 = BY_SIZE["x-384"]
WEIGHTS = {identity.weights: f"{index}" * 64 for index, identity in enumerate(IDENTITIES)}


@pytest.fixture
def adapter():
    return RtmwAdapter(image_weights=lambda: WEIGHTS)


def _wh_pair(text: str, key: str) -> tuple[int, int]:
    match = re.search(rf"{key}\s*=\s*[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]", text)
    assert match, key
    return int(match.group(1)), int(match.group(2))


# --------------------------------------------------------------------------- interface and identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "rtmw-wholebody133"
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False}  # decision 0050
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_identities() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["m", "l-256", "x-256", "l-384", "x-384"]
    for identity in IDENTITIES:
        assert identity.keypoint_count == 133
        assert identity.channel_order == "rgb"
        assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
        assert identity.model_id == f"rtmw-wholebody133-{identity.size_key}"
        assert identity.all_weights == (identity.weights,)  # no backbone checkpoints (0032)
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.model_id)
def test_input_size_matches_configs_width_height_order(identity) -> None:
    """Decision 0003: the configs write (w, h); the identity stores true H and W."""
    deploy_wh = _wh_pair(identity.deploy_cfg_path.read_text(encoding="utf-8"), "input_shape")
    codec_wh = _wh_pair(identity.model_cfg_path.read_text(encoding="utf-8"), "input_size")
    assert (identity.input_width, identity.input_height) == deploy_wh == codec_wh
    assert f"{identity.input_height}x{identity.input_width}" in identity.model_cfg
    assert (identity.input_height, identity.input_width) in {(256, 192), (384, 288)}


def test_layout_and_stems(tmp_path: Path) -> None:
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "keypoint_detectors" / "rtmw" / "wholebody133"
    assert ADAPTER.artifact_stem(M, 3, "fp32") == "rtmw-wholebody133-m_b3_fp32"
    assert ADAPTER.artifact_stem(X384, 1, "fp16") == "rtmw-wholebody133-x-384_b1_fp16"
    assert ADAPTER.sidecar_filename() == "rtmw-wholebody133.yaml"


def test_model_id_is_family_keypoints(tmp_path: Path) -> None:
    """Decision 0039: ``{family}-{keypoints}``, with family and keypoints from the two folders.

    RTMW has one model line upstream, so the id has no training token.
    """
    family, keypoints = ADAPTER.family_dir(tmp_path).parts[-2:]
    assert (family, keypoints) == ("rtmw", "wholebody133")
    assert re.fullmatch(r"[a-z]+[0-9]+", keypoints)  # a set name, then its point count
    assert int(re.search(r"[0-9]+$", keypoints).group()) == 133
    assert ADAPTER.family == f"{family}-{keypoints}"
    assert ADAPTER.sidecar_filename() == f"{ADAPTER.family}.yaml"


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url in sources


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(M, WEIGHTS)
    assert record["url"] == docker_runner.manifest_checkpoints()[M.weights]
    assert record["filename"] == M.weights
    assert record["sha256"] == WEIGHTS[M.weights]
    assert record["md5"] is None
    assert record["config_sidecar"]["url"] == M.config_url
    assert re.fullmatch(r"[0-9a-f]{64}", record["config_sidecar"]["sha256"])
    with pytest.raises(RuntimeError):
        adapter.checkpoint(M, {})
    for identity in IDENTITIES:
        assert identity.weights in docker_runner.manifest_checkpoints()


# --------------------------------------------------------------------------- keypoints


def test_keypoints_are_the_coco133_wholebody_set() -> None:
    assert len(keypoints.WHOLEBODY133_TRACKED_POINTS) == keypoints.KEYPOINT_COUNT == 133
    assert keypoints.WHOLEBODY133_TRACKED_POINTS[0] == "nose"
    assert all(0 <= a < 133 and 0 <= b < 133 for a, b in keypoints.WHOLEBODY133_EDGES)
    groups = keypoints.overlay_groups()
    assert sorted(groups) == ["body", "left_hand", "right_hand"]
    assert sum(len(edges) for edges in groups.values()) == len(keypoints.WHOLEBODY133_EDGES)


# --------------------------------------------------------------------------- export


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(M, 3)
    assert base["checkpoint_sha256"] == WEIGHTS[M.weights]
    assert base["batch"] == 3
    assert base["graph_version"] == export.GRAPH_VERSION == "rtmw1"
    assert base["onnx_version"] == onnx.__version__
    assert base["input_size"] == [256, 192]
    assert base == adapter.export_key(M, 3)
    assert adapter.export_key(M, 2) != base
    assert adapter.export_key(X384, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "rtmw2")
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(onnx, "__version__", "0.0.1")
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    changed = {**WEIGHTS, M.weights: "f" * 64}
    assert RtmwAdapter(image_weights=lambda: changed).export_key(M, 3) != base
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(M, 3) != base


def _pose_graph(identity, batch, *, batch_dim=None, in_type=onnx.TensorProto.FLOAT, outputs=None, keypoints_axis=133):
    """A tiny pose graph with the shapes of a real export. ``batch_dim`` set gives a dynamic batch."""
    batch_value = batch_dim if batch_dim is not None else batch
    bins = {"simcc_x": identity.input_width * 2, "simcc_y": identity.input_height * 2}
    names = outputs or list(bins)
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["mean"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Reshape", ["mean", "shape3"], ["mean3"]),
    ]
    inits = [helper.make_tensor("shape3", onnx.TensorProto.INT64, [3], [0, 1, 1])]
    infos = []
    for name in names:
        size = bins.get(name, 8)
        inits.append(helper.make_tensor(f"{name}_dims", onnx.TensorProto.INT64, [3], [1, keypoints_axis, size]))
        nodes.append(helper.make_node("Expand", ["mean3", f"{name}_dims"], [name]))
        infos.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [batch_value, keypoints_axis, size]))
    graph = helper.make_graph(
        nodes, "pose",
        [helper.make_tensor_value_info("input", in_type, [batch_value, 3, identity.input_height, identity.input_width])],
        infos, inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def _fake_export_worker(calls: list, identity):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = dict(zip(args[::2], args[1::2]))
        onnx.save(_pose_graph(identity, 1, batch_dim="batch_size"), options["--out"])
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    return fake


@pytest.mark.parametrize("identity", [M, X384], ids=lambda i: i.model_id)
def test_export_raw_runs_the_worker_and_specializes(adapter, identity, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_export_worker(calls, identity))
    result = adapter.export_raw(identity, 3, tmp_path)

    assert result["path"] == tmp_path / "raw" / f"{identity.model_id}_b3_fp32.onnx"
    assert len(calls) == 1
    script, args, _ = calls[0]
    options = dict(zip(args[::2], args[1::2]))
    assert script == "export_fp32.py"
    assert options["--weights"] == f"/data/pth/{identity.weights}"
    assert (options["--img-h"], options["--img-w"]) == (str(identity.input_height), str(identity.input_width))

    model = onnx.load(str(result["path"]))
    assert adapter.validate_artifact(model, identity, 3) == []

    dynamic, batch = result["steps"]
    assert [s["step"] for s in result["steps"]] == ["mmdeploy_export", "specialize_batch"]
    assert (dynamic["tool"], dynamic["version"]) == ("mmdeploy", "1.3.1")
    assert dynamic["settings"]["image"] == docker_runner.image_ref()
    assert dynamic["settings"]["checkpoint_sha256"] == WEIGHTS[identity.weights]
    assert dynamic["input_sha256"] == WEIGHTS[identity.weights]
    for key in ("model_cfg_sha256", "deploy_cfg_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", dynamic["settings"][key])
    assert batch["settings"] == {"batch_size": 3}
    assert batch["input_sha256"] == dynamic["output_sha256"]
    assert batch["output_sha256"] == sha256_file(result["path"])
    assert not list((tmp_path / "raw" / "work").rglob("*.onnx"))


def test_export_raw_needs_the_checkpoint_in_the_image(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="does not hold"):
        RtmwAdapter(image_weights=lambda: {}).export_raw(M, 1, tmp_path)


def test_export_raw_fails_when_the_worker_writes_nothing(adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_runner, "run_worker", lambda script, args, **kwargs: None)
    with pytest.raises(RuntimeError, match="did not produce"):
        adapter.export_raw(M, 1, tmp_path)


# --------------------------------------------------------------------------- contract


def test_contract_accepts_a_valid_artifact(adapter) -> None:
    for identity in IDENTITIES:
        assert adapter.validate_artifact(_pose_graph(identity, 3), identity, 3) == []
    assert adapter.output_names(M) == ["simcc_x", "simcc_y"]


def test_contract_accepts_a_symbolic_keypoint_axis(adapter) -> None:
    """The real RTMW-M export declares simcc_x as [1, symbolic, 384] (decision 0019)."""
    model = _pose_graph(M, 1)
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_param = "keypoints"
    assert adapter.validate_artifact(model, M, 1) == []


def test_contract_rejects_a_symbolic_or_wrong_bin_axis(adapter) -> None:
    model = _pose_graph(M, 1)
    model.graph.output[0].type.tensor_type.shape.dim[2].dim_param = "bins"
    assert any("simcc_x" in p and "bins" in p for p in adapter.validate_artifact(model, M, 1))
    model = _pose_graph(M, 1)
    model.graph.output[1].type.tensor_type.shape.dim[2].dim_value = 384  # 2 * W, but simcc_y needs 2 * H
    assert any("simcc_y" in p and "512" in p for p in adapter.validate_artifact(model, M, 1))


def test_contract_rejects_wrong_batch_size(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(M, 2), M, 3)
    assert any("input" in p and "[2, 3, 256, 192]" in p for p in problems)
    assert any("batch 2" in p for p in problems)


def test_contract_rejects_wrong_size(adapter) -> None:
    assert adapter.validate_artifact(_pose_graph(M, 1), X384, 1)
    transposed = _pose_graph(M, 1)
    dims = transposed.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value, dims[3].dim_value = 192, 256
    assert any("expected [1, 3, 256, 192]" in p for p in adapter.validate_artifact(transposed, M, 1))


def test_contract_rejects_dynamic_batch(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(M, 1, batch_dim="batch"), M, 1)
    assert any("static" in p for p in problems)
    assert any("output" in p and "batch None" in p for p in problems)


def test_contract_rejects_other_outputs(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(M, 1, outputs=["simcc_x", "boxes"]), M, 1)
    assert any("outputs are" in p for p in problems)
    problems = adapter.validate_artifact(_pose_graph(M, 1, outputs=["simcc_y", "simcc_x"]), M, 1)
    assert any("outputs are" in p for p in problems)


def test_contract_rejects_wrong_keypoint_axis(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(M, 1, keypoints_axis=17), M, 1)
    assert any("keypoint axis 17" in p for p in problems)


def test_contract_rejects_non_float32_io(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(M, 1, in_type=onnx.TensorProto.FLOAT16), M, 1)
    assert any("not FLOAT" in p for p in problems)


# --------------------------------------------------------------------------- accuracy methods and reports


def test_accuracy_methods_follow_d6(adapter, tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="D6"):
        adapter.run_source_validation(M, 1, [1], tmp_path, tmp_path)
    with pytest.raises(NotImplementedError, match="D6"):
        adapter.source_key(M, 1, {})
    with pytest.raises(NotImplementedError, match="D6"):
        adapter.evaluation(M)
    with pytest.raises(NotImplementedError, match="D6"):
        adapter.dataset(M)
    with pytest.raises(NotImplementedError, match="D6"):
        adapter.category_map()
    assert adapter.reference_ap(M) is None
    assert adapter.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert adapter.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}
    onnx_input = adapter.onnx_input(X384)
    assert (onnx_input["height"], onnx_input["width"]) == (384, 288)
    assert onnx_input["normalization"] == "imagenet_rgb" and onnx_input["color_format"] == "rgb"
    assert onnx_input["resize"]["method"] == "affine_person_crop"
    assert adapter.onnx_decode(M) == {"key": "simcc", "params": {"method": "simcc"}}


def test_report_blocks(adapter) -> None:
    subject = adapter.subject_block(M, 3, "fp16")
    assert subject["subject_id"] == adapter.artifact_stem(M, 3, "fp16")
    assert subject["format"] == "onnx" and subject["batch_agnostic"] is False
    assert subject["input"] == {"width": 192, "height": 256}
    source = adapter.subject_block(M, None, None)
    assert source["subject_id"] == "rtmw-wholebody133-m_source" and source["batch_agnostic"] is True
    block = adapter.model_block(X384, 3, "fp32")
    assert block["variant"] == {"family": "rtmw-wholebody133", "size": "x-384", "size_rank": 4, "precision": "fp32", "batch_size": 3}
    assert [o["shape"] for o in block["outputs"]] == [[3, 133, 576], [3, 133, 768]]
    assert adapter.model_block(M, None, None)["outputs"] == []
    assert adapter.notes(M, "fp32") == {"accuracy_notes": None, "performance_notes": None}


# --------------------------------------------------------------------------- sidecar


def _artifacts(root: Path) -> list[dict]:
    plan = [("m", 1, "fp32"), ("m", 1, "fp16"), ("m", 3, "fp32"), ("m", 3, "fp16"),
            ("l-256", 1, "fp32"), ("x-384", 1, "fp32"), ("x-384", 1, "fp16")]
    entries = []
    for size, batch, precision in plan:
        identity = BY_SIZE[size]
        path = ADAPTER.family_dir(root) / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(_pose_graph(identity, batch), str(path))
        entries.append({"identity": identity, "batch": batch, "precision": precision, "path": path, "sha256": sha256_file(path)})
    return entries


def _dump(payload) -> str:
    return yaml.safe_dump(payload, explicit_start=True, sort_keys=False, width=120)


def test_sidecar_schema(adapter, tmp_path: Path) -> None:
    payload = adapter.sidecar(_artifacts(tmp_path))
    assert list(payload) == ["schema_version", "model_id", "display_name", "role", "input", "batching",
                             "outputs", "pose", "overlay", "sizes"]  # no top-level decode for pose
    assert payload["model_id"] == "rtmw-wholebody133" and payload["role"] == ["pose_estimator"]
    assert _dump(payload).startswith("---")
    assert sorted(payload["sizes"]) == ["l-256", "m", "x-384"]
    artifact = payload["sizes"]["m"]["onnx"]["batch_artifacts"]["3"]["precision_artifacts"]["fp16"]
    assert artifact == {"filename": "rtmw-wholebody133-m_b3_fp16.onnx",
                        "sha256": sha256_file(ADAPTER.family_dir(tmp_path) / artifact["filename"])}

    # SimCC outputs use the spec semantics and omit the (size-dependent) shape.
    assert [o["semantic"] for o in payload["outputs"]] == ["simcc_x", "simcc_y"]
    assert all(o["keypoint_axis"] == 1 and o["keypoint_count"] == 133 for o in payload["outputs"])
    assert "shape" not in payload["outputs"][0]

    inp = payload["input"]
    assert "shape" not in inp and inp["color_format"] == "rgb"
    assert inp["resize"]["method"] == "affine_person_crop"  # required for top-down
    assert inp["resize"]["crop_policy"]["expand_ratio"] == 1.25
    size_m = payload["sizes"]["m"]["input"]
    assert size_m["shape"] == [-1, 3, 256, 192] and size_m["resize"]["target_size"] == [256, 192]
    size_x = payload["sizes"]["x-384"]["input"]
    assert size_x["shape"] == [-1, 3, 384, 288] and size_x["resize"]["target_size"] == [384, 288]

    pose = payload["pose"]
    assert pose["estimator_type"] == "top_down_single_person"
    assert pose["requires_object_detector"] is True
    assert pose["decode"] == {"method": "simcc"}
    assert len(pose["tracked_points"]) == 133 and pose["tracked_points"][0] == "nose"
    connections = pose["connections"]
    assert len(connections) == 1 and connections[0]["name"] == "wholebody"
    assert sum(len(c["edges"]) for c in connections) == len(keypoints.WHOLEBODY133_EDGES)
    tracked = set(pose["tracked_points"])
    for edge in connections[0]["edges"]:  # name pairs that reference tracked points
        assert len(edge) == 2 and all(isinstance(e, str) and e in tracked for e in edge)
    overlay = payload["overlay"]
    assert overlay["skeleton"] == "wholebody"
    assert all(group.get("connections") for group in overlay["groups"].values())


def test_sidecar_single_batch_has_no_output_shapes(adapter, tmp_path: Path) -> None:
    entries = [e for e in _artifacts(tmp_path) if e["batch"] == 1]
    actual = adapter.sidecar(entries)
    assert "output_shapes" not in actual["sizes"]["m"]["onnx"]["batch_artifacts"]["1"]


def test_sidecar_is_independent_of_the_entry_order(adapter, tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    assert adapter.sidecar(entries) == adapter.sidecar(list(reversed(entries)))


def test_sidecar_rejects_empty_and_wrong_outputs(adapter, tmp_path: Path) -> None:
    with pytest.raises(SidecarError):
        adapter.sidecar([])
    path = tmp_path / "bad.onnx"
    onnx.save(_pose_graph(M, 1, outputs=["simcc_x", "boxes"]), str(path))
    with pytest.raises(SidecarError, match="SimCC layout"):
        adapter.sidecar([{"identity": M, "batch": 1, "precision": "fp32", "path": path, "sha256": sha256_file(path)}])


# (config, checkpoint) pairs from mmpose v1.3.2 configs/wholebody_2d_keypoint/rtmpose/cocktail14/
# rtmw_cocktail14.yml (Name -> Weights). A checkpoint loaded into another config's architecture keeps
# part of the model randomly initialised: the export then differs on every run (decision 0032).
UPSTREAM_PAIRS = {
    "rtmw-m_8xb1024-270e_cocktail14-256x192.py": "rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-l_8xb1024-270e_cocktail14-256x192.py": "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-x_8xb704-270e_cocktail14-256x192.py": "rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
    "rtmw-l_8xb320-270e_cocktail14-384x288.py": "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
    "rtmw-x_8xb320-270e_cocktail14-384x288.py": "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
}


def test_each_checkpoint_uses_its_upstream_config() -> None:
    from rtmw.identity import IDENTITIES

    assert {i.model_cfg: i.weights for i in IDENTITIES} == UPSTREAM_PAIRS
    for identity in IDENTITIES:
        assert identity.model_cfg_path.is_file(), identity.model_cfg
