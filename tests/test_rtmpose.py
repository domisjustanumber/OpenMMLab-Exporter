"""Hermetic tests for the rtmpose adapter (family ``rtmpose-halpe26``).

No test runs Docker. The container worker is replaced with a fake that writes the ONNX and JSON
files a real worker would write. The graphs are synthetic (``tests/_graphs.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import onnx
import pytest
import yaml

from exporter import docker_runner
from pipeline.family import check_adapter
from pipeline.orchestrator import has
from report_core.hashing import sha256_file
from rtmo.keypoints import COCO17_TRACKED_POINTS
from rtmpose import ADAPTER, RtmposeAdapter, contract, export, keypoints
from rtmpose.identity import BY_SIZE, IDENTITIES
from rtmpose.sidecar import SidecarError
from tests._graphs import simcc_pose_model

REPO = Path(__file__).resolve().parent.parent
T = BY_SIZE["t"]
M256 = BY_SIZE["m-256"]
M384 = BY_SIZE["m-384"]
X = BY_SIZE["x"]
WEIGHTS = {identity.weights: f"{index}" * 64 for index, identity in enumerate(IDENTITIES)}
RTMPOSEV1 = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"

# (config, checkpoint) pairs of mmpose v1.3.2 configs/body_2d_keypoint/rtmpose/body8/rtmpose_body8-halpe26.yml
# (Config -> Weights). A checkpoint loaded into another config's architecture keeps part of the model
# randomly initialised (decision 0032).
UPSTREAM_PAIRS = {
    "rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py": "rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth",
    "rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py": "rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth",
    "rtmpose-m_8xb512-700e_body8-halpe26-256x192.py": "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth",
    "rtmpose-l_8xb512-700e_body8-halpe26-256x192.py": "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth",
    "rtmpose-m_8xb512-700e_body8-halpe26-384x288.py": "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth",
    "rtmpose-l_8xb512-700e_body8-halpe26-384x288.py": "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth",
    "rtmpose-x_8xb256-700e_body8-halpe26-384x288.py": "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth",
}

# SHA-256 of each upstream config file at mmpose v1.3.2 (raw.githubusercontent.com, read 2026-10-25).
UPSTREAM_SHA256 = {
    "rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py": "9eb8fe771016cece3d3f6a24802a96d19ed4482c21955171cbeefbb1677bff92",
    "rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py": "e47ecc8989d07f778398c5f57092734c68de33b52628f41eeea67d91f783177a",
    "rtmpose-m_8xb512-700e_body8-halpe26-256x192.py": "606a725342f615c02806e259b584443259cb359e9daa59b09f04976da9c45630",
    "rtmpose-l_8xb512-700e_body8-halpe26-256x192.py": "32341202f2262e626fc40d985376eabce6cb073ecfe245042d2d6b9887b3167c",
    "rtmpose-m_8xb512-700e_body8-halpe26-384x288.py": "cc6b8535c426cb0478835124db9e890912192776b3c6e564680153392dd40e61",
    "rtmpose-l_8xb512-700e_body8-halpe26-384x288.py": "daa87b00b486e7a58e4bc30295a59e25c061f3db8a12c0b6919808ff9222c606",
    "rtmpose-x_8xb256-700e_body8-halpe26-384x288.py": "961e5704e4983f27173bc008c17f08e8c2c5907fdb104ea8669ad06c4c68b678",
}
UPSTREAM_BASE_LINE = b"_base_ = ['../../../_base_/default_runtime.py']\n"
LOCAL_BASE_LINE = b"_base_ = ['mmpose::_base_/default_runtime.py']\n"


@pytest.fixture
def adapter():
    return RtmposeAdapter(image_weights=lambda: WEIGHTS)


def _pose_graph(identity, batch, *, keypoints_axis=26, **kwargs):
    """A tiny SimCC graph with the shapes of a real export. ``batch_dim`` set gives a dynamic batch."""
    return simcc_pose_model(identity.input_height, identity.input_width, batch, keypoint_count=keypoints_axis, **kwargs)


def _config_text(identity) -> str:
    return identity.model_cfg_path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- interface and identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "rtmpose-halpe26"
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False}
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_writes_no_sidecar_while_the_spec_is_pending() -> None:
    """Decision 0050 item 7: a new family whose sidecar spec is pending sets ``sidecar`` to False explicitly."""
    assert "sidecar" in ADAPTER.capabilities  # the default of a missing key is True
    assert ADAPTER.capabilities["sidecar"] is False
    assert has(ADAPTER, "sidecar") is False
    assert ADAPTER.sidecar_filename() == "rtmpose-halpe26.yaml"


def test_identities() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["t", "s", "m-256", "l-256", "m-384", "l-384", "x"]
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == list(range(7))
    for identity in IDENTITIES:
        assert identity.keypoint_count == 26
        assert identity.channel_order == "rgb"
        assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
        assert identity.model_id == f"rtmpose-halpe26-{identity.size_key}"
        assert identity.all_weights == (identity.weights,)  # no backbone checkpoint in the manifest
    assert (M256.display_name, X.display_name) == ("RTMPose Halpe26 M 256x192", "RTMPose Halpe26 X")


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.model_id)
def test_identity_matches_its_config(identity) -> None:
    """Decision 0003: the configs write (w, h); the identity stores true H and W."""
    text = _config_text(identity)
    codec = re.search(r"input_size\s*=\s*\((\d+),\s*(\d+)\)", text)
    assert codec and (int(codec.group(1)), int(codec.group(2))) == (identity.input_width, identity.input_height)
    deploy = re.search(r"input_shape=\[(\d+),\s*(\d+)\]", identity.deploy_cfg_path.read_text(encoding="utf-8"))
    assert deploy and (int(deploy.group(1)), int(deploy.group(2))) == (identity.input_width, identity.input_height)
    assert f"{identity.input_height}x{identity.input_width}" in identity.model_cfg
    assert (identity.input_height, identity.input_width) in {(256, 192), (384, 288)}
    assert re.search(r"^num_keypoints = (\d+)$", text, re.MULTILINE).group(1) == str(identity.keypoint_count)
    assert "out_channels=num_keypoints" in text
    assert [float(value) for value in re.findall(r"simcc_split_ratio=([0-9.]+)", text)] == [contract.SIMCC_SPLIT_RATIO]
    assert "bgr_to_rgb=True" in text
    assert "mean=[123.675, 116.28, 103.53]" in text and "std=[58.395, 57.12, 57.375]" in text
    assert "metainfo=dict(from_file='configs/_base_/datasets/halpe26.py')" in text


def test_model_configs_differ_from_upstream_only_in_the_base_line() -> None:
    """Decision 0007: each copy is the upstream file, byte for byte, with only line 1 changed."""
    assert {identity.model_cfg for identity in IDENTITIES} == set(UPSTREAM_SHA256)
    for identity in IDENTITIES:
        first, rest = identity.model_cfg_path.read_bytes().split(b"\n", 1)
        assert first + b"\n" == LOCAL_BASE_LINE
        assert hashlib.sha256(UPSTREAM_BASE_LINE + rest).hexdigest() == UPSTREAM_SHA256[identity.model_cfg]


def test_each_checkpoint_uses_its_upstream_config() -> None:
    assert {identity.model_cfg: identity.weights for identity in IDENTITIES} == UPSTREAM_PAIRS


def test_layout_and_stems(tmp_path: Path) -> None:
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "keypoint_detectors" / "rtmpose" / "halpe26"
    assert ADAPTER.artifact_stem(T, 3, "fp32") == "rtmpose-halpe26-t_b3_fp32"
    assert ADAPTER.artifact_stem(M384, 1, "fp16") == "rtmpose-halpe26-m-384_b1_fp16"


def test_model_id_is_family_keypoints(tmp_path: Path) -> None:
    """Decision 0039: ``{family}-{keypoints}``, with family and keypoints from the two folders.

    Upstream has one RTMPose model with the Halpe26 output, so the id has no training token.
    """
    family, keypoint_set = ADAPTER.family_dir(tmp_path).parts[-2:]
    assert (family, keypoint_set) == ("rtmpose", "halpe26")
    assert re.fullmatch(r"[a-z]+[0-9]+", keypoint_set)  # a set name, then its point count
    assert int(re.search(r"[0-9]+$", keypoint_set).group()) == len(keypoints.HALPE26_TRACKED_POINTS)
    assert ADAPTER.family == f"{family}-{keypoint_set}"
    assert ADAPTER.sidecar_filename() == f"{ADAPTER.family}.yaml"
    assert all(identity.model_id == f"{ADAPTER.family}-{identity.size_key}" for identity in IDENTITIES)


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url == (
            "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/"
            + identity.model_cfg
        )
        assert identity.config_url in sources
        assert identity.deploy_cfg in sources


# --------------------------------------------------------------------------- manifest


def test_manifest_entries_match_the_metafile_urls() -> None:
    manifest = docker_runner.manifest_checkpoints()
    for identity in IDENTITIES:
        assert manifest[identity.weights] == RTMPOSEV1 + identity.weights
        # D30: the filename has a sha256 prefix, so a download is checked against it.
        assert docker_runner.embedded_hash_prefix(identity.weights) is not None


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(T, WEIGHTS)
    assert record["url"] == RTMPOSEV1 + T.weights
    assert (record["filename"], record["sha256"], record["md5"]) == (T.weights, WEIGHTS[T.weights], None)
    assert record["config_sidecar"] == {"url": T.config_url, "sha256": sha256_file(T.model_cfg_path)}
    with pytest.raises(RuntimeError):
        adapter.checkpoint(T, {})


# --------------------------------------------------------------------------- keypoints


def test_keypoints_are_the_halpe26_set() -> None:
    names = keypoints.HALPE26_TRACKED_POINTS
    assert len(names) == len(set(names)) == keypoints.KEYPOINT_COUNT == 26
    assert names[:17] == COCO17_TRACKED_POINTS  # the COCO body points in COCO order
    assert names[17:20] == ("head", "neck", "hip")
    assert names[20:] == ("left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
                          "left_heel", "right_heel")
    edges = keypoints.HALPE26_EDGES
    assert len(edges) == len({tuple(edge) for edge in edges}) == 27
    assert all(0 <= a < 26 and 0 <= b < 26 and a != b for a, b in edges)
    assert keypoints.edge_names(edges) == [list(link) for link in keypoints.HALPE26_LINKS]
    assert keypoints.HALPE26_LINKS[0] == ("left_ankle", "left_knee")  # link id 0 of halpe26.py
    assert keypoints.HALPE26_LINKS[-1] == ("right_ankle", "right_heel")  # link id 26
    assert {name for link in keypoints.HALPE26_LINKS for name in link} == set(names)
    assert keypoints.overlay_groups() == {"body": keypoints.edge_names(edges)}


# --------------------------------------------------------------------------- export


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(M256, 3)
    assert (base["family"], base["model_id"]) == ("rtmpose-halpe26", "rtmpose-halpe26-m-256")
    assert base["checkpoint_sha256"] == WEIGHTS[M256.weights]
    assert base["model_cfg_sha256"] == sha256_file(M256.model_cfg_path)
    assert base["graph_version"] == export.GRAPH_VERSION == "rtmpose1"
    assert base["onnx_version"] == onnx.__version__
    assert (base["input_size"], base["batch"]) == ([256, 192], 3)
    assert base == adapter.export_key(M256, 3)
    assert adapter.export_key(M256, 2) != base
    assert adapter.export_key(M384, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "rtmpose2")
    assert adapter.export_key(M256, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(M256, 3) != base
    monkeypatch.undo()
    changed = {**WEIGHTS, M256.weights: "f" * 64}
    assert RtmposeAdapter(image_weights=lambda: changed).export_key(M256, 3) != base


def _fake_export_worker(calls: list, identity):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = dict(zip(args[::2], args[1::2]))
        onnx.save(_pose_graph(identity, 1, batch_dim="batch_size"), options["--out"])
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    return fake


@pytest.mark.parametrize("identity", [T, X], ids=lambda i: i.model_id)
def test_export_raw_runs_the_worker_and_specializes(adapter, identity, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_export_worker(calls, identity))
    result = adapter.export_raw(identity, 3, tmp_path)

    assert result["path"] == tmp_path / "raw" / f"{identity.model_id}_b3_fp32.onnx"
    ((script, args, _),) = calls
    options = dict(zip(args[::2], args[1::2]))
    assert script == "export_fp32.py"
    assert options["--model-cfg"] == f"/repo/mmdeploy-convert/model_cfgs/{identity.model_cfg}"
    assert options["--deploy-cfg"] == f"/repo/mmdeploy-convert/deploy_cfgs/{identity.deploy_cfg}"
    assert options["--weights"] == f"/data/pth/{identity.weights}"
    assert (options["--img-h"], options["--img-w"]) == (str(identity.input_height), str(identity.input_width))
    assert adapter.validate_artifact(onnx.load(str(result["path"])), identity, 3) == []

    dynamic, batch = result["steps"]
    assert [step["step"] for step in result["steps"]] == ["mmdeploy_export", "specialize_batch"]
    assert (dynamic["tool"], dynamic["version"]) == ("mmdeploy", "1.3.1")
    assert dynamic["settings"]["checkpoint"] == identity.weights
    assert dynamic["input_sha256"] == WEIGHTS[identity.weights]
    assert batch["settings"] == {"batch_size": 3}
    assert batch["input_sha256"] == dynamic["output_sha256"]
    assert batch["output_sha256"] == sha256_file(result["path"])
    assert not list((tmp_path / "raw" / "work").rglob("*.onnx"))


def test_export_raw_needs_the_checkpoint_in_the_image(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="does not hold"):
        RtmposeAdapter(image_weights=dict).export_raw(T, 1, tmp_path)


# --------------------------------------------------------------------------- contract


def test_contract_accepts_a_valid_artifact(adapter) -> None:
    for identity in IDENTITIES:
        assert adapter.validate_artifact(_pose_graph(identity, 3), identity, 3) == []
    assert adapter.output_names(T) == ["simcc_x", "simcc_y"]


def test_contract_accepts_a_symbolic_keypoint_axis(adapter) -> None:
    model = _pose_graph(T, 1)
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_param = "keypoints"
    assert adapter.validate_artifact(model, T, 1) == []


def test_contract_rejects_another_keypoint_count(adapter) -> None:
    problems = adapter.validate_artifact(_pose_graph(T, 1, keypoints_axis=133), T, 1)
    assert any("keypoint axis 133" in p and "expected 26" in p for p in problems)


def test_contract_rejects_wrong_size_batch_outputs_and_types(adapter) -> None:
    assert any("expected [1, 3, 384, 288]" in p for p in adapter.validate_artifact(_pose_graph(T, 1), X, 1))
    assert any("batch 2" in p for p in adapter.validate_artifact(_pose_graph(T, 2), T, 3))
    assert any("static" in p for p in adapter.validate_artifact(_pose_graph(T, 1, batch_dim="batch"), T, 1))
    swapped = _pose_graph(T, 1, outputs=["simcc_y", "simcc_x"])
    assert any("outputs are" in p for p in adapter.validate_artifact(swapped, T, 1))
    half = _pose_graph(T, 1, in_type=onnx.TensorProto.FLOAT16)
    assert any("not FLOAT" in p for p in adapter.validate_artifact(half, T, 1))
    model = _pose_graph(T, 1)
    model.graph.output[1].type.tensor_type.shape.dim[2].dim_value = 384  # 2 * W, but simcc_y needs 2 * H
    assert any("simcc_y" in p and "512" in p for p in adapter.validate_artifact(model, T, 1))


# --------------------------------------------------------------------------- accuracy methods and reports


def test_accuracy_methods_follow_d6(adapter, tmp_path: Path) -> None:
    calls = (
        lambda: adapter.run_source_validation(T, 1, [1], tmp_path, tmp_path),
        lambda: adapter.source_key(T, 1, {}),
        lambda: adapter.evaluation(T),
        lambda: adapter.dataset(T),
        adapter.category_map,
    )
    for call in calls:
        with pytest.raises(NotImplementedError, match=r"rtmpose-halpe26 is an export-only family \(D6\)"):
            call()
    assert adapter.reference_ap(T) is None
    assert adapter.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert adapter.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}
    onnx_input = adapter.onnx_input(X)
    assert (onnx_input["height"], onnx_input["width"]) == (384, 288)
    assert onnx_input["normalization"] == "imagenet_rgb" and onnx_input["color_format"] == "rgb"
    assert onnx_input["resize"]["method"] == "affine_person_crop"
    assert onnx_input["resize"]["crop_policy"] == {"expand_ratio": 1.25, "maintain_aspect_ratio": True}
    assert adapter.onnx_decode(T) == {"key": "simcc", "params": {"method": "simcc"}}


def test_report_blocks(adapter) -> None:
    subject = adapter.subject_block(M256, 3, "fp16")
    assert subject["subject_id"] == adapter.artifact_stem(M256, 3, "fp16") == "rtmpose-halpe26-m-256_b3_fp16"
    assert subject["input"] == {"width": 192, "height": 256}
    assert adapter.subject_block(T, None, None)["subject_id"] == "rtmpose-halpe26-t_source"
    block = adapter.model_block(X, 3, "fp32")
    assert block["variant"] == {"family": "rtmpose-halpe26", "size": "x", "size_rank": 6, "precision": "fp32",
                                "batch_size": 3}
    assert [output["shape"] for output in block["outputs"]] == [[3, 26, 576], [3, 26, 768]]
    assert block["decode"] == {"method": "simcc", "keypoint_count": 26, "outputs": ["simcc_x", "simcc_y"]}
    assert adapter.notes(T, "fp32") == {"accuracy_notes": None, "performance_notes": None}


# --------------------------------------------------------------------------- sidecar (built, not written: 0050)


def _artifacts(root: Path) -> list[dict]:
    plan = [("t", 1, "fp32"), ("t", 1, "fp16"), ("t", 3, "fp32"), ("t", 3, "fp16"), ("m-256", 1, "fp32"),
            ("x", 1, "fp32")]
    entries = []
    for size, batch, precision in plan:
        identity = BY_SIZE[size]
        path = ADAPTER.family_dir(root) / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(_pose_graph(identity, batch), str(path))
        entries.append({"identity": identity, "batch": batch, "precision": precision, "path": path,
                        "sha256": sha256_file(path)})
    return entries


def test_sidecar_schema(adapter, tmp_path: Path) -> None:
    payload = adapter.sidecar(_artifacts(tmp_path))
    assert list(payload) == ["schema_version", "model_id", "display_name", "role", "input", "batching",
                             "outputs", "pose", "overlay", "sizes"]  # no top-level decode for pose
    assert (payload["model_id"], payload["display_name"]) == ("rtmpose-halpe26", "RTMPose Halpe26")
    assert payload["role"] == ["pose_estimator"]
    assert yaml.safe_dump(payload, explicit_start=True, sort_keys=False).startswith("---")
    assert sorted(payload["sizes"]) == ["m-256", "t", "x"]
    artifact = payload["sizes"]["t"]["onnx"]["batch_artifacts"]["3"]["precision_artifacts"]["fp16"]
    assert artifact == {"filename": "rtmpose-halpe26-t_b3_fp16.onnx",
                        "sha256": sha256_file(ADAPTER.family_dir(tmp_path) / artifact["filename"])}
    assert [output["semantic"] for output in payload["outputs"]] == ["simcc_x", "simcc_y"]
    assert all(o["keypoint_axis"] == 1 and o["keypoint_count"] == 26 for o in payload["outputs"])
    assert payload["input"]["resize"]["method"] == "affine_person_crop"
    assert payload["sizes"]["x"]["input"] == {"shape": [-1, 3, 384, 288], "resize": {"target_size": [384, 288]}}

    pose = payload["pose"]
    assert (pose["estimator_type"], pose["requires_object_detector"]) == ("top_down_single_person", True)
    assert pose["landmark_schema"] == "Halpe26"
    assert pose["tracked_points"] == list(keypoints.HALPE26_TRACKED_POINTS)
    assert pose["connections"] == [{"name": "halpe26", "edges": [list(link) for link in keypoints.HALPE26_LINKS]}]
    assert pose["decode"] == {"method": "simcc"}
    overlay = payload["overlay"]
    assert overlay["skeleton"] == "halpe26" and list(overlay["groups"]) == ["body"]
    assert overlay["groups"]["body"]["connections"] == pose["connections"][0]["edges"]


def test_sidecar_is_independent_of_the_entry_order(adapter, tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    assert adapter.sidecar(entries) == adapter.sidecar(list(reversed(entries)))


def test_sidecar_rejects_empty_and_wrong_outputs(adapter, tmp_path: Path) -> None:
    with pytest.raises(SidecarError):
        adapter.sidecar([])
    path = tmp_path / "bad.onnx"
    onnx.save(_pose_graph(T, 1, outputs=["simcc_x", "boxes"]), str(path))
    with pytest.raises(SidecarError, match="SimCC layout"):
        adapter.sidecar([{"identity": T, "batch": 1, "precision": "fp32", "path": path, "sha256": sha256_file(path)}])
