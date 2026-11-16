"""Hermetic tests for the dwpose adapter (family ``dwpose-wholebody133-ubody``).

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

from dwpose import ADAPTER, DwposeAdapter, contract, export, keypoints
from dwpose.identity import BY_SIZE, IDENTITIES
from dwpose.sidecar import SidecarError
from exporter import docker_runner
from pipeline.family import check_adapter
from pipeline.orchestrator import has
from report_core.hashing import sha256_file
from rtmw import keypoints as rtmw_keypoints
from tests._graphs import simcc_pose_model

REPO = Path(__file__).resolve().parent.parent
T = BY_SIZE["t"]
M = BY_SIZE["m"]
L256 = BY_SIZE["l-256"]
L384 = BY_SIZE["l-384"]
WEIGHTS = {identity.weights: f"{index}" * 64 for index, identity in enumerate(IDENTITIES)}
RTMPOSEV1 = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"

# (config, checkpoint) pairs of the "Config" and "Download" columns of mmpose v1.3.2
# configs/wholebody_2d_keypoint/dwpose/README.md. A checkpoint loaded into another config's
# architecture keeps part of the model randomly initialised (decision 0032).
UPSTREAM_PAIRS = {
    "rtmpose-t_8xb64-270e_coco-ubody-wholebody-256x192.py": "rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728.pth",
    "rtmpose-s_8xb64-270e_coco-ubody-wholebody-256x192.py": "rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728.pth",
    "rtmpose-m_8xb64-270e_coco-ubody-wholebody-256x192.py": "rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth",
    "rtmpose-l_8xb64-270e_coco-ubody-wholebody-256x192.py": "rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728.pth",
    "rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py": "rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728.pth",
}

# SHA-256 of each upstream config file at mmpose v1.3.2 (raw.githubusercontent.com, read 2026-10-25).
UPSTREAM_SHA256 = {
    "rtmpose-t_8xb64-270e_coco-ubody-wholebody-256x192.py": "d523d8b877e37105323899af2e7066d8133c7d1f121c07121734732d44ac1154",
    "rtmpose-s_8xb64-270e_coco-ubody-wholebody-256x192.py": "834a4a21135c2a853544a5bacd173dd874406524108c0c5413fb762a139800d8",
    "rtmpose-m_8xb64-270e_coco-ubody-wholebody-256x192.py": "c9a005bc9c0d151c01b2841ab49bdf97ee1e44100f24c0a9cce55c3e044b8da0",
    "rtmpose-l_8xb64-270e_coco-ubody-wholebody-256x192.py": "5f603a60f14b5730be2ed35fcf3ac73e3f96efa2fa3608152112d531efd14956",
    "rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py": "976cf93d2d006154df916252ad058c0dda299766c3100aaf27eadceb4b3a33a2",
}
UPSTREAM_BASE_LINE = b"_base_ = ['../../../_base_/default_runtime.py']\n"
LOCAL_BASE_LINE = b"_base_ = ['mmpose::_base_/default_runtime.py']\n"


@pytest.fixture
def adapter():
    return DwposeAdapter(image_weights=lambda: WEIGHTS)


def _pose_graph(identity, batch, *, keypoints_axis=133, **kwargs):
    """A tiny SimCC graph with the shapes of a real export. ``batch_dim`` set gives a dynamic batch."""
    return simcc_pose_model(identity.input_height, identity.input_width, batch, keypoint_count=keypoints_axis, **kwargs)


def _config_text(identity) -> str:
    return identity.model_cfg_path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- interface and identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "dwpose-wholebody133-ubody"
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False}
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_writes_no_sidecar_while_the_spec_is_pending() -> None:
    """Decision 0050 item 7: a new family whose sidecar spec is pending sets ``sidecar`` to False explicitly."""
    assert "sidecar" in ADAPTER.capabilities  # the default of a missing key is True
    assert ADAPTER.capabilities["sidecar"] is False
    assert has(ADAPTER, "sidecar") is False
    assert ADAPTER.sidecar_filename() == "dwpose-wholebody133-ubody.yaml"


def test_identities() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["t", "s", "m", "l-256", "l-384"]
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == list(range(5))
    for identity in IDENTITIES:
        assert identity.keypoint_count == 133
        assert identity.channel_order == "rgb"
        assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
        assert identity.model_id == f"dwpose-wholebody133-ubody-{identity.size_key}"
        assert identity.all_weights == (identity.weights,)  # no backbone checkpoint in the manifest
    assert (M.display_name, L384.display_name) == ("DWPose WholeBody M", "DWPose WholeBody L 384x288")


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
    assert re.findall(r"out_channels=(\d+)", text) == [str(identity.keypoint_count)]
    assert [float(value) for value in re.findall(r"simcc_split_ratio=([0-9.]+)", text)] == [contract.SIMCC_SPLIT_RATIO]
    assert "bgr_to_rgb=True" in text
    assert "mean=[123.675, 116.28, 103.53]" in text and "std=[58.395, 57.12, 57.375]" in text
    # The test dataset reads the COCO-WholeBody names (the CocoWholeBodyDataset class default).
    assert re.search(r"val_dataloader = dict\(.*?type='CocoWholeBodyDataset'", text, re.DOTALL)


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
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "keypoint_detectors" / "dwpose" / "wholebody133"
    assert ADAPTER.artifact_stem(T, 3, "fp32") == "dwpose-wholebody133-ubody-t_b3_fp32"
    assert ADAPTER.artifact_stem(L384, 1, "fp16") == "dwpose-wholebody133-ubody-l-384_b1_fp16"


def test_model_id_is_family_keypoints_training(tmp_path: Path) -> None:
    """Decision 0039: ``{family}-{keypoints}-{training}``, with family and keypoints from the two folders.

    The COCO-WholeBody-only DWPose configs are the default model ``dwpose-wholebody133``, so the
    UBody students have the training token.
    """
    family, keypoint_set = ADAPTER.family_dir(tmp_path).parts[-2:]
    assert (family, keypoint_set) == ("dwpose", "wholebody133")
    assert re.fullmatch(r"[a-z]+[0-9]+", keypoint_set)  # a set name, then its point count
    assert int(re.search(r"[0-9]+$", keypoint_set).group()) == len(keypoints.WHOLEBODY133_TRACKED_POINTS)
    assert ADAPTER.family == f"{family}-{keypoint_set}-ubody"
    assert ADAPTER.sidecar_filename() == f"{ADAPTER.family}.yaml"
    assert all(identity.model_id == f"{ADAPTER.family}-{identity.size_key}" for identity in IDENTITIES)


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url == (
            "https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/"
            + identity.model_cfg
        )
        assert identity.config_url in sources
        assert identity.deploy_cfg in sources


# --------------------------------------------------------------------------- manifest


def test_manifest_entries_match_the_readme_urls() -> None:
    manifest = docker_runner.manifest_checkpoints()
    for identity in IDENTITIES:
        assert manifest[identity.weights] == RTMPOSEV1 + identity.weights
        # D30: the filename has a sha256 prefix, so a download is checked against it.
        assert docker_runner.embedded_hash_prefix(identity.weights) is not None


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(M, WEIGHTS)
    assert record["url"] == RTMPOSEV1 + M.weights
    assert (record["filename"], record["sha256"], record["md5"]) == (M.weights, WEIGHTS[M.weights], None)
    assert record["config_sidecar"] == {"url": M.config_url, "sha256": sha256_file(M.model_cfg_path)}
    with pytest.raises(RuntimeError):
        adapter.checkpoint(M, {})


# --------------------------------------------------------------------------- keypoints


def test_keypoints_are_the_rtmw_coco_wholebody_set() -> None:
    """The list is a copy of the RTMW list: both read mmpose ``coco_wholebody.py``. RTMW adds face edges (ADR-DQ8A)."""
    assert keypoints.WHOLEBODY133_TRACKED_POINTS == rtmw_keypoints.WHOLEBODY133_TRACKED_POINTS
    assert keypoints.WHOLEBODY133_EDGES == rtmw_keypoints.WHOLEBODY133_EDGES[:65]
    assert len(keypoints.WHOLEBODY133_TRACKED_POINTS) == keypoints.KEYPOINT_COUNT == 133
    assert keypoints.overlay_groups() == {k: v for k, v in rtmw_keypoints.overlay_groups().items() if k != "face"}


# --------------------------------------------------------------------------- export


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(L256, 3)
    assert (base["family"], base["model_id"]) == ("dwpose-wholebody133-ubody", "dwpose-wholebody133-ubody-l-256")
    assert base["checkpoint_sha256"] == WEIGHTS[L256.weights]
    assert base["model_cfg_sha256"] == sha256_file(L256.model_cfg_path)
    assert base["graph_version"] == export.GRAPH_VERSION == "dwpose1"
    assert base["onnx_version"] == onnx.__version__
    assert (base["input_size"], base["batch"]) == ([256, 192], 3)
    assert base == adapter.export_key(L256, 3)
    assert adapter.export_key(L256, 2) != base
    assert adapter.export_key(L384, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "dwpose2")
    assert adapter.export_key(L256, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(L256, 3) != base
    monkeypatch.undo()
    changed = {**WEIGHTS, L256.weights: "f" * 64}
    assert DwposeAdapter(image_weights=lambda: changed).export_key(L256, 3) != base


def _fake_export_worker(calls: list, identity):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = dict(zip(args[::2], args[1::2]))
        onnx.save(_pose_graph(identity, 1, batch_dim="batch_size"), options["--out"])
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    return fake


@pytest.mark.parametrize("identity", [T, L384], ids=lambda i: i.model_id)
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
        DwposeAdapter(image_weights=dict).export_raw(T, 1, tmp_path)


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
    problems = adapter.validate_artifact(_pose_graph(T, 1, keypoints_axis=26), T, 1)
    assert any("keypoint axis 26" in p and "expected 133" in p for p in problems)


def test_contract_rejects_wrong_size_batch_outputs_and_types(adapter) -> None:
    assert any("expected [1, 3, 384, 288]" in p for p in adapter.validate_artifact(_pose_graph(T, 1), L384, 1))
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
        with pytest.raises(NotImplementedError, match=r"dwpose-wholebody133-ubody is an export-only family \(D6\)"):
            call()
    assert adapter.reference_ap(T) is None
    assert adapter.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert adapter.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}
    onnx_input = adapter.onnx_input(L384)
    assert (onnx_input["height"], onnx_input["width"]) == (384, 288)
    assert onnx_input["normalization"] == "imagenet_rgb" and onnx_input["color_format"] == "rgb"
    assert onnx_input["resize"]["method"] == "affine_person_crop"
    assert onnx_input["resize"]["crop_policy"] == {"expand_ratio": 1.25, "maintain_aspect_ratio": True}
    assert adapter.onnx_decode(T) == {"key": "simcc", "params": {"method": "simcc"}}


def test_report_blocks(adapter) -> None:
    subject = adapter.subject_block(M, 3, "fp16")
    assert subject["subject_id"] == adapter.artifact_stem(M, 3, "fp16") == "dwpose-wholebody133-ubody-m_b3_fp16"
    assert subject["input"] == {"width": 192, "height": 256}
    assert adapter.subject_block(T, None, None)["subject_id"] == "dwpose-wholebody133-ubody-t_source"
    block = adapter.model_block(L384, 3, "fp32")
    assert block["variant"] == {"family": "dwpose-wholebody133-ubody", "size": "l-384", "size_rank": 4,
                                "precision": "fp32", "batch_size": 3}
    assert [output["shape"] for output in block["outputs"]] == [[3, 133, 576], [3, 133, 768]]
    assert block["decode"] == {"method": "simcc", "keypoint_count": 133, "outputs": ["simcc_x", "simcc_y"]}
    assert adapter.notes(T, "fp32") == {"accuracy_notes": None, "performance_notes": None}


# --------------------------------------------------------------------------- sidecar (built, not written: 0050)


def _artifacts(root: Path) -> list[dict]:
    plan = [("t", 1, "fp32"), ("t", 1, "fp16"), ("t", 3, "fp32"), ("t", 3, "fp16"), ("l-256", 1, "fp32"),
            ("l-384", 1, "fp32")]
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
    assert (payload["model_id"], payload["display_name"]) == ("dwpose-wholebody133-ubody", "DWPose WholeBody")
    assert payload["role"] == ["pose_estimator"]
    assert yaml.safe_dump(payload, explicit_start=True, sort_keys=False).startswith("---")
    assert sorted(payload["sizes"]) == ["l-256", "l-384", "t"]
    artifact = payload["sizes"]["t"]["onnx"]["batch_artifacts"]["3"]["precision_artifacts"]["fp16"]
    assert artifact == {"filename": "dwpose-wholebody133-ubody-t_b3_fp16.onnx",
                        "sha256": sha256_file(ADAPTER.family_dir(tmp_path) / artifact["filename"])}
    assert [output["semantic"] for output in payload["outputs"]] == ["simcc_x", "simcc_y"]
    assert all(o["keypoint_axis"] == 1 and o["keypoint_count"] == 133 for o in payload["outputs"])
    assert payload["input"]["resize"]["method"] == "affine_person_crop"
    assert payload["sizes"]["l-384"]["input"] == {"shape": [-1, 3, 384, 288], "resize": {"target_size": [384, 288]}}

    pose = payload["pose"]
    assert (pose["estimator_type"], pose["requires_object_detector"]) == ("top_down_single_person", True)
    assert pose["landmark_schema"] == "COCO_WholeBody"
    assert pose["tracked_points"] == list(rtmw_keypoints.WHOLEBODY133_TRACKED_POINTS)
    assert [connection["name"] for connection in pose["connections"]] == ["wholebody"]
    assert len(pose["connections"][0]["edges"]) == len(keypoints.WHOLEBODY133_EDGES) == 65
    assert pose["decode"] == {"method": "simcc"}
    overlay = payload["overlay"]
    assert overlay["skeleton"] == "wholebody"
    assert sorted(overlay["groups"]) == ["body", "left_hand", "right_hand"]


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
