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

from exporter import docker_runner
from pipeline.family import check_adapter
from report_core.hashing import sha256_file
from pipeline import sidecar as pipeline_sidecar
from pipeline.sidecar import PUBLISHED_BATCH
from rtmw import ADAPTER, RtmwAdapter, contract, export, keypoints, model_report, preprocess
from rtmw import license as rtmw_license
from rtmw import score_map as rtmw_score_map
from rtmw import sidecar as rtmw_sidecar
from rtmw.identity import BY_SIZE, IDENTITIES
from rtmw.sidecar import SidecarError
from tests._graphs import simcc_pose_model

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
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False,
                                    "sidecar_writer": True}  # decision 0050; spec 2.0.0 writer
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


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.model_id)
def test_deploy_config_sets_opset_17(identity) -> None:
    """Decision 69KK: at opset 11 the CUDA EP puts the fp16 ``Clip`` nodes on the CPU EP."""
    assert identity.deploy_cfg.startswith("pose-detection_rtmw_onnxruntime_dynamic-")
    text = identity.deploy_cfg_path.read_text(encoding="utf-8")
    assert re.findall(r"opset_version\s*=\s*(\d+)", text) == ["17"]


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
    assert sorted(groups) == ["body", "face", "left_hand", "right_hand"]
    assert sum(len(edges) for edges in groups.values()) == len(keypoints.WHOLEBODY133_EDGES) == 130


def test_face_edges_are_the_ibug_68_polylines() -> None:
    face = [[a - keypoints.FACE_OFFSET, b - keypoints.FACE_OFFSET] for a, b in keypoints.FACE_EDGES]
    assert len(face) == len({tuple(sorted(edge)) for edge in face}) == 65
    assert keypoints.WHOLEBODY133_EDGES[65:] == keypoints.FACE_EDGES  # the 65 mmpose links stay first
    assert {i for edge in face for i in edge} == set(range(68))
    assert [0, 1] in face and [15, 16] in face and [16, 17] not in face  # the jaw is open
    for closing in ([35, 30], [41, 36], [47, 42], [59, 48], [67, 60]):  # dlib's closing lines
        assert closing in face
    assert keypoints.WHOLEBODY133_TRACKED_POINTS[keypoints.FACE_OFFSET] == "face-0"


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


def _pose_graph(identity, batch, *, keypoints_axis=133, **kwargs):
    """A tiny pose graph with the shapes of a real export. ``batch_dim`` set gives a dynamic batch."""
    return simcc_pose_model(identity.input_height, identity.input_width, batch, keypoint_count=keypoints_axis, **kwargs)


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
    assert onnx_input["resize"]["method"] == "affine_crop"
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


# --------------------------------------------------------------------------- sidecar (spec 2.0.0)

SIZE_ORDER = ["m", "l-256", "x-256", "l-384", "x-384"]


def _save_graph(root: Path, identity, batch: int, precision: str, *, symbolic_keypoints: bool = False, **kwargs) -> Path:
    path = ADAPTER.family_dir(root) / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    model = _pose_graph(identity, batch, **kwargs)
    if symbolic_keypoints:  # the real export (decision 0019)
        for output in model.graph.output:
            output.type.tensor_type.shape.dim[1].dim_param = "keypoints"
    onnx.save(model, str(path))
    return path


def _family(root: Path, *, sizes=SIZE_ORDER, batches=(1, 3), symbolic_keypoints: bool = False) -> list[dict]:
    """Write the b1 and b3 graphs of *sizes* and return the b3 entries that the pipeline finds."""
    for size in sizes:
        for batch in batches:
            for precision in ("fp32", "fp16"):
                _save_graph(root, BY_SIZE[size], batch, precision, symbolic_keypoints=symbolic_keypoints)
    return pipeline_sidecar.discover_artifacts(ADAPTER, ADAPTER.family_dir(root), batch=PUBLISHED_BATCH)


def _keys_everywhere(value, found=None) -> set[str]:
    found = set() if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(key)
            _keys_everywhere(item, found)
    elif isinstance(value, list):
        for item in value:
            _keys_everywhere(item, found)
    return found


def test_adapter_is_a_2_0_0_writer_with_no_run_sidecar() -> None:
    assert ADAPTER.capabilities["sidecar"] is False  # decision 0050: the run writes no sidecar
    assert ADAPTER.capabilities["sidecar_writer"] is True
    assert check_adapter(ADAPTER) == []
    assert not hasattr(rtmw_sidecar, "SCHEMA_VERSION")  # the pipeline writes schema_version


def test_sidecar_key_allow_list(adapter, tmp_path: Path) -> None:
    """Every level has exactly the keys that spec 2.0.0 defines for this model, in this order."""
    document = adapter.sidecar(_family(tmp_path))
    assert list(document) == ["model_id", "display_name", "role", "license", "input", "outputs", "keypoint", "sizes"]
    assert list(document["license"]) == ["model", "training_data"]
    assert list(document["license"]["model"]) == ["id", "url"]
    for entry in document["license"]["training_data"]:
        assert list(entry) == ["name", "url", "use", "license"]
        assert list(entry["license"]) in (["id", "url"], ["id", "unknown_reason"])
    inp = document["input"]
    assert list(inp) == ["name", "dtype", "color_format", "normalization", "resize"]
    assert list(inp["dtype"]) == ["fp32", "fp16"]
    assert list(inp["resize"]) == ["method", "interpolation", "crop_policy"]
    assert list(inp["resize"]["crop_policy"]) == ["expand_ratio", "maintain_aspect_ratio", "pad_value"]
    for output in document["outputs"]:
        assert list(output) == ["name", "dtype", "semantic", "keypoint_axis", "keypoint_count"]
        assert list(output["dtype"]) == ["fp32", "fp16"]
    block = document["keypoint"]
    assert list(block) == ["estimator_type", "geometry", "landmark_schema", "point_names", "skeletons", "decode",
                           "overlay"]
    assert [list(skeleton) for skeleton in block["skeletons"]] == [["name", "edges"]]
    assert list(block["decode"]) == ["method"]
    overlay = block["overlay"]
    assert list(overlay) == ["skeleton", "keypoint_color", "parts"]
    assert list(overlay["parts"]) == ["body", "face", "left_hand", "right_hand"]
    for part in overlay["parts"].values():
        assert list(part) == ["edges", "edge_color"]
    for size in document["sizes"].values():
        assert list(size) == ["input", "onnx", "score_map"]  # score_map: proposed post.keypoint.score_map
        assert list(size["input"]) == ["shape", "resize"]
        assert list(size["input"]["resize"]) == ["target_size"]
        assert list(size["onnx"]) == ["precision_artifacts", "output_shapes"]
        assert list(size["onnx"]["precision_artifacts"]) == ["fp32", "fp16"]
        for artifact in size["onnx"]["precision_artifacts"].values():
            assert list(artifact) == ["filename", "sha256"]
        assert list(size["score_map"]) == ["method", "a", "b", "groups", "fit"]
        assert list(size["score_map"]["fit"]) == ["dataset", "split", "recipe"]
    # score_map.groups is a new field; the removed name `groups` is the old keypoint field
    document = {**document, "sizes": {key: {k: v for k, v in size.items() if k != "score_map"}
                                      for key, size in document["sizes"].items()}}
    removed = {"schema_version", "source", "batching", "layout", "rank", "batch_axis", "batch_artifacts",
               "is_3d", "visibility", "flip_test", "decode_visibility",
               # skellytracker ADR-88WQ and ADR-GKD1: the old names, with no alias
               "pose", "tracked_points", "connections", "groups", "connection_color", "requires_object_detector"}
    assert not removed & _keys_everywhere(document)
    assert all("shape" not in output for output in document["outputs"])  # SimCC bins change with the size


def test_sidecar_license_block_is_the_family_constant_and_passes_the_pipeline_check(adapter, tmp_path: Path) -> None:
    """The writer writes the SE3Y license block (ADR-EC75). The pipeline check of -1 to -7 accepts it."""
    document = adapter.sidecar(_family(tmp_path))
    block = document["license"]
    assert block == rtmw_license.LICENSE
    assert block["model"] == {"id": "Apache-2.0", "url": "https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE"}
    datasets = block["training_data"]
    assert len(datasets) == 16
    assert [entry["use"] for entry in datasets] == ["training"] * 14 + ["pretraining"] * 2
    unknown = [entry["name"] for entry in datasets if entry["license"]["id"] == "unknown"]
    assert tuple(unknown) == rtmw_license.UNKNOWN_DATASETS
    for entry in datasets:
        reason = entry["license"].get("unknown_reason")
        assert (reason is not None) == (entry["license"]["id"] == "unknown")
        assert reason is None or reason.startswith("Checked 2026-11-06: ")  # ADR-SE3Y item 3: the date
    by_name = {entry["name"]: entry["license"]["id"] for entry in datasets}
    assert by_name["COCO-WholeBody"] == "CC-BY-NC-4.0 AND LicenseRef-COCO-Images"  # user ruling Q2
    assert by_name["COFW"] == "CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images"  # user ruling Q11
    pipeline_sidecar.check_sidecar_license(document)
    # The sidecar uses common.license, so the hand-over sections list it after common.outputs.
    sections = adapter.sidecar_sections()
    assert sections.index("common.license") == sections.index("common.outputs") + 1
    block["model"]["id"] = "changed"
    assert adapter.sidecar(_family(tmp_path))["license"] == rtmw_license.LICENSE  # a new copy at each call


def test_sidecar_values(adapter, tmp_path: Path) -> None:
    document = adapter.sidecar(_family(tmp_path))
    assert document["model_id"] == "rtmw-wholebody133" == Path(ADAPTER.sidecar_filename()).stem  # 0039
    assert document["display_name"] == "RTMW WholeBody"
    assert document["role"] == ["keypoint_detector"]
    assert document["input"] == {
        "name": "input",
        "dtype": {"fp32": "float32", "fp16": "float32"},
        "color_format": "rgb",
        "normalization": "imagenet",
        "resize": {"method": "affine_crop", "interpolation": "linear",
                   "crop_policy": {"expand_ratio": 1.25, "maintain_aspect_ratio": True, "pad_value": 0}},
    }
    assert document["outputs"] == [
        {"name": "simcc_x", "dtype": {"fp32": "float32", "fp16": "float32"}, "semantic": "simcc_x",
         "keypoint_axis": 1, "keypoint_count": 133},
        {"name": "simcc_y", "dtype": {"fp32": "float32", "fp16": "float32"}, "semantic": "simcc_y",
         "keypoint_axis": 1, "keypoint_count": 133},
    ]
    block = document["keypoint"]
    assert block["estimator_type"] == "top_down"  # V-post.keypoint.schema-3 (skellytracker ADR-KY2J)
    assert block["geometry"] == "2d"
    assert block["landmark_schema"] == "COCO_WholeBody"
    assert block["point_names"] == list(keypoints.WHOLEBODY133_TRACKED_POINTS)
    assert block["skeletons"] == [{"name": "wholebody", "edges": keypoints.edge_names(keypoints.WHOLEBODY133_EDGES)}]
    assert block["decode"] == {"method": "simcc"}
    parts = keypoints.overlay_groups()
    assert block["overlay"] == {
        "skeleton": "wholebody",
        "keypoint_color": [0, 183, 235],
        "parts": {
            "body": {"edges": parts["body"], "edge_color": [0, 200, 83]},
            "face": {"edges": parts["face"], "edge_color": [255, 255, 255]},
            "left_hand": {"edges": parts["left_hand"], "edge_color": [0, 130, 200]},
            "right_hand": {"edges": parts["right_hand"], "edge_color": [255, 82, 82]},
        },
    }
    for size_key, size in document["sizes"].items():
        identity = BY_SIZE[size_key]
        height, width = identity.input_height, identity.input_width
        assert size["input"] == {"shape": [-1, 3, height, width], "resize": {"target_size": [height, width]}}
        assert size["onnx"]["output_shapes"] == [[3, 133, 2 * width], [3, 133, 2 * height]]
        for precision, artifact in size["onnx"]["precision_artifacts"].items():
            filename = f"rtmw-wholebody133-{size_key}_b3_{precision}.onnx"
            assert artifact == {"filename": filename, "sha256": sha256_file(ADAPTER.family_dir(tmp_path) / filename)}


def test_sidecar_score_map_of_each_size(adapter, tmp_path: Path) -> None:
    """Each size has its fitted map (ADR-Q7GS, ADR-557Y), with group names of COCO_WholeBody."""
    document = adapter.sidecar(_family(tmp_path))
    assert set(document["sizes"]) == set(rtmw_score_map.SCORE_MAPS)
    for size_key, size in document["sizes"].items():
        block = size["score_map"]
        assert block["method"] == "logistic"
        assert (block["a"], block["b"]) == (rtmw_score_map.SCORE_MAPS[size_key]["a"],
                                            rtmw_score_map.SCORE_MAPS[size_key]["b"])
        assert set(block["groups"]) <= set(rtmw_score_map.LANDMARK_GROUPS)  # V-post.keypoint.score_map-4
        assert block["fit"] == {"dataset": "COCO-WholeBody v1.0", "split": "val", "recipe": "score-map-fit-v1"}
    hands = document["sizes"]["x-384"]["score_map"]["groups"]
    assert hands["left_hand"] == hands["right_hand"]  # the pooled hand pair
    pipeline_sidecar.check_sidecar_score_map(document)
    block["a"] = 999.0
    assert rtmw_score_map.score_map_block(size_key)["a"] != 999.0  # a new copy at each call


def test_sidecar_maps_the_host_normalizer_in_the_writer_only(monkeypatch: pytest.MonkeyPatch) -> None:
    assert preprocess.NORMALIZATION == "imagenet_rgb"  # the host name does not change
    assert rtmw_sidecar.spec_normalization() == "imagenet"
    monkeypatch.setattr(preprocess, "COLOR_FORMAT", "bgr")
    with pytest.raises(SidecarError, match="no spec normalization"):
        rtmw_sidecar.spec_normalization()
    monkeypatch.undo()
    monkeypatch.setattr(preprocess, "IMAGENET_RGB_MEAN", (103.53, 116.28, 123.675))
    with pytest.raises(SidecarError, match="statistics"):
        rtmw_sidecar.spec_normalization()


def test_sidecar_keypoint_and_overlay_rules(adapter, tmp_path: Path) -> None:
    document = adapter.sidecar(_family(tmp_path, sizes=["m"]))
    block = document["keypoint"]
    overlay = block["overlay"]
    names_of_points = block["point_names"]
    assert len(set(names_of_points)) == len(names_of_points) == 133  # V-post.keypoint.schema-4
    assert all(output["keypoint_count"] == len(names_of_points) for output in document["outputs"])  # schema-8
    names = [skeleton["name"] for skeleton in block["skeletons"]]
    assert len(set(names)) == len(names)  # V-post.keypoint.schema-5
    assert all(endpoint in names_of_points for s in block["skeletons"] for edge in s["edges"] for endpoint in edge)
    assert sorted(o["semantic"] for o in document["outputs"]) == ["simcc_x", "simcc_y"]  # schema-7, 2d
    assert overlay["skeleton"] in names  # V-post.keypoint.overlay-1
    skeleton = {tuple(edge) for edge in block["skeletons"][0]["edges"]}
    assert len(overlay["keypoint_color"]) == 3  # V-post.keypoint.overlay-5
    selected: list[tuple[str, str]] = []
    for part in overlay["parts"].values():
        assert len(part["edge_color"]) == 3 and "prefix" not in part  # V-post.keypoint.overlay-2 and -5
        assert {tuple(edge) for edge in part["edges"]} <= skeleton  # V-post.keypoint.overlay-4
        selected += [tuple(edge) for edge in part["edges"]]
    assert [len(part["edges"]) for part in overlay["parts"].values()] == [25, 65, 20, 20]
    assert sorted(selected) == sorted(skeleton)  # every edge in exactly one part


def test_sidecar_sizes_follow_the_size_rank(adapter, tmp_path: Path) -> None:
    entries = _family(tmp_path)
    document = adapter.sidecar(entries)
    assert list(document["sizes"]) == SIZE_ORDER
    assert adapter.sidecar(list(reversed(entries))) == document
    subset = [entry for entry in entries if entry["identity"].size_key in {"x-384", "m", "l-384"}]
    assert list(adapter.sidecar(list(reversed(subset)))["sizes"]) == ["m", "l-384", "x-384"]


def test_sidecar_keeps_a_symbolic_keypoint_axis(adapter, tmp_path: Path) -> None:
    document = adapter.sidecar(_family(tmp_path, sizes=["m", "x-384"], symbolic_keypoints=True))
    assert document["sizes"]["m"]["onnx"]["output_shapes"] == [[3, -1, 384], [3, -1, 512]]
    assert document["sizes"]["x-384"]["onnx"]["output_shapes"] == [[3, -1, 576], [3, -1, 768]]


def test_sidecar_lists_only_the_given_precisions(adapter, tmp_path: Path) -> None:
    _save_graph(tmp_path, M, 3, "fp32")
    entries = pipeline_sidecar.discover_artifacts(ADAPTER, ADAPTER.family_dir(tmp_path), batch=3)
    document = adapter.sidecar(entries)
    assert list(document["sizes"]["m"]["onnx"]["precision_artifacts"]) == ["fp32"]
    assert list(document["input"]["dtype"]) == ["fp32"]


def test_sidecar_passes_the_pipeline_checks(adapter, tmp_path: Path) -> None:
    """The core builds, checks and renders the document (pipeline.sidecar, spec 2.0.0)."""
    entries = _family(tmp_path)
    document, reason = pipeline_sidecar.build_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None
    assert list(document) == ["schema_version", "source", "model_id", "display_name", "role", "license", "input",
                              "batching", "outputs", "keypoint", "sizes"]
    assert document["license"] == rtmw_license.LICENSE
    assert document["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    pipeline_sidecar.check_sidecar_artifacts(document, entries, PUBLISHED_BATCH)
    names = {artifact["filename"] for size in document["sizes"].values()
             for artifact in size["onnx"]["precision_artifacts"].values()}
    assert len(names) == 10 and all("_b3_" in name for name in names)  # no verification batch

    text, reason = pipeline_sidecar.render_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None
    assert text.startswith('---\nschema_version: "2.0.0"\n')
    assert yaml.safe_load(text) == document
    path, reason = pipeline_sidecar.write_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None and path == ADAPTER.family_dir(tmp_path) / "rtmw-wholebody133.yaml"
    data = path.read_bytes()
    assert b"\r" not in data and not data.startswith(b"\xef\xbb\xbf")
    assert data.decode("utf-8") == text


def test_sidecar_without_the_conversion_verdict_is_not_built(adapter, tmp_path: Path) -> None:
    _family(tmp_path, sizes=["m"])
    document, reason = pipeline_sidecar.build_family_sidecar(adapter, tmp_path, batch_conversion=False)
    assert document is None and "V-common.sizes_and_artifacts-12" in reason


def test_sidecar_rejects_bad_entries(adapter, tmp_path: Path) -> None:
    with pytest.raises(SidecarError, match="no artifacts"):
        adapter.sidecar([])
    entries = _family(tmp_path, sizes=["m"])
    b1 = pipeline_sidecar.discover_artifacts(ADAPTER, ADAPTER.family_dir(tmp_path), batch=1)
    with pytest.raises(SidecarError, match="more than one batch"):
        adapter.sidecar(entries + b1)
    with pytest.raises(SidecarError, match="two fp32 artifacts"):
        adapter.sidecar(entries + [entries[0]])
    with pytest.raises(SidecarError, match="unknown precisions"):
        adapter.sidecar([{**entries[0], "precision": "int8"}])
    fp32 = next(entry for entry in entries if entry["precision"] == "fp32")
    fp16 = next(entry for entry in entries if entry["precision"] == "fp16")
    with pytest.raises(SidecarError, match="output shapes"):
        adapter.sidecar([fp32, {**fp16, "output_shapes": [[3, 133, 1], [3, 133, 2]]}])


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"outputs": ["simcc_y", "simcc_x"]}, "SimCC layout"),
    ({"outputs": ["simcc_x", "boxes"]}, "SimCC layout"),
    ({"in_type": onnx.TensorProto.INT64}, "INT64"),
    # V-common.input-2 (skellytracker ADR-XH1J): input.dtype is float32, float16 or uint8, never int8.
    ({"in_type": onnx.TensorProto.INT8}, r"INT8, which the spec does not allow \(V-common.input-2 allows "
                                         r"float32, float16, uint8\)"),
])
def test_sidecar_rejects_a_bad_graph(adapter, tmp_path: Path, kwargs, match) -> None:
    path = _save_graph(tmp_path, M, 3, "fp32", **kwargs)
    entry = {"identity": M, "batch": 3, "precision": "fp32", "path": path, "sha256": sha256_file(path),
             "output_shapes": [[3, 133, 384], [3, 133, 512]]}
    with pytest.raises(SidecarError, match=match):
        adapter.sidecar([entry])


def _set_output_type(path: Path, elem_type: int) -> None:
    model = onnx.load(str(path))
    for output in model.graph.output:
        output.type.tensor_type.elem_type = elem_type
    onnx.save(model, str(path))


@pytest.mark.parametrize(("elem_type", "name"), [
    (onnx.TensorProto.INT8, "int8"),  # V-common.outputs-2 keeps int8 for the outputs
    (onnx.TensorProto.UINT8, "uint8"),
])
def test_sidecar_keeps_the_output_dtypes_of_the_spec(adapter, tmp_path: Path, elem_type, name) -> None:
    path = _save_graph(tmp_path, M, 3, "fp32")
    _set_output_type(path, elem_type)
    contract = rtmw_sidecar._graph_contract(path)
    assert contract["input_dtype"] == "float32"
    assert contract["output_dtypes"] == {"simcc_x": name, "simcc_y": name}


def test_sidecar_accepts_the_input_dtypes_of_the_spec(tmp_path: Path) -> None:
    for elem_type, name in ((onnx.TensorProto.FLOAT, "float32"), (onnx.TensorProto.FLOAT16, "float16"),
                            (onnx.TensorProto.UINT8, "uint8")):
        path = _save_graph(tmp_path / name, M, 3, "fp32", in_type=elem_type)
        assert rtmw_sidecar._graph_contract(path)["input_dtype"] == name


def test_sidecar_rejects_an_output_dtype_outside_the_spec(tmp_path: Path) -> None:
    path = _save_graph(tmp_path, M, 3, "fp32")
    _set_output_type(path, onnx.TensorProto.INT32)
    with pytest.raises(SidecarError, match=r"INT32, which the spec does not allow \(V-common.outputs-2 allows "
                                           r"float32, float16, uint8, int8\)"):
        rtmw_sidecar._graph_contract(path)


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
