import numpy as np
import onnx
import pytest
import yaml
from onnx import helper

from exporter import models, sidecar


def _det_graph(path, batch="N", h=320, w=320, classes=80):
    """NMS-free detector outputs as exporter.nms_cut writes them."""
    anchors = sum((h // s) * (w // s) for s in (8, 16, 32))
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, h, w])]
    second = "scores" if classes == 1 else "class_logits"
    second_shape = [batch, anchors] if classes == 1 else [batch, anchors, classes]
    outputs = [
        helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [batch, anchors, 4]),
        helper.make_tensor_value_info(second, onnx.TensorProto.FLOAT, second_shape),
    ]
    nodes = [
        helper.make_node("ConstantOfShape", [], ["boxes"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
        helper.make_node("ConstantOfShape", [], [second], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
    ]
    graph = helper.make_graph(nodes, "det", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def _pose_graph(path, batch="N"):
    # 256x192 RTMW: input [N, 3, H=256, W=192]; SimCC bins are 2x W and 2x H.
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, 256, 192])]
    outputs = [
        helper.make_tensor_value_info("simcc_x", onnx.TensorProto.FLOAT, [batch, 133, 384]),
        helper.make_tensor_value_info("simcc_y", onnx.TensorProto.FLOAT, [batch, 133, 512]),
    ]
    nodes = [
        helper.make_node("ConstantOfShape", [], ["simcc_x"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
        helper.make_node("ConstantOfShape", [], ["simcc_y"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
    ]
    graph = helper.make_graph(nodes, "pose", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def _plant_artifact(exports_root, identity, batch, precision, graph_fn):
    path = models.artifact_path(identity, batch, precision, exports_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if graph_fn is _det_graph:
        return _det_graph(path, batch=batch, h=identity.input_height, w=identity.input_width,
                          classes=identity.num_classes)
    return graph_fn(path)


def test_detector_sidecar_schema(tmp_path):
    root = tmp_path / "exports"
    medium = models.RTMDET_PERSON_BY_SIZE["medium"]
    nano = models.RTMDET_PERSON_BY_SIZE["nano"]
    _plant_artifact(root, medium, 1, "fp32", _det_graph)
    _plant_artifact(root, medium, 2, "fp32", _det_graph)
    _plant_artifact(root, nano, 1, "fp16", _det_graph)

    payload = sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, root)
    assert list(payload.keys()) == ["schema_version", "model_id", "display_name", "role", "input",
                                    "batching", "outputs", "decode", "sizes"]
    assert payload["schema_version"] == sidecar.SCHEMA_VERSION
    assert payload["model_id"] == "rtmdet-person"
    assert payload["role"] == ["object_detector"]
    assert payload["batching"] == {"batch_axis": 0}

    inp = payload["input"]
    assert inp["name"] == "input"
    assert inp["dtype"] == {"fp16": "float32", "fp32": "float32"}
    assert inp["layout"] == "NCHW"
    assert "shape" not in inp  # shape is per-size only
    assert inp["color_format"] == "bgr"
    # mmdet's test letterbox, not the stretch mmdeploy's pipeline.json describes
    assert inp["resize"] == {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
                             "pad_value": 114, "interpolation": "linear"}
    assert "normalization_by_precision" not in inp  # float32 graph inputs

    # NMS-free layout: boxes + per-row scores; row count wild because it varies by size
    assert payload["outputs"] == [
        {"name": "boxes", "dtype": {"fp16": "float32", "fp32": "float32"},
         "shape": [-1, -1, 4], "rank": 3, "semantic": "boxes"},
        {"name": "scores", "dtype": {"fp16": "float32", "fp32": "float32"},
         "shape": [-1, -1], "rank": 2, "semantic": "scores"},
    ]

    decode = payload["decode"]
    assert decode["selection"] == "nms"
    assert decode["scores_output"] == "scores"
    assert "class_logits_output" not in decode
    assert decode["is_person_only"] is True
    # rtmdet-person's upstream test_cfg
    assert decode["nms"] == {"iou_threshold": 0.6, "score_threshold": 0.05,
                             "class_agnostic": False, "post_nms_top_k": 100}
    for legacy in ("requires_nms", "may_include_non_person_classes", "max_detections", "score_field"):
        assert legacy not in decode

    sizes = payload["sizes"]
    assert set(sizes) == {"medium", "nano"}
    assert "classes" not in sizes["medium"]  # non-spec key removed
    assert sizes["medium"]["input"]["shape"] == [-1, 3, 640, 640]
    assert sizes["medium"]["input"]["resize"]["target_size"] == [640, 640]
    assert sizes["nano"]["input"]["resize"]["target_size"] == [320, 320]
    medium_batches = sizes["medium"]["onnx"]["batch_artifacts"]
    assert set(medium_batches) == {"1", "2"}  # string batch keys
    shapes = medium_batches["1"]["output_shapes"]  # array, parallel to `outputs`
    assert shapes == [[1, 8400, 4], [1, 8400]]
    nano_batches = sizes["nano"]["onnx"]["batch_artifacts"]
    assert set(nano_batches) == {"1"}
    assert "output_shapes" not in nano_batches["1"]
    assert medium_batches["1"]["precision_artifacts"]["fp32"]["filename"].endswith(".onnx")


def test_person_detector_sidecar_is_separate_and_declares_person_only(tmp_path):
    root = tmp_path / "exports"
    nano = models.RTMDET_PERSON_BY_SIZE["nano"]
    medium = models.RTMDET_PERSON_BY_SIZE["medium"]
    _plant_artifact(root, nano, 1, "fp32", _det_graph)
    _plant_artifact(root, medium, 1, "fp16", _det_graph)
    _plant_artifact(root, models.RTMW_BY_SIZE["m"], 1, "fp32", _pose_graph)

    payload = sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, root)
    assert payload["model_id"] == "rtmdet-person"
    assert payload["display_name"] == "RTMDet Person"
    decode = payload["decode"]
    assert decode["is_person_only"] is True
    assert decode["scores_output"] == "scores"
    assert "class_logits_output" not in decode
    assert decode["nms"] == {"iou_threshold": 0.6, "score_threshold": 0.05,
                             "class_agnostic": False, "post_nms_top_k": 100}
    assert [o["semantic"] for o in payload["outputs"]] == ["boxes", "scores"]
    assert payload["outputs"][1]["shape"] == [-1, -1]
    assert set(payload["sizes"]) == {"nano", "medium"}
    # the pose artifact in its own family is not part of the detector sidecar
    assert sidecar.build_sidecar(models.FAMILY_RTMW, root)["model_id"] == "rtmw-wholebody"


def test_pose_sidecar_schema(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMW_BY_SIZE["m"], 1, "fp32", _pose_graph)
    payload = sidecar.build_sidecar(models.FAMILY_RTMW, root)
    keys = list(payload.keys())
    assert keys == ["schema_version", "model_id", "display_name", "role", "input", "batching",
                    "outputs", "pose", "overlay", "sizes"]  # no top-level decode for pose
    assert payload["model_id"] == "rtmw-wholebody"
    assert payload["role"] == ["pose_estimator"]

    # SIMCC outputs use the spec semantics and omit the (size-dependent) shape.
    assert [o["semantic"] for o in payload["outputs"]] == ["simcc_x", "simcc_y"]
    assert all(o["keypoint_axis"] == 1 for o in payload["outputs"])
    assert all(o["keypoint_count"] == 133 for o in payload["outputs"])
    assert "shape" not in payload["outputs"][0]

    inp = payload["input"]
    assert "shape" not in inp
    assert inp["resize"]["method"] == "affine_person_crop"  # required for top-down
    assert inp["resize"]["crop_policy"]["expand_ratio"] == 1.25

    m = payload["sizes"]["m"]["input"]
    assert m["shape"] == [-1, 3, 256, 192]
    assert m["resize"]["target_size"] == [256, 192]

    pose = payload["pose"]
    assert pose["estimator_type"] == "top_down_single_person"
    assert pose["requires_object_detector"] is True
    assert pose["decode"] == {"method": "simcc"}
    assert len(pose["tracked_points"]) == 133
    assert pose["tracked_points"][0] == "nose"

    conns = pose["connections"]
    assert len(conns) == 1 and conns[0]["name"] == "wholebody"
    assert sum(len(c["edges"]) for c in conns) == len(sidecar.WHOLEBODY133_EDGES)
    tracked = set(pose["tracked_points"])
    for edge in conns[0]["edges"]:  # name pairs referencing tracked points
        assert len(edge) == 2 and all(isinstance(e, str) and e in tracked for e in edge)

    overlay = payload["overlay"]
    assert overlay["skeleton"] == "wholebody"
    assert all(g.get("connections") for g in overlay["groups"].values())


def test_sidecar_family_mismatch_raises(tmp_path):
    root = tmp_path / "exports"
    identity = models.RTMDET_PERSON_BY_SIZE["nano"]

    def other_graph(path):
        inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, ["N", 3, 320, 320])]
        outputs = [helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, ["N", 4, 2])]
        nodes = [helper.make_node("ConstantOfShape", [], ["boxes"],
                                  value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0]))]
        graph = helper.make_graph(nodes, "g", inputs, outputs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        onnx.save(model, str(path))
        return path

    _plant_artifact(root, identity, 1, "fp32", _det_graph)
    _plant_artifact(root, identity, 1, "fp16", other_graph)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, root)


def test_sidecar_requires_artifacts(tmp_path):
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, tmp_path)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMW, tmp_path)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, tmp_path / "missing")


def test_write_sidecar_yaml_roundtrip(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32", _det_graph)
    path = sidecar.write_sidecar(models.FAMILY_RTMDET_PERSON, root)
    assert path.name == "rtmdet-person.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---")
    loaded = yaml.safe_load(text)
    assert loaded["model_id"] == "rtmdet-person"


def test_write_all_sidecars_skips_missing(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMW_BY_SIZE["x-384"], 2, "fp16", _pose_graph)
    _plant_artifact(root, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32", _det_graph)
    written = sidecar.write_all_sidecars(root)
    assert [p.name for p in written] == ["rtmdet-person.yaml", "rtmw-wholebody.yaml"]


def _write_pipeline(artifact, *, to_rgb: bool):
    import json

    mean = [123.675, 116.28, 103.53] if to_rgb else [103.53, 116.28, 123.675]
    std = [58.395, 57.12, 57.375] if to_rgb else [57.375, 57.12, 58.395]
    models.pipeline_json_path(artifact).write_text(
        json.dumps({"pipeline": {"tasks": [
            {"type": "Normalize", "mean": mean, "std": std, "to_rgb": to_rgb},
        ]}}),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "family, identity, to_rgb, graph_fn",
    [
        (models.FAMILY_RTMDET_PERSON, models.RTMDET_PERSON_BY_SIZE["nano"], True, _det_graph),
        (models.FAMILY_RTMW, models.RTMW_BY_SIZE["m"], False, _pose_graph),
    ],
)
def test_sidecar_rejects_artifact_with_wrong_channel_order(
    tmp_path, family, identity, to_rgb, graph_fn
):
    root = tmp_path / "exports"
    artifact = _plant_artifact(root, identity, 1, "fp32", graph_fn)
    _write_pipeline(artifact, to_rgb=to_rgb)
    with pytest.raises(sidecar.SidecarError, match="different family"):
        sidecar.build_sidecar(family, root)
