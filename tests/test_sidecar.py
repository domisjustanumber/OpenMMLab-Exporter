import numpy as np
import onnx
import pytest
import yaml
from onnx import helper

from exporter import models, sidecar


def _det_graph(path, batch="N", h=320, w=320):
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, h, w])]
    outputs = [
        helper.make_tensor_value_info("dets", onnx.TensorProto.FLOAT, [batch, 7, 5]),
        helper.make_tensor_value_info("labels", onnx.TensorProto.INT64, [batch, 7]),
    ]
    nodes = [
        helper.make_node("ConstantOfShape", [], ["dets"], value=helper.make_tensor("v", onnx.TensorProto.FLOAT, [1], [0.0])),
        helper.make_node("ConstantOfShape", [], ["labels"], value=helper.make_tensor("v", onnx.TensorProto.INT64, [1], [0])),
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
    return graph_fn(path)


def test_detector_sidecar_schema(tmp_path):
    root = tmp_path / "exports"
    tiny = models.RTMDET_COCO_BY_SIZE["tiny"]
    small = models.RTMDET_COCO_BY_SIZE["small"]
    _plant_artifact(root, tiny, 1, "fp32", _det_graph)
    _plant_artifact(root, tiny, 2, "fp32", _det_graph)
    _plant_artifact(root, small, 1, "fp16", _det_graph)

    payload = sidecar.build_sidecar(models.FAMILY_RTMDET, root)
    assert list(payload.keys()) == ["schema_version", "model_id", "display_name", "role", "input",
                                    "batching", "outputs", "decode", "sizes"]
    assert payload["schema_version"] == sidecar.SCHEMA_VERSION
    assert payload["model_id"] == "rtmdet"
    assert payload["role"] == ["object_detector"]
    assert payload["batching"] == {"batch_axis": 0}

    inp = payload["input"]
    assert inp["name"] == "input"
    assert inp["dtype"] == {"fp16": "float32", "fp32": "float32"}
    assert inp["layout"] == "NCHW"
    assert "shape" not in inp  # shape is per-size only
    assert inp["normalization"] in ("imagenet_rgb", "imagenet_bgr")
    assert inp["resize"]["method"] == "letterbox"
    assert "normalization_by_precision" not in inp  # float32 graph inputs

    # Exactly one `detections` output; the separate class-id tensor has no spec semantic.
    assert [o["semantic"] for o in payload["outputs"]] == ["detections"]
    dets = payload["outputs"][0]
    assert dets["name"] == "dets"
    assert dets["fields"] == ["x1", "y1", "x2", "y2", "score"]
    assert dets["dtype"] == {"fp16": "float32", "fp32": "float32"}

    decode = payload["decode"]
    assert decode["box_format"] == "xyxy"
    assert decode["requires_nms"] is True
    assert decode["may_include_non_person_classes"] is True
    assert decode["max_detections"] == 7
    assert decode.get("class_field") is None  # not a declared `detections` field

    sizes = payload["sizes"]
    assert set(sizes) == {"tiny", "small"}
    assert "classes" not in sizes["tiny"]  # non-spec key removed
    assert sizes["tiny"]["input"]["shape"] == [-1, 3, 640, 640]
    assert sizes["tiny"]["input"]["resize"]["target_size"] == [640, 640]
    tiny_batches = sizes["tiny"]["onnx"]["batch_artifacts"]
    assert set(tiny_batches) == {"1", "2"}  # string batch keys
    shapes = tiny_batches["1"]["output_shapes"]  # array, parallel to `outputs`
    assert isinstance(shapes, list) and all(isinstance(s, list) for s in shapes)
    assert len(shapes) == len(payload["outputs"])
    small_batches = sizes["small"]["onnx"]["batch_artifacts"]
    assert set(small_batches) == {"1"}
    assert "output_shapes" not in small_batches["1"]
    assert tiny_batches["1"]["precision_artifacts"]["fp32"]["filename"].endswith(".onnx")


def test_person_detector_sidecar_is_separate_and_declares_person_only(tmp_path):
    root = tmp_path / "exports"
    nano = models.RTMDET_PERSON_BY_SIZE["nano"]
    medium = models.RTMDET_PERSON_BY_SIZE["medium"]
    tiny = models.RTMDET_COCO_BY_SIZE["tiny"]
    _plant_artifact(root, nano, 1, "fp32", _det_graph)
    _plant_artifact(root, medium, 1, "fp16", _det_graph)
    _plant_artifact(root, tiny, 1, "fp32", _det_graph)

    payload = sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, root)
    assert payload["model_id"] == "rtmdet-person"
    assert payload["display_name"] == "RTMDet Person"
    assert payload["decode"]["may_include_non_person_classes"] is False
    assert set(payload["sizes"]) == {"nano", "medium"}
    coco_payload = sidecar.build_sidecar(models.FAMILY_RTMDET, root)
    assert coco_payload["model_id"] == "rtmdet"
    assert set(coco_payload["sizes"]) == {"tiny"}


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
        sidecar.build_sidecar(models.FAMILY_RTMDET, tmp_path)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET_PERSON, tmp_path)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET, tmp_path / "missing")


def test_write_sidecar_yaml_roundtrip(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMDET_COCO_BY_SIZE["small"], 1, "fp32", _det_graph)
    path = sidecar.write_sidecar(models.FAMILY_RTMDET, root)
    assert path.name == "rtmdet.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---")
    loaded = yaml.safe_load(text)
    assert loaded["model_id"] == "rtmdet"


def test_write_all_sidecars_skips_missing(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMW_BY_SIZE["x-384"], 2, "fp16", _pose_graph)
    _plant_artifact(root, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32", _det_graph)
    written = sidecar.write_all_sidecars(root)
    assert [p.name for p in written] == ["rtmdet-person.yaml", "rtmw-wholebody.yaml"]


def test_rgb_detector_sidecar_is_separate(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMDET_COCO_RGB_BY_SIZE["l-swin-b"], 1, "fp32", _det_graph)
    _plant_artifact(root, models.RTMDET_COCO_RGB_BY_SIZE["l-convnext-b"], 1, "fp16", _det_graph)
    _plant_artifact(root, models.RTMDET_COCO_BY_SIZE["tiny"], 1, "fp32", _det_graph)

    payload = sidecar.build_sidecar(models.FAMILY_RTMDET_RGB, root)
    assert payload["model_id"] == "rtmdet-rgb"
    assert payload["display_name"] == "RTMDet RGB"
    assert payload["role"] == ["object_detector"]
    assert payload["input"]["normalization"] == "imagenet_rgb"
    assert set(payload["sizes"]) == {"l-swin-b", "l-convnext-b"}

    bgr_payload = sidecar.build_sidecar(models.FAMILY_RTMDET, root)
    assert bgr_payload["input"]["normalization"] == "imagenet_bgr"
    assert set(bgr_payload["sizes"]) == {"tiny"}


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
    "family, identity, to_rgb",
    [
        (models.FAMILY_RTMDET, models.RTMDET_COCO_BY_SIZE["tiny"], True),
        (models.FAMILY_RTMDET_RGB, models.RTMDET_COCO_RGB_BY_SIZE["l-swin-b"], False),
    ],
)
def test_sidecar_rejects_artifact_with_wrong_channel_order(tmp_path, family, identity, to_rgb):
    root = tmp_path / "exports"
    artifact = _plant_artifact(root, identity, 1, "fp32", _det_graph)
    _write_pipeline(artifact, to_rgb=to_rgb)
    with pytest.raises(sidecar.SidecarError, match="different family"):
        sidecar.build_sidecar(family, root)
