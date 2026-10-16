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
    inputs = [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch, 3, 192, 256])]
    outputs = [
        helper.make_tensor_value_info("simcc_x", onnx.TensorProto.FLOAT, [batch, 133, 64]),
        helper.make_tensor_value_info("simcc_y", onnx.TensorProto.FLOAT, [batch, 133, 48]),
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
    nano = models.RTMDET_BY_SIZE["nano"]
    medium = models.RTMDET_BY_SIZE["medium"]
    _plant_artifact(root, nano, 1, "fp32", _det_graph)
    _plant_artifact(root, nano, 2, "fp32", _det_graph)
    _plant_artifact(root, medium, 1, "fp16", _det_graph)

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
    assert "normalization_by_precision" not in inp  # float32 graph inputs

    semantics = {o["semantic"] for o in payload["outputs"]}
    assert semantics == {"detections", "class_ids"}
    dets = next(o for o in payload["outputs"] if o["semantic"] == "detections")
    assert dets["fields"] == ["x1", "y1", "x2", "y2", "score"]
    assert dets["dtype"] == {"fp16": "float32", "fp32": "float32"}

    decode = payload["decode"]
    assert decode["box_format"] == "xyxy"
    assert decode["requires_nms"] is True
    assert decode["max_detections"] == 7

    sizes = payload["sizes"]
    assert set(sizes) == {"nano", "medium"}
    assert sizes["nano"]["classes"] == ["person"]
    assert sizes["medium"]["classes"] == ["person"]
    nano_batches = sizes["nano"]["onnx"]["batch_artifacts"]
    assert set(nano_batches) == {"1", "2"}  # string batch keys
    assert "output_shapes" in nano_batches["1"]  # multi-batch size carries shapes
    medium_batches = sizes["medium"]["onnx"]["batch_artifacts"]
    assert set(medium_batches) == {"1"}
    assert "output_shapes" not in medium_batches["1"]
    assert nano_batches["1"]["precision_artifacts"]["fp32"]["filename"].endswith(".onnx")


def test_pose_sidecar_schema(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMW_BY_SIZE["m"], 1, "fp32", _pose_graph)
    payload = sidecar.build_sidecar(models.FAMILY_RTMW, root)
    keys = list(payload.keys())
    assert keys == ["schema_version", "model_id", "display_name", "role", "input", "batching",
                    "outputs", "decode", "pose", "overlay", "sizes"]
    assert payload["model_id"] == "rtmw-wholebody"
    assert payload["decode"]["method"] == "simcc"
    pose = payload["pose"]
    assert pose["estimator_type"] == "top_down"
    assert pose["requires_object_detector"] is True
    assert len(pose["tracked_points"]) == 133
    assert pose["tracked_points"][0] == "nose"
    assert sum(len(c["edges"]) for c in pose["connections"]) == len(sidecar.WHOLEBODY133_EDGES)
    assert payload["overlay"]["skeleton"] == "wholebody"


def test_sidecar_family_mismatch_raises(tmp_path):
    root = tmp_path / "exports"
    identity = models.RTMDET_BY_SIZE["nano"]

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
        sidecar.build_sidecar(models.FAMILY_RTMDET, root)


def test_sidecar_requires_artifacts(tmp_path):
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET, tmp_path)
    with pytest.raises(sidecar.SidecarError):
        sidecar.build_sidecar(models.FAMILY_RTMDET, tmp_path / "missing")


def test_write_sidecar_yaml_roundtrip(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMDET_BY_SIZE["small"], 1, "fp32", _det_graph)
    path = sidecar.write_sidecar(models.FAMILY_RTMDET, root)
    assert path.name == "rtmdet.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---")
    loaded = yaml.safe_load(text)
    assert loaded["model_id"] == "rtmdet"


def test_write_all_sidecars_skips_missing(tmp_path):
    root = tmp_path / "exports"
    _plant_artifact(root, models.RTMW_BY_SIZE["x-384"], 2, "fp16", _pose_graph)
    written = sidecar.write_all_sidecars(root)
    assert [p.name for p in written] == ["rtmw-wholebody.yaml"]
