import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

from exporter import quantize
from exporter.export_onnx import make_dynamic_test_model


def _tiny_fp32(path: Path) -> Path:
    return make_dynamic_test_model(path)


def _tiny_fp32_with_cast(path: Path) -> Path:
    """fp32 graph with a pre-existing int64 -> float Cast (mmdeploy-style)."""
    input_info = helper.make_tensor_value_info(
        "x", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    output_info = helper.make_tensor_value_info(
        "y", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    idx = helper.make_tensor("idx", onnx.TensorProto.INT64, [], [2])
    cast = helper.make_node(
        "Cast", ["idx"], ["idx_f"], to=onnx.TensorProto.FLOAT, name="idx_cast"
    )
    mul = helper.make_node("Mul", ["x", "idx_f"], ["y"], name="mul")
    graph = helper.make_graph([cast, mul], "with_cast", [input_info], [output_info], [idx])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def test_export_fp16_keeps_fp32_io(tmp_path):
    src = _tiny_fp32(tmp_path / "fp32.onnx")
    out = tmp_path / "fp16.onnx"
    quantize.export_fp16(src, out)
    model = onnx.load(str(out))
    assert model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    weight = {i.name: i for i in model.graph.initializer}["w"]
    assert weight.data_type == onnx.TensorProto.FLOAT16
    onnx.checker.check_model(str(out))

    # nodes are topologically ordered: every node input is produced earlier
    producers = {}
    for index, node in enumerate(model.graph.node):
        for output in node.output:
            producers[output] = index
    initializers = {i.name for i in model.graph.initializer}
    graph_inputs = {v.name for v in model.graph.input}
    for index, node in enumerate(model.graph.node):
        for name in node.input:
            if name in initializers or name in graph_inputs:
                continue
            if name in producers:
                assert producers[name] < index

    # fp16 model runs and stays close to fp32
    x = np.random.default_rng(0).normal(size=(1, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(ref, got, atol=1e-2)


def test_export_fp16_repairs_existing_cast_attribute(tmp_path):
    """Regression: converter rewrites Cast output value_info to fp16 in place.

    The Cast's ``to`` attribute must follow, otherwise ONNX Runtime refuses to
    load the model with a type mismatch on the Cast output.
    """
    src = _tiny_fp32_with_cast(tmp_path / "fp32.onnx")
    out = tmp_path / "fp16.onnx"
    quantize.export_fp16(src, out)

    model = onnx.load(str(out))
    original_cast = next(n for n in model.graph.node if n.name == "idx_cast")
    assert next(a.i for a in original_cast.attribute if a.name == "to") == (
        onnx.TensorProto.FLOAT16
    )
    onnx.checker.check_model(model, full_check=True)
    ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    x = np.random.default_rng(0).normal(size=(2, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(ref, got, atol=1e-2)


def test_export_fp16_summarizes_clamp_warnings(tmp_path, capsys):
    """Tiny weights are clamped to fp16 range; report once instead of per value."""
    input_info = helper.make_tensor_value_info(
        "x", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    output_info = helper.make_tensor_value_info(
        "y", onnx.TensorProto.FLOAT, ["batch", 3, 8, 8]
    )
    tiny = helper.make_tensor("tiny", onnx.TensorProto.FLOAT, [], [1e-11])
    mul = helper.make_node("Mul", ["x", "tiny"], ["y"], name="mul")
    graph = helper.make_graph([mul], "tiny_weight", [input_info], [output_info], [tiny])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    src = tmp_path / "fp32.onnx"
    onnx.save(model, str(src))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quantize.export_fp16(src, tmp_path / "fp16.onnx")

    assert "clamped 1 constant value" in capsys.readouterr().out
    assert not [w for w in caught if "will be truncated" in str(w.message)]
