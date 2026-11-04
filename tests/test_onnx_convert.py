"""Hermetic tests for onnx_convert: fp16 conversion, its repair steps and batch specialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from onnx_convert import (
    FP16_CONVERSION_PARAMS,
    FP16_CONVERSION_VERSION,
    atomic_save,
    convert_fp16_model,
    convert_fp16_model_with_record,
    export_fp16,
    export_fp16_with_record,
    read_fp16_conversion_version,
    specialize_batch,
)
from onnx_convert import fp16

BATCH, CHANNELS, HEIGHT, WIDTH = 1, 3, 16, 16


def _graph(*, intermediate_output: bool = False, identity_input_cast: bool = False) -> onnx.ModelProto:
    conv_input = "casted" if identity_input_cast else "input"
    nodes = []
    if identity_input_cast:
        nodes.append(helper.make_node("Cast", ["input"], ["casted"], to=TensorProto.FLOAT))
    nodes += [
        helper.make_node("Conv", [conv_input, "conv_w"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv"], ["relu"]),
        helper.make_node("GlobalAveragePool", ["relu"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "fc_w"], ["logits"]),
    ]
    if intermediate_output:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["scores"]))
    else:
        nodes.append(helper.make_node("Mul", ["logits", "half"], ["scaled"]))
        nodes.append(helper.make_node("Sigmoid", ["scaled"], ["scores"]))
    nodes.append(helper.make_node("Identity", ["scores"], ["copy"]))
    rng = np.random.default_rng(0)
    graph = helper.make_graph(
        nodes,
        "fp16_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [BATCH, CHANNELS, HEIGHT, WIDTH])],
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [BATCH, 8]),
            helper.make_tensor_value_info("copy", TensorProto.FLOAT, [BATCH, 8]),
        ],
        [
            numpy_helper.from_array(
                (rng.standard_normal((8, CHANNELS, 3, 3)) * 0.1).astype(np.float32), "conv_w"
            ),
            numpy_helper.from_array((rng.standard_normal((8, 8)) * 0.1).astype(np.float32), "fc_w"),
            numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def _save(model: onnx.ModelProto, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _cast_to(converted: onnx.ModelProto, node_op: str) -> int:
    node = next(node for node in converted.graph.node if node.op_type == node_op)
    producer = next(candidate for candidate in converted.graph.node if node.input[0] in candidate.output)
    assert producer.op_type == "Cast"
    return next(attribute.i for attribute in producer.attribute if attribute.name == "to")


# --------------------------------------------------------------------------- conversion


def test_convert_keeps_float32_io_and_is_valid() -> None:
    converted, repairs = convert_fp16_model_with_record(_graph())
    for value_info in (*converted.graph.input, *converted.graph.output):
        assert value_info.type.tensor_type.elem_type == TensorProto.FLOAT
    onnx.checker.check_model(converted, full_check=True)
    assert set(repairs) == {"output_consumers", "input_consumers", "cast_output_types"}


def test_conversion_params_are_plain_data() -> None:
    assert FP16_CONVERSION_PARAMS["keep_io_types"] is True
    assert "full_check=True" in str(FP16_CONVERSION_PARAMS["checker"])


def test_convert_shrinks_weights() -> None:
    model = _graph()
    converted = convert_fp16_model(model)
    original_bytes = sum(len(initializer.raw_data) for initializer in model.graph.initializer)
    converted_bytes = sum(len(initializer.raw_data) for initializer in converted.graph.initializer)
    assert converted_bytes < original_bytes


def test_output_names_are_a_parameter() -> None:
    convert_fp16_model(_graph(), output_names=["scores", "copy"])
    with pytest.raises(RuntimeError, match="expected"):
        convert_fp16_model(_graph(), output_names=["dets", "labels"])


# --------------------------------------------------------------------------- value_info removal


def _keeping_value_info(model: onnx.ModelProto, monkeypatch: pytest.MonkeyPatch) -> onnx.ModelProto:
    """Return the conversion without the value_info removal (the conversion of version 1)."""
    with monkeypatch.context() as patch:
        patch.setattr(fp16, "_remove_value_info", lambda model: 0)
        return convert_fp16_model(model)


def _io(model: onnx.ModelProto) -> list[tuple[str, int, list[int]]]:
    return [
        (value_info.name, value_info.type.tensor_type.elem_type,
         [dim.dim_value for dim in value_info.type.tensor_type.shape.dim])
        for value_info in (*model.graph.input, *model.graph.output)
    ]


def _cpu_outputs(model: onnx.ModelProto) -> list[np.ndarray]:
    ort.preload_dlls()
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = np.random.default_rng(7).random((BATCH, CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
    return session.run(None, {session.get_inputs()[0].name: feed})


@pytest.mark.parametrize("variant", [{}, {"intermediate_output": True}, {"identity_input_cast": True}])
def test_conversion_removes_value_info_and_keeps_the_graph_io(variant: dict[str, bool],
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    kept = _keeping_value_info(_graph(**variant), monkeypatch)
    assert len(kept.graph.value_info) > 0  # the converter writes value_info; the test has a target
    converted = convert_fp16_model(_graph(**variant))
    assert len(converted.graph.value_info) == 0
    assert _io(converted) == _io(kept) == _io(_graph(**variant))
    onnx.checker.check_model(converted, full_check=True)


@pytest.mark.parametrize("variant", [{}, {"intermediate_output": True}, {"identity_input_cast": True}])
def test_value_info_removal_does_not_change_the_cpu_outputs(variant: dict[str, bool],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    kept = _cpu_outputs(_keeping_value_info(_graph(**variant), monkeypatch))
    removed = _cpu_outputs(convert_fp16_model(_graph(**variant)))
    assert len(kept) == len(removed) == 2
    for before, after in zip(kept, removed, strict=True):
        assert before.dtype == after.dtype and before.shape == after.shape
        assert before.tobytes() == after.tobytes()  # bitwise equal


def test_value_info_removal_runs_after_the_repairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The input-consumer repair reads and writes value_info. The removal must come after it."""
    order: list[str] = []
    repair, remove = fp16._repair_input_consumers, fp16._remove_value_info
    monkeypatch.setattr(fp16, "_repair_input_consumers", lambda graph: order.append("repair") or repair(graph))
    monkeypatch.setattr(fp16, "_remove_value_info", lambda model: order.append("remove") or remove(model))
    convert_fp16_model(_graph(identity_input_cast=True))
    assert order == ["repair", "remove"]


def test_conversion_records_its_version(tmp_path: Path) -> None:
    assert FP16_CONVERSION_PARAMS["conversion_version"] == FP16_CONVERSION_VERSION == 2
    assert FP16_CONVERSION_PARAMS["value_info"] == "removed"
    converted = convert_fp16_model(_graph())
    assert read_fp16_conversion_version(converted) == FP16_CONVERSION_VERSION
    keys = [prop.key for prop in converted.metadata_props]
    assert keys.count(fp16.FP16_VERSION_METADATA_KEY) == 1
    path = export_fp16(_save(_graph(), tmp_path / "fp32.onnx"), tmp_path / "fp16.onnx")
    assert read_fp16_conversion_version(path) == FP16_CONVERSION_VERSION
    assert read_fp16_conversion_version(_graph()) is None  # version 1 has no version


def test_a_version_that_is_not_an_integer_raises() -> None:
    model = _graph()
    model.metadata_props.add(key=fp16.FP16_VERSION_METADATA_KEY, value="abc")
    with pytest.raises(ValueError, match="'abc' is not an integer"):
        read_fp16_conversion_version(model)


# --------------------------------------------------------------------------- repair steps


def test_repair_output_consumers_rewires_to_the_fp16_alias() -> None:
    """`scores` is a graph output that the Identity node also reads."""
    converted, repairs = convert_fp16_model_with_record(_graph(intermediate_output=True))
    onnx.checker.check_model(converted, full_check=True)
    assert repairs["output_consumers"] >= 1
    identity = next(node for node in converted.graph.node if node.op_type == "Identity")
    producer = next(node for node in converted.graph.node if identity.input[0] in node.output)
    assert producer.op_type != "Cast"  # reads the fp16 tensor, not the float32 cast result


def test_repair_input_consumers_recasts_the_retained_float32_input() -> None:
    """An identity Cast(input -> float32) lets the converter drop the input cast pair."""
    converted, repairs = convert_fp16_model_with_record(_graph(identity_input_cast=True))
    onnx.checker.check_model(converted, full_check=True)
    assert repairs["input_consumers"] >= 1
    assert _cast_to(converted, "Conv") == TensorProto.FLOAT16


def test_align_cast_output_types_retargets_a_float_cast() -> None:
    graph = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT)],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1])],
    )
    assert fp16._align_cast_output_types(graph) == 1
    assert graph.node[0].attribute[0].i == TensorProto.FLOAT16
    assert fp16._align_cast_output_types(graph) == 0


def test_convert_counts_cast_alignment_on_a_real_conversion() -> None:
    """A float Cast of an int tensor sits in the graph, as in mmdeploy detector graphs."""
    nodes = [
        helper.make_node("Shape", ["input"], ["shape"], name="shape"),
        helper.make_node("Cast", ["shape"], ["shape_f"], to=TensorProto.FLOAT, name="shape_cast"),
        helper.make_node("ReduceSum", ["input"], ["total"], keepdims=0, name="total"),
        helper.make_node("ReduceSum", ["shape_f"], ["shape_f_sum"], keepdims=0, name="shape_sum"),
        helper.make_node("Mul", ["total", "shape_f_sum"], ["out"], name="mul"),
    ]
    graph = helper.make_graph(
        nodes,
        "cast_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    converted, repairs = convert_fp16_model_with_record(model)
    onnx.checker.check_model(converted, full_check=True)
    assert repairs["cast_output_types"] == 1


def test_sort_graph_nodes_orders_producers_first() -> None:
    nodes = [
        helper.make_node("Relu", ["b"], ["c"], name="relu"),
        helper.make_node("Neg", ["a"], ["b"], name="neg"),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])],
    )
    fp16._sort_graph_nodes(graph)
    assert [node.name for node in graph.node] == ["neg", "relu"]


def test_sort_graph_nodes_rejects_a_cycle() -> None:
    graph = helper.make_graph(
        [helper.make_node("Neg", ["b"], ["a"]), helper.make_node("Neg", ["a"], ["b"])],
        "g",
        [],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
    )
    with pytest.raises(ValueError, match="cycle"):
        fp16._sort_graph_nodes(graph)


def test_float32_io_assertion_rejects_float16_boundaries() -> None:
    model = _graph()
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16
    with pytest.raises(RuntimeError, match="expected FLOAT"):
        fp16._assert_float32_io(model)


# --------------------------------------------------------------------------- files


def test_export_fp16_writes_loadable_artifact(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "raw" / "m.onnx")
    out, repairs = export_fp16_with_record(source, tmp_path / "out" / "m_fp16.onnx")
    assert out.is_file()
    assert isinstance(repairs, dict)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].type == "tensor(float)"
    assert {output.type for output in session.get_outputs()} == {"tensor(float)"}
    assert list(out.parent.glob("*.tmp")) == []
    assert export_fp16(source, tmp_path / "out" / "again.onnx").is_file()


def test_atomic_save_creates_parents_and_returns_path(tmp_path: Path) -> None:
    written = atomic_save(_graph(), tmp_path / "sub" / "model.onnx")
    assert written == tmp_path / "sub" / "model.onnx"
    assert onnx.load(str(written)).graph.name == "fp16_probe"


# --------------------------------------------------------------------------- batch


def test_specialize_batch_pins_dim0_only(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "dyn",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch_size", 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch_size", 3, "h", 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    source = _save(model, tmp_path / "dyn.onnx")
    out = specialize_batch(source, tmp_path / "b" / "static.onnx", 3)
    loaded = onnx.load(str(out))
    x_dims = loaded.graph.input[0].type.tensor_type.shape.dim
    y_dims = loaded.graph.output[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in x_dims] == [3, 3, 8, 8]
    assert y_dims[0].dim_value == 3 and y_dims[2].dim_param == "h"
    assert list(out.parent.glob("*.tmp")) == []


def test_specialize_batch_rejects_zero(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "m.onnx")
    with pytest.raises(ValueError, match="batch_size"):
        specialize_batch(source, tmp_path / "o.onnx", 0)
