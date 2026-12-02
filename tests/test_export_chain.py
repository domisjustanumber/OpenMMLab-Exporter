"""Check the host part of the export chain: the file names, the adapters and the fp16 file."""

import importlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from openmmlab_exporter.export import chain
from openmmlab_exporter.families import FAMILIES, package_name


def test_file_name_follows_the_spec_form() -> None:
    assert chain.file_name("yolox-person", "m", 3, "fp16") == "yolox-person-m_b3_fp16.onnx"


def test_each_adapter_has_its_plain_values() -> None:
    for family in FAMILIES:
        adapter = importlib.import_module(package_name(family))
        assert adapter.MODEL_ID == family
        assert adapter.OUTPUTS
        for values in adapter.SIZES.values():
            assert values["url"].endswith(values["checkpoint"])
            assert len(values["sha256"]) == 64


def _tiny_model(path) -> None:
    weight = numpy_helper.from_array(np.ones((1, 3), np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("Add", ["input", "w"], ["out"])], "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])], [weight],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), str(path))


def test_fp16_keeps_float32_io_and_is_deterministic(tmp_path) -> None:
    src = tmp_path / "a_fp32.onnx"
    _tiny_model(src)
    chain.to_fp16(src, tmp_path / "a_fp16.onnx")
    chain.to_fp16(src, tmp_path / "b_fp16.onnx")
    model = onnx.load(str(tmp_path / "a_fp16.onnx"))
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert chain.sha256(tmp_path / "a_fp16.onnx") == chain.sha256(tmp_path / "b_fp16.onnx")
