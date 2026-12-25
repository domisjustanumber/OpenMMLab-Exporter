"""The tensor pairs and the largest values of ``fp16_handover_check.py``, on a graph with one large sum.

    PYTHONPATH=".;decisions/scripts" uv run pytest decisions/scripts/tests
"""
import numpy as np
import onnx
from fp16_handover_check import LIMIT, largest, twins
from onnx import TensorProto, helper
from onnxconverter_common import float16


def graph(nodes, one=TensorProto.FLOAT):
    ends = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [3, 2]) for n in "xy"]
    graph = helper.make_graph(nodes, "g", ends[:1], ends[1:], [helper.make_tensor("one", one, [1], [1.0])])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)


ADD, BIG, ROOT = (helper.make_node(op, i, [o], o) for op, i, o in (("Add", ["x", "one"], "a"), ("Mul", ["a", "a"], "b"), ("Sqrt", ["b"], "y")))


def value(half):
    full, tensors = graph([ADD, BIG, ROOT]), np.full((4, 2), 199, np.float32)
    pairs = twins(full, half)
    assert pairs and None not in pairs.values()
    return max(largest(full, tensors, set(pairs.values())).values())


def test_a_large_value_fails_when_its_tensor_is_float16():
    plain = float16.convert_float_to_float16(graph([ADD, BIG, ROOT]), keep_io_types=True)
    assert value(plain) == 40000 > LIMIT
    # The converter casts to float16 between two nodes of the block list, so the list alone does not repair this graph.
    assert value(float16.convert_float_to_float16(graph([ADD, BIG, ROOT]), keep_io_types=True, node_block_list=["b", "y"])) == 40000


def test_a_large_value_passes_when_its_tensor_stays_float32():
    down, up = helper.make_node("Cast", ["x"], ["x_cast"], to=TensorProto.FLOAT16), helper.make_node("Cast", ["a"], ["a_cast"], to=TensorProto.FLOAT)
    nodes = [down, helper.make_node("Add", ["x_cast", "one"], ["a"]), up, helper.make_node("Mul", ["a_cast", "a_cast"], ["b"]), ROOT]
    assert value(graph(nodes, TensorProto.FLOAT16)) == 200 <= LIMIT
