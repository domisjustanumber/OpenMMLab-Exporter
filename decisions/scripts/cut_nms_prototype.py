"""Cut mmdeploy's RTMDet NMS tail off an exported graph, leaving dense decoded outputs.

usage: cut_nms.py <in.onnx> <out.onnx>

mmdeploy's RTMDet rewrite computes `bboxes` [N, A, 4] (xyxy, input pixels) and sigmoid
`scores` [N, A, C], then always appends multiclass_nms (pre-NMS TopK on the per-anchor
max score, NonMaxSuppression, post-NMS TopK/sort). This keeps everything up to those two
tensors and drops the rest, renaming them `boxes` and `scores`.

Cut points are found structurally, not by name:
- scores: the input of the ReduceMax feeding the first TopK (multiclass_nms's pre_top_k);
- boxes: the [N, A, 4] tensor produced before that TopK and gathered after it.
"""

import sys

import onnx
from onnx import helper, shape_inference, utils

src, dst = sys.argv[1], sys.argv[2]
model = shape_inference.infer_shapes(onnx.load(src))
graph = model.graph
nodes = list(graph.node)
shapes = {
    v.name: [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]
    for v in list(graph.value_info) + list(graph.input) + list(graph.output)
}
producer = {out: i for i, n in enumerate(nodes) for out in n.output}

topk_index = next(i for i, n in enumerate(nodes) if n.op_type == "TopK")
reduce_max = nodes[producer[nodes[topk_index].input[0]]]
assert reduce_max.op_type == "ReduceMax", reduce_max.op_type
scores_name = reduce_max.input[0]

before = {out for n in nodes[:topk_index] for out in n.output}
crossing = sorted({x for n in nodes[topk_index + 1:] for x in n.input if x in before})

# Graph dims are dynamic, so static shape inference cannot resolve these: run the graph
# once with every crossing tensor exposed and read the real shapes.
import numpy as np
import onnxruntime as ort

probe = onnx.load(src)
existing = {o.name for o in probe.graph.output}
for name in crossing:
    if name not in existing:
        probe.graph.output.append(onnx.ValueInfoProto(name=name))
in_dims = [d.dim_value or 1 for d in probe.graph.input[0].type.tensor_type.shape.dim]  # dynamic batch -> 1
session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
values = dict(zip(crossing, session.run(crossing, {graph.input[0].name: np.zeros(in_dims, np.float32)})))
boxes_candidates = [
    name for name, v in values.items()
    if name != scores_name and v.dtype == np.float32 and v.ndim == 3 and v.shape[-1] == 4
]
assert len(boxes_candidates) == 1, boxes_candidates
boxes_name = boxes_candidates[0]
assert values[boxes_name].shape[:2] == values[scores_name].shape[:2]
print("scores:", scores_name, values[scores_name].shape)
print("boxes: ", boxes_name, values[boxes_name].shape)

input_name = graph.input[0].name
batch_dim = graph.input[0].type.tensor_type.shape.dim[0]
batch = batch_dim.dim_value if batch_dim.HasField("dim_value") else batch_dim.dim_param
anchors, classes = values[scores_name].shape[1], values[scores_name].shape[2]

# The cut tensors carry no value_info (their dims are dynamic), which the Extractor needs
# to type the new outputs, so declare them from the probed shapes first.
source = onnx.load(src)
source.graph.value_info.extend([
    helper.make_tensor_value_info(boxes_name, onnx.TensorProto.FLOAT, [batch, anchors, 4]),
    helper.make_tensor_value_info(scores_name, onnx.TensorProto.FLOAT, [batch, anchors, classes]),
])
cut = utils.Extractor(source).extract_model([input_name], [boxes_name, scores_name])
for old, new in ((boxes_name, "boxes"), (scores_name, "scores")):
    cut.graph.node.append(helper.make_node("Identity", [old], [new]))
del cut.graph.output[:]
cut.graph.output.extend([
    helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [batch, anchors, 4]),
    helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [batch, anchors, classes]),
])
onnx.checker.check_model(cut)
onnx.save(cut, dst)
ops = {}
for n in cut.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print("removed ops present:", {k: v for k, v in ops.items() if k in ("TopK", "NonMaxSuppression")})
print("outputs:", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in cut.graph.output])
