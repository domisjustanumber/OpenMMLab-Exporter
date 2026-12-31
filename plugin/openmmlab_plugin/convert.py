"""The convert step: from a checkpoint to the ONNX files, and the comparison of the two. It knows nothing about FreeMoCap."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime
import torch
from onnxruntime.transformers.float16 import convert_float_to_float16

from .checkpoint import Checkpoint, CheckpointError, PoseCheckpoint
from .networks import DETECTOR_OUTPUTS, POSE_OUTPUTS, DetectorNet, PoseNet, write_onnx

BATCH = 3  # the published form of a file that skellytracker can change to another batch size (static-batch-v1)
LIMIT = 1e-4  # of the fp32 file. The published models have 7e-6 or less.
HALF_LIMIT, HALF_SHARE = 0.05, 0.01  # of the fp16 file: at most 1 % of the values can differ more than 5 % of the largest value
HALF_LARGEST = 65504 / 2  # half of the largest fp16 number


@dataclass(frozen=True)
class Converted:
    """The ONNX files of one model."""

    files: dict[str, dict[str, str]]
    """For `fp32`, and for `fp16` when the model permits it: the `filename` and the `sha256`."""
    outputs: dict[str, np.ndarray]
    """The outputs of the fp32 file for the test batch. The first item is the picture of the user, when there is one."""
    difference: float
    """The largest difference of the fp32 file from the original network, as a part of the largest value."""


def build(checkpoint: Checkpoint, subject: int = 0) -> torch.nn.Module:
    """The network of the checkpoint. ``subject`` is the class index that a detector must find."""
    from mmengine.model import revert_sync_batchnorm
    from mmengine.registry import init_default_scope

    importlib.import_module(checkpoint.library + ".models")
    init_default_scope(checkpoint.library)
    models = importlib.import_module(checkpoint.library + ".registry").MODELS
    try:
        model = revert_sync_batchnorm(models.build(checkpoint.model))
        model.load_state_dict(checkpoint.weights, strict=True)
    except (RuntimeError, TypeError, ValueError, KeyError, AttributeError, AssertionError, MemoryError) as error:
        raise CheckpointError("The weights do not fit the settings of the model. Use the checkpoint and the config file of the same training run.") from error
    net = PoseNet(model) if isinstance(checkpoint, PoseCheckpoint) else DetectorNet(model, checkpoint.height, checkpoint.width, subject)
    return net.eval()


def convert(net: torch.nn.Module, checkpoint: Checkpoint, folder: Path, name: str, picture: np.ndarray | None = None) -> Converted:
    """Write the ONNX files into ``folder``, and compare each one with the original network. Raise when the fp32 file does not agree.

    The first item of the test batch is ``picture`` (an input tensor, 3 x height x width), and the others are noise.
    """
    names = POSE_OUTPUTS if isinstance(checkpoint, PoseCheckpoint) else DETECTOR_OUTPUTS
    batch = np.random.default_rng(0).uniform(-2, 2, (BATCH, 3, checkpoint.height, checkpoint.width)).astype(np.float32)
    if checkpoint.mean is None:
        batch = (batch + 2) * 63.75
    if picture is not None:
        batch[0] = picture
    with torch.no_grad():
        original = [t.numpy() for t in net(torch.from_numpy(batch))]

    full = folder / f"{name}_b{BATCH}_fp32.onnx"
    write_onnx(net, checkpoint.height, checkpoint.width, BATCH, full, names)
    outputs = _run(full, batch)
    if not (difference := largest_difference(original, outputs)) <= LIMIT:  # a NaN fails too
        raise CheckpointError("The converted model gives other results than the original model, so it was not imported.")
    files = {"fp32": full}
    if half_model := to_half(onnx.load(str(full)), batch):
        half = folder / f"{name}_b{BATCH}_fp16.onnx"
        onnx.save(half_model, str(half))
        if wrong_share(original, _run(half, batch)) <= HALF_SHARE:
            files["fp16"] = half
        else:
            half.unlink()
    return Converted(
        {precision: {"filename": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()} for precision, file in files.items()},
        dict(zip(names, outputs, strict=True)), difference)


def _run(model: Path | bytes, batch: np.ndarray, outputs: list[str] | None = None) -> list[np.ndarray]:
    session = onnxruntime.InferenceSession(model if isinstance(model, bytes) else str(model), providers=["CPUExecutionProvider"])
    return session.run(outputs, {"input": batch})


def largest_difference(original: list[np.ndarray], converted: list[np.ndarray]) -> float:
    """The largest difference of an output, as a part of its largest value.

    A detector gives very small scores for noise. The 0.01 keeps their rounding errors out of the result, and a wrong score still shows.
    """
    if [a.shape for a in original] != [b.shape for b in converted]:
        return float("inf")
    return float(np.max([np.abs(a - b).max() / (np.abs(a).max() + 0.01) for a, b in zip(original, converted, strict=True)]))


def wrong_share(original: list[np.ndarray], half: list[np.ndarray]) -> float:
    """The largest share of the values of an output that differ too much in fp16.

    One value proves nothing: two classes of a detector with almost the same score can change places, and the score is then 0.
    """
    return max(float(np.mean(~(np.abs(a - b) <= HALF_LIMIT * (np.abs(a).max() + 0.01)))) for a, b in zip(original, half, strict=True))


def to_half(model: onnx.ModelProto, batch: np.ndarray) -> onnx.ModelProto | None:
    """The fp16 form of the model, with float32 inputs and outputs. None when a number in it is too large for fp16."""
    # The squared sums in the head of RTMPose are larger than the largest fp16 number, so these nodes stay float32.
    kept = [node.name for node in model.graph.node if node.op_type in ("Pow", "ReduceSum")]
    if not _largest_number(model, kept, batch) <= HALF_LARGEST:
        return None
    half = convert_float_to_float16(model, keep_io_types=True, node_block_list=kept)
    _repair_casts(half.graph, kept)
    half.graph.ClearField("value_info")  # the change of the batch size (static-batch-v1) refuses the shapes that the converter wrote
    return half


def _repair_casts(graph: onnx.GraphProto, kept: list[str]) -> None:
    """Repair two faults of the converter. It puts each tensor between two kept nodes through fp16, where it can become infinite.
    And it writes the same Cast two times when two kept nodes read one tensor, which ONNX Runtime refuses."""
    def casts(kind: int) -> dict[str, str]:
        return {node.output[0]: node.input[0] for node in graph.node if node.op_type == "Cast" and node.attribute[0].i == kind}

    full = {name for node in graph.node if node.name in kept for name in node.output}
    down = {half: name for half, name in casts(onnx.TensorProto.FLOAT16).items() if name in full}
    back = {again: down[half] for again, half in casts(onnx.TensorProto.FLOAT).items() if half in down}
    unique: dict[bytes, None] = {}
    for node in graph.node:
        if node.output[0] in back:
            continue
        for i, name in enumerate(node.input):
            node.input[i] = back.get(name, name)
        unique[node.SerializeToString()] = None
    graph.ClearField("node")
    graph.node.extend(onnx.NodeProto.FromString(data) for data in unique)


def _largest_number(model: onnx.ModelProto, kept: list[str], batch: np.ndarray) -> float:
    """The largest absolute number that the fp16 form holds: each weight, and each inner tensor for this batch.

    It runs the fp32 model, because the CPU of ONNX Runtime calculates fp16 nodes in float32 and hides an overflow.
    """
    probe = onnx.shape_inference.infer_shapes(model)
    graph, float32 = probe.graph, onnx.TensorProto.FLOAT
    readers: dict[str, list[str]] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node.name)
    kinds = {v.name: v.type.tensor_type.elem_type for v in graph.value_info}
    # A tensor between two kept nodes stays float32.
    inner = [o for node in graph.node for o in node.output
             if kinds.get(o) == float32 and not (node.name in kept and all(r in kept for r in readers.get(o, ())))]
    for i, name in enumerate(inner):
        graph.node.append(onnx.helper.make_node("Abs", [name], [f"probe_{i}_abs"]))
        graph.node.append(onnx.helper.make_node("ReduceMax", [f"probe_{i}_abs"], [f"probe_{i}"], keepdims=0))
        graph.output.append(onnx.helper.make_tensor_value_info(f"probe_{i}", float32, []))
    weights = [np.abs(onnx.numpy_helper.to_array(w)).max(initial=0) for w in graph.initializer if w.data_type == float32]
    return float(np.max([*weights, *_run(probe.SerializeToString(), batch, [f"probe_{i}" for i in range(len(inner))])]))
