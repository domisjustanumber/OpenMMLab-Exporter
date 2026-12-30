"""The convert step: from a checkpoint to an ONNX file, and the comparison of the two. It knows nothing about FreeMoCap."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

from .checkpoint import Checkpoint, CheckpointError

BATCH = 3  # the published form of a file that skellytracker can change to another batch size (static-batch-v1)
LIMIT = 1e-4  # of the largest value: 20 times the difference that the published models have


def build(checkpoint: Checkpoint, subject: int = 0) -> Any:
    """The network of the checkpoint. ``subject`` is the class index that a detector must find."""
    from mmengine.model import revert_sync_batchnorm
    from mmengine.registry import init_default_scope

    from .networks import DetectorNet, PoseNet

    library = "mmpose" if checkpoint.kind == "pose" else "mmdet"
    importlib.import_module(library + ".models")
    init_default_scope(library)
    model = revert_sync_batchnorm(importlib.import_module(library + ".registry").MODELS.build(checkpoint.model))
    try:
        model.load_state_dict(checkpoint.weights, strict=True)
    except RuntimeError as error:
        raise CheckpointError("The weights do not fit the settings of the model. Choose the config file of the same training run.") from error
    net = PoseNet(model) if checkpoint.kind == "pose" else DetectorNet(model, checkpoint.height, checkpoint.width, subject)
    return net.eval()


def convert(net: Any, checkpoint: Checkpoint, file: Path) -> str:
    """Write the ONNX file and return its SHA-256."""
    from .networks import DETECTOR_OUTPUTS, POSE_OUTPUTS, write_onnx

    file.parent.mkdir(parents=True, exist_ok=True)
    write_onnx(net, checkpoint.height, checkpoint.width, BATCH, file, POSE_OUTPUTS if checkpoint.kind == "pose" else DETECTOR_OUTPUTS)
    return hashlib.sha256(file.read_bytes()).hexdigest()


def compare(net: Any, checkpoint: Checkpoint, file: Path, picture: Any = None) -> list[Any]:
    """Run one batch in the original library and in ONNX Runtime. Return the ONNX outputs, and raise when they do not agree.

    The first item of the batch is ``picture`` (an input tensor, 3 x height x width), and the others are noise.
    """
    import numpy as np
    import onnxruntime
    import torch

    tensor = np.random.default_rng(0).uniform(-2, 2, (BATCH, 3, checkpoint.height, checkpoint.width)).astype(np.float32)
    if checkpoint.mean is None:
        tensor = (tensor + 2) * 63.75
    if picture is not None:
        tensor[0] = picture
    with torch.no_grad():
        original = [t.numpy() for t in net(torch.from_numpy(tensor))]
    session = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    converted = session.run(None, {"input": tensor})
    for a, b in zip(original, converted, strict=True):
        # `not (... <= ...)`: a NaN fails too.
        if a.shape != b.shape or not np.abs(a - b).max() <= LIMIT * max(1.0, np.abs(a).max()):
            raise CheckpointError("The converted model gives other results than the original model, so it was not imported.")
    return converted
