"""The test picture of the user: the input tensor of a model, and the result drawn on the picture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .checkpoint import Checkpoint, CheckpointError


def read(path: Path) -> np.ndarray:
    # `cv2.imread` cannot open a path with a letter such as é on Windows.
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise CheckpointError(f"{path.name} is not a picture that can be read.")
    return frame


def matrix(checkpoint: Checkpoint, frame: np.ndarray) -> np.ndarray:
    """From picture pixels to input pixels. A pose model gets the whole picture as the box of the subject."""
    height, width = frame.shape[:2]
    scale = min(checkpoint.width / width, checkpoint.height / height)
    if checkpoint.kind == "detector":
        return np.array([[scale, 0, 0], [0, scale, 0]], np.float64)
    scale /= checkpoint.expand_ratio
    return np.array([[scale, 0, checkpoint.width / 2 - scale * width / 2], [0, scale, checkpoint.height / 2 - scale * height / 2]], np.float64)


def tensor(checkpoint: Checkpoint, frame: np.ndarray) -> np.ndarray:
    pad = checkpoint.pad if checkpoint.kind == "detector" else 0
    warped = cv2.warpAffine(frame, matrix(checkpoint, frame), (checkpoint.width, checkpoint.height), borderValue=(pad,) * 3)
    pixels = (warped if checkpoint.color == "bgr" else warped[..., ::-1]).astype(np.float32)
    if checkpoint.mean is not None and checkpoint.std is not None:
        pixels = (pixels - np.array(checkpoint.mean, np.float32)) / np.array(checkpoint.std, np.float32)
    return pixels.transpose(2, 0, 1)


def draw(checkpoint: Checkpoint, frame: np.ndarray, outputs: list[Any], file: Path) -> None:
    """Draw the first item of the ONNX outputs on the picture, and write a PNG file."""
    m, canvas, radius = matrix(checkpoint, frame), frame.copy(), max(3, max(frame.shape[:2]) // 150)
    if checkpoint.kind == "pose":
        x, y = (o[0].argmax(-1) * size / o.shape[-1] for o, size in zip(outputs, (checkpoint.width, checkpoint.height), strict=True))
        points = [(round(float((a - m[0, 2]) / m[0, 0])), round(float((b - m[1, 2]) / m[1, 1]))) for a, b in zip(x, y, strict=True)]
        for a, b in checkpoint.links:
            cv2.line(canvas, points[a], points[b], (83, 200, 0), max(1, radius // 2), cv2.LINE_AA)
        for point in points:
            cv2.circle(canvas, point, radius, (235, 183, 0), -1, cv2.LINE_AA)
    else:
        boxes, scores = outputs[0][0], outputs[1][0]
        x1, y1, x2, y2 = (round(float(v / m[0, 0])) for v in boxes[scores.argmax()])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (83, 200, 0), radius)
    ok, data = cv2.imencode(".png", canvas)
    if not ok:
        raise CheckpointError("The result could not be drawn on the test picture.")
    file.write_bytes(data.tobytes())
