"""The test picture of the user: the input tensor of a model, and the result drawn on the picture."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .checkpoint import Checkpoint, CheckpointError, PoseCheckpoint

GREEN, BLUE = (83, 200, 0), (235, 183, 0)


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
    if not isinstance(checkpoint, PoseCheckpoint):
        return np.array([[scale, 0, 0], [0, scale, 0]], np.float64)
    scale /= checkpoint.expand_ratio
    return np.array([[scale, 0, checkpoint.width / 2 - scale * width / 2], [0, scale, checkpoint.height / 2 - scale * height / 2]], np.float64)


def tensor(checkpoint: Checkpoint, frame: np.ndarray) -> np.ndarray:
    warped = cv2.warpAffine(frame, matrix(checkpoint, frame), (checkpoint.width, checkpoint.height), borderValue=(checkpoint.pad,) * 3)
    pixels = (warped if checkpoint.color == "bgr" else warped[..., ::-1]).astype(np.float32)
    if checkpoint.mean is not None and checkpoint.std is not None:
        pixels = (pixels - np.array(checkpoint.mean, np.float32)) / np.array(checkpoint.std, np.float32)
    return pixels.transpose(2, 0, 1)


def draw(checkpoint: Checkpoint, frame: np.ndarray, outputs: dict[str, np.ndarray], file: Path) -> str:
    """Draw the first item of the ONNX outputs on the picture, and write a PNG file. Return the title of the picture."""
    m, canvas, radius = matrix(checkpoint, frame), frame.copy(), max(3, max(frame.shape[:2]) // 150)

    def pixel(x: float, y: float) -> tuple[int, int]:
        return round(float((x - m[0, 2]) / m[0, 0])), round(float((y - m[1, 2]) / m[1, 1]))

    if isinstance(checkpoint, PoseCheckpoint):
        x, y = (outputs[name][0].argmax(-1) * side / outputs[name].shape[-1] for name, side in (("simcc_x", checkpoint.width), ("simcc_y", checkpoint.height)))
        points = [pixel(a, b) for a, b in zip(x, y, strict=True)]
        for a, b in checkpoint.links:
            cv2.line(canvas, points[a], points[b], GREEN, max(1, radius // 2), cv2.LINE_AA)
        for point in points:
            cv2.circle(canvas, point, radius, BLUE, -1, cv2.LINE_AA)
        title = "The points"
    else:
        scores = outputs["scores"][0]
        x1, y1, x2, y2 = outputs["boxes"][0][scores.argmax()]
        cv2.rectangle(canvas, pixel(x1, y1), pixel(x2, y2), GREEN, radius)
        title = f"The best box (confidence {scores.max():.2f})"
    ok, data = cv2.imencode(".png", canvas)
    if not ok:
        raise CheckpointError("The result could not be drawn on the test picture.")
    file.write_bytes(data.tobytes())
    return title
