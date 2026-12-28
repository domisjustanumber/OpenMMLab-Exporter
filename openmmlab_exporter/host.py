"""The published files of one family in the skellytracker host."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.processing.post.object_selection_nms import box_iou
from skellytracker.core.detectors.processing.pre.preprocess import preprocess_image
from skellytracker.core.eps import build_session
from skellytracker.core.model_spec.loader import load_sidecar

from openmmlab_exporter.families import adapter, sidecar_path
from openmmlab_exporter.sidecar.writer import SOURCE

# The pixels of cv2.warpAffine (OpenCV 5.1.0) depend on its number of threads, and a call gets fewer threads when another call runs.
_OPENCV = threading.Lock()


class HostModel:
    """The loaded sidecar of a family under the export root ``root``, with its files and its detectors."""

    def __init__(self, root: Path, family: str) -> None:
        self.root, self.adapter = root, adapter(family)
        self.path = sidecar_path(root, self.adapter)
        self.sidecar = load_sidecar(self.path, root, root)
        self.top_down = self.sidecar.keypoint is not None

    def file(self, size: str, precision: str) -> Path:
        return self.path.parent / self.sidecar.artifact(size, precision).filename

    def preprocess(self, size: str, items: list) -> tuple[np.ndarray, list]:
        """The fp32 input tensors of the ``(frame, roi)`` items, and the geometry of each. ``roi`` is None for a detector."""
        with _OPENCV:
            tensors, geometries = zip(*(preprocess_image(frame, self.sidecar, size, "fp32", roi) for frame, roi in items), strict=True)
        return np.stack(tensors), list(geometries)

    def detector(self, size: str, precision: str, ep: str):
        """The skellytracker detector. The user root needs the pinned version in the key."""
        key = f"{self.adapter.MODEL_ID}@{SOURCE['name']}=={SOURCE['version']}"
        return create_detector(key, execution_provider=ep, size=size, precision=precision, user_root=self.root)

    def run(self, size: str, precision: str, ep: str, tensors: np.ndarray) -> tuple[dict, int]:
        """The outputs of the published file on the EP, and the number of its nodes on the CPU EP."""
        session, report = build_session(str(self.file(size, precision)), execution_provider=ep)
        if report.used_ep != ep:
            raise RuntimeError(f"{size} {precision} ran on {report.used_ep}, not on {ep}")
        batch, names = self.sidecar.batching.batch, [o.name for o in session.get_outputs()]
        padded = np.concatenate([tensors, np.repeat(tensors[-1:], -len(tensors) % batch, axis=0)])
        parts = [session.run(None, {session.get_inputs()[0].name: padded[i:i + batch]}) for i in range(0, len(padded), batch)]
        return {n: np.concatenate(part)[:len(tensors)] for n, part in zip(names, zip(*parts), strict=True)}, report.cpu_nodes


def pair_rows(boxes_a: np.ndarray, boxes_b: np.ndarray) -> list[tuple[int, int, float]]:
    """``(row of a, row of b, IoU)`` of each pair, the largest IoU first. A row is in one pair or none, and each IoU is above 0."""
    if not len(boxes_a) or not len(boxes_b):
        return []
    overlap = box_iou(np.asarray(boxes_a, np.float64).T[..., None], np.asarray(boxes_b, np.float64))
    pairs, used_a, used_b = [], set(), set()
    for index in np.argsort(-overlap, axis=None, kind="stable"):
        a, b = (int(i) for i in np.unravel_index(index, overlap.shape))
        if overlap[a, b] > 0 and a not in used_a and b not in used_b:
            used_a.add(a), used_b.add(b)
            pairs.append((a, b, float(overlap[a, b])))
    return pairs
