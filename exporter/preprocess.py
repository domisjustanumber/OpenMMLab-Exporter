"""Image preprocessing shared by sidecar generation and the ONNX FPS benchmark.

Parameters are derived from the exported model's mmdeploy ``pipeline.json`` when
available (single source of truth, never hardcoded model-specific constants),
with role-based fallbacks matching the mmdet/mmpose validation pipelines.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from exporter.models import CHANNEL_ORDER_BGR, CHANNEL_ORDER_RGB, RtmModelIdentity

_IMAGENET_MEAN = (123.675, 116.28, 103.53)  # RGB order, 0-255 scale
_IMAGENET_STD = (58.395, 57.12, 57.375)


@dataclass(frozen=True)
class Preprocessing:
    input_h: int
    input_w: int
    mean: tuple[float, float, float] = _IMAGENET_MEAN
    std: tuple[float, float, float] = _IMAGENET_STD
    bgr_to_rgb: bool = True
    keep_ratio: bool = True
    pad_value: float = 114.0
    resize_interpolation: str = "bilinear"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Preprocessing":
        return cls(
            input_h=int(data["input_h"]),
            input_w=int(data["input_w"]),
            mean=tuple(data.get("mean", _IMAGENET_MEAN)),
            std=tuple(data.get("std", _IMAGENET_STD)),
            bgr_to_rgb=bool(data.get("bgr_to_rgb", True)),
            keep_ratio=bool(data.get("keep_ratio", True)),
            pad_value=float(data.get("pad_value", 114.0)),
            resize_interpolation=str(data.get("resize_interpolation", "bilinear")),
        )


def fallback_preprocessing(identity: RtmModelIdentity) -> Preprocessing:
    """Role fallback matching mmdet/mmpose val pipelines (ImageNet stats, letterbox pad 114).

    Mean/std follow the model's channel order (BGR models carry BGR-ordered stats,
    as mmdet's RTMDet configs do). Identity-like objects without a family (the FPS
    benchmark's) keep the RGB default; channel order does not affect timing.
    """
    if getattr(identity, "channel_order", CHANNEL_ORDER_RGB) == CHANNEL_ORDER_BGR:
        return Preprocessing(
            input_h=identity.input_height,
            input_w=identity.input_width,
            mean=_IMAGENET_MEAN[::-1],
            std=_IMAGENET_STD[::-1],
            bgr_to_rgb=False,
        )
    return Preprocessing(input_h=identity.input_height, input_w=identity.input_width)


def load_preprocessing(
    pipeline_json: Path | None, identity: RtmModelIdentity
) -> Preprocessing:
    """Load preprocessing from the mmdeploy pipeline.json next to an export.

    Falls back to role defaults when the file is missing or unparsable.
    """
    if pipeline_json and Path(pipeline_json).is_file():
        try:
            return _from_pipeline_json(Path(pipeline_json), identity)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return fallback_preprocessing(identity)


def _from_pipeline_json(path: Path, identity: RtmModelIdentity) -> Preprocessing:
    doc = json.loads(path.read_text(encoding="utf-8"))
    transforms = _collect_transforms(doc)
    mean, std, to_rgb = _IMAGENET_MEAN, _IMAGENET_STD, True
    keep_ratio, pad_value, interp = True, 114.0, "bilinear"
    for transform in transforms:
        ttype = str(transform.get("type", "")).lower()
        if ttype == "normalize":
            mean = tuple(float(v) for v in transform.get("mean", mean))
            std = tuple(float(v) for v in transform.get("std", std))
            to_rgb = bool(transform.get("to_rgb", to_rgb))
        elif ttype == "resize":
            scale = transform.get("scale") or transform.get("size")
            if scale:
                keep_ratio = bool(transform.get("keep_ratio", keep_ratio))
                interp = str(transform.get("interpolation", interp)).lower()
        elif ttype == "pad":
            pad_val = transform.get("pad_val")
            if isinstance(pad_val, dict):
                pad_val = pad_val.get("img", pad_val)
            if isinstance(pad_val, (list, tuple)):
                pad_value = float(np.mean([float(v) for v in pad_val]))
            elif pad_val is not None:
                pad_value = float(pad_val)
    return Preprocessing(
        input_h=identity.input_height,
        input_w=identity.input_width,
        mean=mean,
        std=std,
        bgr_to_rgb=to_rgb,
        keep_ratio=keep_ratio,
        pad_value=pad_value,
        resize_interpolation=interp,
    )


def _collect_transforms(node, found: list | None = None) -> list:
    if found is None:
        found = []
    if isinstance(node, dict):
        if "type" in node and isinstance(node.get("type"), str):
            found.append(node)
        for value in node.values():
            _collect_transforms(value, found)
    elif isinstance(node, list):
        for item in node:
            _collect_transforms(item, found)
    return found


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------


def letterbox(image: np.ndarray, prep: Preprocessing) -> np.ndarray:
    """HWC uint8 -> HWC float32 RGB, resized (keep ratio) and padded to (input_h, input_w)."""
    h, w = image.shape[:2]
    if prep.keep_ratio:
        scale = min(prep.input_h / h, prep.input_w / w)
        new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    else:
        new_h, new_w = prep.input_h, prep.input_w
    pil = Image.fromarray(image)
    resample = Image.BILINEAR if prep.resize_interpolation != "nearest" else Image.NEAREST
    pil = pil.resize((new_w, new_h), resample=resample)
    canvas = np.full((prep.input_h, prep.input_w, 3), prep.pad_value, dtype=np.float32)
    canvas[:new_h, :new_w, :] = np.asarray(pil, dtype=np.float32)
    return canvas


def preprocess_array(image: np.ndarray, prep: Preprocessing) -> np.ndarray:
    """HWC uint8 image -> CHW float32 normalized tensor (model input).

    ``bgr_to_rgb`` records the model's channel contract (True = the training
    pipeline converts BGR sources to RGB, i.e. the model consumes RGB; False =
    the model consumes BGR, as mmdeploy writes when it folds the conversion
    into reversed mean/std). Source images here are always RGB, so BGR-contract
    models get their channels flipped.
    """
    canvas = letterbox(image, prep)
    if not prep.bgr_to_rgb:
        canvas = canvas[:, :, ::-1]
    canvas = (canvas - np.array(prep.mean, dtype=np.float32)) / np.array(
        prep.std, dtype=np.float32
    )
    return canvas.transpose(2, 0, 1).astype(np.float32)


def load_image(path: Path) -> np.ndarray:
    """Decode an image file to HWC uint8 (RGB)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))
