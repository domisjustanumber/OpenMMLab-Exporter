"""Select the ONNX Runtime decoder that an adapter names.

This module uses ASD-STE100 Simplified Technical English.

An adapter names its decoder with ``onnx_decode(identity) -> {"key", "params"}``. ``params`` is the
sidecar ``object.decode`` block. An optional ``classes`` holds ``object.classes``. Without it, the
decoder uses one class. This module maps the key to a decoder in ``onnx_runtime``. The pipeline then
decodes the ONNX passes as the sidecar declares (decision 0009). A key without a decoder raises
:class:`UnknownDecoderError`. The caller writes an ``error`` report for it.

A decoder is a function ``(outputs, metas) -> [(boxes_xyxy, scores, class_indices), ...]``, one
tuple for each image. ``outputs`` maps the graph output names to arrays. ``metas`` are the letterbox
metadata of the images. The boxes are in source-image pixels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from onnx_runtime.decode_nms import NmsDecoder

Decoded = list[tuple[np.ndarray, np.ndarray, np.ndarray]]
Decoder = Callable[[Mapping[str, np.ndarray], Sequence[Any]], Decoded]


class UnknownDecoderError(RuntimeError):
    """``onnx_runtime`` has no decoder for the key that the adapter names."""


def _nms_boxes_scores(
    params: Mapping[str, Any],
    *,
    provider: str,
    device_id: int,
    output_ranks: Mapping[str, int],
    confidence_threshold: float | None,
    classes: Sequence[Any] | None = None,
) -> Decoder:
    boxes_name = str(params["boxes_output"])
    scores_name = str(params.get("class_logits_output") or params["scores_output"])
    decoder = NmsDecoder(
        params,
        score_rank=int(output_ranks.get(scores_name, 2)),
        classes=classes,
        confidence_threshold=confidence_threshold,
        provider=provider,
        device_id=device_id,
    )

    def decode(outputs: Mapping[str, np.ndarray], metas: Sequence[Any]) -> Decoded:
        return decoder(outputs[boxes_name], outputs[scores_name], metas)

    return decode


DECODERS: dict[str, Callable[..., Decoder]] = {"nms_boxes_scores": _nms_boxes_scores}


def build_decoder(
    onnx_decode: Mapping[str, Any],
    *,
    provider: str,
    device_id: int = 0,
    output_ranks: Mapping[str, int] | None = None,
    confidence_threshold: float | None = None,
) -> Decoder:
    """Return the decoder for ``adapter.onnx_decode(identity)``.

    Args:
        onnx_decode: ``{"key", "params"}`` from the adapter, with an optional ``classes``.
        provider: the provider key of the pass. The decode graph runs on it.
        output_ranks: the rank of each graph output, from the session.
        confidence_threshold: the run-time threshold. ``None`` uses the sidecar default. An
            accuracy pass gives ``0.0``, so only the NMS ``score_threshold`` filters.
    """
    key = str(onnx_decode.get("key"))
    factory = DECODERS.get(key)
    if factory is None:
        raise UnknownDecoderError(f"onnx_runtime has no decoder for key {key!r}")
    return factory(
        dict(onnx_decode.get("params") or {}),
        provider=provider,
        device_id=device_id,
        output_ranks=dict(output_ranks or {}),
        confidence_threshold=confidence_threshold,
        classes=onnx_decode.get("classes"),
    )


def decoder_provider(provider: str) -> str:
    """Return the provider of the decode graph for a pass on *provider*.

    The decode graph runs on CPU or CUDA. A TensorRT RTX pass decodes on CUDA (the same GPU). An
    OpenVINO pass decodes on CPU. The performance record stores the decode provider.
    """
    if provider in ("cpu", "cuda"):
        return provider
    return "cuda" if provider == "tensorrt_rtx" else "cpu"


__all__ = ["DECODERS", "Decoded", "Decoder", "UnknownDecoderError", "build_decoder", "decoder_provider"]
