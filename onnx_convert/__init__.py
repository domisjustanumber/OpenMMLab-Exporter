"""Generic ONNX graph conversion: fp16 conversion and batch specialization.

This package has no model-family logic. It does not import torch, skellybench, report code,
an adapter package or the ``exporter`` package.
"""

from __future__ import annotations

from .batch import specialize_batch
from .fp16 import (
    FP16_CONVERSION_PARAMS,
    FP16_CONVERSION_VERSION,
    atomic_save,
    convert_fp16_model,
    convert_fp16_model_with_record,
    export_fp16,
    export_fp16_with_record,
    read_fp16_conversion_version,
)

__all__ = [
    "FP16_CONVERSION_PARAMS",
    "FP16_CONVERSION_VERSION",
    "atomic_save",
    "convert_fp16_model",
    "convert_fp16_model_with_record",
    "export_fp16",
    "export_fp16_with_record",
    "read_fp16_conversion_version",
    "specialize_batch",
]
