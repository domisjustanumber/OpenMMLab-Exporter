"""ONNX Runtime sessions, preprocessing, decode, contract inspection and throughput timing.

This package owns the generic ONNX Runtime work. It has no model-family logic.
It does not import torch, skellybench, an adapter package or the legacy ``exporter`` package.
Callers pass plain data in and receive plain data back.
"""

from __future__ import annotations

from .contract import (
    assert_contract,
    assert_fixed_batch,
    assert_fixed_batch_model,
    check_contract,
    describe_model,
    graph_batch_size,
    graph_input_size,
    input_signature,
    load_model,
    match_output_roles,
    output_names,
    probe_initializer,
    read_metadata,
    tensor_inputs,
)
from .decode_nms import NmsDecoder, build_nms_decode_model
from .inference import input_name, run_feeds, run_raw
from .preprocess import (
    DEFAULT_RESIZE,
    LetterboxMeta,
    letterbox,
    load_image_bgr,
    make_normalizer,
    preprocess_batch,
    stack_batch,
)
from .providers import (
    MODES,
    PROVIDERS,
    PROVIDER_KEYS,
    ProviderResolution,
    ProviderSpec,
    provider_options,
    provider_spec,
    resolve_provider,
    sanitize_provider_options,
    unregister_provider,
)
from .session import SessionBundle, create_session, preload_dlls
from .throughput import DEFAULT_PROTOCOL, StageTimer, run_passes

__all__ = [
    "DEFAULT_PROTOCOL",
    "DEFAULT_RESIZE",
    "MODES",
    "PROVIDERS",
    "PROVIDER_KEYS",
    "LetterboxMeta",
    "NmsDecoder",
    "ProviderResolution",
    "ProviderSpec",
    "SessionBundle",
    "StageTimer",
    "assert_contract",
    "assert_fixed_batch",
    "assert_fixed_batch_model",
    "build_nms_decode_model",
    "check_contract",
    "create_session",
    "describe_model",
    "graph_batch_size",
    "graph_input_size",
    "input_name",
    "input_signature",
    "letterbox",
    "load_image_bgr",
    "load_model",
    "make_normalizer",
    "match_output_roles",
    "output_names",
    "preload_dlls",
    "preprocess_batch",
    "probe_initializer",
    "provider_options",
    "provider_spec",
    "read_metadata",
    "resolve_provider",
    "run_feeds",
    "run_passes",
    "run_raw",
    "sanitize_provider_options",
    "stack_batch",
    "tensor_inputs",
    "unregister_provider",
]
