# 0003 — RTMW input height and width

**Status:** accepted, 2026-10-20; superseded by [5MH4](5MH4-pose-family-contracts.md), 2026-11-04 (main) · **Commit:** `6bc04fd`

## Decision

OpenMMLab names sizes H×W ("256x192" means H=256, W=192), but its configs write sizes as
**(w, h)**: mmpose `codec.input_size=(192, 256)` and mmdeploy `onnx_config.input_shape=[192, 256]`.

- `RtmModelIdentity.input_height` / `input_width` are true H and W: 256×192 → H 256, W 192;
  384×288 → H 384, W 288. The ONNX input is `[N, 3, 256, 192]`.
- `exporter/worker/export_fp32.py` passes mmdeploy `onnx_input_shape(h, w) == (w, h)`.

## Context

The registry stored the sizes transposed, and the export worker transposed them back. The two
mistakes cancelled out for the graph itself, but the sidecar, preprocessing and benchmark used
the wrong size. Both had to be fixed together.

## Guard

`tests/test_models.py::test_input_size_matches_configs_width_height_order` checks every model
against its deploy config and, for RTMW, against the mmpose codec `input_size`. It fails if
either half of the pair is wrong on its own.

## Open

No RTMW model has been exported since the fix. Confirm `[N, 3, 256, 192]` on the first real
RTMW graph.
