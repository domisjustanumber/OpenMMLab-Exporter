# 0012 — Leave TF32 on

**Status:** accepted, 2026-10-20 (Dom); absorbed into [`AGENTS.md#export-and-accuracy-rules`](../../AGENTS.md#export-and-accuracy-rules), 2026-11-04 (main)

## Decision

ONNX evaluation uses onnxruntime's default CUDA settings, which enable TF32 on Ampere and later
GPUs. No code sets `use_tf32`.

## What TF32 does

TF32 rounds the inputs of fp32 convolutions and matmuls to a 10-bit mantissa, about 3
significant digits, and accumulates in fp32. cuDNN picks a convolution algorithm per input
shape, so with TF32 the results also vary slightly with batch size. PyTorch enables TF32 for
cuDNN convolutions by default too, so the PyTorch baselines ran with TF32 convolutions.

## Evidence

rtmdet-tiny, dense fp32 graph, batch 2 vs batch 1, 40 COCO images (`scripts/batch_tf32_check.py`):

| Setting | Max score diff | Max box diff (score > 0.3) |
|---|---|---|
| CUDA, TF32 on (default) | 4.7e-3 | 1.6 px |
| CUDA, TF32 off | 7.6e-6 | 0.0007 px |
| CPU | **0** | **0** |

AP is unaffected: dense tiny fp32 scored 0.4114 with TF32 on and 0.4113 with it off, against
PyTorch's 0.4112.

## Not repeated

- Batch-size differences in CUDA outputs are **TF32 noise, not an export bug**. Check on CPU,
  where batch N is bit-identical to batch 1.
- Box differences measured across all anchors look large (17 px). They come from junk
  low-score anchors, so compare only boxes with confident scores.
- fp16 is unaffected, because TF32 only applies to fp32 ops.
