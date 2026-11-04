# 0013 — fp16 and static batches keep AP parity

**Status:** evidence, 2026-10-20; used by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main)

## Result

The dense (NMS-cut) graphs were built in pipeline order (dynamic graph → cut → specialize batch
→ `quantize.export_fp16`) and evaluated on full COCO val2017 with the mmdet decode, on CUDA
(`scripts/make_variants.py`, `scripts/onnx_coco_eval_dense.py`):

| Model | Precision | Batch | AP | PyTorch | ΔAP |
|---|---|---|---|---|---|
| tiny | fp32 | 1 | 0.4113 | 0.4112 | +0.0001 |
| tiny | fp32 | 2 | 0.4113 | 0.4112 | +0.0001 |
| tiny | fp16 | 1 | 0.4110 | 0.4112 | −0.0002 |
| xlarge | fp16 | 1 | 0.5279 | 0.5283 | −0.0004 |
| xlarge | fp16 | 2 | 0.5279 | 0.5283 | −0.0004 |
| person-medium | fp16 | 1 | 0.6253 | 0.6255 | −0.0002 |
| person-medium | fp16 | 4 | 0.6253 | 0.6255 | −0.0002 |

- fp16 costs at most 0.0004 AP, 25 times inside its 0.01 limit.
- Batch 2 and 4 change AP by 0.0000; AR moves by at most 0.0002.
- AR matches PyTorch within 0.0005 everywhere.

## Not repeated

- fp16 conversion clamps a few hundred tiny constants into fp16 range (23 for tiny, 186 for
  xlarge, 92 for person-medium). This is expected and harmless.
- fp16 artifacts keep float32 inputs and outputs (`keep_io_types=True`).
