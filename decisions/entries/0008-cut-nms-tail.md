# 0008 — Cut mmdeploy's NMS tail off detector graphs

**Status:** accepted, 2026-10-20; superseded by [T05Z](T05Z-person-detectors-and-nms-cut.md), 2026-11-04 (main) · **Code:** `exporter/nms_cut.py`, called from `export_onnx.export_dynamic_fp32`.
The words "sigmoid class scores" (Decision, line 8) and the version rule "Bump it when the surgery
changes" (lines 19-20) are superseded in part by [0058](0058-yolox-person-export-only.md), 2026-10-28.

## Decision

After mmdeploy exports a detector, the host cuts the graph at the decoded boxes and the
sigmoid class scores, just before multiclass_nms's first `TopK`. The cached dynamic graph is
the cut one; batch specialization and fp16 conversion follow. The output layout is in
[0009](0009-detector-output-layout-and-decode.md).

- **Cut points are found by graph structure, not tensor names:**
  - scores: the input of the `ReduceMax` feeding the first `TopK`;
  - boxes: the one rank-3 float `[N, A, 4]` tensor produced before that `TopK` and consumed
    after it.
  Shapes are dynamic, so they are read by running the graph once on a zero input.
- `nms_cut.NmsCutError` is raised when the structure is missing, when the cut graph still
  contains `TopK`/`NonMaxSuppression`, or when an internal tensor already uses an output name.
- `export_onnx.DETECTOR_GRAPH_VERSION` ("nmscut1") is part of the dynamic-graph cache key.
  Bump it when the surgery changes.

## Why: the in-graph NMS costs AP

mmdeploy's RTMDet rewrite always appends multiclass_nms. With the caps described in
[0007](0007-upstream-configs-only.md), it drops candidates PyTorch keeps. Full COCO val2017,
fp32, onnxruntime CUDA, decoded the way mmdet decodes (`scripts/onnx_coco_eval.py`):

| Model | PyTorch AP / AR | Capped graph AP / AR | ΔAP |
|---|---|---|---|
| rtmdet-tiny | 0.4112 / 0.6053 | 0.4093 / 0.5964 | −0.0019 |
| rtmdet-xlarge | 0.5283 / — | 0.5256 / 0.6926 | −0.0027 |
| rtmdet-person-medium | 0.6255 / 0.7247 | 0.6141 / 0.6977 | **−0.0114** |

Person-medium's AR fell by 0.027. Crowded scenes lose people: with an NMS that suppresses
nothing, the 200-per-class limit fills with duplicate boxes of the same few people.

The cut graphs match PyTorch (`scripts/onnx_coco_eval_dense.py`, mmdet decode mode):
tiny **0.4113–0.4114**, person-medium **0.6255 / 0.7247**.

## Why: the in-graph NMS costs time

The graph's NMS does no suppression (IoU 1.0) yet dominated runtime. In an onnxruntime CUDA
profile of rtmdet-xlarge (`scripts/ort_placement.py`), `NonMaxSuppression` took **57%** of
inference time and the convolutions 31%. Every heavy op, NMS included, ran on CUDA; only tiny
shape ops sat on CPU.

RTX 3070, median of 200 COCO images, batch 1 (`scripts/bench_capped_vs_dense.py`):

| Model | Inference, capped | Inference, dense | Decode at 0.3, capped / dense | Total at 0.3 |
|---|---|---|---|---|
| tiny | 38.5 ms | 6.0 ms | 0.6 / 1.5 ms | 39.1 → 7.5 ms |
| xlarge | 68.2 ms | 36.3 ms | 0.6 / 1.6 ms | 68.8 → 37.9 ms |
| person-medium | 13.8 ms | 13.0 ms | 0.3 / 0.4 ms | 14.1 → 13.4 ms |

## Verification checks on the cut graphs

| Check | Result |
|---|---|
| Row count | 8400 at 640 (80² + 40² + 20²); 2100 at 320 (40² + 20² + 10²) |
| Boxes | `xyxy` in model-input pixels; all 16,000 rows the capped tiny graph emitted (200 × 80) appear in the dense output with identical box and score |
| Sigmoid | In the graph: the cut point is the `Sigmoid` output, and scores lie in [0, 1] |
| Dtypes | float32 for fp32 and fp16 artifacts (fp16 keeps fp32 I/O), batch 1, 2 and 4 |
| Batch | Cutting the dynamic graph keeps the dynamic batch dim; batch-specialized graphs are bit-identical to batch 1 on CPU |

## Not repeated

- `onnx.utils.extract_model` fails its own checker on untyped cut outputs; add `value_info`
  and use `utils.Extractor`.
- mmdeploy has no config switch for an NMS-free RTMDet end2end export: the `with_nms` flag
  exists only on the head rewrite.
- The old in-container ONNX eval (mmdeploy task processor) reported AP 0.005 for tiny. That was
  never traced, and the path was removed ([0010](0010-validation-split.md)). Don't chase it.
