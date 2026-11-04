# 0029 — Scorer parity: pycocotools (source) vs faster-coco-eval (ONNX)

**Status:** evidence, 2026-10-21 (plan D4, D22, P7); used by [0023](0023-source-pass-and-notes.md), 2026-11-04 (main)

## Question

The source pass is scored in the container with pycocotools, by the source library's own tool
(`tools/test.py`, D4). The ONNX passes are scored on the host by skellybench with faster-coco-eval
(D22). Does the change of scorer move AP, so that the fp32-vs-source ΔAP includes a scorer error?

## Method

The source predictions file of the full-dataset smoke run (rtmdet-person nano, batch 3, 4,998
images, 290,760 detections; run `20261021T170606Z-gerald`) was scored again with
`skellybench.score_columns(..., category_ids=[1])` against `instances_val2017.json`, and compared
with the pycocotools metrics that the container wrote for the same detections.

## Result

| Metric | pycocotools | faster-coco-eval | Difference |
|---|---|---|---|
| AP | 0.403257 | 0.403257 | 0.000000 |
| AP50 | 0.618852 | 0.618852 | 0.000000 |
| AP75 | 0.419154 | 0.419154 | 0.000000 |
| AR100 | 0.520637 | 0.520637 | 0.000000 |

The two scorers agree to 6 decimal places. The fp32-vs-source ΔAP therefore comes from the decode
difference ([0009](0009-detector-output-layout-and-decode.md)) and the export, not from the scorer.

## Same run, for context

| Subject | AP | Comparison |
|---|---|---|
| source (`tools/test.py`) | 0.4033 | published 0.403 (gate passes) |
| fp32 ONNX, CUDA | 0.4036 | vs source ΔAP +0.0004, ok (limit 0.005) |
| fp16 ONNX, CUDA | 0.4036 | vs fp32 ΔAP −0.0001, ok (limit 0.01) |

These agree with the pre-migration results ([0017](0017-person-detectors-only.md)).

## Consequence

The rtmdet-person fp32 `accuracy_notes` state the scorer parity as a measured value. The fp16 note
describes the fp16-vs-fp32 comparison instead, because both use the same decode and scorer.
