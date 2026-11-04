# 0018 — FPS is end to end, including the ONNX NMS decode

**Status:** accepted, 2026-10-20 (Dom); superseded by [W9RE](W9RE-fps-and-stage-timings.md), 2026-11-04 (main) · **Code:** `exporter/benchmark.py`, `exporter/nms_decode.py`

## Decision

The report FPS for every ONNX artifact is **end to end** and directly comparable with NMS-free models such as
YOLO26 from Ultralytics-Exporter:

```text
FPS = 1000 / (preprocess + inference + postprocess)     per image, CPU onnxruntime
```

These are the same three stages, and the same formula, Ultralytics-Exporter uses: `yolo_report.extract_validation_metrics`
sums Ultralytics' validator `speed` dict. Stage boundaries follow Ultralytics' validator:

| Stage | Ultralytics validator (YOLO26) | This repo |
|---|---|---|
| letterbox | in the dataloader, **not timed** | timed separately as `letterbox_ms_per_image`, **excluded** from FPS |
| preprocess | batch to device, `/255` float | sidecar normalization (`imagenet_bgr`) and NCHW stacking |
| inference | model forward | ONNX session run (CPU provider) |
| postprocess | `non_max_suppression(..., end2end=True)`: a threshold/top-k over the head's 300 rows | the sidecar's `selection: nms` decode with onnxruntime's `NonMaxSuppression` (`exporter/nms_decode.py`) + unprojection |

- **Threshold:** postprocess runs at the sidecar's runtime default,
  `max(nms.score_threshold, decode.confidence_threshold_default)`, which is 0.7 for `rtmdet-person`. Filtering at
  the final threshold before NMS gives exactly the same detections as the spec's order (NMS, then the confidence
  filter), because a lower-scoring box can never suppress a higher-scoring one. `tests/test_nms_decode.py` checks
  this.
- **The NMS decode** is the one skellytracker is planned to use: a small ONNX graph with the standard
  `NonMaxSuppression` op, thresholds fed at run time, then numpy unprojection and clamping. It is checked against
  a plain numpy implementation of the spec's NMS rule (per-class, suppress IoU > threshold, no "+1" area).
- Reports carry `speed_breakdown_ms`, `letterbox_ms_per_image`, `postprocess_scope`, `nms_score_threshold` and
  `detections_per_image` under `performance.converted`. A report note ("FPS is end to end") states the
  definition.
- Pose models have no NMS. Their postprocess (SimCC decode) is not timed yet, and `postprocess_scope` says so.

## Remaining differences from the Ultralytics numbers

- **Threshold.** Ultralytics' validator postprocesses at its `conf` (0.001 by default). For YOLO26's NMS-free head
  that is a filter over 300 rows, so its cost barely changes with the threshold. Timing RTMDet's NMS at 0.001
  would instead measure a validation-only workload that no runtime consumer runs.
- **Preprocess work.** RTMDet normalizes with ImageNet mean/std on the host. YOLO26 only divides by 255. That is a
  real difference between the models, not between the measurements.
- **Runtime.** Ultralytics times through its own `AutoBackend`; this repo calls onnxruntime directly. Both run on
  CPU.

## Evidence

CPU, 200 COCO val2017 images, batch 1, fp32, ms per image:

| Artifact | preprocess | inference | postprocess (NMS) | letterbox (excluded) | FPS |
|---|---|---|---|---|---|
| `rtmdet-person-nano_b1_fp32` | 1.86 | 4.30 | **0.14** | 0.20 | 158.9 |
| `rtmdet-person-medium_b1_fp32` | 6.61 | 65.38 | **0.24** | 0.46 | 13.8 |

The NMS decode costs a fraction of a millisecond at the runtime threshold, consistent with
[0016](0016-ingraph-nms-at-runtime-thresholds.md).

All 8 person reports regenerated with this definition (overview `exports/report-overview-20261021T014451Z.*`;
CPU, 200 COCO images, ms per image):

| Artifact | ONNX AP (ΔAP) | preprocess | inference | postprocess (NMS) | FPS |
|---|---|---|---|---|---|
| `rtmdet-person-nano_b1_fp32` | 0.4036 (+0.0003) | 1.89 | 4.44 | 0.13 | 155.0 |
| `rtmdet-person-nano_b1_fp16` | 0.4035 (+0.0002) | 2.00 | 3.95 | 0.32 | 159.6 |
| `rtmdet-person-nano_b2_fp32` | 0.4036 (+0.0004) | 1.90 | 2.90 | 0.12 | 203.5 |
| `rtmdet-person-nano_b2_fp16` | 0.4036 (+0.0003) | 1.90 | 3.05 | 0.11 | 197.5 |
| `rtmdet-person-medium_b1_fp32` | 0.6255 (+0.0000) | 6.71 | 66.62 | 0.28 | 13.6 |
| `rtmdet-person-medium_b1_fp16` | 0.6254 (−0.0001) | 6.80 | 67.25 | 0.28 | 13.5 |
| `rtmdet-person-medium_b2_fp32` | 0.6255 (+0.0001) | 6.63 | 66.45 | 0.16 | 13.7 |
| `rtmdet-person-medium_b2_fp16` | 0.6253 (−0.0001) | 6.73 | 68.21 | 0.17 | 13.3 |

fp16 doesn't speed up CPU inference: the CPU provider computes these graphs in fp32 anyway.
