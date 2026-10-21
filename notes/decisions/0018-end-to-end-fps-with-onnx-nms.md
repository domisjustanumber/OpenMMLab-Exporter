# 0018 — FPS is end to end, including the ONNX NMS decode

**Status:** accepted, 2026-10-20 (Dom) · **Code:** `exporter/benchmark.py`, `exporter/nms_decode.py`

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
[0016](0016-ingraph-nms-at-runtime-thresholds.md). The published reports for all 8 person artifacts were
regenerated with this definition (see the overview in `exports/`).
