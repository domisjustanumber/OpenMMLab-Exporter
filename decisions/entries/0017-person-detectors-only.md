# 0017 — Export only the person-only RTMDet detectors

**Status:** accepted, 2026-10-20 (Dom); superseded by [T05Z](T05Z-person-detectors-and-nms-cut.md), 2026-11-04 (main). The detector list (lines 7-9: only `rtmdet-person`) is
superseded in part by [0058](0058-yolox-person-export-only.md), 2026-10-28: `yolox-person` is a second
person detector family. The COCO-80 removal stays.

## Decision

The COCO-80 `rtmdet` family (tiny, small, medium, large, xlarge) is no longer exported. The
detectors are `rtmdet-person-nano` (320) and `rtmdet-person-medium` (640) in the
`rtmdet-person` family, plus RTMW for pose.

Removed:
- the registry entries (`RTMDET_COCO_MODELS`, `FAMILY_RTMDET` and its NMS settings);
- the five `rtmdet_{tiny,s,m,l,x}_8xb32-300e_coco.py` config shims, recorded in
  `CONFIG_SOURCES.md` → "Removed";
- the five COCO-80 checkpoints from the downloader, the checkout and the image (rebuilt with
  `--force`, 11 weights remain);
- the exported COCO-80 artifacts and sidecar.

## Context

- skellytracker needs person boxes for the top-down pose models. For the 80-class detectors,
  YOLO26 and RF-DETR give better accuracy at equal latency (see
  [0005](0005-dropped-models-unobtainable-weights.md)).
- The COCO-80 models were the reason for the heaviest parts of the NMS-free design. Their
  `class_logits [N, A, 80]` output needs `class_logits` with `selection: nms`, which the
  skellytracker spec does not yet allow ([0009](0009-detector-output-layout-and-decode.md)). They
  also made the 0.001-threshold decode cost about 70–400 ms per image
  ([0009](0009-detector-output-layout-and-decode.md)), and in-graph NMS costs 9–11 ms on CUDA
  ([0016](0016-ingraph-nms-at-runtime-thresholds.md)).
- The person family's layout (`boxes` + `scores`, `selection: nms` with `scores_output`) needs
  only the spec's row-count change.

## What stays

- **The generic code paths stay**, so a multi-class family could be added back:
  `exporter/nms_cut.py` still emits `class_logits` for graphs with more than one class
  (covered by synthetic-graph tests), and `onnx_eval.SidecarDecoder` still decodes
  `class_logits_output`.
- **The COCO-80 measurements in 0008, 0009 and 0012–0016 stay valid as evidence**. They
  established the NMS-cut, decode and TF32 decisions the person family relies on.
- The scorer's COCO-80 category-mapping fix and tests ([0001](0001-coco-scorer-category-mapping.md))
  stay, because the scorer is generic.

## Person artifacts after this change (full COCO val2017, person AP)

| Artifact | PyTorch AP | ONNX AP | ΔAP | ONNX AR |
|---|---|---|---|---|
| `rtmdet-person-nano_b1_fp32.onnx` | 0.4033 | 0.4036 | +0.0003 | 0.5211 |
| `rtmdet-person-nano_b1_fp16.onnx` | 0.4033 | 0.4035 | +0.0002 | 0.5206 |
| `rtmdet-person-nano_b2_fp32.onnx` | 0.4033 | 0.4036 | +0.0004 | 0.5211 |
| `rtmdet-person-nano_b2_fp16.onnx` | 0.4033 | 0.4036 | +0.0003 | 0.5204 |
| `rtmdet-person-medium_b1_fp32.onnx` | 0.6255 | 0.6255 | +0.0000 | 0.7248 |
| `rtmdet-person-medium_b1_fp16.onnx` | 0.6255 | 0.6254 | −0.0001 | 0.7245 |
| `rtmdet-person-medium_b2_fp32.onnx` | 0.6254 | 0.6255 | +0.0001 | 0.7249 |
| `rtmdet-person-medium_b2_fp16.onnx` | 0.6254 | 0.6253 | −0.0001 | 0.7243 |

All are in `exports/detectors/object_detectors/rtmdet-person/`, described by
`rtmdet-person.yaml`. The overview is `exports/report-overview-20261021T004026Z.*`.

## Follow-up worth reconsidering

The CUDA torch + torchvision dependency ([0014](0014-dependencies-onnxruntime-gpu-torch.md)) was
justified by the COCO-80 decode at 0.001. The person decode at 0.05 costs about 0.6 ms per image,
so a torch-free host NMS (CPU, or onnxruntime's `NonMaxSuppression`, which costs nothing
measurable for one class in [0016](0016-ingraph-nms-at-runtime-thresholds.md)) would now be
enough. Dropping torch would save about 3 GB of install.
