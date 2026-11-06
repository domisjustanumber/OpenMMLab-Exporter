# RTMDet-person Decode Rules

This document uses ASD-STE100 Simplified Technical English.

## Two decoders by design

The family has two decoders. They are not copies of one rule. Each belongs to one pass:

| Decoder | Pass | Where | Rule source |
|---|---|---|---|
| mmdet decode | Source pass | Inside mmdet `tools/test.py`, in the Docker image | The upstream `test_cfg` and the mmdet head code |
| Sidecar NMS decode | fp32 and fp16 ONNX passes, and every consumer of the sidecar | `onnx_runtime/decode_nms.py` (ONNX Runtime `NonMaxSuppression`) | The sidecar `decode` block (decision 0009) |

Reason (D4): the source model is always scored by the benchmark tool of its own library. An
ONNX consumer does not have the mmdet code. It has only the sidecar. So the ONNX passes must use
what the sidecar declares. The comparison of the two passes then measures what a consumer gets.

Do not make the source pass use the sidecar decode. Do not make the ONNX passes use the mmdet decode.
`rtmdet_person/preprocess.py` and `onnx_runtime/preprocess.py` are independent copies of the
letterbox. A test compares them. If you change one, change the other in the same change.

## mmdet decode (source pass)

`identity.MMDET_TEST_CFG` records the settings. A test compares them with the upstream configs:

| Setting | Value |
|---|---|
| `nms_pre` | 1000 candidates for each feature level |
| `score_thr` | 0.05 |
| `nms.iou_threshold` | 0.6 |
| `max_per_img` | 100 |

mmdet keeps the top candidates of each feature level and clamps the boxes to the image before NMS.

## Sidecar NMS decode (ONNX passes)

The graph has no `TopK` and no `NonMaxSuppression` node ([ADR-T05Z](../decisions/entries/T05Z-person-detectors-and-nms-cut.md)). It outputs `boxes`
`[B, A, 4]` (xyxy, model-input pixels) and `scores` `[B, A]` (sigmoid already applied). `A` is 2100 at
320x320 and 8400 at 640x640. The decoder does these steps:

1. Candidates are the (row, class) pairs with `score > score_threshold`. The family has one class.
2. Per-class hard NMS suppresses IoU > `iou_threshold` (0.6). It uses the unclamped boxes in
   model-input pixels. The IoU has no "+1" pixel area.
3. Keep the top `post_nms_top_k` (100) survivors by score.
4. Unproject with the letterbox scale and padding. The pad is at the bottom and right.
5. Clamp the boxes to the source image.

The decoder filters at `max(nms.score_threshold, confidence threshold)` before the NMS. This gives the
same result as the spec order (NMS, then the final confidence filter), because a lower score cannot
suppress a higher score.

`nms_pre` is not in the sidecar decode. The spec cannot express it. Decision 0009 measured that
dropping it changes AP by +0.0001 on a COCO-80 model and by 0 on person-medium.

The values of the sidecar decode are in `model_report.decode_params()`:
`confidence_threshold_default` 0.7, `clamp_boxes` true, `nms` with IoU 0.6, score 0.05, top 100,
`class_agnostic` false.

`NmsDecoder` implements the decode steps of `post.det.selection.nms` and the shared steps of
`post.det.decode` that the `nms` mode uses
([ADR-H1EF](../decisions/entries/H1EF-host-code-passes-all-section-vectors.md)). It does not
validate the sidecar. It refuses a `score_activation` other than `none`, because the spec applies
`score_activation` only to the `class_logits` of `selection: top_k`.
It reads `class_id_map`, `class_id_base`, `is_person_only`, `person_class_id`, a
`detections` layout with `fields` (a score from `score_field` or from `scores_output`),
`class_agnostic: true`, the box formats `xywh` and `cxcywh`, the normalized box scales,
`min_box_size` and the other resize methods (`onnx_runtime/unprojection.py`).
Of these options, the family block uses only `class_id_base` 0, `is_person_only` true and
`person_class_id` 0. The block has no class source, so each detection gets `person_class_id` 0.
The scorer maps class 0 to COCO category 1. The class mapping drops come before the NMS.
`min_box_size` comes after the clamp and after `post_nms_top_k`.
`tests/test_decode_nms.py` compares the decoder with a copy of the decoder before these options.
With `decode_params()`, the boxes, the scores and the class ids are bit-identical.
`tests/test_decode_nms_vectors.py` holds the vector cases of the spec.

For class scores `[B, Q, C]` (a host layout that no family uses), a tie of equal scores now goes to
the lower row, then to the lower class, as the spec says. Before, it went to the lower class first.
When equal scores meet at the `post_nms_top_k` limit, this changes which detections stay, not only
their order. The rtmdet-person `[B, A]` path does not change.

## Letterbox

The letterbox is the mmdet test pipeline, not the stretch of the mmdeploy `pipeline.json`:

- `Resize(keep_ratio=True)`. The new size is `int(x + 0.5)` (`half_up`). The resize uses linear
  interpolation.
- Pad at the bottom and right (`top_left`) with value 114.
- Normalize with `imagenet_bgr`: BGR order, mean `(103.53, 116.28, 123.675)`, standard deviation
  `(57.375, 57.12, 58.395)`.

Decision 0009 shows why: the letterbox gives AP 0.449 and the stretch gives 0.437 (rtmdet-tiny, 500
images).

## Measured differences

| Comparison | Result | Decision |
|---|---|---|
| mmdet decode against sidecar decode, COCO-80 tiny | 0.4113 against 0.4114 AP | 0009 |
| mmdet decode against sidecar decode, person-medium | 0.0000 ΔAP | 0009 |
| Best class per row only (not allowed) | −0.0051 ΔAP | 0009 |
| pycocotools against faster-coco-eval, same detections | 0.000000 AP difference | 0029 |
| fp32 ONNX against source, nano b3 | +0.0004 (limit 0.005) | 0029 |
| fp16 ONNX against fp32, nano b3 | −0.0001 (limit 0.01) | 0029 |

Multi-label candidates are necessary: the decode must keep every (row, class) pair above the score
threshold. A best-class-per-row decode fails the fp32 limit.

## When you change a decoder

1. Read [ADR-T05Z](../decisions/entries/T05Z-person-detectors-and-nms-cut.md), [ADR-0009](../decisions/entries/0009-detector-output-layout-and-decode.md), [ADR-W9RE](../decisions/entries/W9RE-fps-and-stage-timings.md) and [ADR-0029](../decisions/entries/0029-scorer-parity.md).
2. Run a full COCO val2017 pass for nano and medium. The fp32 ONNX AP must stay within 0.005 of the
   source AP.
3. Update `ACCURACY_CONTRACT.md` and the notes in `model_report.py` if a measured value changes.
4. Add a decision entry with the new measurement.
