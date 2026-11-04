# CT0V — Detector output and decode

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0009](0009-detector-output-layout-and-decode.md) in full. It changes no decision.

1. **Outputs.** Each `rtmdet-person` artifact has two float32 outputs: `boxes [B, A, 4]` and
   `scores [B, A]`. `boxes` are xyxy in model-input pixels (the letterbox canvas). `scores` are
   sigmoid-activated, with the one class axis removed. `A` is 2100 at 320 x 320 and 8400 at
   640 x 640. `rtmdet_person/contract.py` checks the layout. The host NMS cut makes this layout
   ([ADR-T05Z](T05Z-person-detectors-and-nms-cut.md), item 4).
   [ADR-0058](0058-yolox-person-export-only.md) stays accepted. It gives `yolox-person` the same
   `boxes` + `scores` layout, with its own sizes, row counts and score (its items 8 and 9).
2. **Output shapes in the sidecar.** The family `outputs[].shape` has `-1` for the batch and row
   dimensions: `boxes [-1, -1, 4]`, `scores [-1, -1]`. The row count changes with the input size. When a
   size has more than one batch, each batch entry adds `output_shapes` with the real shapes.
3. **Sidecar input.** `color_format: bgr`, `normalization: imagenet_bgr`, and `resize` with
   `method: letterbox`, `pad_position: top_left`, `rounding: half_up`, `pad_value: 114`,
   `interpolation: linear` (`rtmdet_person/preprocess.RESIZE`).
4. **Sidecar decode block.** `rtmdet_person/model_report.decode_params()` gives it:
   `selection: nms`, `boxes_output: boxes`, `scores_output: scores`, `box_format: xyxy`,
   `box_scale: pixel`, `class_id_base: 0`, `person_class_id: 0`, `is_person_only: true`,
   `confidence_threshold_default: 0.7`, `clamp_boxes: true`, and `nms` with `iou_threshold: 0.6`,
   `score_threshold: 0.05`, `class_agnostic: false`, `post_nms_top_k: 100`. The `nms` values are
   the upstream `test_cfg` of the person configs (`identity.NMS`). `tests/test_rtmdet_person.py`
   checks them, and compares `identity.MMDET_TEST_CFG` with the config text.
5. **Decode semantics.** The
   [sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes) section
   states the steps. Candidates are every (row, class) pair above the score threshold. A
   best-class-per-row decode is not allowed. The NMS is per class and uses the unclamped boxes. The
   clamp comes after the unprojection. The decoder filters at
   `max(nms.score_threshold, confidence threshold)` before the NMS
   ([ADR-W9RE](W9RE-fps-and-stage-timings.md), item 3). The one decoder is
   `onnx_runtime/decode_nms.py` ([ADR-TXP5](TXP5-dependencies-and-host-decoder.md), item 8).
6. **No `nms_pre`.** The sidecar decode has no `nms_pre`. The spec cannot express it. Only the
   mmdet decode of the source pass keeps it.
7. **Letterbox.** The [letterbox](../../rtmdet_person/DECODE_RULES.md#letterbox) is the mmdet test
   pipeline. The code holds it as constants. It does not come from the mmdeploy `pipeline.json`,
   which describes the stretch of the mmdeploy SDK. `rtmdet_person/preprocess.py` and
   `onnx_runtime/preprocess.py` are independent copies. A test compares them.
8. **Sidecar writer.** `rtmdet_person/sidecar.py` sets `schema_version` to `vNEXT`
   (`SCHEMA_VERSION`), the spec placeholder. The writer raises `SidecarError` when the outputs are
   not `boxes` + `scores`, or when the shapes are not `[batch, rows, 4]` and `[batch, rows]`.
   `capabilities["sidecar"]` is False, so the pipeline does not call the writer now
   ([ADR-0050](0050-no-sidecar-while-spec-pending.md)). The release version string and the
   `<stem>.preprocess.json` item are in [open work](../open-work.md).

Gone: the COCO-80 `rtmdet` rows (`class_logits [N, A, 80]`, NMS 0.65 / 0.001 / 300,
`score_activation: none`), removed by [ADR-T05Z](T05Z-person-detectors-and-nms-cut.md), item 1
(the generic `class_logits` path stays, item 7). Also gone: `exporter/nms_cut.py`,
`exporter/sidecar.py` (with `DETECTOR_RESIZE`) and `onnx_eval.SidecarDecoder`
([ADR-8RJP](8RJP-architecture-and-legacy-cutover.md), item 8), `models.FAMILY_NMS`, and the
torchvision GPU NMS of the host eval ([ADR-TXP5](TXP5-dependencies-and-host-decoder.md)). The code
in items 1 to 8 replaces them.

## Reason

[ADR-0009](0009-detector-output-layout-and-decode.md) names removed modules and the COCO-80 rows.
Later entries changed parts of it and did not supersede it. The kit process does not allow a
partial supersession. This entry states each rule that stays in its current form.

The reasons stay in [ADR-0009](0009-detector-output-layout-and-decode.md). In short: a consumer has
only the sidecar, so the ONNX passes decode as the sidecar declares. The source pass and the ONNX
passes use the same letterbox as the mmdet test pipeline.

## Evidence

The measurements stay in [ADR-0009](0009-detector-output-layout-and-decode.md): the AP of the
letterbox and the stretch, the full val2017 parity of the spec decode and the mmdet decode, the
best-class-per-row loss, and the effect of `nms_pre`. The
[measured differences](../../rtmdet_person/DECODE_RULES.md#measured-differences) table lists the
decode parity and the best-class-per-row loss.

## Not repeated

- Do not build the sidecar `input` from the mmdeploy `pipeline.json`.
- Do not restore the `dets` + `labels` layout of the deleted note
  `notes/sidecar-spec-companion-outputs.md`. The `boxes` + `scores` layout replaced it.
