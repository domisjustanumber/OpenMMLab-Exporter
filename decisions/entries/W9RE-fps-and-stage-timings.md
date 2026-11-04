# W9RE — FPS and stage timings

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0018](0018-end-to-end-fps-with-onnx-nms.md) and
[ADR-0034](0034-stage-timings-and-dataset.md) in full. It changes no decision.

1. **End-to-end FPS.** The FPS of each ONNX artifact is end to end: preprocess, inference and
   postprocess (D8). The figures must stay comparable with NMS-free models such as YOLO26
   (Ultralytics-Exporter). The rule applies to each provider and mode. The
   [performance reports](../../pipeline/REPORT_CONTRACT.md#performance-reports-d8) section states
   the timing scope. The end-to-end figures
   (`images_per_second`, `ms_per_image`) come from the pass clock of
   `onnx_runtime.throughput.run_passes`. They do not depend on the stage names. The adapter
   `performance_notes` (D23) tell what the time includes.
2. **Stage boundaries.** The boundaries follow the Ultralytics validator. The batch transfer to the
   device is in preprocess. The model forward is in inference. The NMS is in postprocess. The
   [performance reports](../../pipeline/REPORT_CONTRACT.md#performance-reports-d8) section states
   `STAGE_DEFINITIONS` (the skellybench text) and the mode table. Also:
   - In `device` mode, preprocess uploads the input explicitly (`OrtValue.ortvalue_from_numpy`, then
     `bind_ortvalue_input`) and binds the outputs. Inference is `session.run_with_iobinding` only.
     Postprocess first copies the outputs to the host (`copy_outputs_to_cpu`).
   - When the binding device is `cpu` (the CPU and OpenVINO providers), the value stays on the host.
     Nothing is copied.
   - In `host` mode, inference holds the internal input and output copies of ONNX Runtime. The
     pipeline cannot split them out.
3. **Decode in postprocess.** Postprocess holds the sidecar NMS decode, the unprojection and the
   clamp ([ADR-TXP5](TXP5-dependencies-and-host-decoder.md), item 8). In the performance passes, the
   decode runs at the sidecar run-time default,
   `max(nms.score_threshold, decode.confidence_threshold_default)`. For `rtmdet-person` this is 0.7.
   The accuracy passes use the same decoder at confidence threshold 0
   ([accuracy reports](../../pipeline/REPORT_CONTRACT.md#accuracy-reports)).
   The [sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes)
   section states the filter before the NMS and why it gives the spec result.
   `tests/test_decode_nms.py` checks the decode against a numpy form of the spec rule.
4. **Stage providers, letterbox and "other".** The
   [performance reports](../../pipeline/REPORT_CONTRACT.md#performance-reports-d8) section also
   states `timing.stage_providers`, `timing.excluded_ms_per_image.letterbox` and the 10% bound of
   "other". [ADR-TXP5](TXP5-dependencies-and-host-decoder.md), item 9, gives the decode provider of
   each pass. Also:
   - The inference provider is the same text as `execution.provider.ep_name`.
   - The pages hide a stage provider that equals the pass provider.
   - `letterbox_batches` letterboxes each batch one time, before the passes. The letterbox value is
     the same for each mode and provider of one artifact.
   - When "other" goes above the bound, correct the stage boundaries.
5. **Accuracy and source timings.** The
   [accuracy reports](../../pipeline/REPORT_CONTRACT.md#accuracy-reports) section states the `host`
   reference timing of the ONNX passes (`ACCURACY_STAGE_DEFINITIONS`, no `excluded_ms_per_image`).
   It also states the source pass: each stage is `null`, with no `stage_providers`. The pipeline
   does not make up a split.
6. **Dataset blocks.** The
   [dataset blocks](../../pipeline/REPORT_CONTRACT.md#dataset-blocks-0034) section states
   `adapter.dataset(identity)`, the image selection of `pipeline.coco_dataset`, the join in
   `pipeline.accuracy.dataset_block` and the three report blocks. Also:
   - `evaluation()` keeps the settings that the passes share and compare. `dataset()` describes the
     data. The pipeline has no family branch for it.
   - `rtmdet-person` gives `coco-val2017`, split `val2017`, `instances_val2017.json`,
     `[{id: 1, name: "person"}]`.
   - In each export-only family (D6), `dataset()` raises `NotImplementedError`, as `evaluation()`
     does.
   - The model report block comes from `skellybench.blocks.build_model_dataset`.
   - The dataset fields do not change the source reuse key
     ([source pass reuse](../../pipeline/REPORT_CONTRACT.md#source-pass-reuse-d11)).

Gone from [ADR-0018](0018-end-to-end-fps-with-onnx-nms.md): the CPU-only timing (D8 times each
provider), the FPS formula as the sum of the three stages (the pass clock replaces it), old
report fields such as `speed_breakdown_ms` and the untimed pose postprocess (pose families have no
performance pass, D6).

Gone from [ADR-0034](0034-stage-timings-and-dataset.md): the removal of the pre-0.4.0 reports, the
`protocol_id` change and the totals `preprocess_ms`, `inference_ms` and `decode_ms`.

## Reason

[ADR-0034](0034-stage-timings-and-dataset.md) changed the report fields and the `device` stage
boundaries of [ADR-0018](0018-end-to-end-fps-with-onnx-nms.md). Neither entry gave the current
rules in full. The reasons stay in the superseded entries.

## Evidence

The measurements stay in [ADR-0018](0018-end-to-end-fps-with-onnx-nms.md) (NMS decode cost, CPU FPS)
and [ADR-0034](0034-stage-timings-and-dataset.md) (device and host parity, "other" share of each
provider).

## Not repeated

- Do not time the NMS at the validation threshold (Ultralytics `conf` 0.001). No run-time
  consumer runs that workload. The YOLO26 cost changes very little with the threshold. The RTMDet
  NMS cost does change.
- `rtmdet-person` normalizes with the ImageNet mean and std. YOLO26 only divides by 255. This is a
  model difference, not a measurement difference.
- Do not read a slow OpenVINO iGPU figure in [ADR-0034](0034-stage-timings-and-dataset.md) as an
  fp16 effect. Read [ADR-0037](0037-openvino-gpu-device-only.md) first.
