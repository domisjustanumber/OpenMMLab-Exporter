# 0034 — Stage timings, stage providers and the dataset blocks

**Status:** accepted, 2026-10-21 (resume plan stage A, skellybench 0.4.0) · **Code:** `pipeline/benchmark.py`,
`pipeline/accuracy.py`, `pipeline/reports.py`, `pipeline/family.py`, `rtmdet_person/model_report.py`

## Decision

### Stage boundaries

Each performance record has `timing.stages_ms_per_image = {preprocess, inference, postprocess}`.
The protocol records the text of each stage in `protocol.stage_definitions[mode][stage]`.
`pipeline.benchmark.STAGE_DEFINITIONS` holds the skellybench reference text without changes.

| Mode | preprocess | inference | postprocess |
|---|---|---|---|
| `device` | Normalization and NCHW stacking, the IO binding set-up, and an explicit host-to-device copy of the input (`OrtValue.ortvalue_from_numpy`, then `bind_ortvalue_input`). The outputs are bound here too. | `session.run_with_iobinding` only. | `copy_outputs_to_cpu`, then the sidecar decode (NMS, unprojection, clamping). |
| `host` | Normalization and NCHW stacking. | `session.run` only, with the internal input and output copies of ONNX Runtime. | The sidecar decode. |
| both | The letterbox is excluded and timed separately. | | |

Reasons:

- The Ultralytics validator is the reference of [0018](0018-end-to-end-fps-with-onnx-nms.md). It puts
  the batch transfer to the device in preprocess, the model forward in inference, and the NMS in
  postprocess. The same boundaries keep the figures comparable with YOLO26 from Ultralytics-Exporter.
- Before this decision, the device-mode `inference` held the IO binding set-up, the input copy and the
  output copy. The explicit upload moves the device copies into preprocess and postprocess. Then
  `inference` is the session run only in device mode.
- When the binding device is `cpu` (the CPU and OpenVINO providers), the `OrtValue` stays on the host.
  Nothing is copied, and the boundaries do not change.
- In host mode, ONNX Runtime does the copies inside `session.run`. The pipeline cannot split them out,
  so the host definition says that `inference` holds them.
- The end-to-end figures (`images_per_second`, `ms_per_image`) come from the pass clock of
  `onnx_runtime.throughput.run_passes`. They do not depend on the stage names.

### Stage providers

`timing.stage_providers` names the execution provider of each stage:

- `preprocess`: `null`. The work runs in numpy on the host and uses no execution provider.
- `inference`: the EP name of the session, the same text as `execution.provider.ep_name`. The pages
  hide a stage provider that equals the provider of the pass.
- `postprocess`: the EP name of the decode graph (`pipeline.decoders.decoder_provider`). A TensorRT RTX
  pass decodes on `CUDAExecutionProvider`. An OpenVINO pass decodes on `CPUExecutionProvider`. The pages
  show these two, because they differ from the provider of the pass.

### Excluded letterbox time

`letterbox_batches` times each letterbox call before the passes. The image load is not in that time.
Each performance record has `timing.excluded_ms_per_image = {"letterbox": <ms per image>}`.
The value is the same for each mode and provider of one artifact, because the letterbox runs one time.

### Accuracy passes

- The ONNX accuracy passes write a reference timing in `host` mode with their own definitions
  (`pipeline.accuracy.ACCURACY_STAGE_DEFINITIONS`), given to `accuracy_protocol(stage_definitions=...)`.
  In that pass, preprocess also holds the image load and the letterbox. Postprocess also holds the
  conversion of the detections into prediction columns. The pass writes no `excluded_ms_per_image`,
  because its protocol has no excluded stage. This timing is not a performance benchmark.
- The source pass (`tools/test.py` in the container) gives one wall time only. It writes each stage as
  `null` and writes no `stage_providers`. The pipeline does not make up a split.

### The "other" bound

The pages show `ms_per_image` minus the sum of the stages as "other". It holds the loop and clock
overhead and any work that no stage holds. For each provider and mode, "other" must stay below about
10% of `ms_per_image`. A larger value means that the stage boundaries miss work. Then correct the
boundaries.

### Dataset blocks

- The adapter interface has a new method `dataset(identity)`. It returns `name`, `split`,
  `annotation_file` (a file name, not a path) and `categories` (`[{id, name}]`). `evaluation()` keeps the
  settings that the passes share and compare. `dataset()` describes the data. The pipeline has no family
  branch for it.
- `rtmdet-person`: `coco-val2017`, split `val2017`, `instances_val2017.json`, `[{id: 1, name: "person"}]`.
- `rtmw` and `rtmo` are export only (D6). They write no reports, so `dataset()` raises
  `NotImplementedError` as `evaluation()` does.
- `pipeline.coco_dataset` gives only the image selection (hashes, counts, selection, limit).
  `pipeline.accuracy.dataset_block` joins it with the adapter description.
- An accuracy report has the full block, with `annotation_sha256`.
- A performance report reads no annotations. Its block has `name`, `split`, the image selection and the
  image list hash. `annotation_file`, `categories` and `annotation_sha256` are `null`.
- A model report has a top-level `dataset` block, made from the dataset of `accuracy.self` with
  `skellybench.blocks.build_model_dataset`.
- The source reuse key (D11) uses only the annotation hash, the image list hash and the GPU UUID. The
  new fields do not change it.

## Consequences

- Reports written before skellybench 0.4.0 fail validation. Only scratch smoke reports have the old
  shape. Delete them. Do not migrate them.
- The performance `protocol_id` changes, because the protocol now holds the stage definitions. The ONNX
  accuracy `protocol_id` changes for the same reason. The source `protocol_id` does not change.
- The ONNX accuracy timing no longer has the per-stage totals `preprocess_ms`, `inference_ms` and
  `decode_ms`. `stages_ms_per_image` replaces them.

## Evidence

Measured values: added by the supervisor after the A9 runs.
