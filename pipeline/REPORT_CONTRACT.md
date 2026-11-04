# Report Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `pipeline/orchestrator.py`, `pipeline/reports.py`, `pipeline/accuracy.py`,
`pipeline/benchmark.py`, `pipeline/reuse.py`, `pipeline/run_context.py` and `pipeline/devices.py`.
The data format is in the skellybench report contract (`src/skellybench/REPORT_CONTRACT.md`,
version 0.4.0). [ADR-W9RE](../decisions/entries/W9RE-fps-and-stage-timings.md) records the stage timings and the dataset blocks.

## Reports

| Report | JSON | HTML | One per |
|---|---|---|---|
| Benchmark report | yes, write-once | yes | run, subject, benchmark type, execution provider |
| Predictions file | yes, write-once | no | accuracy benchmark report |
| Model report | yes, write-once | yes | model artifact or source checkpoint |
| Run summary | no | yes | run |
| Family overview | no | yes | model family |

- JSON reports are the source of truth. Write each JSON report once. Do not edit it.
- Render every HTML page from JSON. `--render-reports` rebuilds HTML only and claims no run ID.

## Layout and names

- Model reports: `<family dir>/<subject>.model.json`.
- Benchmark reports: `<family dir>/benchmarks/<subject>/<subject>.<type>.<ep>[.b<batch>].<run_id>.json`.
  `.b<batch>` is only for a source checkpoint.
- The source subject is `<model_id>_source`. Its EP slug is `torch-cuda`.
- Run summaries: `<exports root>/runs/<run_id>.html`.
- Store every path relative to the family directory. Do not store an absolute local path.

## Run ID

- One invocation has one run ID: `<UTC YYYYMMDDTHHMMSSZ>-<hostname slug>`.
- Claim the run ID before the run writes anything (exclusive create of `runs/<run_id>.html`).
- A claimed run ID stops the run with exit code 1.
- After the claim, a failure writes a "run failed" summary.
- `--dry-run` and `--render-reports` do not claim a run ID.

## Environment and devices

- Get the facts of the host from `skellybench.probes` only, one time for each run.
- Map an ONNX Runtime CUDA `device_id` to a host GPU by UUID: `probes.local.cuda_devices()` gives the
  UUID of each CUDA index, and the UUID must be in `host.gpus`. Do not use torch (D13).
- Do not set `CUDA_DEVICE_ORDER`.
- Record only the native libraries of the provider of the pass, after its first inference.
- The source pass runs in the Docker container. Its `environment` comes from
  `blocks.build_external_environment` with the container data of the adapter (D20). Its `execution`
  block names the host GPU whose UUID the container reported.
- The container GPU UUID must equal the UUID of the host CUDA device 0, else the run stops.

## Dataset blocks (0034)

- `adapter.dataset(identity)` gives `name`, `split`, `annotation_file` (a file name, not a path) and
  `categories` (`[{id, name}]`). `pipeline.coco_dataset` gives the image selection: the hashes, the
  counts, the selection and the limit. `pipeline.accuracy.dataset_block` joins the two parts.
- An accuracy report has the full block. `annotation_sha256` is the hash of the annotation file.
- A performance report reads no annotations. Its block has `name`, `split`, the image selection and
  `image_list_sha256`. `annotation_file`, `categories` and `annotation_sha256` are `null`. Do not
  invent values for them.
- A model report has a top-level `dataset` block. It comes from the dataset of `accuracy.self`
  (`blocks.build_model_dataset`).

## Accuracy reports

- For each size and batch, the passes run one after the other: source, fp32, fp16. Each pass frees
  its model before the next pass loads one.
- All passes of a group use the same image ids, image order and batch chunks. Only complete batches.
- **Source pass** (D4, D21): the metrics of the source tool, `method.scored_by: "source_tool"`. The
  pipeline writes the predictions file and does not score it again. `protocol.params.source_key` is
  the D11 reuse key.
- **ONNX passes** (D22): host `cuda`, the preprocessing of `adapter.onnx_input` and the decoder of
  `adapter.onnx_decode` at confidence threshold 0, so only the NMS score threshold filters. Write the
  predictions file, then score the stored file with `category_ids` of `adapter.evaluation`.
  `method.scored_by: "skellybench"`.
- `accuracy.evaluation` is `adapter.evaluation(identity)`. Both passes of a pair share it.
- **Reference timing.** An ONNX pass writes one `host` record with `stages_ms_per_image` and
  `stage_providers`. Its protocol has `stage_definitions` (`ACCURACY_STAGE_DEFINITIONS`): preprocess
  also holds the image load and the letterbox, and postprocess also holds the conversion into
  prediction columns. It writes no `excluded_ms_per_image`. This timing is not a performance benchmark.
- The source pass gives one wall time. It writes each stage as `null` and no `stage_providers`.
- When the host has no CUDA device, write `unavailable` accuracy reports and run no source pass.

## Source pass reuse (D11)

- A run reuses the newest measured source report of the same subject and batch with an equal
  source key. The key is the hash of `adapter.source_key(identity, batch, dataset)`, where `dataset`
  has the annotation hash, the image list hash and the host GPU UUID.
- `--force` and `--limit` do not reuse a source pass.

## Published-AP gate (decision 0002)

- A full-dataset source pass (no `--limit`) whose AP differs from `adapter.reference_ap` by more than
  0.01 stops the run. The gate also applies to a reused source pass.

## Performance reports (D8)

- Write one performance report for each artifact and execution provider, also for a provider that
  is not available (`unavailable`) or that fails (`error`).
- `timing_scope: "end_to_end"`: preprocessing after the letterbox, inference and the sidecar decode at
  the run-time threshold. The letterbox runs before the passes. The protocol has
  `excluded_stages: ["letterbox"]`.
- `timing.stages_ms_per_image` splits the time into `preprocess`, `inference` and `postprocess`.
  `protocol.stage_definitions` holds `pipeline.benchmark.STAGE_DEFINITIONS`, the skellybench reference
  text. The code must do what the text says:

  | Mode | preprocess | inference | postprocess |
  |---|---|---|---|
  | `device` | Normalize, stack, IO binding set-up, `OrtValue.ortvalue_from_numpy` upload, bind the outputs | `run_with_iobinding` only | `copy_outputs_to_cpu`, then the decode |
  | `host` | Normalize, stack | `session.run` only | The decode |

- `timing.stage_providers`: preprocess `null` (numpy on the host), inference the EP name of the
  session, postprocess the EP name of the decode graph.
- The decode runs on CPU or CUDA. A TensorRT RTX pass decodes on CUDA. An OpenVINO pass decodes on
  CPU. `session.decode_provider` records the provider key.
- `timing.excluded_ms_per_image.letterbox` is the mean letterbox time per image. The image load is not
  in it.
- "Other" (`ms_per_image` minus the stages) must stay below about 10% of `ms_per_image` for each
  provider and mode. A larger value means that the stage boundaries miss work.

## Model reports

- Write a model report only for an artifact that the run published.
- It needs measured accuracy of the model in this run and of its parent. The parent pass can be a
  reused source pass from an earlier run. Then `accuracy.parent_run_id` names that run.
- The comparison uses `adapter.thresholds(precision)`: fp32 against the source fails above 0.005,
  fp16 against fp32 fails above 0.01. There is no warn band (D5).
- `accuracy_notes` and `performance_notes` come from `adapter.notes(identity, precision)` (D23).
- The source checkpoint report is written one time for each checkpoint. Its accuracy is the
  smallest batch of the run that writes it.
- No model reports for `--limit` or `--skip-validation`. The run summary shows the reason for each
  missing model report.
- Before a new model report, move the old one to `superseded/<created_run_id>/`.

## Export-only families (D6, 0058)

- A family with `capabilities` `{"accuracy": False, "performance": False}` gets exports and a sidecar
  only. A family that also sets `"sidecar": False` gets exports only (decision 0050). The run writes
  no accuracy, performance or model report for it. The run summary tells why.

## Docker (D31)

- The image workflow runs at most one time for each run, and only when an export or a source pass
  that the run cannot reuse needs the container, or with `--rebuild-docker`.
- The reuse keys need the checkpoint SHA-256. The pipeline reads it from the image weights label
  without a pull. When a checkpoint that the run needs is not in the label, the image workflow runs
  before the keys.
- `--dry-run`, `--render-reports` and `--benchmark-only` do not run the image workflow.
  `--benchmark-only --rebuild-docker` rebuilds, because the user asked for it.

## Exit codes

- 0: success. 1: a failed comparison (after all reports are written), a lineage error, a claimed run
  ID or another stop condition. 2: an invalid argument, before any work.
