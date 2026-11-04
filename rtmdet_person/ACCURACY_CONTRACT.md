# RTMDet-person Accuracy Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to the accuracy passes of the family `rtmdet-person` (nano and medium).
It covers `rtmdet_person/source_validation.py`, `rtmdet_person/benchmark_contract.py`,
`rtmdet_person/model_report.py`, `rtmdet_person/preprocess.py`, the workers
`exporter/worker/eval_pth.py` and `exporter/worker/_eval_common.py`, and the generic accuracy code
in `pipeline/accuracy.py` and `pipeline/reports.py`.
The rules for the two decoders are in [`DECODE_RULES.md`](DECODE_RULES.md).
The report format is in [`pipeline/REPORT_CONTRACT.md`](../pipeline/REPORT_CONTRACT.md).

Only this family has accuracy passes. `yolox_person`, `rtmw`, `rtmo`, `rtmpose` and `dwpose` are
export only (D6, 0058).

## Passes

For each size and batch, the passes run one after the other. They use the same image ids, the same
image order and the same batch chunks. Only complete batches count.

1. The **source pass** scores the PyTorch checkpoint.
2. The **fp32 pass** scores the published fp32 artifact.
3. The **fp16 pass** scores the published fp16 artifact.

The pipeline frees each model before the next model loads.

## Source pass (D4, D20, D21)

- The source model is always scored with the benchmark tool of its own library. For this family the
  tool is `tools/test.py` of mmdetection. `benchmark_contract.SOURCE_TOOL` names it.
- The tool runs in the Docker image, through `docker_runner.run_worker`:
  - `collect_env.py --all-packages --gpu-uuid` writes the environment and the GPU UUID of the
    container.
  - `eval_pth.py --image-ids ... --predictions-out ...` runs `tools/test.py` on the given images
    and scores the result with pycocotools in the container.
- The model config is the upstream config, unchanged (decision 0007). The worker writes a derived
  config that only points the test dataloader at the mounted COCO split, sets the batch size and
  keeps `drop_last=True`.
- The mmdet version must be `benchmark_contract.SUPPORTED_MMDET_VERSION` (3.3.0). Another version
  stops the pass before it scores anything (`UnsupportedSourceLibraryError`).
- The device is `cuda:0`. The GPU UUID of the container must equal the UUID of the host CUDA device
  of the ONNX passes. If not, the run stops.
- The metrics are the twelve COCOeval statistics of the person category. The class label 0 is COCO
  category 1 (decision 0001).
- The pipeline writes the detections of the worker as the predictions file. It does not score them
  again (D21). The report has `method.scored_by: "source_tool"`.
- The environment of the report comes from `skellybench.blocks.build_external_environment`. It names
  the image (tag, digest, Dockerfile hash, `published`) and `collected_by: "exporter:docker"`.

## Source pass reuse (D11)

- The source key is the hash of `source_validation.source_key(...)`: the checkpoint SHA-256, the
  Dockerfile SHA-256, the SHA-256 of `eval_pth.py` and `_eval_common.py`, the model config SHA-256,
  the dataset hashes and the host GPU UUID, the batch, the evaluation block, the tool and the device.
- A run reuses the newest measured source report with an equal key.
- `--force` and `--limit` never reuse a source pass.
- A change to `Dockerfile.exporter` changes the key. Every cached source pass is then old. This is
  intended.

## ONNX passes (D22)

- Both passes run host-side on `cuda`, with `CUDAExecutionProvider` (D13: no torch on the host).
- Preprocessing is `adapter.onnx_input`: the mmdet letterbox and `imagenet_bgr` normalization, as
  the sidecar declares it.
- The decoder is `adapter.onnx_decode`: the ONNX Runtime `NonMaxSuppression` decode of
  `onnx_runtime.decode_nms`, with the sidecar `decode.nms` block. The confidence threshold is 0, so
  only the NMS score threshold (0.05) filters.
- The pipeline writes the predictions file first. skellybench then scores the stored file with
  faster-coco-eval. `method.scored_by` is `"skellybench"`.
- Never fall back to the CPU for a full evaluation.
- TF32 stays on (decision 0012).

## Shared evaluation

`adapter.evaluation()` gives the settings that both passes of a pair share:

| Field | Value |
|---|---|
| `annotation` | `instances_val2017.json` |
| `category_ids` | `[1]` (person) |
| `iou_type` | `bbox` |
| `max_dets` | `100` |

The per-pass parts (decode, scorer, who scored) are in `accuracy.method`. Nobody compares them.

## Comparison thresholds (D5)

| Pair | The run fails when |
|---|---|
| fp32 against the source checkpoint | `abs(ΔAP) > 0.005` |
| fp16 against its fp32 parent | `abs(ΔAP) > 0.01` |

- `ΔAP` is the AP of the model minus the AP of its parent.
- There is no warn band. The warn threshold is the fail threshold.
- A failed comparison leaves the artifact and every artifact made from it out of the sidecar. The run
  exits with code 1 after it writes all reports.
- Compare whole-run AP only. Do not match single images ([ADR-04Q8](../decisions/entries/04Q8-accuracy-gates-and-reuse.md)).

## Published-AP gate (decision 0002)

- A full-dataset source pass must reproduce the model-zoo AP of `identity.published_ap` within
  `PUBLISHED_AP_TOLERANCE` (0.01). The values are 0.403 for nano and 0.625 for medium.
- A source pass whose AP is farther away stops the run. The evaluation is wrong, not the model.
- The gate also applies to a reused source pass.
- A `--limit` run does not apply the gate.

## Dataset and batches

- The accuracy dataset is COCO val2017, found as described in the Readme (D16).
- A pass uses all images in file-name order. `--limit N` uses a stride sample of N images. The list
  ends at the last complete batch.
- A fixed batch drops the incomplete last batch. At batch 3, 4,998 of 5,000 images count. All passes
  of one pair drop the same images.

## Notes (D23)

The model report has two notes from `model_report.notes(identity, precision)`:

- `accuracy_notes` tells why the AP of the model can differ from its parent.
  For fp32 it names the two decoders (mmdet decode and sidecar decode, measured AP difference 0.0002
  or less) and the two scorers (pycocotools and faster-coco-eval, equal to 6 decimal places,
  decision 0029).
  For fp16 it says that the pair uses the same decode and the same scorer, and gives the measured
  difference (0.0004 or less).
- `performance_notes` tells what the end-to-end time includes: the NMS decode at the score threshold
  0.7, measured 0.1 ms to 0.3 ms per image on CPU; the letterbox is not in the time.
- Write the notes in ASD-STE100. Use short sentences. Each sentence with a number states a value
  from the decision log. Do not add a number that nobody measured.

## Reports

- The source pass writes an accuracy report with the execution slug `torch-cuda` and `.b<batch>`.
- A model report needs measured accuracy of the model and of its parent. A reused source pass is a
  valid parent: `accuracy.parent_run_id` names its run.
- No model report is written for `--limit` or `--skip-validation`.
- When the host has no CUDA device, the pipeline writes `unavailable` accuracy reports and runs no
  pass.
