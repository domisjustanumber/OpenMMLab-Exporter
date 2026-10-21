# 0023 — The source pass uses the source library's benchmark tool; model reports carry notes

**Status:** accepted, 2026-10-21 (plan D4, D23, section 5). Code: `rtmdet_person/source_validation.py`,
`rtmdet_person/benchmark_contract.py`, `rtmdet_person/model_report.py`, `exporter/worker/eval_pth.py`,
`exporter/worker/_eval_common.py`, `exporter/worker/collect_env.py`, `pipeline/accuracy.py`.
Contract: [`rtmdet_person/ACCURACY_CONTRACT.md`](../../rtmdet_person/ACCURACY_CONTRACT.md).
Extends [0010](0010-validation-split.md) and [0002](0002-published-ap-gate.md).

## Decision

### The source pass (D4)

- The source model is always scored with the benchmark tool of its own library. For mmdet this is
  `tools/test.py`. `eval_pth.py` runs it in the container with the mmdet pipeline and decode, and
  `_eval_common.evaluate_pkl` scores the result with pycocotools in the container.
- The upstream config stays unchanged ([0007](0007-upstream-configs-only.md)). The worker writes a
  derived config that only points the test dataloader at the mounted COCO split, sets the batch size
  and keeps `drop_last=True`.
- The source library version must be known. For mmdet the only supported version is
  `benchmark_contract.SUPPORTED_MMDET_VERSION` (3.3.0). Any other version stops the pass before it
  scores anything.
- The pass gives plain data to the pipeline (plan section 3): the twelve COCO statistics of the
  person category, the scorer name and version, the per-image detections, the wall-clock time, the
  container environment and the GPU UUID. Category ids map through the sorted COCO ids
  ([0001](0001-coco-scorer-category-mapping.md)).
- The worker flags that this needed (D2, plan section 5.1): `eval_pth.py --image-ids` and
  `--predictions-out`, `collect_env.py --all-packages` and `--gpu-uuid`. The GPU UUID comes from the
  CUDA driver API with `ctypes`, because torch 2.0.0 in the image has no device `uuid`
  (plan section 5.1, verified 2026-10-21).
- One container run per batch, because `tools/test.py` loads the model for each invocation.
- The published-AP gate ([0002](0002-published-ap-gate.md)) applies to each full-dataset source pass,
  and to a reused one ([0028](0028-raw-export-and-source-pass-reuse.md)).

### The notes (D23)

- A model report has two optional fields, `accuracy_notes` and `performance_notes`. They tell why the
  model can differ from the source benchmark.
- Rules: ASD-STE100, short technical sentences, and a measured value in each note that has a number.
  The adapter supplies the notes as plain data (`model_report.notes(identity, precision)`).
- The `rtmdet-person` notes in `rtmdet_person/model_report.py` say:
  - the source score uses the mmdet decode and pycocotools, the ONNX score uses the sidecar decode and
    faster-coco-eval;
  - the measured AP difference of the two decodes is 0.0002 or less (plan section 5.5);
  - the two scorers give the same AP to 6 decimal places ([0029](0029-scorer-parity.md));
  - for fp16, the pair uses the same decode and scorer, and the measured difference to the fp32
    parent is 0.0004 or less;
  - the end-to-end time includes the NMS decode at score threshold 0.7, measured at 0.1 ms to 0.3 ms
    per image on CPU, and about 0.6 ms at threshold 0.05 ([0018](0018-end-to-end-fps-with-onnx-nms.md),
    [0017](0017-person-detectors-only.md)). The time does not include the letterbox.

## Reason

- The source AP is the reference that every ONNX result is compared with. If the exporter scored the
  source with its own decode, a decode error would not show. The library's own tool is the one
  measurement that matches the published model-zoo figure ([0002](0002-published-ap-gate.md)).
- The two passes use two decoders and two scorers by design. A reader of a report sees an AP
  difference and needs to know what causes it. The notes put the cause and its measured size next to
  the number.

## Evidence

- Source passes reproduce the published AP within 0.01 ([0002](0002-published-ap-gate.md)). The
  smoke run in [0029](0029-scorer-parity.md) gives 0.4033 for nano against 0.403 published.
- Real-container check of P3 (plan): a source pass on 24 images at batch 3 honours `--image-ids`,
  gives the twelve statistics and the container GPU UUID, which equals the host UUID.

## Not repeated

- Do not add a number to a note that nobody measured. Each number must be in the decision log.
- Do not score the source predictions file again on the host (D21). The pipeline stores it only.
- The ONNX passes never run in the container ([0010](0010-validation-split.md)).
