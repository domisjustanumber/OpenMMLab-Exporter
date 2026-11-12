# TB5R — Batch-conversion evidence at the target batches 1, 2 and 6

**Status:** evidence, 2026-11-06 (user); used by [Z6J3](Z6J3-verification-batches-1-2-3-6.md), 2026-11-12 (main).

## Decision

This entry records a measurement. It is the evidence of the skellytracker proposal bundle
`proposal-verification-batches@openmmlab-exporter`. That bundle asks skellytracker to change the
verification batches of the batch-conversion check (`common.batch_conversion`, Authoring guidance)
from 1, 2, 3 and 4 to 1, 2, 3 and 6. The user gave the reason: b1, b2, b3 and b6 are more
representative of end-user batch sizes, so the same files are also useful benchmark values later.

The exporter does not change. [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) item 1 stays:
the hand-over exports and checks the batches 1, 2, 3 and 4, until skellytracker accepts the
proposal. A later entry changes the exporter after the acceptance.

## Reason

- The coverage that the user accepted: b1 is the fallback form and the smallest down-conversion. b2
  is a down-conversion that is not a multiple of `S` = 3, so a rule that works only for multiples of
  3 fails. b6 is an up-conversion that is a multiple of 3. A batch-axis `Slice` or `Gather` end that
  the profile left at 3 truncates the output at b6, and a down-conversion can hide it by clamping.
- The proposal needs measured evidence that `static-batch-v1` passes at the new batches.

## Evidence

- Script: [`batch_conversion_n_variant.py`](../scripts/batch_conversion_n_variant.py). It repeats
  steps V3 and V5 of the skellytracker `tools/intake_bundle.py batch` check with the tool's own
  runner, tolerances (`rtol` = `atol` = 1e-3 for fp16, 1e-5 for fp32), input A (seed 42) and input
  B. Input B has 6 different COCO val2017 images (ids 139, 785, 872, 885, 1000 and 1268), made with
  the functions of the hand-over tool. Environment: the skellytracker checkout at `8351b7f8`,
  ONNX Runtime 1.27.0 CPU.
- N = 1, 2 and 6: 66 of 66 tuples pass V3 and V5 (6 `yolox-person` sizes and 5
  `rtmw-wholebody133` sizes, fp32 and fp16, each N). The largest absolute difference is 0.0 on
  input A and on input B in each tuple. The N = 1 and N = 2 results equal the hand-over check.
- N = 1, 2 and 4, as a comparison: 66 of 66 pass V3 and 65 of 66 pass V5. The one failure is
  `yolox-person` `l` fp16 at N = 4 on input A: `boxes` differs by 0.75. The hand-over check of the
  same files and the same input gives 0.0. In 20 repeats with new sessions, each run gives 0.0. The
  failure is run-to-run noise of ONNX Runtime CPU on fp16, not a property of N = 4.

## Consequences

- The noise can also give a false `does not convert` in the skellytracker check. A batch tool fix
  is a skellytracker matter.

## Alternatives rejected

- Keep b4 as the up-conversion batch. b4 is not a multiple of 3, but it is not a typical end-user
  batch, and b2 already gives the case that is not a multiple of 3.
