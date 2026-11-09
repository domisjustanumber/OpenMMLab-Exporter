# YR3X — The yolox-person parity does not change with the normalize-dtype reference module

**Status:** evidence, 2026-11-06 (user); used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement: part 5 of the proposal bundle
`proposal-normalize-input-dtype@openmmlab-exporter`. The yolox-person parity check ran with the part 3
file `pre_normalize.py` of that bundle and the five landed skellytracker reference modules in place
of the host code. The result does not change. The exporter does not change.

## Evidence

- Script: [`yolox_person_reference_swap.py`](../scripts/yolox_person_reference_swap.py), unchanged
  since commit `53a48480d0b715f9b726963bce002ddb503b050b`
  ([ADR-3NNK](3NNK-yolox-reference-swap.md)). Exporter commit
  `c2e610e91fee0a961032e12737ff9147697a7e53`, with no tracked changes. Host: ONNX Runtime 1.31.1 CUDA.
- Reference modules (SHA-256 prefix): `pre_normalize` `a0858722` (the bundle draft), and the
  skellytracker `specs/model-sidecar/reference/` files at `b065f6e6850686b65bcd08ca944116d739aa62de`:
  `pre_resize_letterbox` `b3f81c0c`, `pre_resize_interpolation` `e7d779db`, `post_det_decode`
  `454914d5`, `post_det_selection_nms` `1e88d98b`, `post_unprojection` `dc08fe16`.
- Gates and controls: 155 of 155 pass/fail values are equal to the run at `18320f4` (6 sizes, fp32
  and fp16). The parity exit code is 0. The G1 data is equal.
- Sidecar normalizer: 540 of 540 tensors are equal to the host (difference 0), mode `none`, `bgr`.
  The letterbox canvas and its geometry are equal in 324 of 324 calls.
- Decode totals, the letterbox record and the normalizer record are equal to the run of ADR-3NNK. No
  sidecar decoder call has a row, score or class difference.
- The script gives `result_does_not_change: false` for one reason only: its rule needs each host file
  to equal the file at `18320f4`, and commit `7bc72b45137faa4b211d05a38f58812ffae5a109` changed
  `onnx_runtime/preprocess.py` (the top-level check of `V-pre.normalize-1`). The same file is the
  only environment difference. Each other verdict value passes.
- Result file (not tracked): `yolox_person_reference_swap_results.json` `de4b1a00`.
