# 3NNK — The yolox-person parity does not change with the bundle reference modules

**Status:** evidence, 2026-11-06 (user); used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement: step 3 of "The step" of the skellytracker reference-implementation
step (`specs/model-sidecar/model-addition-workflow/reference-implementations.md`) for the bundle
`model-yolox-person@openmmlab-exporter`. The parity check ran with the six reference modules of the
bundle in place of the host code. The result does not change. The exporter does not change.

## Evidence

- Script: [`yolox_person_reference_swap.py`](../scripts/yolox_person_reference_swap.py) at commit
  `53a48480d0b715f9b726963bce002ddb503b050b`, recorded as committed. It runs the unchanged
  `yolox_person_parity.py` (commit `344fd8f`) on the container output of its run at `18320f4`. In
  memory, it replaces the host letterbox, normalizer and `NmsDecoder` (thus also the host
  unprojection) with adapters over the modules `pre_resize_letterbox`, `pre_resize_interpolation`,
  `pre_normalize`, `post_det_decode`, `post_det_selection_nms` and `post_unprojection`. Host: ONNX
  Runtime 1.31.1 CUDA.
- Gates and controls: 155 of 155 pass/fail values are equal to the run at `18320f4` (6 sizes, fp32
  and fp16). The G1 data is equal. In the gate data, only 69 `max_box_diff_px` values change, by at
  most 1.22e-4 px.
- Sidecar path, compared with the host on the same inputs: 12296 rows on 432 image entries. The
  rows, their order, the scores and the classes are equal. 5773 boxes differ by at most 1.22e-4 px
  (one float32 step), because the modules compute in float64. No score or IoU lies at a threshold
  boundary. The letterbox canvas and its geometry are equal in 324 of 324 calls, and the tensor in
  540 of 540 calls.
- A fault test (the `linear` flag mapped to nearest) changed no pass/fail value of the parity gates.
  So the verdict also needs the equal G1 data and the equal letterbox canvas.
- Result file (not tracked): `yolox_person_reference_swap_results.json` `a78c2275`.
