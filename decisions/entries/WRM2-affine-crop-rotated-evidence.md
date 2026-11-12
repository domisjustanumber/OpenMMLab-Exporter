# WRM2 — The rotated crop of the proposal gives the mmpose matrix and crop bit for bit

**Status:** evidence, 2026-11-12 (the condition of skellytracker ADR-G3FA).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. It is the part 5 evidence of the skellytracker proposal bundle
`proposal-affine-crop-rotated-roi@openmmlab-exporter`. The proposal lets `pre.resize.affine_crop`
(now `pre.resize.affine_person_crop`) take an ROI `(c_x, c_y, w, h, rotation)`. skellytracker
ADR-G3FA accepts version 1 on one condition: this check is committed and run, and the pass gates G1,
G2 and G3 pass. The result is `pass`. The G4 control finds no failed keypoint. The exporter does not
change.

## Evidence

- Script: [`affine_crop_rotated_check.py`](../scripts/affine_crop_rotated_check.py) and its container
  worker [`affine_crop_rotated_worker.py`](../scripts/affine_crop_rotated_worker.py) at commit
  `8448da393b8ebdae86d0b5b5b8ee3019adbc3349`. The run recorded the two files and the imported
  `rtmw_parity.py` and `rtmw_parity_worker.py` as committed with no change.
- Reference: the bundle file `reference/pre_resize_affine_crop.py` of version 1, SHA-256 prefix
  `d6a5dc29`, the file that the user approved. The landed file
  `specs/model-sidecar/reference/pre_resize_affine_person_crop.py` at skellytracker `114e795`,
  SHA-256 prefix `d68f2d97`.
- Gates: written at 2026-11-12T16:20:13Z, before the measurement. They are the gates of part 5 of
  version 1.
- Environments: host NumPy 2.5.4, OpenCV 5.0.0, onnxruntime-gpu 1.31.1 (CUDA, TF32 on). Container
  image `df-dcab32049439`: mmpose 1.3.2, OpenCV 4.5.4, NumPy 1.24.4, torch 2.0.0.
- G1 (pass gate): with rotation 0, the bundle `M`, centre and crop size equal the landed values bit
  for bit for 25480 of 25480 ROIs: the 6352 COCO val2017 persons and the 18 synthetic boxes of the
  ADR-6A8S run, the targets 256x192 and 384x288, both values of `maintain_aspect_ratio`. A box
  input and an ROI input give the same result. At 256x192, 1826 boxes are in the `h` branch and 4544
  in the `w` branch.
- G2 (pass gate): in the container, the bundle `M` equals the mmpose `get_warp_matrix` `M` with
  `rot = degrees(r)` bit for bit for 203840 of 203840 ROIs: each G1 box with 8 rotations
  (`-π + k π / 4`) and both values of `maintain_aspect_ratio`. The centre and the crop size equal
  the mmpose values for each ROI. Record R1: the host bundle `M` also equals the container mmpose
  `M` for 203840 of 203840 ROIs.
- G3 (pass gate): in the container, the bundle crop equals the `TopdownAffine` crop with
  `bbox_rotation` for 784 of 784 crops (max abs diff 0): the 49 persons of the RTMW parity run, 8
  rotations, input sizes 256x192 (RTMW m) and 384x288 (RTMW x-384).
- G4 (control): the published b3 RTMW files on the upstream tensor of each rotated crop, the host
  `decode_simcc` and the Inverse of the bundle file. The G5 rule of
  [ADR-0053](0053-pose-sidecar-parity-runs.md) fails for 0 of 52136 keypoints in each of m fp32, m
  fp16, x-384 fp32 and x-384 fp16. Bin changes inside the export error: 1826, 7390, 4722 and 23104.
  With the same bins, the positions agree within 2.3e-13 px.
- Record R2: mmpose `add_pred_to_datasample` maps the keypoints back with the centre and the scale
  only. Its final keypoints differ from the rotation-aware upstream keypoints by at most 5.7e-5 px
  for rotation 0 and by up to 1120 px for the other rotations. Thus a rotated parity run must use
  the inverse of the upstream `M`, not the mmpose final keypoints.
- Result files (not tracked): `gates.json` `ce97a926`, `summary.json` `6490bf99`.

## Not repeated

- Reset the capture of `rtmw_parity_worker.py` before the test pipeline runs. `get_warp_matrix`
  runs in the pipeline, before `model.test_step`.
- With a rotation, each source coordinate mixes both model axes. Compare a source position only
  when both bins are the same.
