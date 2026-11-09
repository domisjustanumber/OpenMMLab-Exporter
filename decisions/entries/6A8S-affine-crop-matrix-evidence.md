# 6A8S — The float32 crop matrix of mmpose equals the matrix of the crop proposal

**Status:** evidence, 2026-11-06 (user); used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. It is the part 5 evidence of the skellytracker proposal bundle
`proposal-affine-crop-matrix@openmmlab-exporter` ([ADR-W2Y4](W2Y4-intake-rulings-yolox-rtmw.md)
item 5). The proposal states the person crop matrix `M` of `pre.resize.affine_person_crop` in
float32, as mmpose v1.3.2 computes it. The result is `pass` on each of the 6 runs. The exporter
does not change.

## Evidence

- Script: [`affine_crop_matrix_check.py`](../scripts/affine_crop_matrix_check.py) at commit
  `0d07c982fb6915fee6fa0b8ccac35873c77c4db2`, host CPU (NumPy 2.5.4, OpenCV 5.0.0). The run recorded
  each repository file of the check as `committed`. The bundle reference file
  `payload/reference/pre_resize_affine_person_crop.py` has the SHA-256 prefix `62bd8750`.
- Gates: written at 2026-11-06T19:44:54Z, before the measurement.
- Data: the upstream dumps of the [ADR-VB67](VB67-simcc-score-rule-bundle-rerun.md) run (mmpose
  v1.3.2 in the image `df-dcab32049439`): RTMPose Halpe26 m-256 and m-384, DWPose m and l-384, RTMW
  m-256 and x-384. Each run has 6370 persons (6352 COCO val2017 persons and 18 synthetic boxes),
  1827 in the `h` branch of the aspect fix and 4543 in the `w` branch. Each target has the aspect
  0.75.
- G1 (pass gate): the bundle `M`, the centre and the crop size equal the upstream values bit for bit
  for 38220 of 38220 persons.
- G2 (control): the exact-math `M` of the current text differs from the upstream `M` by more than
  1e-6 for 6226 (256x192) and 6245 (384x288) persons of 6370. The maximum is 3.6e-3.
- G3 (control): with the exact-math `M`, 5992 (256x192) and 6047 (384x288) of 6370 crops differ from
  the crops with the upstream `M`, by at most 1 grey level. In the 318-person box set, 292 and 293
  crops differ.
- Records: the host crop of the exporter equals the exact-math warp (0 crops differ). The host
  OpenCV crop differs from the container OpenCV 4.5.4 crop by up to 7 grey levels on the same `M`.
  The Inverse of each `M` gives the upstream source keypoints within 9.6e-5 px.
- Result files (not tracked): `gates.json` `d54ac053`, `summary.json` `36325668`.
