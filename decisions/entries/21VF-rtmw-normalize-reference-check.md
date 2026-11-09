# 21VF — The normalize-dtype reference module agrees with the RTMW host normalizer

**Status:** evidence, 2026-11-09 (user); used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement: the RTMW part of part 5 of the proposal bundle
`proposal-normalize-input-dtype@openmmlab-exporter` (version 2). The skellytracker response r2 of
that bundle asks for a run with `imagenet` and `rgb`. On the RTMW branch, the reference module
`pre_normalize.py` gives the host values within float32 rounding. The exporter does not change.

## Evidence

- Script: [`rtmw_normalize_reference_check.py`](../scripts/rtmw_normalize_reference_check.py) at
  commit `c8ca30caf2bca4e8a88d8342739d5fc5addc343a`, committed unchanged, no tracked changes. CPU,
  no model. Python 3.14.2, NumPy 2.5.4, OpenCV 5.0.0.
- Compared: the host `make_normalizer("imagenet_rgb", "rgb")` (float32) and the reference
  `normalize(pixels, "imagenet", "rgb", dtype="float32", resize=<RTMW block>)` (float64, then the
  cast). Reference modules (SHA-256 prefix): `pre_normalize` `879fe3ae` (version 2 of the bundle),
  `pre_resize_interpolation` `e7d779db` (skellytracker, landed).
- Gate, set before the run: an absolute difference of at most 5e-7, from the float32 roundings of
  the host (the script docstring gives the bound).
- All 768 channel and value pairs: 401 values are equal, and the largest difference is 2.38e-7.
  The normalization is elementwise, so this covers each uint8 crop.
- RTMW crops of the 300 non-synthetic persons of `pose_parity_boxes.json` at 256 x 192 and
  384 x 288: 143769600 values, the largest difference 2.38e-7, no shape or dtype difference, no
  missing image. The spec form `make_normalizer("imagenet", "rgb")` gives the same results.
- The first gate (one float32 spacing of the result) was replaced before the recorded run. A run of
  the uncommitted script showed that it does not apply near `p = m`, where the result is small but
  the roundings of the host stay at the 0-255 scale (up to 112 spacings).
- Result file (not tracked): `rtmw_normalize_reference_check_results.json` `e82689f3`.
