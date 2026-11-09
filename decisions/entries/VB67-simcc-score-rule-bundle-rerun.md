# VB67 — The simcc-score-rule parity passes with the reference file of the bundle

**Status:** evidence, 2026-11-06 (user); used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. It is the part 5 evidence of the skellytracker proposal bundle
`proposal-simcc-score-rule@openmmlab-exporter`. The user made the proposal 2D only on 2026-11-06,
and asked for a parity run with the reference file of the bundle
(`payload/reference/post_pose_decode_simcc.py`, SHA-256 `45f24b0d`). The run of
[ADR-0053](0053-pose-sidecar-parity-runs.md) used an earlier draft (`14305a21`) with the same rule.

The result is `pass` on each of the 6 runs. The exporter does not change.

## Evidence

- Script: [`simcc_score_rule_bundle_rerun.py`](../scripts/simcc_score_rule_bundle_rerun.py) at
  commit `438138208691a522f54320961f058e61b60d54a3`. It runs the unchanged scripts of ADR-0053
  through an adapter of the bundle file. The other four reference files are those of the ADR-0053
  run (affine `26ccb39f`, normalize `2d19f610`, heatmap `84b1d337`, flip test `179e766a`). The run
  recorded each script as `committed` at that commit.
- Gates: written at 2026-11-06T17:23:17Z, before the run. They equal the gates of ADR-0053. Only one
  source path differs (`notes/decisions/` became `decisions/`).
- New dumps with the same command (mmpose v1.3.2 in the image `df-dcab32049439`, `--device cuda
  --threads 4`, the same box set: 6352 COCO val2017 persons and 18 synthetic boxes). The large dump
  arrays of ADR-0053 were not kept. Host: ONNX Runtime 1.31.1 CUDA, TF32 on.
- Decode-only check: 0 of 11160240 values differ (all 6 runs).
- Gates 1, 3, 4, 5 and 6: 0 violations on each run. The reference crop equals the upstream crop in
  6370 of 6370 crops on each run. The rule for a score `<= 0` ran on Halpe26: 3 keypoints (m-256)
  and 1 keypoint (m-384).
- Gate 7, body OKS AP (pycocotools 2.0.7), host minus upstream, at most 7.9e-4 on each path:

  | Run | Upstream | Host, reference crop | Raw mean | Softmax mean |
  |---|---|---|---|---|
  | RTMW m-256 | 0.74766 | 0.74769 | 0.74612 | 0.65602 |
  | RTMW x-384 | 0.79530 | 0.79523 | 0.79507 | 0.72182 |

  Halpe26 m-256, m-384 and DWPose m, l-384 also pass. These numbers equal those of ADR-0053.
- Result files (not tracked): `gates.json` `44c3e26f`, `summary.json` `626b0fd7`, `ap.json`
  `30141bcc`.
