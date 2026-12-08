# CVN8 — Score map of rtmw-wholebody133 m (score-map-fit-v1)

**Status:** evidence, 2026-12-08 (exporter guide, phase 2b; the user asked for a new fit of `m`).

## Decision

The score map of `rtmw-wholebody133` `m` is the output of
[`rtmw_score_map_fit_m.py`](../scripts/rtmw_score_map_fit_m.py) below. That script runs the decided
script of [ADR-SW09](SW09-rtmw-score-map-fit.md) with the size `m`
([ADR-M007](M007-second-pass-scope-and-rtmw-m-source.md)), and the decided script does not change.
`SCORE_MAPS` of `openmmlab_exporter/families/rtmw_wholebody133/sidecar.py` holds the map, and the
writer of [ADR-XG3E](XG3E-sidecar-writer-face-edges-and-confirmed-rulings.md) writes it to
`sizes.m.score_map`.

## Evidence

- Command: `PYTHONPATH=. uv run python decisions/scripts/rtmw_score_map_fit_m.py exports
  ../_datasets/coco_data/coco_val2017/coco/images/val2017
  ../_datasets/coco_wholebody/annotations/coco_wholebody_val_v1.0.json cuda`, one run on
  2026-12-08.
- Tools: skellytracker `d6da1085` (the installed package equals the files of that commit;
  `create_detector`, the export root as the user root), ONNX Runtime 1.30.0, EP `cuda`. The files
  are the b3 files of the lineage of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The run used
  a sidecar with a provisional map (`a: 1`, `b: 0`). The fit reads `KeypointDetections.raw_scores`,
  which the map does not change.
- Data: COCO-WholeBody v1.0 val, 6352 persons (step 1 of the fit procedure). The weights did not
  train on val. Ground-truth boxes, no flip test.

| Item | Value |
|---|---|
| Points: fit split, check split | 173864, 170172 |
| Size pair `a`, `b` | 8.1172, -4.1211 |
| Check-split ECE of the size pair: `body`, `feet`, `face`, `left_hand`, `right_hand` | 0.0213, 0.0962, 0.0078, 0.0176, 0.0075 |
| Group pairs (ECE above 0.02) | `body` 8.6143, -4.357 (own ECE 0.0187); `feet` 8.7898, -3.9829 (own ECE 0.0244) |
| Check-split ECE with the final map: fp32, fp16 | 0.0062, 0.0061 (difference 0.0001, limit 0.005) |
| p99 of `|p_fp16 - p_fp32|` | 0.004 (limit 0.02) |
| fp16 check | pass |

- The size pair is near the `m` map of the package sidecar `rtmw-wholebody133` 0.4.0 (`a: 8.1176`,
  `b: -4.1208`), which the old exporter fitted on the old `m` files.
- The `feet` pair has an own check-split ECE above 0.02. The fit procedure keeps the group pair, as
  it lowers the ECE from 0.0962.
