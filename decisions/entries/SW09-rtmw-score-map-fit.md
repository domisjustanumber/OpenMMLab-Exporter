# SW09 — Score map of rtmw-wholebody133 l-256 (score-map-fit-v1)

**Status:** evidence, 2026-12-03 (exporter guide, phase 2b; unattended session).

## Decision

The score map of `rtmw-wholebody133` `l-256` is the output of
[`rtmw_score_map_fit.py`](../scripts/rtmw_score_map_fit.py) below. `SCORE_MAPS` of
`openmmlab_exporter/families/rtmw_wholebody133/sidecar.py` holds it, and the writer of
[ADR-7KRR](7KRR-sidecar-writer-and-hand-over-payload.md) writes it to `sizes.l-256.score_map`.

## Evidence

- Command: `uv run python decisions/scripts/rtmw_score_map_fit.py exports
  ../_datasets/coco_data/coco_val2017/coco/images/val2017
  ../_datasets/coco_wholebody/annotations/coco_wholebody_val_v1.0.json cuda`, one run on
  2026-12-03.
- Tools: skellytracker `62c8b3fed9a87fdd3b6dbf6491a3aaf1a4ee7704` (`create_detector`, the export
  root as the user root), ONNX Runtime 1.30.0, EP `cuda`. The files are the b3 files of the lineage
  of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The run used a sidecar with a provisional map
  (`a: 1`, `b: 0`). The fit reads `KeypointDetections.raw_scores`, which the map does not change.
- Data: COCO-WholeBody v1.0 val, 6352 persons (step 1 of the fit procedure). The weights did not
  train on val. Ground-truth boxes, no flip test.

| Item | Value |
|---|---|
| Points: fit split, check split | 173864, 170172 |
| Size pair `a`, `b` | 8.2951, -4.3771 |
| Check-split ECE of the size pair: `body`, `feet`, `face`, `left_hand`, `right_hand` | 0.0223, 0.1037, 0.0111, 0.0134, 0.0181 |
| Group pairs (ECE above 0.02) | `body` 8.6936, -4.56 (own ECE 0.0193); `feet` 9.1717, -4.3069 (own ECE 0.0201) |
| Check-split ECE with the final map: fp32, fp16 | 0.0071, 0.0069 (difference 0.0002, limit 0.005) |
| p99 of `|p_fp16 - p_fp32|` | 0.0034 (limit 0.02) |
| fp16 check | pass |

- The script did not pool `left_hand` and `right_hand`. Neither hand group is above 0.02.
