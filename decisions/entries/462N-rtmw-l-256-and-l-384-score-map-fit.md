# 462N — Score maps of rtmw-wholebody133 l-256 and l-384 (score-map-fit-v1)

**Status:** evidence, 2026-12-08 (exporter guide, phase 2b; the user added `l-256` and `l-384`).

## Decision

The score maps of `rtmw-wholebody133` `l-256` and `l-384` are the output of
[`rtmw_score_map_fit_l.py`](../scripts/rtmw_score_map_fit_l.py) below. That script runs the decided
script of [ADR-SW09](SW09-rtmw-score-map-fit.md) with the two sizes
([ADR-W1Z7](W1Z7-rtmw-l-sizes-of-the-old-freemocap-defaults.md) item 13). The decided script does
not change. The wrapper pins the detector key to the `source.version` of the writer
([ADR-6RNS](6RNS-sidecar-writer-source-version-1-1-0.md)), because the skellytracker package takes a
sidecar of the user root only with a pin. `SCORE_MAPS` of
`openmmlab_exporter/families/rtmw_wholebody133/sidecar.py` holds the maps.

## Evidence

- Command: `PYTHONPATH=. uv run python decisions/scripts/rtmw_score_map_fit_l.py exports
  ../_datasets/coco_data/coco_val2017/coco/images/val2017
  ../_datasets/coco_wholebody/annotations/coco_wholebody_val_v1.0.json cuda`, with
  `UV_NO_SYNC=1`, one run on 2026-12-08.
- Tools: the skellytracker package in the exporter environment equals the files of skellytracker
  `c52d91c88ce4a916d08c8cbf0dadecebf18fe68a` in 431 of 433 files. The other two,
  `core/pipelines/config.py` and `core/pipelines/pipeline.schema.json`, came from uncommitted work
  in the checkout; the fit does not use them. ONNX Runtime 1.30.0, EP `cuda`. The files are the b3
  files of the lineage of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The run used a sidecar
  with a provisional map (`a: 1`, `b: 0`) for the two sizes.
- Data: COCO-WholeBody v1.0 val, 6352 persons, ground-truth boxes, no flip test. The weights did not
  train on val. Points: fit split 173864, check split 170172, for each size.

| Item | `l-256` | `l-384` |
|---|---|---|
| Size pair `a`, `b` | 8.2951, -4.3771 | 1.1106, -3.1592 |
| Check-split ECE of the size pair: `body`, `feet`, `face`, `left_hand`, `right_hand` | 0.0223, 0.1037, 0.0111, 0.0134, 0.0181 | 0.0696, 0.0445, 0.0123, 0.0229, 0.0158 |
| Group pairs (ECE above 0.02), with their own ECE | `body` 8.6936, -4.56 (0.0193); `feet` 9.1717, -4.3069 (0.0201) | `body` 1.4181, -4.0782 (0.048); `feet` 1.3327, -3.8126 (0.0242); `left_hand` 1.0719, -2.7589 (0.0149) |
| Check-split ECE with the final map: fp32, fp16 | 0.0071, 0.0069 | 0.0216, 0.0216 |
| p99 of `|p_fp16 - p_fp32|` (limit 0.02) | 0.0034 | 0.0036 |
| fp16 check | pass | pass |

- The `l-256` numbers equal the numbers of SW09, which came from the files of the first pass. Thus
  the new `l-256` export gives the same raw scores.
- `l-384` has a larger raw score scale and a weaker fit of the group `body`. `score-map.md` of
  skellyspecs states both as known limits, with a size-level ECE of 0.0230 at `l-384` in the
  decided proposal. The final ECE 0.0216 is below the stop control 0.03 of that proposal.
