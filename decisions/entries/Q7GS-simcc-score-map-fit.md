# Q7GS — The logistic SimCC score map of each rtmw size: fit, group pairs and fp16 check

**Status:** evidence, 2026-11-16 (skellytracker session); used by [557Y](557Y-rtmw-score-map-writer.md), 2026-11-16 (main).

For the proposal `proposal-simcc-score-map@openmmlab-exporter` · **Scripts:**
[`simcc_score_map_measure.py`](../scripts/simcc_score_map_measure.py),
[`simcc_score_map_fit.py`](../scripts/simcc_score_map_fit.py) · **Data:** COCO-WholeBody v1.0 val,
COCO val2017 images.

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. The fit recipe `score-map-fit-v1` (the docstring of
`simcc_score_map_fit.py` and part 2.3 of the proposal) gives these pairs for the five
`rtmw-wholebody133` sizes. Each size passes the fp16 check. [ADR-557Y](557Y-rtmw-score-map-writer.md)
writes the pairs.

| Size | Size pair `(a, b)` | Raw score at `p = 0.5` | 95 % interval of `a` | Own groups |
|---|---|---|---|---|
| m | (8.1176, −4.1208) | 0.508 | [7.881, 8.369] | body (8.6158, −4.3577), feet (8.7918, −3.9831) |
| l-256 | (8.2948, −4.3772) | 0.528 | [8.019, 8.562] | body (8.6926, −4.5592), feet (9.1933, −4.3199) |
| x-256 | (8.0613, −4.2109) | 0.522 | [7.823, 8.270] | body (7.9494, −4.0804), feet (7.857, −3.8762) |
| l-384 | (1.111, −3.161) | 2.845 | [1.058, 1.169] | body (1.4181, −4.0784), feet (1.3327, −3.8127) |
| x-384 | (0.8944, −4.653) | 5.202 | [0.867, 0.922] | body (0.8629, −4.4277), feet (1.0674, −5.2791), hands (1.0031, −5.623) |

## Method

- Persons: each val annotation with `iscrowd` 0, `num_keypoints > 0` and a box with `w > 1` and
  `h > 1`: 6352 persons (as [ADR-0041](0041-rtmw-wrist-gate.md)). Fit split: even `image_id`, 3232
  persons. Check split: odd `image_id`, 3120 persons.
- Sidecar path: the v5 sidecar of `model-rtmw-wholebody133` and the host functions of
  `rtmw_parity_vocabulary.py` path A (`affine_person_crop`, `make_normalizer`, `decode_simcc`,
  `unproject_points`), the published b3 files, ONNX Runtime 1.31.1 CUDA (TF32 on), NumPy 2.5.4,
  OpenCV 5.0.0. The GT box, no flip test. Each file SHA-256 equals the sidecar value.
- Fit set: a point with a finite raw score `> 0` in a valid part. Target: `v > 0` and the OKS term
  `>= 0.5` with the mmpose v1.3.2 COCO-WholeBody sigmas. No valid point has a raw score `<= 0`.
- Fit: maximum likelihood (Newton steps with step halving), 4 decimals. ECE: 15 equal bins on the
  check split. Own pair: size-pair ECE of the group `> 0.02`. Bootstrap: 500 image resamples, seed 0.

## Results

### ECE of each group on the check split: size pair, then the final map

| Size | Size level | body | feet | face | hands |
|---|---|---|---|---|---|
| m | 0.0089 → 0.0063 | 0.0212 → 0.0186 | 0.0960 → 0.0241 | 0.0078 | 0.0093 |
| l-256 | 0.0099 → 0.0071 | 0.0221 → 0.0193 | 0.1036 → 0.0197 | 0.0110 | 0.0148 |
| x-256 | 0.0098 → 0.0091 | 0.0272 → 0.0241 | 0.0447 → 0.0195 | 0.0063 | 0.0164 |
| l-384 | 0.0306 → 0.0230 | 0.0695 → 0.0479 | 0.0446 → 0.0237 | 0.0123 | 0.0188 |
| x-384 | 0.0129 → 0.0118 | 0.0304 → 0.0274 | 0.0706 → 0.0197 | 0.0107 | 0.0239 → 0.0119 |

Precision and recall at `p = 0.5` (final map, check split): 0.903 to 0.915 and 0.963 to 0.971.

### fp16 check (the fp32 map on the fp16 raw scores)

| Size | ECE fp32 | ECE fp16 | p99 \|p16 − p32\| | max | Result |
|---|---|---|---|---|---|
| m | 0.0063 | 0.0062 | 0.0041 | 0.027 | pass |
| l-256 | 0.0071 | 0.0069 | 0.0034 | 0.033 | pass |
| x-256 | 0.0091 | 0.0088 | 0.0040 | 0.051 | pass |
| l-384 | 0.0230 | 0.0230 | 0.0037 | 0.041 | pass |
| x-384 | 0.0118 | 0.0119 | 0.0086 | 0.112 | pass |

No point changes its missing state between fp32 and fp16.

### The ADR-0041 wrist thresholds as mapped values (body pair of each size)

| Size | `t_recall` | `t_J` | `t_agree` |
|---|---|---|---|
| m | 0.104 | 0.825 | 0.481 |
| l-256 | 0.115 | 0.850 | 0.475 |
| x-256 | 0.132 | 0.844 | 0.312 |
| l-384 | 0.203 | 0.763 | 0.400 |
| x-384 | 0.135 | 0.856 | 0.415 |

The raw `t_J` goes from 0.686 to 7.198. The mapped `t_J` goes from 0.763 to 0.856.

### Comparisons (information only)

- One raw pair for the three 256x192 sizes (pooled fit, (8.1422, −4.2236), no groups): check ECE
  m 0.0131, l-256 0.0088, x-256 0.0109.
- The same recipe with `a * ln(raw) + b` (no bootstrap): size-level ECE with groups m 0.0139,
  l-256 0.0123, x-256 0.0156, l-384 0.0099, x-384 0.0088. Own groups: 2, 2, 2, 2, 4 (raw: 2, 2, 2,
  2, 3). l-384 body: 0.0292 (raw: 0.0479). Precision and recall at 0.5: 0.899 to 0.911 and 0.969
  to 0.976. One pooled ln pair for the 256x192 sizes: ECE 0.0134, 0.0167, 0.0192. Each size passes
  the fp16 check.

## Limits

- The logistic map in raw does not fit the body group of l-384 well: its ECE stays 0.048 with its
  own pair. The size-level ECE is 0.023.
- GT boxes only. A person detector changes the crops.
- `v > 0` and the OKS term measure the annotation, not the visibility.
- RTMW trains on COCO-WholeBody train, not val.

## Files (not tracked)

| File | SHA-256 (first 16) |
|---|---|
| `measure.json` | `93cdcc40aa76551e` |
| `persons.npz` | `fce0d11c3bb69b44` |
| `fit.json` (raw, bootstrap 500) | `c40a4cfd78b7aa30` |
| `fit_ln.json` (ln, no bootstrap) | `71221c6dbdc570e4` |

Commands (`<W>` is a scratch folder, `<S>` the v5 sidecar, `<D>` is `../_datasets`):

```text
uv run python decisions/scripts/simcc_score_map_measure.py --out <W> --sidecar <S> --wholebody-ann <D>/coco_wholebody/annotations/coco_wholebody_val_v1.0.json --images <D>/coco_data/coco_val2017/coco/images/val2017
uv run python decisions/scripts/simcc_score_map_fit.py --work <W> --out <W>/fit.json
uv run python decisions/scripts/simcc_score_map_fit.py --work <W> --out <W>/fit_ln.json --feature ln --bootstrap 0
```

The measurement took 30 to 83 s for each artifact on an RTX 3070.
