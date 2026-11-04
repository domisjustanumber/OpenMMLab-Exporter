# 0002 — PyTorch baselines must reproduce the published model-zoo AP

**Status:** accepted, 2026-10-20; superseded by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main) · **Commit:** `a6c2405`

## Decision

- Each detector carries `published_ap` in `exporter/models.py`.
  `validation.get_or_create_source_baseline` raises `BaselineMismatchError` when the PyTorch
  baseline is more than `PUBLISHED_AP_TOLERANCE = 0.01` away from it.
- The result is cached before the check raises, so a re-run fails straight away without
  repeating the eval.
- Cached baselines record `BASELINE_SCORER_VERSION` (currently 2). Bump it whenever the scorer
  changes, so stale cache entries are re-evaluated.
- RTMW has no `published_ap`: its published figure is COCO-WholeBody AP, which the COCO-17
  keypoint scorer does not compute.

## Sources of the reference values

- **COCO-80 RTMDet:** the box AP table in mmdet's `configs/rtmdet/README.md` (copied in
  `docs/RTMDet_readme.md`). It reflects the post-PR#9494 `test_cfg` these configs use. mmdet's
  `metafile.yml` still has the older figures, about 0.002 lower; don't use them.
- **Person RTMDet:** "Model AP (COCO)" in mmpose `projects/rtmpose/README.md`. The configs
  restrict the dataset to `classes=('person',)`, so that figure is person-category bbox AP,
  the same thing the scorer computes.

## Evidence: PyTorch baselines (full COCO val2017, batch 1, GPU in the exporter image)

| Model | Our AP | Published | Gate |
|---|---|---|---|
| rtmdet-tiny | 0.4112 | 0.411 | pass |
| rtmdet-small | 0.4466 | 0.446 | pass |
| rtmdet-medium | 0.4939 | 0.494 | pass |
| rtmdet-large | 0.5151 | 0.515 | pass |
| rtmdet-xlarge | 0.5283 | 0.528 | pass |
| rtmdet-person-nano | 0.4033 | 0.403 | pass |
| rtmdet-person-medium | 0.6255 | 0.625 | pass |

Run with `scripts/run_baselines.py`. The upstream configs, the published weights and the
fixed scorer reproduce the model zoo within 0.001, so these baselines are the reference
every ONNX result is compared with.
