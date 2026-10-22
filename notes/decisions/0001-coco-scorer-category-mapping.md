# 0001 — COCO scorer: category-id mapping and standard person AP

**Status:** accepted, 2026-10-20 · **Commit:** `a6c2405`

## Decision

`exporter/worker/_eval_common.py` maps a model's class index to a COCO category id through the
**sorted** COCO category ids (`label_to_category_id`). Person-only AP/AR are the standard COCOeval
`stats[0]`/`stats[8]` from a run restricted to the person category.

## Context

- The scorer wrote `category_id = label + 1`. That is right only for person-only models. COCO's 80
  ids are non-contiguous (12, 26, 29, 30, 45, 66, 68, 69, 71 and 83 are unused), so every COCO-80
  RTMDet AP published before this fix was invalid: rtmdet-tiny scored **0.066** instead of ~0.41.
- The person-only path averaged the precision array over every area range and maxDets setting,
  not just area=all and maxDets=100.

## Evidence

- Ground-truth sanity check in the exporter image, with real pycocotools: "perfect" predictions
  built from the full val2017 annotations score **AP = 1.000** on both the 80-class and the
  person-only paths (`scripts/gt_scorer_check.py`).
- After the fix, every PyTorch baseline reproduces its published AP (see [0002](0002-published-ap-gate.md)).

## Not repeated

- The `label + 1` mapping shows up as an AP of about 0.07 on COCO-80 models. Any similar number
  means the scorer is broken, not the model.
