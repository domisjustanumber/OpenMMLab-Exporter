# 0007 — Export from the upstream configs unchanged

**Status:** accepted, 2026-10-20; absorbed into [`AGENTS.md#export-and-accuracy-rules`](../../AGENTS.md#export-and-accuracy-rules), 2026-11-04 (main)

## Decision

Detectors export from the OpenMMLab-supplied model configs as they are: `model_cfg` is the
upstream config, used for both the export and the PyTorch baseline. The seven local
`rtmdet_*_no-nms.py` raw-head configs and the `baseline_model_cfg` split were removed. The
detection deploy configs keep only the base, input shape and dynamic batch axis.

## Context

- The `_no-nms` configs overrode `test_cfg` (IoU 1.0, score 0.0, `max_per_img` 100000) to
  neutralize mmdeploy's in-graph NMS.
- The deploy configs' `post_processing` sat at the **top level**. mmdeploy only reads
  `codebase_config.post_processing` (`mmdeploy/codebase/mmdet/deploy/utils.py:get_post_processing_params`),
  so its defaults from `base_static.py` were baked in: `pre_top_k=5000` and
  `max_output_boxes_per_class=200`.
- With the NMS tail cut off ([0008](0008-cut-nms-tail.md)), everything these configs changed
  lies after the cut.

## Evidence

On CPU, for rtmdet-tiny and rtmdet-person-medium, the cut graph exported from the upstream
config and the cut graph from the `_no-nms` config have the same 414 and 531 ops in the same
order, and produce **bit-identical** `boxes` and `scores` on a batch-2 input.

## Rejected

- "Phase 3 as first planned": move `post_processing` under `codebase_config`, set
  `max_per_img=-1`, drop `score_thr=0.0`, and add a graph cap check. It needed config edits and
  kept the slow in-graph NMS. The cut makes all of it unnecessary.
