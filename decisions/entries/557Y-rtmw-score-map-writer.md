# 557Y — The rtmw sidecar writes a fitted logistic score map in each size

**Status:** accepted, 2026-11-16 (user decisions of 2026-11-16, relayed by the skellytracker session).

## Decision

1. Each rtmw size has `sizes.<size>.score_map` (`method: logistic`, `a`, `b`, `groups`, `fit`), the
   proposed section `post.keypoint.score_map` (bundle `proposal-simcc-score-map@openmmlab-exporter`).
   The numbers are the fp32 pairs of [ADR-Q7GS](Q7GS-simcc-score-map-fit.md) in `rtmw/score_map.py`.
   They also serve fp16.
2. The ONNX files, the `license` block and the other fields stay as in bundle version 5.
3. `onnx_runtime/score_map.py` is the host map. `pipeline/sidecar.py::check_sidecar_score_map` checks
   rules `-1`, `-2`, `-3`, `-5` and `-6`. The rtmw tests check rule `-4`.
4. `SIDECAR_SECTIONS` gets `post.keypoint.score_map` after skellytracker lands it.

## Reason

The user wants a `[0, 1]` score, defined in the sidecar (Z1: in each size). The raw scale differs by
size ([ADR-0041](0041-rtmw-wrist-gate.md)).
