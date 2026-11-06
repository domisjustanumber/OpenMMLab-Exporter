# W2Y4 — Intake rulings for yolox-person and rtmw-wholebody133

**Status:** accepted, 2026-11-06 (user); superseded by [N19R](N19R-rebuild-writers-after-rtmw.md), 2026-11-06 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry supersedes [ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md) in full. Only its item 10
changes. The intakes are `payload/intake.md` of the hand-over bundles
`model-yolox-person@openmmlab-exporter` and `model-rtmw-wholebody133@openmmlab-exporter`
([ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md)).

1. **Kept from 9JQK, items 1 to 9.** [Artifact contract, Sidecar](../../pipeline/ARTIFACT_CONTRACT.md#sidecar)
   states them: the spec 2.0.0 writers of `yolox-person` and `rtmw-wholebody133`, the quoted
   `schema_version`, `source`, one `batching` (b3) with `batch_conversion`, the artifact hashes and
   their check, and the `sidecar_writer` capability. All six families keep
   `capabilities["sidecar"]` False ([ADR-0050](0050-no-sidecar-while-spec-pending.md)).
   `rtmdet-person`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody` keep draft
   writers and get no work until yolox and rtmw complete the export and `describes` process.
2. **Ids (changes 9JQK item 10).** The ids and folders of [ADR-0039](0039-keypoint-model-id-format.md)
   stay: `rtmw-wholebody133` in `rtmw/wholebody133/`. The rtmw intake rows F1 (`model_id`) and L1
   (path) are `exact`. Their sidecar value is the spec value (`rtmw-wholebody`). The last column
   gives the exporter value as an exporter departure. The proposal bundle
   `proposal-model-id-suffix@openmmlab-exporter` asks the spec to allow it.
3. **yolox row D8 is `out of scope`.** The upstream YOLOX head keeps a score `>=` `score_thr`. The
   spec keeps a score `>` the threshold (skellytracker ADR-Q6W6). The two differ only for a score
   that equals the threshold. The intake writes the verdict and states that the workflow text names
   the threshold comparison as a `near-miss` example. No proposal.
4. **rtmw: two rows are `out of scope`.** The flip test of the upstream test configs, and the
   keypoint visibility that [ADR-0041](0041-rtmw-wrist-gate.md) leaves out. No proposal.
5. **rtmw row T4b is a `near-miss`.** mmpose computes the crop matrix in float32. The spec states
   the crop geometry in exact math. The proposal bundle `proposal-affine-crop-matrix@openmmlab-exporter`
   covers it. The rows T10 (normalization) and D11 (unprojection) are `exact`: they differ only by
   float32 rounding of a result, which the spec accepts (skellytracker ADR-PHJ3). The earlier
   proposal for all three rows (`arithmetic-precision`) is dropped.

## Reason

- A name or a path changes no output, so its row is never a `near-miss`. A value that the exporter
  chooses is `exact` with the exporter defect in the last column (skellytracker
  `specs/model-sidecar/model-addition-workflow/rules.md`, "Rules"). The proposal A header already
  said so.
- D8: the yolox parity found no score that equals the threshold. The user accepts the difference for
  that case.
- Flip test and visibility: the exporter does not run the flip test, and its graph has no visibility
  output. The user decided that the spec does not need to describe them for this model.
- T4b: the float32 matrix changes the crop by 1 grey level on most COCO boxes. That is a change of
  the output, not a rounding of one result.

## Alternatives rejected

1. F1 and L1 as `gap` (9JQK item 10). The workflow rules give `exact` for a name or a path.
2. D8 as a `near-miss` with a proposal. The user keeps `describes` for yolox.
3. T4b `exact`. The workflow names the arithmetic precision as a `near-miss` example when the output
   changes.
4. One proposal for the crop, the normalization and the unprojection. Two of the three rows differ
   only by float32 rounding.
