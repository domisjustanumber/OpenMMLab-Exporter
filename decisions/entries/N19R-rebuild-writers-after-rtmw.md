# N19R — Rebuild writers for rtmdet-person and rtmo-coco17-body7 after rtmw

**Status:** accepted, 2026-11-06 (user); superseded by [8QD0](8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md), 2026-11-09 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry supersedes [ADR-W2Y4](W2Y4-intake-rulings-yolox-rtmw.md) in full. Only its item 1
changes. The intakes are `payload/intake.md` of the hand-over bundles
`model-yolox-person@openmmlab-exporter` and `model-rtmw-wholebody133@openmmlab-exporter`
([ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md)).

1. **Writers and draft families (changes W2Y4 item 1).**
   [Artifact contract, Sidecar](../../pipeline/ARTIFACT_CONTRACT.md#sidecar) states the kept rules
   of [ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md) items 1 to 9: the spec 2.0.0 writers of
   `yolox-person` and `rtmw-wholebody133`, the quoted `schema_version`, `source`, one `batching`
   (b3) with `batch_conversion`, the artifact hashes and their check, and the `sidecar_writer`
   capability. All six families keep `capabilities["sidecar"]` False
   ([ADR-0050](0050-no-sidecar-while-spec-pending.md)).
   - `rtmdet-person` and `rtmo-coco17-body7` get spec 2.0.0 writers and rebuild bundles. This work
     starts when the rtmw intake gets the verdict `describes`. It does not wait for a landed
     example.
   - `rtmpose-halpe26` and `dwpose-wholebody133-ubody` keep draft writers. They get no work until
     yolox and rtmw complete the export and `describes` process.
2. **Ids.** The ids and folders of [ADR-0039](0039-keypoint-model-id-format.md) stay:
   `rtmw-wholebody133` in `rtmw/wholebody133/`. The rtmw intake rows F1 (`model_id`) and L1 (path)
   are `exact`. Their sidecar value is the spec value (`rtmw-wholebody`). The last column gives the
   exporter value as an exporter departure. The proposal bundle
   `proposal-model-id-suffix@openmmlab-exporter` asks the spec to allow it.
3. **yolox row D8 is `out of scope`.** The upstream YOLOX head keeps a score `>=` `score_thr`. The
   spec keeps a score `>` the threshold (skellytracker ADR-Q6W6). The two differ only for a score
   that equals the threshold. No proposal.
4. **rtmw: two rows are `out of scope`.** The flip test of the upstream test configs, and the
   keypoint visibility that [ADR-0041](0041-rtmw-wrist-gate.md) leaves out. No proposal.
5. **rtmw row T4b is a `near-miss`.** The proposal bundle
   `proposal-affine-crop-matrix@openmmlab-exporter` covers the float32 crop matrix of mmpose. The
   rows T10 (normalization) and D11 (unprojection) are `exact`: they differ only by float32
   rounding of a result, which the spec accepts (skellytracker ADR-PHJ3).

## Reason

- skellytracker ADR-SE3Y item 6: the content commit that adds `common.license` waits for the
  rebuild bundles of its re-export request. Three of them are from this exporter: `rtmdet-person`,
  `rtmw-wholebody` and `rtmo-body7`.
- The skellytracker response r1 of `model-yolox-person@openmmlab-exporter` (2026-11-06) defers the
  yolox example until that content commit, because the key `license` has no section at the current
  text (`V-format.composition-5`). Thus under W2Y4 item 1, no example of this exporter could land.
- The start waits for the rtmw `describes` verdict. The rtmw rows that are open (the crop matrix and
  the SimCC score) and the verification batches of skellytracker ADR-50BW can still change the
  writer code that the two families share with rtmw.
- Items 2 to 5 keep the reasons of W2Y4.

## Consequences

- The pack permission of [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) stays for yolox and
  rtmw only. When the two rebuild writers exist, a new entry supersedes 3Y2Y and adds the two
  families.
- The `rtmo-coco17-body7` rebuild uses the 0039 id and folder. It goes with
  `proposal-model-id-suffix@openmmlab-exporter`, whose part 7 gives `rtmo-body7` as `needs-export`.

## Alternatives rejected

1. Keep W2Y4 item 1. The SE3Y content commit, and each example of this exporter, then stay blocked.
2. Start the two writers now. The open rtmw rows and the verification batches can still change the
   shared writer code.
