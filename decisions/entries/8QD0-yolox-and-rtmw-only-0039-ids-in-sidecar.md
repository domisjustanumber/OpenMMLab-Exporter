# 8QD0 — Only yolox and rtmw go ahead; the 0039 ids are the sidecar values

**Status:** accepted, 2026-11-09 (user).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry supersedes [ADR-N19R](N19R-rebuild-writers-after-rtmw.md) in full. Items 1, 2 and 5
change. Items 3 and 4 stay. The intakes are `payload/intake.md` of the hand-over bundles
`model-yolox-person@openmmlab-exporter` and `model-rtmw-wholebody133@openmmlab-exporter`.

1. **Families (changes N19R item 1).** Only `yolox-person` and `rtmw-wholebody133` get sidecar
   work: the spec 2.0.0 writers and the hand-over bundles.
   [Artifact contract, Sidecar](../../pipeline/ARTIFACT_CONTRACT.md#sidecar) states the kept rules
   of [ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md) items 1 to 9. All six families keep
   `capabilities["sidecar"]` False ([ADR-0050](0050-no-sidecar-while-spec-pending.md)).
   - `rtmdet-person`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody` are
     deferred. They keep their draft writers. They get no sidecar work and no rebuild bundle.
   - No verdict starts the work on a deferred family. A new entry must start it.
   - The rtmw bundle does not wait for a rebuild bundle of a deferred family.
2. **Ids (changes N19R item 2).** The ids and folders of
   [ADR-0039](0039-keypoint-model-id-format.md) are the values of the sidecar and of the intake.
   For rtmw, the `model_id` is `rtmw-wholebody133`, the files are
   `rtmw-wholebody133-<size>_b3_<precision>.onnx` and the sidecar is
   `detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml`.
   - The rtmw intake rows F1 (`model_id`), F5 (file names) and L1 (path) give these values with the
     verdict `exact`. Their basis is part 2 of skellytracker ADR-52NQ (`proposal-model-id-suffix`,
     accepted, not landed).
   - These rows have no exporter departure.
   - The intake names the spec heading "Keypoint detector id" as text, not as a link, until 52NQ
     lands (skellytracker ADR-730P).
3. **yolox row D8 is `out of scope`.** The upstream YOLOX head keeps a score `>=` `score_thr`. The
   spec keeps a score `>` the threshold (skellytracker ADR-Q6W6). The two differ only for a score
   that equals the threshold. No proposal.
4. **rtmw: two rows are `out of scope`.** The flip test of the upstream test configs, and the
   keypoint visibility that [ADR-0041](0041-rtmw-wrist-gate.md) leaves out. No proposal.
5. **rtmw row T4b is `exact` (changes N19R item 5).** The landed text of
   `pre.resize.affine_person_crop` gives the float32 steps of `M` (skellytracker ADR-3S5G). The
   host follows these steps ([ADR-HJF1](HJF1-host-adopts-landed-spec-text.md)). The rows T10
   (normalization) and D11 (unprojection) stay `exact`: they differ only by float32 rounding of a
   result, which the spec accepts (skellytracker ADR-PHJ3).

## Reason

- User, 2026-11-09: "I want the r5 layout across the board." "RTMO is deferred for now. RTMW must
  land now." "Only yolox and rtmw are for now, every other model is deferred."
- The skellytracker response r5 of `proposal-model-id-suffix@openmmlab-exporter` (2026-11-09):
  "Write the next model-rtmw-wholebody133 version for the layout of this proposal, and tell the user
  if that is not possible."
- The skellytracker response r4 of `model-rtmw-wholebody133@openmmlab-exporter` (2026-11-09) asks
  for a new version after the landed crop, SimCC and normalize text.
- Items 3 and 4 keep the reasons of N19R.

## Consequences

- Item 2 needs no code change. Each writer already writes the 0039 id and folder (for example
  `rtmw/identity.py`).
- The pack permission of [ADR-Z6J3](Z6J3-verification-batches-1-2-3-6.md) item 3 does not change.
- The rtmw example cannot land in skellytracker yet. Two skellytracker content commits must land
  first, and each waits for the `rtmo-body7` rebuild bundle, which item 1 defers:
  - the `common.license` section (skellytracker ADR-SE3Y item 6). Until it lands, the key `license`
    breaks `V-format.composition-5`. The yolox example waits for the same commit.
  - the model id grammar (skellytracker ADR-52NQ, response r5 finding 2).
- Only a skellytracker ruling can let these commits land without the `rtmo-body7` rebuild. The rtmw
  intake tells the skellytracker session about item 1.

## Alternatives rejected

1. Keep N19R item 2: the spec value `rtmw-wholebody` in the rows, with the 0039 id as a departure.
   The response r5 asks for the layout of the proposal.
2. Wait for the `rtmo-coco17-body7` rebuild. The user deferred every family other than yolox and
   rtmw.
