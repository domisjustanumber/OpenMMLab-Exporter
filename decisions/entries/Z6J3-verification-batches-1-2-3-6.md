# Z6J3 — Verification batches 1, 2, 3 and 6, and the hand-over tool

**Status:** accepted, 2026-11-06 (user).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry supersedes [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) in full. Items 1 and 2
change from batch 4 to batch 6 and from 4 to 6 input B items. Item 3 adds the proposal bundles.

1. **Verification batches.** [Readme, Verification batches](../../Readme.md#verification-batches)
   states the rule: `yolox-person` and `rtmw-wholebody133` export each size and precision at the
   batches 1, 2, 3 and 6 into the family folder. The sidecar lists only b3. The b1, b2 and b6 files
   stay for the later benchmark, and they are removed before the bundle is published.
2. **The hand-over tool.** [Readme, Hand-over](../../Readme.md#hand-over) states the outputs of
   `export_all.py --handover`. `external` lists the b1, b2, b3 and b6 files. Input B holds the 6
   COCO val2017 images with the lowest ids that have a person box (not crowd, positive size), each
   with its largest person box. The tool never runs `pack`.
3. **Pack permission.** A pack into `../freemocap/skellytracker/intakes/` needs the approval of the
   user for each pack. The allowed bundles are the `model` bundles of `yolox-person` and
   `rtmw-wholebody133` and the proposal bundles of this exporter. A pack is the only write into the
   skellytracker checkout.

## Reason

- skellytracker landed the verification-batches proposal of this exporter (skellytracker ADR-50BW,
  and ADR-JY47 for its workflow and tool). Its `verify` now refuses a model bundle without batch 6
  of each pair or without 6 input B items (responses r2 of both model bundles, 2026-11-06).
- Batch 6 is a batch size that end users run, and it also serves as a benchmark value (user).
- The user approved each proposal pack of 2026-11-06. Item 3 states that practice.
- Items 1 and 2 keep the other reasons of 3Y2Y.

## Consequences

- The b4 files in the family folders are no longer verification files. No tool removes them, and
  the project rule stays: do not delete files in `exports/` by hand.
- Each model bundle needs a new `--handover` run: new input B, a new batch check and new
  `vector-runs.yaml`.

## Evidence

- Code: `pipeline/handover.py` (`VERIFICATION_BATCHES`, `INPUT_B_ITEMS`) and its tests.
- [ADR-TB5R](TB5R-verification-batches-1-2-6-evidence.md): `static-batch-v1` passes at N = 1, 2 and
  6 on all yolox and rtmw sizes.
