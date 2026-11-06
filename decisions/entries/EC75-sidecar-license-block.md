# EC75 — The sidecar license block for yolox-person and rtmw-wholebody133

**Status:** accepted, 2026-11-06 (user rulings of 2026-11-06; skellytracker ADR-SE3Y).

## Decision

1. **Writers.** The `yolox-person` and `rtmw-wholebody133` writers write the `license` block of
   skellytracker ADR-SE3Y item 2. The values are constants in `yolox_person/license.py` and
   `rtmw/license.py`. All sizes of a family share one block. The four draft writers do not change.
2. **Placement.** `license` comes directly after `role` and before `input`. The section
   `common/license.md` of the spec is not written yet, so this order is a choice of this repository.
3. **Sources and rulings.** The values come from the license research of 2026-11-06. The user ruled
   on that date:
   - COCO 2017 is `CC-BY-4.0 AND LicenseRef-COCO-Images` (Q1).
   - COCO-WholeBody is `CC-BY-NC-4.0 AND LicenseRef-COCO-Images` (Q2).
   - A distillation teacher counts as a start checkpoint (Q4). Where a checkpoint name and its config
     disagree, the list holds the union of both dataset sets (Q5). Neither rule adds a dataset.
   - sub-JHMDB is `unknown` (Q6). COFW is `CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images` (Q11).
   - The UBody ref is `LicenseRef-UBody-Media`.
4. **Unknowns.** Five `rtmw-wholebody133` datasets are `unknown`: AI Challenger, CrowdPose,
   sub-JHMDB, Halpe-FullBody and WFLW. Each reason names each source checked and the date.
5. **Check.** Before the write, `pipeline.sidecar.check_sidecar_license` checks the block rule by rule
   (`V-common.license-1` to `-7`). A failure raises `SidecarError` with the rule.
6. **SPDX list.** `V-common.license-3` uses the pinned ids of the SPDX License List `v3.29.0`
   (2026-09-16) in `pipeline/spdx/spdx-ids.json`, from `tools/spdx_ids.py`. The parser
   `pipeline.spdx.parse_expression` accepts ids, `LicenseRef-<idstring>`, `AND`, `OR`, `WITH`,
   parentheses and `+`. Ids match without regard to case. Deprecated ids are valid.

The tables are in [yolox-person, License and training data](../../yolox_person/README.md#license-and-training-data)
and [rtmw-wholebody133, License and training data](../../rtmw/README.md#license-and-training-data).
[Artifact contract, Sidecar](../../pipeline/ARTIFACT_CONTRACT.md#sidecar) states the check.

## Reason

- ADR-SE3Y item 6 asks the exporters for the rebuild sidecars with the `license` block.
- The exporter knows the configs and the start checkpoints of each upstream model.
- A pinned list makes the check hermetic and gives the same result in each checkout.

## Consequences

- The weights are `Apache-2.0`, but each dataset of both families is non-commercial, research only,
  or unknown, or it holds such a part. Thus the training data does not clear the models for
  commercial use.
- `SIDECAR_SECTIONS` does not name `common.license` until the spec has the section and its vectors.
- The spec package rejects `license` until stage M8 of skellytracker (ADR-SE3Y, Consequences).

## Alternatives rejected

1. Write `license` at the end of the document. Identity and license are both catalog data, so the
   block stays near `role`.
2. Check only the keys, not the SPDX expression. `V-common.license-3` needs a valid expression.

## Open work

See [open-work.md](../open-work.md).
