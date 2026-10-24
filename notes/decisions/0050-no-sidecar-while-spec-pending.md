# 0050 — No family writes a sidecar while its sidecar spec is pending

**Status:** accepted, 2026-10-24 (user, decision 5 of the sidecar review). Code: `rtmdet_person/adapter.py`,
`rtmw/adapter.py`, `pipeline/orchestrator.py`. Supersedes [0040](0040-rtmo-model-only-sidecar-switch.md)
in full. Amends the "Sidecar" section of [`pipeline/ARTIFACT_CONTRACT.md`](../../pipeline/ARTIFACT_CONTRACT.md).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

A family writes a sidecar only when its sidecar intake has the final verdict `describes`. Today no
family has that verdict, so no family writes a sidecar. This entry restates the rules of 0040 and
extends its switch from RTMO to `rtmdet-person` and `rtmw-wholebody133`.

1. `Capabilities` (`pipeline/family.py`) has the optional key `sidecar`. `CAPABILITY_DEFAULTS` gives
   the default of each capability: `accuracy` False, `performance` False, `sidecar` True.
2. `pipeline.orchestrator.has` takes the default of a capability that the adapter does not declare. An
   unknown capability name raises `KeyError`.
3. `pipeline.family.check_adapter` reports each `capabilities` key that is not in
   `CAPABILITY_DEFAULTS` and each value that is not a `bool`.
4. When `sidecar` is False, the sidecar step does not call `write_family_sidecar`. It gives the warning
   `NO_SIDECAR_REASON` in the run summary. When the sidecar file of an earlier run is in the family
   folder, it also gives `EARLIER_SIDECAR_REASON`. The run never removes a sidecar. The family pages are
   rendered as before.
5. `--dry-run` prints the `NO_SIDECAR_REASON` line for each family with `sidecar` False.
6. All three adapters set `"sidecar": False`: `rtmdet-person` (`{"accuracy": True, "performance": True,
   "sidecar": False}`), `rtmw-wholebody133` and `rtmo-coco17-body7` (`{"accuracy": False,
   "performance": False, "sidecar": False}`). Each adapter keeps `sidecar_filename()`, `sidecar()` and
   its `sidecar.py`: the interface requires them, the model reports use `decode_params`, and the tests
   use `build_sidecar`.
7. A new family whose sidecar spec is pending sets `"sidecar": False` explicitly (AGENTS.md section 6).
   Do not write its sidecar on another path.
8. A later decision sets a family to `"sidecar": True` again, when its intake has the verdict
   `describes` (the exporter guide of the skellytracker spec, phase 1 step 5). For RTMO, that change
   also removes the decision comment in `rtmo-coco17-body7.yaml` and makes `rtmo/sidecar.py` write the
   `sha256` of each artifact (0042, "Not repeated").

The generic code has no family name and no family branch. The generic messages name only this
decision.

## Context

- 0040 turned off the RTMO sidecar and kept `rtmdet-person` and RTMW at True. The contract text said
  that an adapter sets False "while the sidecar spec of its family is pending". The two did not agree.
- The sidecar review of 2026-10-24 gave the `rtmdet-person` and RTMW intakes the final verdict
  `does not describe`. `rtmdet-person` has a `near-miss` on the NMS step order and gaps on the NMS
  clamp and the pre-NMS cap. RTMW has gaps on the flip test and the keypoint visibility, and near-misses
  on the score rule and the crop and normalize arithmetic. The guide (phase 1, step 5) has the writer
  write the sidecar only when no row is `near-miss` or `gap`.
- No code reads a written sidecar. The accuracy pass takes its decode values from the adapter
  (`decode_params`), not from the YAML file.

## Rejected

1. Keep the two families at True and change the contract text to "new families". The sidecar then
   describes the model with known differences (for example, RTMW with no flip test).
2. Turn off only RTMW. The `rtmdet-person` intake has the same final verdict.
3. Delete the sidecars of earlier runs. That is a delete in `exports/` that cannot be reversed.

## Effects on existing outputs

- `exports/detectors/object_detectors/rtmdet-person/rtmdet-person.yaml` stays as the last run wrote it,
  with no `source` and no hashes (before 0042). Each run gives `EARLIER_SIDECAR_REASON` for it.
- `exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml` (the old id) and
  `.../rtmo/body7/rtmo-body7.yaml` stay. The adapters do not look at those folders. No run writes
  `rtmw/wholebody133/rtmw-wholebody133.yaml`.
- No key changes. No export key, source key or report key has a sidecar input or a capability.

## Not repeated

- The default of `sidecar` is True. A new family that leaves out the key writes a sidecar. Set
  `"sidecar": False` explicitly and test it for each adapter.
- skellybench prints "The sidecar leaves out this model" on the model page and in the run-summary
  failure banner when an accuracy comparison fails. With `sidecar` False there is no sidecar, so that
  text is not correct for `rtmdet-person`. skellybench owns the text. Do not vendor or patch it here.
- Do not remove `rtmdet_person/sidecar.py`, `rtmw/sidecar.py` or `rtmo/sidecar.py`, or the hash check of
  0042. The next sidecar round uses them.
