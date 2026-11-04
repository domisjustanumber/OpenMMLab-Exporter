# 0040 — RTMO exports the model only: the adapter capability `sidecar`

**Status:** accepted, 2026-10-24 (user, M1 option (a), T5; questions S1 to S6 as recommended); superseded by [0050](0050-no-sidecar-while-spec-pending.md), 2026-10-24 (recorded 2026-11-04, main). Code:
`pipeline/family.py`, `pipeline/orchestrator.py`, `rtmo/adapter.py`.
Supersedes in part [0025](0025-pose-export-only-and-rtmo.md) and D6 in
[migration-decisions.md](../migration-decisions.md): the statement that the pose families "make fp32 and
fp16 artifacts and the sidecar". Amends the "Sidecar" section of
[`pipeline/ARTIFACT_CONTRACT.md`](../../pipeline/ARTIFACT_CONTRACT.md).
[0020](0020-rtmo-sidecar-contract.md) is not superseded. It stays the contract of `rtmo/sidecar.py`.

## Decision

RTMO is not part of the current round of sidecar spec changes. For now RTMO exports the model only:
the pipeline writes no RTMO sidecar.

1. `Capabilities` (`pipeline/family.py`) has the optional key `sidecar`. `CAPABILITY_DEFAULTS` gives
   the default of each capability: `accuracy` False, `performance` False, `sidecar` True.
   `rtmdet-person` and `rtmw-wholebody133` set `"sidecar": True` explicitly.
2. `pipeline.orchestrator.has` takes the default of a capability that the adapter does not declare. An
   unknown capability name raises `KeyError`.
3. `pipeline.family.check_adapter` reports each `capabilities` key that is not in
   `CAPABILITY_DEFAULTS` and each value that is not a `bool`. A misspelled key (for example `sidcar`)
   cannot then write a sidecar without a sign.
4. When `sidecar` is False, the sidecar step does not call `write_family_sidecar`. It gives the warning
   `NO_SIDECAR_REASON` in the run summary. When the sidecar file of an earlier run is in the family
   folder, it also gives `EARLIER_SIDECAR_REASON`. The run never removes a sidecar (S1). The family
   pages are rendered as before.
5. `--dry-run` prints the `NO_SIDECAR_REASON` line for each family with `sidecar` False.
6. `rtmo/adapter.py` sets `capabilities = {"accuracy": False, "performance": False, "sidecar": False}`.
   `sidecar_filename()`, `sidecar()` and `rtmo/sidecar.py` stay unchanged: the interface requires them,
   `rtmo/model_report.py` uses `decode_params`, `tests/test_rtmo.py` compares `build_sidecar` with the
   committed example [`rtmo-coco17-body7.yaml`](../rtmo-coco17-body7.yaml), and the later sidecar round
   uses them.
7. A new family whose sidecar spec is pending sets `"sidecar": False` explicitly (AGENTS.md section 6).
   Do not write its sidecar on another path.
8. A later decision sets RTMO to `"sidecar": True` again, when the RTMO sidecar round starts. That
   change also removes the 0040 comment in `rtmo-coco17-body7.yaml`.

The generic code has no family name and no family branch. The generic messages name only this
decision.

## Context

- Before this change, the pipeline wrote the sidecar of every family on every run, also for an
  export-only family (`pipeline/ARTIFACT_CONTRACT.md`, "Sidecar").
- The current RTMO sidecar describes the graph with the in-graph NMS (0020). The parked host NMS cut
  (local work in `plans/rtmo/`, not committed) replaces that graph and its sidecar. The user deferred
  that work on 2026-10-24.

## Rejected

1. Remove RTMO from `FAMILY_PACKAGES`. That also stops the RTMO export.
2. A family branch in `pipeline`. AGENTS.md section 4 forbids it.
3. `adapter.sidecar()` returns `None`. The reason is then not visible, and the interface changes.
4. The program deletes the sidecar of an earlier run. That is a delete in `exports/` that cannot be
   reversed.

## Effects on existing outputs

- The only RTMO sidecar on disk is `exports/detectors/keypoint_detectors/rtmo/body7/rtmo-body7.yaml`
  (the old id, written 2026-10-21). No run wrote `rtmo/coco17/rtmo-coco17-body7.yaml`.
- After [0039](0039-keypoint-model-id-format.md), the adapter does not look at `rtmo/body7/`. The next
  run leaves that folder. No page links it. The folder has no JSON report. The user does not have to
  do anything.
- This change changes no key. The RTMO export key (`rtmo/export.py`, `export_key`) has no sidecar input
  and no capability. RTMO has no source key and no report key. The next `--pose` run exports RTMO again
  in the container because of 0039 (the stem changed), not because of this decision.

## Not repeated

- Do not remove or rewrite `rtmo/sidecar.py` while `sidecar` is False. The model report and the tests
  use it.
- The default of `sidecar` is True. A new family that leaves out the key writes a sidecar. Set
  `"sidecar": False` explicitly and test it for each adapter. The `check_adapter` guard finds a
  misspelled key, not a missing key.
- The skellybench text "The sidecar leaves out this model" (model pages, run-summary failure banner) is
  not correct for an accuracy family with `sidecar` False. No such family exists now.

_Edited 2026-11-04 (main): link repair._
