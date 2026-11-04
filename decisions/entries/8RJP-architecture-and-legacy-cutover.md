# 8RJP — Architecture and the legacy cutover

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0021](0021-adopt-schema3-architecture.md),
[ADR-0033](0033-partial-p8-cutover.md) and [ADR-0036](0036-retire-legacy-evidence-scripts.md) in
full. It changes no decision.

1. **Architecture.** The project uses the skellybench schema-3 architecture. The package layout is
   the table in [`AGENTS.md`](../../AGENTS.md#1-purpose) and in the
   [`change-module` layout](../../.claude/skills/change-module/SKILL.md#layout). There are six family
   adapters: `rtmdet_person/`, `yolox_person/`, `rtmw/`, `rtmo/`, `rtmpose/` and `dwpose/`
   ([ADR-0054](0054-rtmpose-halpe26-export-only.md),
   [ADR-0055](0055-dwpose-wholebody133-ubody-export-only.md),
   [ADR-0058](0058-yolox-person-export-only.md)). An adapter holds the identity, the export, the
   artifact contract, the preprocessing, the sidecar and the report data of its family.
2. **Pipeline.** `pipeline/` is built on the `FamilyAdapter` protocol in `pipeline/family.py`.
   `export_all.py` passes the adapter objects in. The pipeline must have no family branches. The
   generic packages `onnx_runtime/`, `onnx_convert/` and `report_core/` must have no family code. The
   [dependency rules](../../AGENTS.md#dependency-rules) state the import limits.
3. **Docker bridge.** `exporter/` is the Docker bridge only: `docker_runner.py`, `worker/` and
   `models.py` (D3). `models.py` keeps only the shared Docker constants. The Docker code stays
   OpenMMLab-specific (D1). The installed packages, the clones and `/data/pth` as the weights path do
   not change. Only the image lifecycle and the worker flags can change (D1, D2).
4. **Model registry.** The adapter identities are the only model registry. `download_files.py` builds
   its list of expected checkpoints from `identity.all_weights`. `all_weights` holds only the
   checkpoint of the identity. There is no `backbone_weights` field, because an export never reads
   the `init_cfg` backbone checkpoints ([ADR-0032](0032-rtmw-l-config-pairing-and-backbones.md)).
5. **Tests on the identities.** The config guards run against the identities in
   `tests/test_identities.py`: the input size
   ([ADR-5MH4](5MH4-pose-family-contracts.md), item 2) and the channel order
   ([ADR-5MH4](5MH4-pose-family-contracts.md), item 1). The sidecar schema tests are in the adapter tests.
6. **Reports.** skellybench writes and renders all reports
   ([Output layout](../../Readme.md#output-layout)). The legacy `exporter/report.py` is gone.
7. **Raw export chain.** The chain is in [Export](../../Readme.md#export): the mmdeploy dynamic export
   from the unchanged upstream configs, then a host step, then `specialize_batch` (D9). The host step
   is the NMS cut for the person detectors ([ADR-T05Z](T05Z-person-detectors-and-nms-cut.md), item 2)
   or the masked score for RTMO ([ADR-0060](0060-rtmo-masked-score.md)). RTMW, RTMPose and DWPose
   have no host step.
   [Reuse](../../Readme.md#reuse-d10-d11) states the reuse by key.
8. **Legacy modules.** These legacy modules are removed: `exporter/export_all.py`, `export_onnx.py`,
   `nms_cut.py`, `nms_decode.py`, `onnx_eval.py`, `preprocess.py`, `quantize.py`, `report.py`,
   `sidecar.py`, `validation.py`, `benchmark.py`, `wholebody_schema.py` and `coco17_schema.py`. Do not
   restore them ([export and accuracy rules](../../AGENTS.md#export-and-accuracy-rules)). Commit
   [`38ed76f`](https://github.com/domisjustanumber/OpenMMLab-Exporter/commit/38ed76f1221d68987e1d56b84daa99559d97588c) holds the last legacy state.
9. **Legacy evidence scripts.** `make_variants.py`, `run_baselines.py` and `bench_ingraph_nms.py` are
   deleted, because they import the removed modules. Commit `38ed76f` holds them. Their results stay
   in [ADR-0013](0013-fp16-and-batch-parity.md), [ADR-0002](0002-published-ap-gate.md) and
   [ADR-0016](0016-ingraph-nms-at-runtime-thresholds.md). `color_order.py` is ported to the adapters
   `rtmdet_person`, `rtmw` and `rtmo`. It is in `decisions/scripts/`.
10. **Tag.** The git tag `pre-schema3` is deleted. A doc must cite commit `38ed76f`, not the tag.
11. **Cutover.** The P8 cutover is done ([Migration status](../../Readme.md#migration-status)). The
    old reports are not migrated (D18). The `--force` re-export of 2026-10-21 made all 66 artifacts
    again. The pre-schema-3 reports are removed from `exports/`, and `eval_cache/` is removed.
12. **Documentation.** All new and changed documentation must use ASD-STE100
    ([`AGENTS.md`](../../AGENTS.md#repository-instructions)).

## Reason

[ADR-0036](0036-retire-legacy-evidence-scripts.md) changed rules of
[ADR-0021](0021-adopt-schema3-architecture.md) and [ADR-0033](0033-partial-p8-cutover.md) in part.
It deleted the tag `pre-schema3` and the three scripts that ran at it.
[ADR-0021](0021-adopt-schema3-architecture.md) also listed three families, the NMS cut for RTMDet
only and an open re-export. [ADR-0033](0033-partial-p8-cutover.md) listed the
`backbone_weights` field. Later entries changed these rules. This entry gives each rule in its current
form in one place. The reasons for each rule stay in the superseded entries.

## Evidence

The evidence stays in [ADR-0033](0033-partial-p8-cutover.md) (the test count before the removal) and
in [ADR-0035](0035-published-artifact-reuse-and-p8-reexport.md) (the P8 re-export: 66 artifacts,
every AP comparison `ok`).

## Not repeated

- Do not restore the removed modules or the scripts to run them. To reproduce a legacy result, check
  out `38ed76f` in a separate worktree.
- Do not point a doc at the tag `pre-schema3`. The tag does not exist.
