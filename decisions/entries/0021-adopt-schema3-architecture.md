# 0021 — Adopt the schema-3 architecture

**Status:** accepted, 2026-10-21 (plan D1–D3, D9, D18; phases P0 to P8); superseded by [8RJP](8RJP-architecture-and-legacy-cutover.md), 2026-11-04 (main). Code: `export_all.py`,
`pipeline/`, `onnx_runtime/`, `onnx_convert/`, `report_core/`, `rtmdet_person/`, `rtmw/`, `rtmo/`,
`exporter/docker_runner.py`, `exporter/worker/`. Plan decisions: [migration-decisions.md](../migration-decisions.md) (the plan file is local only since [0038](0038-plans-local-only.md)).
The other entries of the migration are [0022](0022-skellybench-exporter-split.md) to
[0033](0033-partial-p8-cutover.md).

## Decision

The project moves to the skellybench schema-3 architecture of the exporter architecture prompt. The
legacy `exporter/*` modules are replaced by these packages (plan section 2):

| Package | Role |
|---|---|
| `export_all.py` | The thin CLI ([0026](0026-cli-changes.md)) |
| `pipeline/` | The orchestration, built on the `FamilyAdapter` protocol in `pipeline/family.py` |
| `rtmdet_person/`, `rtmw/`, `rtmo/` | The family adapters. They hold the model registry (identity), export, preprocessing, sidecar and report data |
| `onnx_runtime/`, `onnx_convert/`, `report_core/` | Generic packages. They have no family code |
| `exporter/` | The Docker bridge only (D3): `docker_runner.py`, `models.py` (Docker constants), `worker/` |

- Three families share one pipeline, so the pipeline has no family branches. `export_all.py` passes
  the adapter objects in (plan section 3).
- skellybench writes and renders all reports. The legacy `exporter/report.py` is deleted
  ([0022](0022-skellybench-exporter-split.md)).
- The raw export is the mmdeploy dynamic export, then the host NMS cut (RTMDet only,
  [0008](0008-cut-nms-tail.md)), then batch specialization (D9). Raw exports and source passes are
  reused by key ([0028](0028-raw-export-and-source-pass-reuse.md)). The image workflow is in
  [0030](0030-published-image-workflow.md).
- Old reports are not migrated (D18). `exports/` was backed up in P0, and the old reports are to be
  removed before a `--force` re-export makes the new ones. This re-export is still open
  ([0033](0033-partial-p8-cutover.md)).
- The legacy code stays available at tag `pre-schema3`.

## Reason

- The reference exporter (`../RoboFlow-Exporter`) already has this architecture. One report format,
  one reuse mechanism and one CLI make the exporters comparable in skellybench.
- Only this project and skellybench matter for compatibility. The other exporters move to the new
  skellybench later, so skellybench could change without backward compatibility (plan,
  "Compatibility").
- The decisions 0001 to 0017 are orthogonal to the prompt or are overridden by entries of this
  series. 0018 to 0020 are newer than the prompt and are kept (plan, "Precedence").

## Status of the phases

The plan records each phase and its date (section 9). P8 is partly done
([0033](0033-partial-p8-cutover.md)).

## Not repeated

- Docker stays OpenMMLab-specific code (D1). The installed packages, the clones and `/data/pth`
  as the weights path do not change. Only the image lifecycle and the worker flags change (D2).
- Do not restore the removed `exporter/*` modules. Read them at tag `pre-schema3` if needed.

_Edited 2026-11-04 (main): link repair._
