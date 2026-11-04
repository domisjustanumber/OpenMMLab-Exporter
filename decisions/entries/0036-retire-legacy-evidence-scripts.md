# 0036 — Retire the legacy evidence scripts and the tag `pre-schema3`

**Status:** accepted, 2026-10-21 (user); superseded by [8RJP](8RJP-architecture-and-legacy-cutover.md), 2026-11-04 (main). Completes [0033](0033-partial-p8-cutover.md) and
[0035](0035-published-artifact-reuse-and-p8-reexport.md).

## Decision

- Delete the git tag `pre-schema3`. It was never pushed.
- Delete the three evidence scripts that import the removed `exporter/*` modules:

| Script | Imported | Results in |
|---|---|---|
| `make_variants.py` | `exporter.export_onnx`, `exporter.quantize` | [0013](0013-fp16-and-batch-parity.md) |
| `run_baselines.py` | `exporter.validation`, `exporter.models` | [0002](0002-published-ap-gate.md) |
| `bench_ingraph_nms.py` | `exporter.onnx_eval` | [0016](0016-ingraph-nms-at-runtime-thresholds.md) |

- The results stay in the entries above. Those entries are not changed (AGENTS.md section 7).
- Commit `38ed76f` (the commit that the tag named) is in the history of `schema3-migration` on
  GitHub. It holds the scripts and the legacy modules. Docs that pointed at the tag now point at this
  commit.

## Reason

The legacy code ran only on the machine of the user. The user kept the tag only until one full
export sweep passed on the schema-3 pipeline. The `--force` re-export of 0035 is that sweep: 66
artifacts, every AP comparison `ok`.

## Not repeated

- Do not restore the scripts to run them. Check out `38ed76f` in a separate worktree if a result must
  be reproduced.
