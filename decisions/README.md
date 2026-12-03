# Decision log

This log records the technical decisions of OpenMMLab-Exporter, with their reasons and evidence. Read this
file and [open-work.md](open-work.md) before you change the export code, the sidecar writer, the parity code, the Docker files, the CI or the agent instructions. The
[Rules](#rules) tell you which entries to read
([ADR-0001](entries/0001-decision-log-agents-md-and-private-data.md)).

Each entry gives the decision, its reason, the evidence (when there is evidence), the alternatives
rejected and a "Not repeated" section for pitfalls already found. When a decision changes, add a new
entry that supersedes the old entry in full. The body of a decided entry changes only by the edits
that the skill [`change-decision-log`](../.claude/skills/change-decision-log/SKILL.md) allows. To write an entry,
load that skill and use [template.md](template.md).

## Index

### Active

These entries are `accepted`.

| # | Decision | Status |
|---|----------|--------|
| [0001](entries/0001-decision-log-agents-md-and-private-data.md) | Decision log and its rules; `AGENTS.md` files hold the instructions; `plans/` is local; no private data | accepted |
| [DBC7](entries/DBC7-rebuild-scope-and-export-environment.md) | Rebuild on `v2`; first pass `yolox-person` `m` and `rtmw-wholebody133` `l-256` in fp32 and fp16; old OpenMMLab stack in Docker; old Docker files readable | accepted |
| [SY9S](entries/SY9S-bootstrap-kit-commit-and-answers.md) | Kit commit 2caee87 and the answers to the kit questions; skipped units; `target_branch` `v2` during the rebuild | accepted |
| [2JE8](entries/2JE8-skellytracker-path-source-and-folders.md) | skellytracker from the checkout as a path source; exact pins; package `openmmlab-exporter` 1.0.0; folders `openmmlab_exporter/` and `tests/` | accepted |
| [Z73T](entries/Z73T-export-environment.md) | Export environment: `docker/Dockerfile` (old OpenMMLab stack), local tag `df-<sha12>`, weights mounted from ignored `weights/`; EP packs `cuda` and `trt-rtx` | accepted |
| [JS1A](entries/JS1A-source-of-rtmw-wholebody133.md) | Source of `rtmw-wholebody133` `l-256`: mmpose 1.3.2, config, checkpoint SHA-256, `inference_topdown` as reference | accepted |
| [T1VK](entries/T1VK-source-of-yolox-person.md) | Source of `yolox-person` `m`: mmdet 3.3.0 with the mmpose HumanArt config and checkpoint, `inference_detector` as reference | accepted |
| [NE8G](entries/NE8G-yolox-constant-priors.md) | `yolox-person`: the prior grid is a constant buffer of the static input size; the fp16 file loads with no Cast repair | accepted |
| [CD9M](entries/CD9M-yolox-argmax-person-score.md) | `yolox-person`: `scores` `[B, A]` is the person score where `person` is the argmax class, else 0 | accepted |
| [1MZ7](entries/1MZ7-final-files-fp16-and-lineage.md) | Final files in `exports/` (sidecar layout); fp16: onnxconverter-common 1.16.0 `keep_io_types`, no `value_info`; `lineage.json`; two-export determinism check | accepted |
| [7KRR](entries/7KRR-sidecar-writer-and-hand-over-payload.md) | Sidecar writer and family values; b3 published (`converts`); input B; payload `handover/`; kept ruling on yolox D8; license blocks of 2026-11-06 | accepted |

### Proposed

These entries wait for a decision of the user. Section is the section or area of the change, or
`none`.

| # | Decision | Section | Status |
|---|----------|---------|--------|

The entries that are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done` are in [historical.md](historical.md).
The entries that are `evidence` are in [evidence.md](evidence.md).

## Open work

The open work is in [open-work.md](open-work.md).

## Rules

<!-- kit:reading-rules -->
- Read the Active entries that apply to your task. Then you do not repeat a settled question. Before
  you make a measurement, scan the rows of `evidence.md` of each log, and read the entries that
  apply. Then you do not repeat a completed measurement. `evidence.md` and its entries are not in
  the read path. Read a Proposed entry only for work in its section, or when a skill
  tells you to. Read an entry of [historical.md](historical.md) only to find the reason for a
  decision.
- A decision that a document or code refers to must be in an entry. "This log" in an older entry or
  in the Rules means all logs.
- Delete an open-work item when the work is done. Put a dated fact in `open-work.md` or in an
  entry, not in `AGENTS.md`.
- Before you add or change an entry, a status or a row of a table, load the skill
  [`change-decision-log`](../.claude/skills/change-decision-log/SKILL.md). It gives the rules for
  each change to a log.
<!-- /kit -->
