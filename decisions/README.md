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
| [02KE](entries/02KE-pipelines-of-the-rtmpose-families.md) | One pipeline for each RTMPose family in `exports/pipelines/`, written by code from the built-in; size m; `expand_ratio` 1.33 and 1.21 | accepted |
| [G9SM](entries/G9SM-final-pair-with-the-accepted-review-answers.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name; folders; declared format `2.0.0-alpha.2`; clones for the tools | accepted |
| [VV49](entries/VV49-kit-commit-certify-skips-and-frozen-doc-checks.md) | Kit commit of `kit.toml` and the answers to the kit questions; skipped units with certify; secret scan on each PR; frozen sync in the doc checks | accepted |
| [Z73T](entries/Z73T-export-environment.md) | Export environment: `docker/Dockerfile` (old OpenMMLab stack), local tag `df-<sha12>`, weights mounted from ignored `weights/`; EP packs `cuda` and `trt-rtx` | accepted |
| [3BPD](entries/3BPD-halpe-val-for-the-halpe26-score-map.md) | The Halpe26 score maps use Halpe val and the Halpe sigmas; neck and hip have no label and are not in the fit | accepted |
| [4Y72](entries/4Y72-checkpoints-of-the-more-models-sizes.md) | The 21 checkpoints of the more-models sizes with their SHA-256; strict load in the container | accepted |
| [T1VK](entries/T1VK-source-of-yolox-person.md) | Source of `yolox-person` `m`: mmdet 3.3.0 with the mmpose HumanArt config and checkpoint, `inference_detector` as reference | accepted |
| [NE8G](entries/NE8G-yolox-constant-priors.md) | `yolox-person`: the prior grid is a constant buffer of the static input size; the fp16 file loads with no Cast repair | accepted |
| [CD9M](entries/CD9M-yolox-argmax-person-score.md) | `yolox-person`: `scores` `[B, A]` is the person score where `person` is the argmax class, else 0 | accepted |
| [5D61](entries/5D61-the-export-root-changes-only-after-two-equal-exports.md) | Final files in `exports/`, replaced only after two equal exports; fp16 float32 I/O; RTMPose: ScaleNorm, one Sigmoid in 3 sizes, stay float32; lineage | accepted |
| [00EC](entries/00EC-scope-of-the-more-models-pass.md) | Scope: `rtmpose-coco17-body7` and `rtmpose-halpe26` in 7 sizes, all sizes of `rtmw-wholebody133` and `yolox-person`, fp32 and fp16; Docker export stack; sources | accepted |
| [EJF8](entries/EJF8-sidecar-writer-and-a-fields-file-name-with-no-at-sign.md) | Sidecar writer, format 2.0.0-alpha.2, `source.version` 1.2.0-alpha.1; b3 published; input B as hashes; payload; keypoint block; licences; fit record | accepted |
| [BHM2](entries/BHM2-the-user-accepts-two-calculation-differences.md) | Accepted near-misses: row D11 (float32 against float64) of the four families, and row D4a (NMS) of `yolox-person` | accepted |
| [SJ87](entries/SJ87-the-repeated-checks-are-in-the-package.md) | The checks of each hand-over are in the package; a NaN fails; only a passed result replaces the last one; one preprocessing at a time | accepted |
| [QJM4](entries/QJM4-the-converter-plugin.md) | `plugin/` converts RTMPose, RTMW and YOLOX checkpoints of a user for FreeMoCap: own environment, no code of the file runs, copied score map | accepted |
| [58GP](entries/58GP-onnx-runtime-in-the-plugin.md) | The plugin has `onnxruntime==1.30.0` for its self-check, with `protobuf` 3.20.3; the exporter environment still has no ONNX Runtime | accepted |
| [7MDD](entries/7MDD-checks-that-a-wrong-file-could-pass.md) | Stricter checks: raw limit of a detector, lost points, clean code with the networks, checkpoint hashes, and fp32 on a GPU against the CPU | accepted |
| [B355](entries/B355-a-safer-plugin-reader-and-the-shared-kit.md) | Plugin 0.1.1: reads only the network parts, stricter comparison, fp16 file, shared kit, Linux, tests in its own environment | accepted |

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
