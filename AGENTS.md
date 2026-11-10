# Repository Instructions

All new and changed documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `AGENTS.md`, `Readme.md`, skills, contracts, module docstrings, decision entries
and templates.
Use short sentences. Use active voice. Use one instruction per sentence.
Use "must" for a requirement.
Keep technical names, field names, values, formulas, code and YAML unchanged.

## 1. Purpose

This repository exports OpenMMLab models to ONNX in fp32 and fp16 with a static batch size.
The models are the person-only RTMDet detectors (`rtmdet-person`), the HumanArt YOLOX person
detectors (`yolox-person`), RTMW whole-body pose models (`rtmw-wholebody133`), RTMO pose models
(`rtmo-coco17-body7`), RTMPose Halpe26 pose models (`rtmpose-halpe26`) and DWPose pose models
(`dwpose-wholebody133-ubody`).
Only `rtmdet-person` has accuracy and performance passes. The other families export only.
The program writes skellybench schema-3 reports, run summaries, a family overview and one skellytracker
sidecar for each family that declares one.
The only entry point is `export_all.py`. Run `uv run python export_all.py --help`.
Read `Readme.md` first. It has the CLI, the output layout and the Docker image workflow.

| Path | Role |
|---|---|
| `AGENTS.md` | The root instructions file for coding agents |
| `CLAUDE.md` | Imports this file. It has no other content. |
| `export_all.py` | Thin CLI |
| `pipeline/` | Orchestration |
| `rtmdet_person/`, `yolox_person/`, `rtmw/`, `rtmo/`, `rtmpose/`, `dwpose/` | Family adapters |
| `onnx_runtime/`, `onnx_convert/`, `report_core/` | Generic packages |
| `exporter/` | Docker bridge only: `docker_runner.py`, `models.py`, `worker/` |
| `mmdeploy-convert/` | Configs, `download_files.py`, `Dockerfile.exporter` |
| `decisions/` | Decision log ([`README.md`](decisions/README.md)) and its open work ([`open-work.md`](decisions/open-work.md)). The migration decisions D1 to D32 are in [`migration-decisions.md`](decisions/migration-decisions.md). |
| `tools/` | The doc checks: `check_decision_log.py`, `check_links.py`, `check_private_data.py` and `check_ai_attribution.py`. Their tests are in `tools/tests/`. |
| `notes/` | Code maps of this repository and of the sibling exporters. They are not normative. |
| `plans/` | A local working folder. Git ignores it. |

## 2. Skills

Load the skill that matches the task.
If your agent does not support skills, read the file `.claude/skills/<skill>/SKILL.md`.
The rules in this file also apply.

| Skill | Use it to |
|---|---|
| [`run-exports`](.claude/skills/run-exports/SKILL.md) | Run exports, accuracy checks, benchmarks, or report rebuilds. Handle the Docker image. |
| [`change-module`](.claude/skills/change-module/SKILL.md) | Change code, tests, or dependency pins. It has the layout and the contract list. |

## 3. Install and Test

Run `uv sync`.
It also installs the `dev` group: `pytest` and `pre-commit`.
Then run `uv run pre-commit install` once in the clone ([section 8](#8-private-data)).
It installs the pre-commit hooks, the commit-msg hook and the pre-push hook.
Run it again in each clone after `.pre-commit-config.yaml` changes.
Use `uv run` for project commands.
Do not depend on an activated virtual environment.

Run `uv run pytest`.
These tests must pass.
Run `uv run pytest tools/tests` to run only the doc checks.
The doc checks test the decision log, the relative links and the private-data rule.
Report each new test failure to the user.
Fix the failures of one root cause in one commit.

Do not add tests that need network access, Docker, model weights, or COCO data.
Use fake objects, temporary paths, and monkeypatch.
Use `tests/_graphs.py` for synthetic ONNX graphs and `tests/_pipeline_fakes.py` for pipeline fakes.

## 4. Project Rules

Do not change code that your task does not need.

### Dependency rules

`tests/test_import_boundaries.py` enforces these rules.

- `report_core`, `onnx_runtime` and `onnx_convert` must not import `skellybench`, `torch`,
  `torchvision`, `exporter`, or an adapter package (`rtmdet_person`, `yolox_person`, `rtmw`, `rtmo`,
  `rtmpose`, `dwpose`).
- `report_core` uses only the standard library.
- `onnx_runtime/providers.py` must not import `onnxruntime` at module scope.
- An adapter package must not import `pipeline`, `onnx_runtime`, `onnxruntime`, `skellybench`,
  `torch`, `torchvision`, or `faster_coco_eval`. An adapter may import `exporter` (the Docker bridge)
  and `onnx_convert`.
- `pipeline` may connect all packages. It has no family branches. It must not import `torch`,
  `torchvision`, `pycocotools`, or `faster_coco_eval`.
- No host package imports `torch`, `torchvision`, or `pycocotools`. Only `decisions/scripts/` and
  the container workers may use them.
- Only `skellybench` and `decisions/scripts/` may import `faster_coco_eval`. The exporter parses
  annotations with `json`.
- `export_all.py` must stay a thin CLI.
- `skellybench` is an external dependency with a plain-data API. Do not vendor it.
- Every ONNX Runtime session calls `ort.preload_dlls()` first
  ([ADR-TXP5](decisions/entries/TXP5-dependencies-and-host-decoder.md)).

### Contracts

Before you change a package, read the contract files that apply.
Do not skip a contract because a change looks small.

| File | Applies to |
|---|---|
| `pipeline/ARTIFACT_CONTRACT.md` | Raw exports, published fp32 and fp16 artifacts, the creation chain, the sidecar |
| `pipeline/REPORT_CONTRACT.md` | Reports, run IDs, devices, accuracy and performance reports, Docker rules |
| `onnx_convert/FP16_CONTRACT.md` | fp16 conversion, graph repairs, batch specialization |
| `rtmdet_person/ACCURACY_CONTRACT.md` | Source pass, ONNX passes, thresholds, the published-AP gate, notes |
| `rtmdet_person/DECODE_RULES.md` | The two decoders and the letterbox |
| `yolox_person/README.md` | The export-only person detector family and its open items |
| `rtmw/README.md`, `rtmo/README.md`, `rtmpose/README.md`, `dwpose/README.md` | Pose families and their open items |

The two decoders of `rtmdet-person` differ by design: the mmdet decode scores the source and the
sidecar NMS decode scores the ONNX files. `rtmdet_person/preprocess.py` and `onnx_runtime/preprocess.py`
are independent copies of the letterbox. If you change one, change the other in the same commit.

### Export and accuracy rules

- Do not overwrite a JSON report. JSON reports are written once. Use `--force` to supersede.
- Do not add a report that exists only as JSON in the `exports/` root. Run summaries and the family
  overview are HTML only.
- Export from the upstream OpenMMLab configs unchanged
  ([ADR-0007](decisions/entries/0007-upstream-configs-only.md)). The export and the source pass use
  the same upstream `model_cfg`. The detection deploy configs keep only the base, the input shape and
  the dynamic batch axis.
- Cut the NMS tail of detector graphs on the host (`onnx_convert/nms_cut.py`,
  [ADR-T05Z](decisions/entries/T05Z-person-detectors-and-nms-cut.md)). RTMO keeps its in-graph NMS. Its rows get the masked score on the host
  (`onnx_convert/masked_score.py`, [ADR-0060](decisions/entries/0060-rtmo-masked-score.md)).
- The default batch is 3. The default precision is fp16. fp16 also exports fp32
  ([ADR-M4HF](decisions/entries/M4HF-cli-and-model-selection.md)).
- Score the source model with `tools/test.py` in the container
  ([ADR-0023](decisions/entries/0023-source-pass-and-notes.md)).
- The source AP must match the published model-zoo AP within 0.01
  ([ADR-04Q8](decisions/entries/04Q8-accuracy-gates-and-reuse.md)).
- Run every ONNX evaluation on the host GPU. Decode as the sidecar declares. Never use the CPU for a
  full evaluation ([ADR-0010](decisions/entries/0010-validation-split.md)).
- Compare ONNX with the source by whole-run COCO AP. Keep TF32 on
  ([ADR-0012](decisions/entries/0012-tf32-left-on.md)).
- Compare fp16 with its fp32 parent. fp32 against the source fails above 0.005. fp16 against fp32 fails
  above 0.01. There is no warn band ([ADR-04Q8](decisions/entries/04Q8-accuracy-gates-and-reuse.md)).
- The program reuses source passes and raw exports when their keys match
  ([ADR-04Q8](decisions/entries/04Q8-accuracy-gates-and-reuse.md)). There is no `eval_cache/`.
- Never set `CUDA_DEVICE_ORDER`.
- Do not put torch, torchvision, or pycocotools on the host.
- The published Docker image `domscott/openmmlab-exporter:df-<sha>` is the only source of weights at run
  time. `mmdeploy-convert/pth/` is a build input only. The `download_files.py` manifest limits it. Do not
  read weights from it for an export ([ADR-F5VE](decisions/entries/F5VE-docker-image.md)). The flags are
  `--rebuild-docker` and `--no-docker-build` ([ADR-M4HF](decisions/entries/M4HF-cli-and-model-selection.md)).
- Do not restore the removed `exporter/*` modules (`export_all`, `export_onnx`, `nms_cut`, `onnx_eval`,
  `quantize`, `report`, `sidecar`, `validation` and others). Commit
  [`38ed76f`](https://github.com/domisjustanumber/OpenMMLab-Exporter/commit/38ed76f1221d68987e1d56b84daa99559d97588c)
  holds them (the last legacy state,
  [ADR-8RJP](decisions/entries/8RJP-architecture-and-legacy-cutover.md)).
- Do not add int8 export.
- Do not add an import that breaks the [dependency rules](#dependency-rules).
- Do not commit `exports/` or `build/`.
- Do not edit or delete files in `exports/` or `build/` by hand. Use `--force`.
- Save Playwright screenshots to `temp/playwright/`. Do not save them in the repository root.
- A family whose sidecar spec is pending sets `capabilities["sidecar"]` to False. Do not write its
  sidecar on another path ([ADR-0050](decisions/entries/0050-no-sidecar-while-spec-pending.md)).

## Sidecars

Source: `../freemocap/skellytracker/specs/draft/exporter-guide/sidecars/README.md`, skellytracker commit `42358a3e8e45ed7251b1410fc256abb3d3268b40`.
Do not change this section here. Copy it again when the source changes.

- The sidecar spec is in the skellytracker checkout `../freemocap/skellytracker`. Read it there,
  read-only. Do not change a file in that checkout. The only exception: the new version folders of
  your own bundles in `intakes/`. Read
  `../freemocap/skellytracker/specs/model-sidecar/model-addition-workflow/hand-over.md`.
- Run the batch check in the checkout environment:
  `uv run --project ../freemocap/skellytracker --no-sync python -B ../freemocap/skellytracker/tools/intake_bundle.py batch ...`.
  Do not add skellytracker as a dependency yet.
- Before each sidecar task, read the section "Sidecars" of
  `../freemocap/skellytracker/specs/draft/exporter-guide/sidecars/README.md`. Follow the workflow in
  `../freemocap/skellytracker/specs/model-sidecar/model-addition-workflow/README.md`.
- For workflow phase 1, use the skill
  `../freemocap/skellytracker/.claude/skills/author-sidecar/SKILL.md`. For workflow phase 2, use
  the skill `../freemocap/skellytracker/.claude/skills/propose-sidecar-change/SKILL.md`.
- The spec is normative. Do not change its meaning in docs or code.
- If a model property does not map exactly to the spec, do not use an approximate mapping. Write a
  change proposal and stop.
- Cite primary evidence: an upstream file and line, an upstream config key, or a read of the ONNX
  graph. Mark each secondary source `(secondary)`.
- Do not publish a `vNEXT` sidecar to a shared or remote folder. Publish a sidecar only after the
  release step ("Publishing" in
  `../freemocap/skellytracker/specs/model-sidecar/model-addition-workflow/validation-and-publishing.md`).

## 5. Decision Log

Read [`decisions/README.md`](decisions/README.md) and
[`open-work.md`](decisions/open-work.md) before you change export, accuracy, sidecar or Docker code,
the evidence scripts or these instructions.
For a task in a module with a log, also read the `decisions/README.md` and the
`decisions/open-work.md` of that module. The `AGENTS.md` of the module links to its log.
An entry goes in the log of a module only when each file that its Decision section names or
changes is in that module.
All other entries go in the root log, also each case that you cannot decide.
A new module log needs the approval of the user. The commit that adds it also adds its folder to
`LOG_DIRS` of `tools/check_decision_log.py`.
Each log has a `README.md` with an Active table, a Proposed table and `## Open work`, a
`historical.md`, an `open-work.md` and its entry files in `entries/`. The Rules and `template.md` are only in the root log.
All logs have one ID space. Do not add a module name to an ID.
When the scope of a module entry grows to more than one module, a new root entry supersedes it.
A tool is code that a test, a hook, a CI job, a skill or a workflow step runs, or code that writes a
tracked file. It is in the root `tools/`, also when only one module uses it. It has tests.
A script made the evidence for an entry or did its one-off job, and the entry names it. It is in
`scripts/` of the log that holds the entry. Its own tests, if any, are in `scripts/tests/`.
A script does not change after its entry is decided. When a step starts to run it, move it to
`tools/` and add a test.
The [Rules](decisions/README.md#rules) of the index give the allowed edits, the status changes and
the rules that no tool checks. `tools/check_decision_log.py` checks the tables, the IDs and the
limits.
Add one entry for each new decision or measurement.
Get its ID from `uv run python tools/check_decision_log.py --new`.
End each commit subject that adds or changes an entry with `(ADR-<ID>)`.
Cite each entry as a Markdown link with `ADR-<ID>` as the link text, in upper case, for example
[ADR-YA3F](decisions/entries/YA3F-decision-log-agents-md-and-private-data.md).
This rule applies to each text that you write: a tracked file, a plan, a PR body and a reply to the
user. In a reply or a plan, the path is relative to the repository root or to the file.
A commit message cannot hold a working link. In the commit body, write `ADR-<ID>` with no link.
Cite an entry of another repository with the repository name and `ADR-<ID>`. Also link it with a
full-SHA permalink when the entry is on the default branch of that repository
(see the [Rules](decisions/README.md#rules)).
D1 to D32 are the rows of [`migration-decisions.md`](decisions/migration-decisions.md). Do not change
a row. [ADR-29WB](decisions/entries/29WB-kit-migration.md) gives the rows that later entries changed.

## 6. Git Rules

- `plans/` is a local working folder. Git ignores it. Do not commit it. Do not cite or link to
  `plans/`, or cite the content of a plan
  ([ADR-YA3F](decisions/entries/YA3F-decision-log-agents-md-and-private-data.md)).
- You can push to `origin` when the task needs it. A push does not need the approval of the user.
  A force-push needs the approval of the user.
- Ask the user before any other action that is visible outside this machine, for example a PR, a PR
  comment, a release or a published Docker image.
- Do not add AI attribution, for example a `Co-Authored-By:` trailer, to a commit or a PR.
- Commit to `main`. Do not open a side branch unless the user names one.
- Put one kind of change in each commit: code, docs or CI. Commit a source change and its tests in
  one commit.

## 7. Tool Calls

Before a tool call that needs user permission, write a one-line summary of the call.
The summary must tell what the call does and what it changes.
Write the summary in the message text, not only in the tool description.

## 8. Private Data

This repository is public, or it can become public. Git history is permanent
([ADR-YA3F](decisions/entries/YA3F-decision-log-agents-md-and-private-data.md)).
Do not write these in a tracked file, a commit message or a PR body:

- a credential, a token, a password or a private key;
- an absolute path in a user folder;
- a hostname or a user name in prose;
- an email address that is not on the allowlist of `tools/check_private_data.py`;
- a private URL or a private IP address;
- a raw dump of `env`, `pip list`, `nvidia-smi` or `docker inspect`.

- Use paths relative to the repository, for example `../freemocap/skellytracker/specs/`.
- Give a measurement as a summary with its tool and its version.
- A report field or a test fake can contain a hostname.
- Text from `plans/` must obey these rules before it goes into a tracked file.
- To also block a hostname or a user name, put it in `.private-terms` in the repository root. Git
  ignores that file. Do not commit it.
- If you find private data in a tracked file, remove it with a redaction edit. Then tell the user,
  because git history keeps the data. Also revoke a leaked credential.
- The pre-commit hook runs `gitleaks` and `tools/check_private_data.py`. CI runs `gitleaks` on each
  push and PR. `.gitleaks.toml` holds the reviewed false positives.
- The commit-msg hook warns about AI attribution. If you are an AI agent and you see
  this warning, tell the user.
- Turn on secret scanning and push protection for a private repository on the day that it becomes
  public.
