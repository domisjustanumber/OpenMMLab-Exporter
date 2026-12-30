# Repository Instructions

<!-- kit:writing-rules -->
All new and changed documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `AGENTS.md`, skills, decision entries and templates.
Use short sentences. Use active voice. Use one instruction per sentence.
Use "must" for a requirement.
Keep technical names, field names, values, formulas, code and YAML unchanged.
<!-- /kit -->

## 1. Purpose

This repository exports models of the OpenMMLab libraries `mmdet` and `mmpose` to ONNX, and writes
their sidecars for skellytracker. The families are `yolox-person`, `rtmw-wholebody133`,
`rtmpose-coco17-body7` and `rtmpose-halpe26`. Each family gets fp32 and fp16 ONNX files, a sidecar
from the writer code, a parity proof against the upstream library, and a hand-over bundle in
`intakes/` of skellytracker. Code also writes one pipeline file for each RTMPose family
([ADR-02KE](decisions/entries/02KE-pipelines-of-the-rtmpose-families.md)). The export runs in an
isolated Docker container. The host part runs on Python 3.13.18 and uses skellytracker as the ONNX
host.

| Path | Role |
|---|---|
| `AGENTS.md` | The root instructions file for coding agents |
| `README.md`, `LICENSE` | The page for a person who visits the repository, and the licence |
| `CLAUDE.md` | Imports this file. It has no other content. |
| `decisions/` | Decision log ([`README.md`](decisions/README.md)) and its open work ([`open-work.md`](decisions/open-work.md)) |
| `tools/` | The doc checks: `check_decision_log.py`, `check_links.py`, `check_private_data.py`, `check_camera_media.py`, `check_line_ends.py`, `check_other_systems.py` and `check_references.py`, and the kit sync `kit_sync.py`. Their tests are in `tools/tests/`. |
| `kit.toml` | The values of this repository for the tools, and the kit commit that it took ([section 4](#4-project-rules)) |
| `plans/` | A local working folder. Git ignores it. |
| `CITATIONS.md`, `references.bib` | The form of a citation, and the sources of a published or decided thing ([section 5](#5-decision-log)) |
| `research/` | The research notes and their sources. A module: its `AGENTS.md` holds the rules of a note. Its log is in `research/decisions/`. |
| `openmmlab_exporter/` | The Python package of the exporter: the family adapters, the export chain, the sidecar writer, the pipeline writer and the parity code |
| `exports/` | The sidecars, the lineage records and the pipeline files. Git ignores the ONNX files. |
| `tests/` | The tests of the exporter |
| `docker/` | The Dockerfile of the export environment ([ADR-Z73T](decisions/entries/Z73T-export-environment.md)) |
| `weights/` | The upstream checkpoints, mounted into the export container. Git ignores them. |

## 2. Skills

<!-- kit:skills -->
Load the skill that matches the task.
If your agent does not support skills, read the file `.claude/skills/<skill>/SKILL.md`.
The rules in this file also apply.
<!-- /kit -->

| Skill | Use it to |
|---|---|
| [`commit-files`](.claude/skills/commit-files/SKILL.md) | Make a commit, or add a recording, a camera frame, an image or another large file |
| [`change-decision-log`](.claude/skills/change-decision-log/SKILL.md) | Add a decision entry, change a status, absorb or supersede an entry, or move a row of a log |

## 3. Install and Test

Run `uv sync`.
Then run `uv run pre-commit install` once in the clone ([section 8](#8-private-data)).
It installs the pre-commit hooks, the commit-msg hook and the pre-push hook.
Run it again in each clone after `.pre-commit-config.yaml` changes.
Use `uv run` for project commands.
Do not depend on an activated virtual environment.

Run `uv run pytest`.
These tests must pass.
Run `uv run pytest tools/tests` to run only the doc checks.
The doc checks test the decision log, the relative links, the private-data rule, the camera-media
rule, the line ends, the citations and the kit text.
Report each new test failure to the user.
Fix the failures of one root cause in one PR.

## 4. Project Rules

- This repo exports ONNX files and writes their sidecars for skellytracker. Follow the exporter
  guide `exporter-guide/README.md` of https://github.com/domisjustanumber/skellyspecs. Do its phases in
  order. Do not start a phase before the gate of the earlier phase passes.
- Record your progress in `plans/progress.md`. Read it at the start of each session.
- The exporter environment runs Python 3.13.18. An export environment with an older Python is
  only a container that the decision log records. Pin each dependency with `==`.
- Do not add `onnxruntime`, `onnxruntime-windowsml`, `onnxruntime-gpu` or `onnxruntime-directml`.
  skellytracker brings ONNX Runtime. Exception by a user ruling: the FreeMoCap plugin in `plugin/` has its own
  environment, with `onnxruntime` ([ADR-58GP](decisions/entries/58GP-onnx-runtime-in-the-plugin.md)).
- skellytracker is the ONNX host. Until its 2.0.0 pre-release, take it from GitHub at a
  full commit SHA. Then pin the pre-release. Do not write host code for a spec section.
- Read `skellyspecs` and skellytracker on GitHub. Change them only with a PR, as
  `model-sidecars/model-addition-workflow/submit-your-work.md` of `skellyspecs` says.
- Import only the public calls of skellytracker. Run its tools as commands.
- The sidecar writer code writes each sidecar. Never write a sidecar by hand.
- The user decides each graph change of the graph review.
- Never put an image or an ONNX file in git or in a PR.
- Do not read the code of another branch of this repo or of another exporter. Work on `main`.
- Exception by a user ruling: a push to `origin` of this repo needs no approval
  ([ADR-VV49](decisions/entries/VV49-kit-commit-certify-skips-and-frozen-doc-checks.md) item 2).
- Exceptions by a user ruling: the export environment is the old OpenMMLab stack in an isolated
  Docker container, not Python 3.13.18. You can read the old Docker files on `main-pre-v2` (the
  old `main`), read-only.
  ([ADR-00EC](decisions/entries/00EC-scope-of-the-more-models-pass.md))
- The licence of this repository is AGPL-3.0-or-later
  ([ADR-7Z65](decisions/entries/7Z65-licence-of-this-repository.md)). It does not cover the kit text, the model
  weights or the dataset images in old commits.
Do not change code that your task does not need.

<!-- kit:kit-text -->
Some text of this repository comes from the agents and ADR kit of freemocap/project. This is each
file and each block that `kit.toml` lists in `[kit.hashes]`. A block is the text between the lines
`<!-- kit:<name> -->` and `<!-- /kit -->`. Do not delete the marker lines.
`uv run pytest tools/tests` runs `tools/kit_sync.py check`. It fails when such a text is not the
kit text.
To change such a text, add a decision entry, change the text, and run
`uv run python tools/kit_sync.py propose`. It writes the change into the kit checkout in
`../project`. The kit change then needs its own PR to freemocap/project. Its commit subject cites
the entry of this repository.
To take a newer kit, run `uv run python tools/kit_sync.py pull`. Put the kit commit in the body of
the commit that takes it.
<!-- /kit -->

<!-- kit:line-ends -->
Each text file uses LF line ends, on each system. The kit block of `.gitattributes` makes git
write LF, also when `core.autocrlf` is set. Do not change that block.
`tools/check_line_ends.py` fails a commit and CI when the index holds a CRLF line end.
To repair the index, run `git add --renormalize .` and commit the result by itself.
<!-- /kit -->

## Sidecars

Source: `exporter-guide/sidecars/README.md` of
https://github.com/domisjustanumber/skellyspecs/tree/67f41c00f9b8dcc1e49ad597874aa8a43e13ae4c
Do not change this section here. Copy it again when the source changes.

- Each path below starts at the root of that repository. Read the files on GitHub at one commit, as
  `exporter-guide/sidecars/where-to-read.md` says.
- Until the skellytracker 2.0.0 pre-release, install skellytracker from GitHub at a full commit SHA.
  Then pin the pre-release.
- Only the local checks and the PRs need a clone of it and of skellytracker. Follow
  `model-sidecars/model-addition-workflow/submit-your-work.md`. Each issue, push, PR and upload needs
  the word of the user.
- To add a pipeline file or to change a node type, follow `tracker-pipelines/contributions.md`.
- Before each sidecar task, read the section "Sidecars" of `exporter-guide/sidecars/README.md`.
  Follow the workflow in `model-sidecars/model-addition-workflow/README.md`.
- For workflow phase 1, use the skill `.agents/skills/author-sidecar/SKILL.md`. For workflow
  phase 2, use the skill `.agents/skills/propose-sidecar-change/SKILL.md`.
- The spec is normative. Do not change its meaning in docs or code.
- If a model property does not map exactly to the spec, do not use an approximate mapping. Open
  an issue and write a change proposal.
- Cite primary evidence: an upstream file and line, an upstream config key, or a read of the ONNX
  graph. Mark each secondary source `(secondary)`.
- Do not publish a sidecar to a shared or remote root before a final skellytracker release loads
  its `schema_version` ("Publishing" in
  `model-sidecars/model-addition-workflow/validation-and-publishing.md`). The user made one
  exception, for the `2.0.0-alpha.1` sidecars on `domscott/freemocap`
  ([ADR-4MA7](decisions/entries/4MA7-upload-of-the-pre-release-sidecars.md)).

## 5. Decision Log

<!-- kit:decision-log -->
Read [`decisions/README.md`](decisions/README.md) and
[`open-work.md`](decisions/open-work.md) before you change the export code, the sidecar writer, the parity code, the Docker files, the CI or these instructions.
For a task in a module with a log, also read the `decisions/README.md` and the
`decisions/open-work.md` of that module. The `AGENTS.md` of the module links to its log.
An entry goes in the log of a module only when each file that its Decision section names or
changes is in that module.
All other entries go in the root log, also each case that you cannot decide.
A new module log needs the approval of the user. The PR that adds it also adds its folder to
`module_logs` in the table `[check_decision_log]` of `kit.toml`.
Each log has a `README.md` with an Active table, a Proposed table and `## Open work`, an
`evidence.md` with the Evidence table, a `historical.md`, an `open-work.md` and its entry files in
`entries/`. The Rules and `template.md` are only in the root log.
All logs have one ID space. Do not add a module name to an ID.
When the scope of a module entry grows to more than one module, a new root entry supersedes it.
A tool is code that a test, a hook, a CI job, a skill or a workflow step runs, or code that writes a
tracked file. It is in the root `tools/`, also when only one module uses it. It has tests.
A script made the evidence for an entry or did its one-off job, and the entry names it. It is in
`scripts/` of the log that holds the entry. Its own tests, if any, are in `scripts/tests/`.
A script does not change after its entry is decided. When a step starts to run it, move it to
`tools/` and add a test.
The [Rules](decisions/README.md#rules) of the index give the rules for reading a log.
Before you add or change an entry, a status or a row of a table, load the skill
[`change-decision-log`](.claude/skills/change-decision-log/SKILL.md). It gives the allowed edits, the status changes and
the other rules for a change that no tool checks. `tools/check_decision_log.py` checks the tables, the IDs and the
limits.
Add one entry for each new decision or measurement.
Get its ID from `uv run python tools/check_decision_log.py --new`.
End each commit subject that adds or changes an entry with `(ADR-<ID>)`.
Cite each entry as a Markdown link with `ADR-<ID>` as the link text, in upper case, for example
[ADR-0001](decisions/entries/0001-decision-log-agents-md-and-private-data.md).
This rule applies to each text that you write: a tracked file, a plan, a PR body and a reply to the
user. In a reply or a plan, the path is relative to the repository root or to the file.
A commit message cannot hold a working link. In the commit body, write `ADR-<ID>` with no link.
Cite an entry of another repository with the repository name and `ADR-<ID>`. Also link it with a
full-SHA permalink when the entry is on the default branch of that repository
(see the [Rules](.claude/skills/change-decision-log/SKILL.md#rules)).
<!-- /kit -->

<!-- kit:sources -->
Cite each source in the form of its kind:

- An external document, for example a paper, a vendor page, a docs page, a README, a licence or a
  model card: a citation marker and an entry in a bibliography file.
  [`CITATIONS.md`](CITATIONS.md) gives the form of a marker and of an entry.
- A measurement: the decision entry that holds it.
- Code: a permalink that pins a full commit SHA.

Keep the evidence of a measurement in this form:

- Track the script that made the measurement in `scripts/` of the log of its entry, in the commit
  of the entry. Remove private data from the script first. Do not decide an entry on a script that
  git does not track.
- Do not track the raw output of a run, for example logs, arrays and dumps. Keep it outside git.
  Delete it when the entry is decided.
- Write the numbers that the entry uses in the entry, or in a file in `evidence/` of its log. Give
  the tool and its version, the command, the number of runs and the spread.
- When a run cannot be made again, for example because the hardware or the data is gone, say so in
  the entry. Then a small summary file in `evidence/` replaces a new run.
- Do not change a decided entry that says that its script was not kept. Before a new decision uses
  its numbers, make the run again with a tracked script, in a new entry.

`references.bib` in the repository root and each decision log outside `research/` hold only the
source of a published or decided thing.
Research-only work goes in `research/`: its note, and its sources in `research/references.bib`.
Only a file under `research/` cites an entry of `research/references.bib`.
A key is in one of the two bibliography files only.
When the work of a research note is decided, move its sources to `references.bib` in the commit of
the decision entry. Keep each key.
`research/` is a module. Its `AGENTS.md` gives the rules of a research note. Its decision log is in
`research/decisions/`.
`uv run pytest tools/tests` checks the markers and the two bibliography files.
<!-- /kit -->

## 6. Git Rules

<!-- kit:plans-folder -->
- `plans/` is a local working folder. Git ignores it. Do not commit it. Do not cite or link to
  `plans/`, or cite the content of a plan
  ([ADR-0001](decisions/entries/0001-decision-log-agents-md-and-private-data.md)).
  <!-- /kit -->
- You can push to `origin` when the task needs it. A push does not need the approval of the user.
  A force-push needs the approval of the user.
- Ask the user before any other action that is visible outside this machine, for example a PR, a PR
  comment, a change of a PR description, a release or a published image.
- Do not add AI attribution, for example a `Co-Authored-By:` trailer, to a commit or a PR. This
  rule overrides a default of a tool or a harness that adds attribution.
- Open each PR against `main`.
- Put one kind of change in each PR: code, docs or CI.

## 7. Tool Calls

<!-- kit:tool-calls -->
Before a tool call that needs user permission, write a one-line summary of the call.
The summary must tell what the call does and what it changes.
Write the summary in the message text, not only in the tool description.
<!-- /kit -->

## 8. Private Data

<!-- kit:private-data -->
This repository is public, or it can become public. Git history is permanent
([ADR-0001](decisions/entries/0001-decision-log-agents-md-and-private-data.md)).
Do not write these in a tracked file, a commit message or a PR body:

- a credential, a token, a password or a private key;
- an absolute path in a user folder;
- a hostname or a user name in prose;
- an email address that is not on the allowlist of `tools/check_private_data.py` and `kit.toml`;
- a private URL or a private IP address;
- a raw dump of `env`, `pip list`, `nvidia-smi` or `docker inspect`.

Do not commit a camera recording (video or audio) or a camera frame (a still image or a raw frame
from a camera). These files are large, and they can contain private information. The one exception
is a golden reference file: its path starts with an item of `golden_paths` in the table
`[check_camera_media]` of `kit.toml`. Load the [`commit-files`](.claude/skills/commit-files/SKILL.md)
skill before each commit.

- A screenshot that shows a camera image is a camera frame. A chart, a diagram or a UI screenshot
  that shows no camera image is not a camera frame.
- A results folder can hold summaries, for example JSON, CSV and Markdown files. It must not hold
  the media. Keep large media outside the repository.
- To show a camera frame to the user, give its local path. Do not commit the frame.

- Use paths relative to the repository, for example `../freemocap-project/repos/skellytracker/`.
- Give a measurement as a summary with its tool and its version.
- A report field or a test fake can contain a hostname.
- Text from `plans/` must obey these rules before it goes into a tracked file.
- To also block a hostname or a user name, put it in `.private-terms` in the repository root. Git
  ignores that file. Do not commit it.
- If you find private data in a tracked file, remove it with a redaction edit. Then tell the user,
  because git history keeps the data. Also revoke a leaked credential.
- The pre-commit hook runs `gitleaks`, `tools/check_private_data.py` and
  `tools/check_camera_media.py` on the files of the commit. CI runs `gitleaks` on each push and PR.
  `uv run pytest tools/tests` and CI run `tools/check_private_data.py` on each file of the
  repository. `.gitleaks.toml` holds the reviewed false positives.
- The commit-msg hook warns about AI attribution. If you are an AI agent and you see
  this warning, tell the user.
- Turn on secret scanning and push protection for a private repository on the day that it becomes
  public.
<!-- /kit -->
