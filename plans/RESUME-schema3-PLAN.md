# Resume plan: finish the schema-3 migration

Status: 2026-10-21, stages A, B, C, D, F and G are done. Stage E (the PR into `main`) is the last step. Stage H is later work.
This file is the entry point for the next session.
Read it first, then `CLAUDE.md`, `AGENTS.md`, and the full decision record in
[`architecture-migration-PLAN.md`](architecture-migration-PLAN.md) (decisions D1–D32, §12 review log).

## 1. Where things stand

| Item | State |
|---|---|
| Branch | `schema3-migration`, pushed; PR #1 into `main`. Branched from `onnx-only`. Commit `38ed76f` is the last legacy state (the tag `pre-schema3` is deleted, 0036). |
| Tests | `uv run pytest` passes (411 tests, no GPU, Docker, weights or dataset needed). |
| skellybench | 0.4.0, merged (fast-forward) into `main` at `ad43c97` and pushed. This repo pins that commit (stage D). |
| Docker image | `domscott/openmmlab-exporter:df-dcab32049439` and `:latest`. Republished 2026-10-21 without the four backbone checkpoints: 11 weights, digest `sha256:fe297e9fa18dd31738994209217f124f9f27357e89414aa432c607e3f08807bc` (registry checked). |
| `mmdeploy-convert/pth/` | The 11 manifest checkpoints. The four backbone files were deleted (0032). |
| `exports/` | Schema-3 only: 66 artifacts from the `--force` re-export of 2026-10-21 (0035). The legacy reports and `eval_cache/` are deleted. Backup of the old state: `C:\Users\Dom\GitHub\_backups\OpenMMLab-Exporter\exports-pre-schema3-20261021`. |
| Architecture prompt | `../RoboFlow-Exporter/plans/exporter-architecture-reimplementation-prompt.md`, revised four times on 2026-10-21 (stage G). It is gitignored, so only the local copy exists. Backup before stage G: `C:\Users\Dom\GitHub\_backups\RoboFlow-Exporter\exporter-architecture-reimplementation-prompt.20261021T185834.md`. |

Phase status (details in the migration plan, §9):

| Phase | State |
|---|---|
| P0–P6 | Done. P1 is still on its unmerged skellybench branch. |
| P7 | Done: smoke runs, scorer parity (0029), image determinism (0031), RTMO and RTMW export, backbone check (0032), prompt back-ports. |
| P8 | Done (0033, 0035): legacy code removed, docs rewritten, full `--force` re-export, legacy reports and `eval_cache/` removed. |

Measured on 2026-10-21 (nano, batch 3, full COCO val2017, scratch exports root):

| Subject | AP | Check |
|---|---|---|
| Source (`tools/test.py`) | 0.4033 | Published 0.403 |
| fp32, CUDA | 0.4036 | ΔAP +0.0004 vs source (limit 0.005) |
| fp16, CUDA | 0.4036 | ΔAP −0.0001 vs fp32 (limit 0.01) |

Throughput (end to end, images/s): TensorRT RTX ~280, CUDA ~255, CPU ~235, OpenVINO iGPU ~125.

## 2. Remaining work, in order

Stage results (2026-10-21): A in 0034, B1 in 0032 ("Follow-up"), B2 in `2a8c954`, C in 0035, D in `f93f56d`, F in 0021 to 0027, G in the prompt (fourth revision). Stage E: the user chose a PR into `main`, and keeps the tag `pre-schema3` local until a later full sweep. Follow-ups found on the way are in 0035 ("Observations for later work").

### A. Report updates: stage timings and the dataset (do this before the re-export in C)

JSON reports are written once. Reports written before this stage cannot gain the new fields, because
a re-render only reads the JSON. So finish this stage, then do the full re-export in C.

**Requirements (user, 2026-10-21):**

1. Benchmark figures show the full end-to-end time as **FPS (images/s)** and **ms per image**, plus a
   **breakdown into preprocess, inference and postprocess** ms per image, for the specific execution
   provider of the report. This applies on every page that shows performance.
2. **Model reports and benchmark reports state the dataset** that the benchmark ran against.

**What exists today** (checked on the 2026-10-21 smoke reports):

| Item | State |
|---|---|
| End-to-end FPS and ms/image | In each performance record (`timing.images_per_second`, `timing.ms_per_image`) for each provider and mode. **Only the benchmark page shows both.** The model page shows images/s only. The family overview shows images/s and a "p50 ms" column that is the **median batch time** (12.1 ms for nano b3), not ms per image (3.85 ms). |
| Stage boundaries | Not defined in any contract. `pipeline/benchmark.py:160-176` times `preprocess` (normalize and stack), `inference` and `decode`. In device mode, `inference` also holds the IO binding set-up, the input copy to the device and the output copy back. In host mode these happen inside `session.run`. |
| Source pass timing | `tools/test.py` gives one wall time that includes model load and data loading. It has no stage breakdown. |
| Stage breakdown | **Measured but not reported.** The JSON has an undocumented `timing.stage_ms_per_image` = `{preprocess, inference, decode}`. skellybench does not validate it, and no page shows it. Example, CUDA nano b3 fp32, device mode: preprocess 1.81, inference 1.51, decode 0.28 ms. |
| Postprocess provider | `session.decode_provider` records where the decode ran. It can differ from the pass's provider: a TensorRT RTX pass decodes on CUDA, and an OpenVINO pass decodes on CPU. |
| Excluded letterbox | Recorded only as `protocol.excluded_stages: ["letterbox"]`. Its time is not reported. |
| Dataset, benchmark reports | A `dataset` block is present (`name: coco-val2017`, images used, selection, hashes) and shown on the benchmark page. The name does not state the annotation file or the category subset (person only). Performance reports have `annotation_sha256: null`. |
| Dataset, model reports | **Missing** as its own field. It exists only inside the embedded accuracy snapshots. The model page and the family overview do not say which dataset or categories the AP is measured on. |

**Work in skellybench** (on branch `exporter-plain-data-api`, before stage D merges and pins it). The
new fields are required, so **bump skellybench to 0.4.0**. Reports written with 0.3.0 then fail
validation and readers skip them. That is acceptable: only scratch smoke reports use 0.3.0. Delete
them, do not migrate them.

1. Schema: make the stage breakdown a validated field of a performance record:
   `timing.stages_ms_per_image = {preprocess, inference, postprocess}` (non-negative numbers).
   Add an optional `timing.stage_providers = {preprocess, inference, postprocess}` that names where each
   stage ran, and an optional `timing.excluded_ms_per_image = {letterbox: …}` for the stages left out
   of the total. Do not require the stages to add up exactly to `ms_per_image`. The renderer shows the
   unattributed rest as "other".
   - **Define the stage boundaries once** and record them in the protocol (for example
     `stage_definitions`), as `excluded_stages` is recorded today. Decide where the device copies
     and the IO binding set-up count. Keep the Ultralytics boundaries of 0018 as the reference, so
     the figures stay comparable with YOLO26. Then the same stage names mean the same work for every
     provider and mode.
   - A pass without a breakdown (the source pass, item 5) records the stages as not measured
     (`null`). Do not make up a split.
2. Schema: add a top-level `dataset` block to the model report, built from its own accuracy pass:
   `name`, `split`, `annotation_file`, `categories` (ids and names, for example `[1] person`),
   `images_used` of `images_available`, `selection`, and the two hashes. The validator checks that it
   equals the dataset of `accuracy.self`. Add `annotation_file` and `categories` to the dataset block
   of **accuracy** benchmark reports too.
   - **Performance reports read no annotations** (today `annotation_sha256: null`). They state the image
     source only: the image set (COCO val2017 images), the selection (stride sample of 120) and the
     image-list hash. `annotation_file` and `categories` stay `null` there. Do not invent values.
3. Render:
   - Benchmark page: the performance table shows FPS (images/s), end-to-end ms/image, then preprocess,
     inference and postprocess ms/image, the provider of each stage when it differs, and the
     excluded letterbox time as a note.
   - Model page: the same columns in the performance table (it has images/s only today) and the chart
     tooltip, and a dataset line in the header and the accuracy section.
   - Family overview: a dataset line in the header; end-to-end ms/image and the stage columns in the
     "All rows" table; the breakdown in the hover text. Rename the batch latency column to
     "p50 ms per batch", so nobody reads it as ms per image.
   - Run summary: FPS and ms/image for each artifact.
   - Model page "Methods" table: render the `decode` block as a readable key/value list (nested
     blocks such as `nms` indented), not as a raw Python dict. The benchmark page "Decode" row too.
     A renderer test checks that no `{'` text appears.
4. Tests for the validators and renderers, `capabilities` entries, `CHANGELOG.md`,
   `REPORT_CONTRACT.md`, `docs/api_documentation.md`.

**Work in this repository:**

5. `pipeline/benchmark.py`: write `stages_ms_per_image` with the key `postprocess` (was `decode`),
   `stage_providers` from the session (`decode_provider` for the postprocess stage), and the letterbox
   time as `excluded_ms_per_image`. Use the stage boundaries of item 1. Do the same for the reference
   timing of the ONNX accuracy passes. The source pass has no breakdown (item 1): write `null` stages.
6. Adapters: supply the dataset description through `evaluation()` or a new `dataset()` method:
   - `rtmdet-person`: COCO val2017, `instances_val2017.json`, category 1 person.
   - Export-only families write no model reports, so they need nothing yet.
7. `pipeline/reports.py` and `pipeline/accuracy.py`: fill the new dataset fields.
8. Tests (hermetic). Update `pipeline/REPORT_CONTRACT.md`, `Readme.md` (report section) and add a
   decision entry (for example 0034).
9. Verify with a `--limit 8` run into a scratch exports root, then one full nano b3 run:
   `uv run --group benchmark python export_all.py --detectors --sizes nano --batch 3 --fp16 --benchmark-providers all --no-docker-build --exports-root <scratch>`.
   Without `--group benchmark`, TensorRT RTX and OpenVINO report `unavailable`.
   - For each provider and mode, the unattributed "other" must stay under about 10% of `ms_per_image`
     (today: 3.60 of 3.85 ms on CUDA, about 6%). More than that means the stage boundaries miss work.
     Fix them.
   - Check the benchmark page, the model page, the overview and the run summary with headless
     screenshots.
10. The back-port of these fields to the architecture prompt happens in stage G.

### B. Config and runtime clean-ups (before the re-export in C)

These change the export and source keys, so do them before the full re-export.

**B1. Point the backbone `init_cfg` back at the upstream URL.** Four configs still name
`/data/pth/<backbone>` files that the image no longer holds (0032):

| Config | Backbone file it names |
|---|---|
| `rtmdet_m_640-8xb32_coco-person.py` | `cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth` |
| `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` |
| `rtmw-x_8xb704-270e_cocktail14-256x192.py` | `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth` |
| `rtmw-x_8xb320-270e_cocktail14-384x288.py` | `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth` |

Reason: a path to a missing file misleads a reader, and the upstream URL brings the config closer to
the upstream file (0007). The RTMW-L and RTMO configs already keep their upstream URL.

1. Copy each `checkpoint=` line exactly from the same config in the mmpose v1.3.2 tree in the image
   (`/root/workspace/mmpose/...`). Do not type the URL by hand.
2. Update `mmdeploy-convert/CONFIG_SOURCES.md`: these rows no longer say "repointed at `/data/pth`".
3. The config SHA-256 changes, so the export keys and the source keys change. The planner then marks
   every published artifact of these models as stale (by design). The `--force` re-export in C
   covers this.
4. Verify that the change has no effect on the graph. Export rtmdet-person medium b1, RTMW m b1 and
   RTMW x-256 b1 with `docker run --network none`. Compare the mmdeploy-export SHA-256 with 0032:
   `172bad21…`, `00aa0597…`, `3312bdb1…`. They must be equal.
5. Record the result in decision 0032 (or a short new entry).

**B2. Remove the ONNX Runtime warning** "No registered plugin EP device found for
'CUDAExecutionProvider' with device_id=0".

- Cause (measured 2026-10-21, onnxruntime-gpu 1.31.0): the warning appears only when the CUDA provider
  options hold `device_id`. ORT then looks for a plugin EP device, finds none (built-in CUDA is not a
  plugin; `ort.get_ep_devices()` lists only the CPU), warns, and continues on the built-in provider.
  Other options, or no options, give no warning. `SessionOptions.log_severity_level` does not stop it,
  because the default logger writes it.
- Fix in `onnx_runtime/session.py` (`create_session`; `pipeline/decoders.py` and `NmsDecoder` use it
  too): leave out `device_id` when it is 0, the provider default. Keep it for another index. The
  warning is then correct, because that case really asks for another device.
- Do not lower the global ORT log level. That would hide real warnings.
- Test: the provider options for CUDA device 0 hold no `device_id`, and those for device 1 hold it.
  Check the strict provider check and the GPU UUID mapping for device 0 (they do not read the option).
- Verify on a real run that the log has no such line. On Windows, ORT writes its log lines to a
  redirected stderr as wide characters, which shows as spaced-out text in the logs. With the warning
  gone, most of this noise goes too.

### C. Finish P8 (needs a GPU, Docker and the dataset; about 1–2 h)

Do stages A and B first.

1. Read `.claude/skills/run-exports/SKILL.md`.
2. Back up `exports/` again if it changed after the 2026-10-21 backup.
3. Check the plan: `uv run --group benchmark python export_all.py --detectors --sizes nano,medium --batch 1,2,3 --fp16 --force --benchmark-providers all --dry-run`.
4. Re-export the detector matrix with validation and benchmarks:
   `uv run --group benchmark python export_all.py --detectors --sizes nano,medium --batch 1,2,3 --fp16 --force --benchmark-providers all`.
   - **Keep `--force`.** The legacy artifacts in `exports/` have no creation records. Without `--force`,
     the run reuses them and only warns, so pre-migration files stay that are not byte copies of a
     current raw export.
   - Expect source AP 0.4033 (nano) and 0.6255 (medium), and ΔAP within the D5 limits (see 0017 for earlier values).
   - A failed comparison exits 1 and leaves the artifact out of the sidecar.
5. Export the pose families (export only): `uv run python export_all.py --pose --batch 1,2,3 --fp16 --force`.
   - RTMW-L must use the `rtmw-l` configs (0032). The planner now re-exports stale artifacts by export key.
6. Delete the legacy files in `exports/`. **Select them by legacy file type only:**
   - `*.onnx.report.json/html`, `*.env.json`, `*.pipeline.json`;
   - `exports/report-overview-*`.

   Do **not** select artifacts by "no schema-3 model report". Export-only families (RTMW, RTMO) never
   get model reports (D6), so that rule deletes every pose artifact. Keep each `.onnx` that has a
   creation record in `build/raw/` or that its family sidecar lists. List any other `.onnx` and ask
   the user before you delete it.

   Then delete `eval_cache/`, and the `eval_cache/` line in `.dockerignore`.
7. Check the pages with headless screenshots in `temp/playwright/`: the family overview, a model page, the run summary.
8. Fact-check `Readme.md` (462 lines, written by a sub-agent) against the code and the new reports.
9. Update `CLAUDE.md` "Migration status", the plan §9 P8, and decision 0033 (or a new entry).

### D. skellybench (needs the user's OK to push)

1. Review branch `exporter-plain-data-api`, including the stage A changes. Its 93 tests passed before stage A. Merge it to skellybench `main` and push.
2. Pin the merged commit in this repo: `skellybench = { git = "https://github.com/domisjustanumber/skellybench.git", rev = "<sha>" }`. Remove the TEMPORARY path source and its comment, run `uv lock`, `uv sync --extra dev`, `uv run pytest`.
3. The other exporters (RF-DETR, Ultralytics, Qualcomm) move to 0.4.0 later. The changes since 0.2.0 are not backward compatible: `accuracy.method`, the model report `dataset` and the stage timings are required, and every performance `protocol_id` changes. See its `CHANGELOG.md`.

### E. Publish the migration (needs the user's OK)

1. Push `schema3-migration` and open a PR into `onnx-only` (or `main`).
2. Decide whether the tag `pre-schema3` is pushed. **Decided 2026-10-21:** not pushed. After the full re-export the tag is deleted and the three tag-only evidence scripts are retired (0036).

### F. Decision log gaps

The plan (§10) reserved entries 0021–0027. They are not written yet. Numbers 0028–0033 exist.

| Entry | Topic |
|---|---|
| 0021 | Adopt the schema-3 architecture |
| 0022 | skellybench/exporter split for environment and validation (D19–D22) |
| 0023 | Source pass via the source library's benchmark tool; notes (D4, D23) |
| 0024 | Comparison gate (D5; supersedes 0011's "vs PyTorch" for fp16) |
| 0025 | Pose families export only; RTMO joins the matrix with a dynamic-row contract (D6, D26) |
| 0026 | CLI changes (D7, D15–D17, D27, D31) |
| 0027 | One ONNX decoder; no torch, torchvision or pycocotools on the host (D12, D13; supersedes 0014) |

Also mark 0006, 0011 and 0014 as superseded where these entries replace them.

### G. Back-port to the architecture prompt (last migration stage)

Merge the relevant decisions and changes of this repository back into
`../RoboFlow-Exporter/plans/exporter-architecture-reimplementation-prompt.md` (the "prompt").

**Rules (from the earlier back-ports, 2026-10-21):**

- Back up the prompt first. It is gitignored, so the backup is the only undo.
- Back-port only **general** rules, true for any exporter family (RF-DETR, RTMPose/RTMDet,
  Ultralytics, the Qualcomm runtime). Use OpenMMLab facts only as labelled examples.
- Keep these out (the user excluded them as OpenMMLab-only): export-only families, the in-graph NMS
  dynamic-row exception, the container image workflow (D24–D32), and repo values such as batch 3, the
  0.005 fp32 limit, the RTMDet decode settings and `--detectors`/`--pose`.
- Write in ASD-STE100. Keep the prompt's structure and numbering; add subsections, do not renumber.
- Add one "Revised" line at the top. Add each lesson to §11 (cause → required fix), §13 tests, §16
  acceptance and §19 "do not" where it fits.
- A Sonnet sub-agent can draft it. The supervisor reads every changed section end to end before
  accepting it, and checks every number and example against the decision log. In the last back-port
  the sub-agent did not re-read its own edits, and one example was wrong.

**Candidates already known** (check each against the final code and decision log before you add it):

| Source | Rule to back-port | Prompt sections |
|---|---|---|
| Stage A | The stage breakdown (preprocess, inference, postprocess) beside end-to-end FPS and ms/image for each provider; stage boundaries defined once and recorded in the protocol; the stage providers; the excluded-stage times; `null` stages when a pass cannot split them; the 10% bound on unattributed time | §7.3, §10, §13 |
| Stage A | A `dataset` block in model reports (annotation file, categories, images used) that equals the dataset of `accuracy.self`; performance reports state only the image source | §7.3, §7.5 |
| Stage A | Every page that shows performance shows ms per image; label a batch latency as "per batch" | §6, §7.7 |
| 226b1f5 | A published artifact is reused only when its raw-export creation record has the current export key. A changed key makes it again (and its fp16 child). No record: reuse and warn. A file changed by hand stops the run through the lineage checks. | §6.2, §6.16, §13 |
| 0032 | Pin each (config, checkpoint) pair to the upstream metafile in a test. Non-strict checkpoint loading hides an architecture mismatch, and the model keeps random weights. Two exports of the same checkpoint must be byte-identical; a difference means random weights. | §6.3, §11, §13, §18 |
| 0032 | A byte hash cannot show that an input is unused when the export is not deterministic. Check determinism first. | §11 |
| Stage B2 | Pass a provider option only when it differs from the default. Example: ORT 1.31 warns for `device_id` 0 on built-in CUDA. Do not lower the global ORT log level. | §6.7, §11 |
| Stage C | Any lesson from the full re-export (new bugs, timings, the legacy-file clean-up rule: select legacy files by type, never by "no model report") | §11, §14 |
| Stage D | The skellybench pin: version 0.4.0 and the merged commit. The other exporters must move to it. | §3, §21 |
| Stage F | Nothing new to back-port: the decision-log rules are in §3.2 and §6.22 | — |

**Done when** the prompt has the new revision line and every candidate is either added or listed in
the stage report with the reason it stayed out. Then update §1 of this file (the prompt row) and the
migration plan.

### H. Later (not part of the migration)

- **Pose accuracy:** skellybench needs a keypoint predictions format and OKS AP. Then RTMW (COCO-WholeBody vs COCO-17, person-box source) and RTMO (plan §8 flagged items: NMS caps, dynamic rows, fp16 with in-graph NMS, the spec's `fit` text).
- **Sidecar `schema_version: vNEXT`:** waits for a released skellytracker version string.
- `../freemocap/skellytracker/plans/nms-tool-PLAN.md` (in-graph NMS variants) is out of scope. It conflicts with 0008/0016 unless it uses separate identities.

## 3. Working practice that held up

- **Supervisor plus sub-agents** (prompt §17.2): Sonnet for well-specified ports, adapters, tests and docs; Opus for orchestration; the supervisor keeps real-environment checks, merges and every publish.
- **Each sub-agent brief states its base commit**, with `git reset --hard <base>` if the worktree starts elsewhere. Worktrees started on an old base more than once.
- **In a worktree, `../freemocap/skellybench` does not resolve.** Run the tests from the main checkout, or link the path. This goes away once skellybench is pinned (D2).
- **Commit in small steps.** Two sessions ended and one hit a usage limit mid-task. A stopped sub-agent resumes with a message; one whose session ended does not.
- **Verify, do not trust:** run parity checks on real data, check contracts against real graphs, and check fakes against the real tool once. Every real-environment check in this migration found a bug that the unit tests missed: the Unicode crash, the false "published" status, the environment shape, the RTMW axes, the RTMW-L pairing, and stale artifact reuse.
