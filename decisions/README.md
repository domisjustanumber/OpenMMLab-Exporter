# Decision log

This log records the technical decisions of OpenMMLab-Exporter, with their reasons and evidence. Read
this file and [open-work.md](open-work.md) before you change export, accuracy, sidecar or Docker code,
the evidence scripts or the agent instructions. Then read
the Active entries that apply to your task. Then you do not repeat a settled question or a completed
measurement. Read a Proposed entry only for work in its section, or when a skill tells you to. Read
an entry of [historical.md](historical.md) only to find the reason for a decision
([ADR-YA3F](entries/YA3F-decision-log-agents-md-and-private-data.md)).

Each entry gives the decision, its reason, the evidence (when there is evidence), the alternatives
rejected and a "Not repeated" section for pitfalls already found. When a decision changes, add a new
entry that supersedes the old entry in full. A change of the text under a heading that an entry
links does not supersede that entry. The body of a decided entry changes only by the edits
that the [Rules](#rules) allow. To write an entry, use [template.md](template.md).

Entries 0001 to 0060 have numbers from before the random IDs. The migration decisions D1 to D32
are the rows of [migration-decisions.md](migration-decisions.md), a frozen copy. The scripts of
the evidence are in [`scripts/`](scripts/README.md) ([ADR-29WB](entries/29WB-kit-migration.md)).

## Index

### Active

These entries are `accepted` or `evidence`.

| # | Decision | Status |
|---|----------|--------|
| [0001](entries/0001-coco-scorer-category-mapping.md) | COCO scorer maps labels through sorted category ids; standard person AP | accepted |
| [0005](entries/0005-dropped-models-unobtainable-weights.md) | X-P6, ConvNeXt-B, Swin-B, Swin-B-P6 dropped: weights 404, `mim` fails silently | accepted |
| [0015](entries/0015-representative-reexport-2026-10-20.md) | Representative re-export through `export_all`: 10 artifacts, all within 0.0003 AP of PyTorch | evidence |
| [0022](entries/0022-skellybench-exporter-split.md) | skellybench probes and scores the ONNX side; the exporter validates the source model and collects the container environment | accepted |
| [0023](entries/0023-source-pass-and-notes.md) | The source model is scored with the source library's own tool (`tools/test.py`); model reports carry `accuracy_notes` and `performance_notes` | accepted |
| [0032](entries/0032-rtmw-l-config-pairing-and-backbones.md) | RTMW-L checkpoints need the `rtmw-l` configs (the legacy X pairing left weights random); the four `init_cfg` backbone checkpoints are never read | accepted |
| [0037](entries/0037-openvino-gpu-device-only.md) | Pass only the OpenVINO GPU device to the session; the iGPU speed has two states, so fp16 is not slower than fp32 | accepted |
| [0039](entries/0039-keypoint-model-id-format.md) | Keypoint model ids are `{family}-{keypoints}[-{training}]` in `{family}/{keypoints}/`, for example `rtmw-wholebody133` and `rtmo-coco17-body7` | accepted |
| [0041](entries/0041-rtmw-wrist-gate.md) | The RTMW raw wrist score is a suitable `score_gate` for the hand ROI refiner at every size, fp32 and fp16; the decoded RTMW visibility is dropped; H3 confirmed | evidence |
| [0050](entries/0050-no-sidecar-while-spec-pending.md) | No family writes a sidecar while its sidecar intake is not `describes`: `rtmdet-person`, RTMW and RTMO set `capabilities["sidecar"]` to False | accepted |
| [0052](entries/0052-hand-handedness-upstream.md) | The MediaPipe hand label `Right` names the right hand of the person in an image that is not mirrored (upstream `HandLandmarker` +0.861 / −0.862) | evidence |
| [0053](entries/0053-pose-sidecar-parity-runs.md) | Parity runs of five pose sidecar proposals: SimCC and normalize pass; affine, flip test and heatmap fail only on ViTPose (ORT CUDA is not deterministic) | evidence |
| [0054](entries/0054-rtmpose-halpe26-export-only.md) | `rtmpose-halpe26` (7 sizes, `--pose`) is export only; no sidecar; configs change only on line 1; the `m-384` config keeps `petrel` | accepted |
| [0055](entries/0055-dwpose-wholebody133-ubody-export-only.md) | `dwpose-wholebody133-ubody` (5 sizes, `--pose`) is export only; no sidecar; display name `DWPose WholeBody` | accepted |
| [0059](entries/0059-yolox-person-onnx-sdk-parity.md) | The 36 `yolox-person` artifacts match the rtmlib and skellytracker `onnx_sdk` graphs: fp32 within 6e-6 score and 0.0022 px; fp16 within one anchor per image | evidence |
| [0060](entries/0060-rtmo-masked-score.md) | RTMO keeps the in-graph NMS; the host step `onnx_convert.masked_score` puts the masked score in `dets`; the host NMS cut and a capped cut are rejected | accepted |
| [YA3F](entries/YA3F-decision-log-agents-md-and-private-data.md) | Decision log and its rules; `AGENTS.md` holds the instructions; `plans/` is local; no private data (the kit entry 0001 of skellytracker) | accepted |
| [29WB](entries/29WB-kit-migration.md) | Kit migration: the log in `decisions/entries/`; old numbers stay; one script path repair; the D rows that later entries changed; supersedes 0038 | accepted |
| [F5VE](entries/F5VE-docker-image.md) | Consolidation: the `df-<sha>` image and labels, manifest-only weights, rebuild triggers, weight recovery, publish proof, the container rules | accepted |
| [T05Z](entries/T05Z-person-detectors-and-nms-cut.md) | Consolidation: person detectors only (`rtmdet-person`, `yolox-person`; no COCO-80 `rtmdet`); the host NMS cut and its outputs | accepted |
| [04Q8](entries/04Q8-accuracy-gates-and-reuse.md) | Consolidation: the published-AP gate, the comparison gate (0.005, 0.01, no warn band), whole-run AP only, reuse of raw exports, source passes and fp32 | accepted |
| [TXP5](entries/TXP5-dependencies-and-host-decoder.md) | Consolidation: `onnxruntime-gpu[cuda,cudnn]`, `preload_dlls()`, the lock environments, one ONNX `NonMaxSuppression` decoder, no torch on the host | accepted |
| [W9RE](entries/W9RE-fps-and-stage-timings.md) | Consolidation: end-to-end FPS, the Ultralytics stage boundaries, the decode in postprocess, the stage providers, the excluded letterbox, dataset blocks | accepted |
| [5MH4](entries/5MH4-pose-family-contracts.md) | Consolidation: (w, h) sizes and channel order per family; pose families export only (D6); RTMO in the matrix (D26) with its in-graph NMS | accepted |
| [8RJP](entries/8RJP-architecture-and-legacy-cutover.md) | Consolidation: the schema-3 layout (adapters, `pipeline/`, generic packages, Docker bridge only); legacy modules and scripts removed; commit `38ed76f` | accepted |
| [M4HF](entries/M4HF-cli-and-model-selection.md) | Consolidation: batch 3, fp16 default, role flags, size keys and `m-<suffix>`, `--models` patterns, exit 2, `--force`, the dataset lookup | accepted |
| [CT0V](entries/CT0V-detector-output-and-decode.md) | Consolidation: `rtmdet-person` `boxes` + `scores` outputs, the sidecar input and decode block, the NMS decode semantics, no `nms_pre`, the letterbox | accepted |
| [Z6J3](entries/Z6J3-verification-batches-1-2-3-6.md) | Verification batches b1, b2, b3, b6 and 6 input B items (skellytracker 50BW); `--handover`; pack with user approval: yolox, rtmw, proposals; supersedes 3Y2Y | accepted |
| [36VX](entries/36VX-fp16-no-value-info.md) | fp16 conversion removes `value_info` as its last step; `FP16_CONVERSION_VERSION` 2 in `metadata_props`; an older fp16 is converted again | accepted |
| [Y7JK](entries/Y7JK-yolox-person-argmax-score.md) | `yolox-person` (HumanArt YOLOX n to x) is export only; class-0 cut, then `onnx_convert.argmax_score`: 0 unless class 0 is the argmax; `nmscut1-class1-argmax1` | accepted |
| [H1EF](entries/H1EF-host-code-passes-all-section-vectors.md) | The `onnx_runtime` host code passes every numeric vector case of the sidecar sections of yolox and rtmw, also unused modes; rtmdet decode bit-identical | accepted |
| [TB5R](entries/TB5R-verification-batches-1-2-6-evidence.md) | `static-batch-v1` passes V3 and V5 at N = 1, 2 and 6 on all yolox and rtmw sizes (66/66, diff 0.0); evidence of the 1, 2, 3, 6 proposal | evidence |
| [EC75](entries/EC75-sidecar-license-block.md) | yolox and rtmw write the skellytracker SE3Y `license` block after `role`; check of `V-common.license-1` to `-7` with SPDX list `v3.29.0`; 5 rtmw unknowns | accepted |
| [VB67](entries/VB67-simcc-score-rule-bundle-rerun.md) | The simcc-score-rule parity passes with the 2D reference file of the bundle on 6 runs: decode-only 0 of 11160240 values differ; AP within 7.9e-4 | evidence |
| [6A8S](entries/6A8S-affine-crop-matrix-evidence.md) | The float32 crop matrix of the affine-crop-matrix proposal equals the mmpose `M` bit for bit on 38220 persons; the exact-math `M` differs by up to 3.6e-3 | evidence |
| [N19R](entries/N19R-rebuild-writers-after-rtmw.md) | rtmdet-person and rtmo-coco17-body7 get 2.0.0 writers and rebuild bundles after the rtmw `describes`; W2Y4 intake rulings kept; supersedes W2Y4 | accepted |
| [21VF](entries/21VF-rtmw-normalize-reference-check.md) | The normalize-dtype `pre_normalize.py` gives the RTMW host normalizer (`imagenet`, `rgb`) within 2.38e-7 on all 768 pixel values and 600 crops | evidence |
| [YR3X](entries/YR3X-normalize-reference-swap.md) | yolox-person parity with the normalize-dtype `pre_normalize.py` and landed modules: gates, G1, tensors and decode equal 3NNK; only `preprocess.py` differs | evidence |
| [3NNK](entries/3NNK-yolox-reference-swap.md) | The yolox-person parity with the bundle reference modules in place of the host code: same gates, rows, scores and classes; boxes within 1.22e-4 px | evidence |

### Proposed

These entries wait for a decision of the user. Section is the section or area of the change, or
`none`.

| # | Decision | Section | Status |
|---|----------|---------|--------|

The entries that are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX` or `done` are in [historical.md](historical.md).

## Open work

The open work is in [open-work.md](open-work.md).

## Rules

- The body of an entry that is not `proposed` changes only by four edits: a link or anchor repair, a
  typo that does not change the meaning, the redaction of private data, and a change of ID with the
  repair of its citations. Each edit adds `_Edited YYYY-MM-DD (#PR): <kind>._` at the end of the
  entry, with `main` in place of `#PR` for a commit to `main`, for example `re-ID from XXXX`. For a
  change of ID, the renamed entry gets `re-ID from XXXX`, and each repaired entry gets
  `citation repair`. Add these two lines only to an entry that is on `main`.
- An absorb document is one of these: the root or a nested `AGENTS.md`, the skills, the contract files (`pipeline/ARTIFACT_CONTRACT.md`,
  `pipeline/REPORT_CONTRACT.md`, `onnx_convert/FP16_CONTRACT.md`, `rtmdet_person/ACCURACY_CONTRACT.md`,
  `rtmdet_person/DECODE_RULES.md`), the family READMEs (`yolox_person/`, `rtmw/`, `rtmo/`, `rtmpose/`,
  `dwpose/`), `Readme.md`, the Rules of this file with [template.md](template.md), and the docstring of a
  tool in `tools/` for the rules that it checks. An accepted entry is absorbed when one absorb
  document states all of its rules.
- The entry that supersedes an old entry restates each rule of the old entry that stays. A link can
  restate a rule. The link must go to a heading of an absorb document, and that heading must state
  the rule. The commit that changes the text under such a heading cites its own entry next to the
  changed rule.
- Only these status changes are allowed: `proposed` to `accepted` or `rejected`; `accepted` to
  `superseded by XXXX`, `absorbed into <path>#<anchor>` or `done`; `absorbed into <path>#<anchor>`
  to `superseded by XXXX`; and `evidence` to
  `evidence; used by XXXX`, when an accepted entry cites the `evidence` entry for its decision.
  `done` is for an accepted entry that records a one-off action, with no rule that stays, when the
  action is complete. Each status change adds its date and the PR that made it, or `main`. In the same commit,
  change the status in the index and move the row to the table for the new status.
- `tools/check_decision_log.py` checks the tables, the status forms, the Section cell, the ID
  alphabet and the size limits. Its docstring states them. `tools/check_links.py` checks the links
  and the full-SHA permalinks. A tool is the source of a rule that it checks.
- A consolidation entry states the rules that stay from a group of entries, and it supersedes each
  entry of the group. It changes no decision. Write one when the read-path limit fails.
- Delete an open-work item when the work is done. Put a dated fact in `open-work.md` or in an
  entry, not in `AGENTS.md`.
- Put long evidence in a tracked file next to the entry, and link to it. A commit that raises a limit
  of `tools/check_decision_log.py` must add an entry.
- An ID changes only on a `re-ID:` line of `tools/check_decision_log.py`, to the ID of a new `--new`
  run.
- Until a commit is on `origin/main`, cite the file path, not its SHA.
  The `ADR-` prefix is for citations only: a file name, a
  heading, an index row and a status line hold the bare ID. Cite a provisional entry of another repo
  by the repo name, the PR number and the slug. Do not edit a decided entry only to add or move the
  prefix or the link.
