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
| [0054](entries/0054-rtmpose-halpe26-export-only.md) | `rtmpose-halpe26` (7 sizes, `--pose`) is export only; no sidecar; configs change only on line 1; the `m-384` config keeps `petrel` | accepted |
| [0055](entries/0055-dwpose-wholebody133-ubody-export-only.md) | `dwpose-wholebody133-ubody` (5 sizes, `--pose`) is export only; no sidecar; display name `DWPose WholeBody` | accepted |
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
| [HJF1](entries/HJF1-host-adopts-landed-spec-text.md) | The host follows the landed crop (float32 `M`), SimCC and normalize text; every numeric vector case passes; int8 input refused; supersedes H1EF | accepted |
| [EC75](entries/EC75-sidecar-license-block.md) | yolox and rtmw write the skellytracker SE3Y `license` block after `role`; check of `V-common.license-1` to `-7` with SPDX list `v3.29.0`; 5 rtmw unknowns | accepted |
| [8QD0](entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md) | Only yolox and rtmw get sidecar work, the other four are deferred; the 0039 ids are the sidecar values; rtmw T4b `exact`; supersedes N19R | accepted |
| [RVA4](entries/RVA4-exporter-guide-block-and-not-used-cases.md) | `AGENTS.md` holds the exporter guide block (skellytracker `42358a3`); `--handover` writes `not used` for a case of a mode that the family does not use | accepted |
| [WRM2](entries/WRM2-affine-crop-rotated-evidence.md) | Rotated crop of skellytracker G3FA: mmpose v1.3.2 `M` (203840/203840) and crop (784/784) bit for bit; rotation 0 as landed; RTMW control passes | evidence |
| [V0K7](entries/V0K7-sidecar-vocabulary-in-writers-and-host.md) | yolox and rtmw writers and the host use the 88WQ, GKD1 and G3FA names; NMS class filter by index; ROI crop; old keys refused | accepted |
| [P94S](entries/P94S-vocabulary-parity-runs.md) | yolox-person and rtmw-wholebody133 pass parity with the new sidecar names: copies of the decided scripts, all gates pass | evidence |
| [69KK](entries/69KK-rtmw-opset-17.md) | rtmw-wholebody133 exports at opset 17 with its own deploy configs; at opset 11 the CUDA EP puts the 3 fp16 `Clip` nodes on the CPU EP | accepted |
| [DG2G](entries/DG2G-rtmw-opset-17-placement-and-parity.md) | Opset 17 rtmw: 40/40 artifacts with 0 CPU nodes on the CUDA and TensorRT RTX plugins; parity passes, summary equal to P94S | evidence |
| [DQ8A](entries/DQ8A-rtmw-face-edges-and-top-down.md) | rtmw skeleton: 65 mmpose links + 65 dlib iBUG-68 face edges; overlay part `face`; `estimator_type: top_down` (skellytracker KY2J) | accepted |
| [557Y](entries/557Y-rtmw-score-map-writer.md) | rtmw writes `sizes.<size>.score_map` (logistic in raw, Q7GS pairs, group pairs by the 0.02 ECE rule); host `map_scores`; pipeline score-map check | accepted |
| [C102](entries/C102-package-version-0-4-0.md) | Package version `0.4.0`; a sidecar with new bytes needs a new version, minor for new content; supersedes D8V6 | accepted |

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
