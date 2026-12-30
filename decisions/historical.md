# Decision log: historical entries

<!-- kit:historical-intro -->
These entries are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done`. They are not in the read path. Read an entry here only to find
the reason for a decision. The [index](README.md) has the Active and Proposed entries and the
[Rules](README.md#rules).
<!-- /kit -->

### Historical

| # | Decision | Status |
|---|----------|--------|
| [A6P2](entries/A6P2-docker-trial-export-error.md) | Docker route trial: strict load passes; RTMW `l-256` and YOLOX `m` export error far within the gates at batch 1 and 3 | evidence; used by Z73T |
| [DBC7](entries/DBC7-rebuild-scope-and-export-environment.md) | Rebuild on `v2`; first pass `yolox-person` `m` and `rtmw-wholebody133` `l-256` in fp32 and fp16; old OpenMMLab stack in Docker; old Docker files readable | superseded by M007 |
| [JS1A](entries/JS1A-source-of-rtmw-wholebody133.md) | Source of `rtmw-wholebody133` `l-256`: mmpose 1.3.2, config, checkpoint SHA-256, `inference_topdown` as reference | superseded by M007 |
| [7KRR](entries/7KRR-sidecar-writer-and-hand-over-payload.md) | Sidecar writer and family values; b3 published (`converts`); input B; payload `handover/`; kept ruling on yolox D8; license blocks of 2026-11-06 | superseded by XG3E |
| [SY9S](entries/SY9S-bootstrap-kit-commit-and-answers.md) | Kit commit 2caee87 and the answers to the kit questions; skipped units; `target_branch` `v2` during the rebuild | superseded by G4GM |
| [G4GM](entries/G4GM-kit-answers-after-v2-landed.md) | Kit commit 2caee87 and the answers to the kit questions; skipped units; secret scan on each PR (kit change); `target_branch` `main` | superseded by VV49 |
| [M007](entries/M007-second-pass-scope-and-rtmw-m-source.md) | Rebuild on `v2`: `yolox-person` `m`, `rtmw-wholebody133` `m` (replaces `l-256`), fp32 and fp16; Docker export stack; source of rtmw `m` | superseded by W1Z7 |
| [XG3E](entries/XG3E-sidecar-writer-face-edges-and-confirmed-rulings.md) | Sidecar writer; b3 published; input B; payload `handover/`; rtmw dlib face edges and overlay; confirmed D8 and license rulings | superseded by 6RNS |
| [2JE8](entries/2JE8-skellytracker-path-source-and-folders.md) | skellytracker from the checkout as a path source; exact pins; package `openmmlab-exporter` 1.0.0; folders `openmmlab_exporter/` and `tests/` | superseded by GE97 |
| [6RNS](entries/6RNS-sidecar-writer-source-version-1-1-0.md) | Sidecar writer, `source.version` 1.1.0; b3 published; input B; payload `handover/`; rtmw face edges and overlay; confirmed D8 and license rulings | superseded by 6HJD |
| [7Z65](entries/7Z65-licence-of-this-repository.md) | The licence of this repository is AGPL-3.0-or-later | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [4MA7](entries/4MA7-upload-of-the-pre-release-sidecars.md) | The 2.0.0-alpha.1 sidecars are on Hugging Face, as an exception to the publish ban | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [5HT6](entries/5HT6-second-commits-of-the-more-models-pass.md) | Second commits of the more-models pass; exact pins; package name | superseded by V01K |
| [6HJD](entries/6HJD-sidecar-writer-with-format-2-0-0-alpha-1.md) | Sidecar writer, `source.version` 1.1.1-alpha.1; b3 published; input B | superseded by 9KJ9 |
| [D54Y](entries/D54Y-commits-of-the-more-models-pass.md) | First commits of the more-models pass; exact pins; package name | superseded by 5HT6 |
| [GE97](entries/GE97-skellytracker-from-github-and-the-declared-format-version.md) | skellytracker from GitHub at a full commit; exact pins; package name, version and folders; declared sidecar format version | superseded by D54Y |
| [W1Z7](entries/W1Z7-rtmw-l-sizes-of-the-old-freemocap-defaults.md) | `yolox-person` `m`; `rtmw-wholebody133` `m`, `l-256`, `l-384` (old freemocap choices), fp32 and fp16; Docker export stack; source of each rtmw size | superseded by 00EC |
| [V01K](entries/V01K-third-commits-of-the-more-models-pass.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name, version and folders; declared format version; checkouts of the local tools | superseded by 01WN |
| [9KJ9](entries/9KJ9-sidecar-writer-source-version-1-2-0-alpha-1.md) | Sidecar writer, `schema_version` 2.0.0-alpha.1, `source.version` 1.2.0-alpha.1; b3 published; input B; payload `handover/`; rtmw overlay; kept rulings | superseded by XT22 |
| [01WN](entries/01WN-fourth-commits-of-the-more-models-pass.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name; folders; declared format `2.0.0-alpha.2`; clones for the tools | superseded by 30H0 |
| [30H0](entries/30H0-final-commits-of-the-more-models-pass.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name; folders; declared format `2.0.0-alpha.2`; clones for the tools | superseded by TA7S |
| [TA7S](entries/TA7S-commits-with-the-gpu-limits-of-an-fp16-file.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name; folders; declared format `2.0.0-alpha.2`; clones for the tools | superseded by WBY3 |
| [WBY3](entries/WBY3-final-pair-with-the-deciding-eps-of-an-fp16-file.md) | skellytracker from GitHub at a commit of `dom/more-models`; exact pins; package name; folders; declared format `2.0.0-alpha.2`; clones for the tools | superseded by G9SM |
| [XT22](entries/XT22-sidecar-writer-with-format-2-0-0-alpha-2.md) | Sidecar writer, format 2.0.0-alpha.2, `source.version` 1.2.0-alpha.1; b3 published; input B as hashes; payload; keypoint block; licences; fit record | superseded by EJF8 |
| [1MZ7](entries/1MZ7-final-files-fp16-and-lineage.md) | Final files in `exports/` (sidecar layout); fp16: onnxconverter-common 1.16.0 `keep_io_types`, no `value_info`; `lineage.json`; two-export determinism check | superseded by CQ20 |
| [JK5A](entries/JK5A-step-9-of-the-score-maps-on-each-gpu-ep.md) | The 19 sizes with a score map: step 9 on `cuda`, `trt-rtx` and `directml`; `rtmpose-coco17-body7` `m-384` fails on `directml` | evidence; replaced by G0WY |
| [CQ20](entries/CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md) | Final files in `exports/`; fp16 with float32 I/O, no `value_info`; RTMPose: ScaleNorm, and one Sigmoid in 3 sizes, stay float32; lineage | superseded by 5D61 |
| [V5NJ](entries/V5NJ-an-export-environment-with-no-container.md) | The four families: a plain Python 3.11 environment on Windows, with no container, gives the same fp32 files as the container | evidence; used by QJM4 |
