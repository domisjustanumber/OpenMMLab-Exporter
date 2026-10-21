# Resume plan: finish the schema-3 migration

Status: paused 2026-10-21. This file is the entry point for the next session.
Read it first, then `CLAUDE.md`, `AGENTS.md`, and the full decision record in
[`architecture-migration-PLAN.md`](architecture-migration-PLAN.md) (decisions D1–D32, §12 review log).

## 1. Where things stand

| Item | State |
|---|---|
| Branch | `schema3-migration`. Local only, not pushed. Branched from `onnx-only`. Tag `pre-schema3` marks the last legacy state. |
| Tests | `uv run pytest` passes (about 395 tests, no GPU, Docker, weights or dataset needed). |
| skellybench | Local branch `exporter-plain-data-api` in `../freemocap/skellybench` (version 0.3.0, 7 commits on `a1658a0`). Not merged, not pushed. This repo uses it through a **temporary** editable path source in `pyproject.toml`. |
| Docker image | `domscott/openmmlab-exporter:df-dcab32049439` and `:latest`. Republished 2026-10-21 without the four backbone checkpoints: 11 weights, digest `sha256:fe297e9fa18dd31738994209217f124f9f27357e89414aa432c607e3f08807bc` (registry checked). |
| `mmdeploy-convert/pth/` | The 11 manifest checkpoints. The four backbone files were deleted (0032). |
| `exports/` | Still the **pre-schema-3 legacy** reports and artifacts. Backup: `C:\Users\Dom\GitHub\_backups\OpenMMLab-Exporter\exports-pre-schema3-20261021`. |
| Architecture prompt | `../RoboFlow-Exporter/plans/exporter-architecture-reimplementation-prompt.md`, revised three times on 2026-10-21. It is gitignored, so only the local copy exists. |

Phase status (details in the migration plan, §9):

| Phase | State |
|---|---|
| P0–P6 | Done. P1 is still on its unmerged skellybench branch. |
| P7 | Done: smoke runs, scorer parity (0029), image determinism (0031), RTMO and RTMW export, backbone check (0032), prompt back-ports. |
| P8 | Partial (0033). Legacy code removed, docs rewritten in ASD-STE100. **Re-export and report cleanup still open.** |

Measured on 2026-10-21 (nano, batch 3, full COCO val2017, scratch exports root):

| Subject | AP | Check |
|---|---|---|
| Source (`tools/test.py`) | 0.4033 | Published 0.403 |
| fp32, CUDA | 0.4036 | ΔAP +0.0004 vs source (limit 0.005) |
| fp16, CUDA | 0.4036 | ΔAP −0.0001 vs fp32 (limit 0.01) |

Throughput (end to end, images/s): TensorRT RTX ~280, CUDA ~255, CPU ~235, OpenVINO iGPU ~125.

## 2. Remaining work, in order

### A. Finish P8 (needs a GPU, Docker and the dataset; about 1–2 h)

1. Read `.claude/skills/run-exports/SKILL.md`.
2. Back up `exports/` again if it changed after the 2026-10-21 backup.
3. Check the plan: `uv run python export_all.py --detectors --sizes nano,medium --batch 1,2,3 --fp16 --benchmark-providers all --dry-run`.
4. Re-export the detector matrix with validation and benchmarks:
   `uv run --group benchmark python export_all.py --detectors --sizes nano,medium --batch 1,2,3 --fp16 --force --benchmark-providers all`.
   - Expect source AP 0.4033 (nano) and 0.6255 (medium), and ΔAP within the D5 limits (see 0017 for earlier values).
   - A failed comparison exits 1 and leaves the artifact out of the sidecar.
5. Export the pose families (export only): `uv run python export_all.py --pose --batch 1,2,3 --fp16 --force`.
   - RTMW-L must use the `rtmw-l` configs (0032). The planner now re-exports stale artifacts by export key.
6. Delete the legacy files in `exports/`:
   - `*.onnx.report.json/html`, `*.env.json`, `*.pipeline.json`;
   - `exports/report-overview-*`;
   - stale artifacts with no schema-3 model report.

   Then delete `eval_cache/`, and the `eval_cache/` line in `.dockerignore`.
7. Check the pages with headless screenshots in `temp/playwright/`: the family overview, a model page, the run summary.
8. Fact-check `Readme.md` (462 lines, written by a sub-agent) against the code and the new reports.
9. Update `CLAUDE.md` "Migration status", the plan §9 P8, and decision 0033 (or a new entry).

### B. skellybench (needs the user's OK to push)

1. Review branch `exporter-plain-data-api`. Its 93 tests pass. Merge it to skellybench `main` and push.
2. Pin the merged commit in this repo: `skellybench = { git = "https://github.com/domisjustanumber/skellybench.git", rev = "<sha>" }`. Remove the TEMPORARY path source and its comment, run `uv lock`, `uv sync --extra dev`, `uv run pytest`.
3. The other exporters (RF-DETR, Ultralytics, Qualcomm) move to 0.3.0 later. Its changes are not backward compatible: `accuracy.method` is required, and every performance `protocol_id` changes. See its `CHANGELOG.md`.

### C. Publish the migration (needs the user's OK)

1. Push `schema3-migration` and open a PR into `onnx-only` (or `main`).
2. Decide whether the tag `pre-schema3` is pushed. Three evidence scripts run only at that tag (`notes/decisions/scripts/README.md`).

### D. Decision log gaps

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

### E. Later (not part of the migration)

- **Pose accuracy:** skellybench needs a keypoint predictions format and OKS AP. Then RTMW (COCO-WholeBody vs COCO-17, person-box source) and RTMO (plan §8 flagged items: NMS caps, dynamic rows, fp16 with in-graph NMS, the spec's `fit` text).
- **Configs:** the RTMDet and RTMW-M/X configs still point their `init_cfg` at `/data/pth/<backbone>` files that the image no longer holds. This is harmless: the export does not read them (0032). Change them to the upstream URL only with a reason, because the config SHA-256 is part of the export and source keys.
- **Cosmetic:** the model page renders the decode block as a raw Python dict, and ONNX Runtime prints a "no registered plugin EP device" warning.
- **Sidecar `schema_version: vNEXT`:** waits for a released skellytracker version string.
- `.opencode/plans/nms-tool-PLAN.md` (in-graph NMS variants) is out of scope. It conflicts with 0008/0016 unless it uses separate identities.

## 3. Working practice that held up

- **Supervisor plus sub-agents** (prompt §17.2): Sonnet for well-specified ports, adapters, tests and docs; Opus for orchestration; the supervisor keeps real-environment checks, merges and every publish.
- **Each sub-agent brief states its base commit**, with `git reset --hard <base>` if the worktree starts elsewhere. Worktrees started on an old base more than once.
- **In a worktree, `../freemocap/skellybench` does not resolve.** Run the tests from the main checkout, or link the path. This goes away once skellybench is pinned (B2).
- **Commit in small steps.** Two sessions ended and one hit a usage limit mid-task. A stopped sub-agent resumes with a message; one whose session ended does not.
- **Verify, do not trust:** run parity checks on real data, check contracts against real graphs, and check fakes against the real tool once. Every real-environment check in this migration found a bug that the unit tests missed: the Unicode crash, the false "published" status, the environment shape, the RTMW axes, the RTMW-L pairing, and stale artifact reuse.
