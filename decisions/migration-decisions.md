# Migration decisions D1 to D32

These are the decisions of the schema-3 migration (2026-10-21). The code, the contracts and the
decision entries refer to them as D1 to D32. This table is a verbatim copy of section 1 of the
migration plan. The plan is now a local working file and is not in git ([ADR-29WB](entries/29WB-kit-migration.md)).

- "prompt §n" is a section of the exporter architecture prompt
  (`../RoboFlow-Exporter/plans/exporter-architecture-reimplementation-prompt.md`).
- A plain "§n" is a section of the migration plan. The decision entries hold the same detail:

| Plan section | Decision entry |
|---|---|
| §2 Target layout | [0021](entries/0021-adopt-schema3-architecture.md) |
| §4 skellybench plain-data API | [0022](entries/0022-skellybench-exporter-split.md) |
| §5.1 Worker flags, §5.5 Notes | [0023](entries/0023-source-pass-and-notes.md) |
| §5.3 Source pass reuse, §5.4 Raw export reuse | [0028](entries/0028-raw-export-and-source-pass-reuse.md) |
| §6 Published image workflow | [0030](entries/0030-published-image-workflow.md), [0031](entries/0031-per-checkpoint-layers-evidence.md) |
| §7 Artifact contracts, §8 RTMO | [0025](entries/0025-pose-export-only-and-rtmo.md) |

Do not change a row. Record a new decision as an entry with an ID from
`uv run python tools/check_decision_log.py --new` ([ADR-29WB](entries/29WB-kit-migration.md)). The
rows that later entries changed are in item 6 of ADR-29WB.

### Docker and the published image

| # | Decision | Source |
|---|---|---|
| D1 | Docker is OpenMMLab-specific code. The adapters call it. Changes are limited to the image lifecycle (D24, D25) and the worker flags (D2). The installed packages, the clones and `/data/pth` as the weights path do not change. | user |
| D2 | `exporter/worker/*` can get new flags or change flags when the pipeline needs it (§5.1). | user |
| D3 | `exporter/docker_runner.py`, `exporter/worker/` and `mmdeploy-convert/` stay at their paths. `exporter/models.py` stays and keeps only the Docker constants (`PTH_DIR`, `REPO_ROOT`, `MMDEPLOY_DIR`, `CONTAINER_PTH`, `DOCKER_REPOSITORY`). The family registry moves out to the adapters. | user |
| D28 | `models.DOCKER_IMAGE` (a fixed name) is replaced by `docker_runner.image_ref()`, which returns `<DOCKER_REPOSITORY>:df-<sha>`. Every caller changes to it: `docker_runner`, the adapters and `download_files.py --verify`. | review 15 |
| D7 | Docker flags: `--rebuild-docker` and `--no-docker-build` only. `--no-build` is renamed. `--rebuild-image`, `--use-image-weights` and the Docker meaning of `--force` are removed. `--rebuild-docker` always rebuilds and publishes. `--no-docker-build` allows a pull, but stops where §6 would build. Both together exit 2 before any work. | user |
| D24 | **Published image workflow** (§6). Other machines pull the published image and never build. The image is rebuilt only when the local `pth/` has manifest weights the image lacks, or when the checkout's Dockerfile has no published image. Each rebuild is published. Runs use only the image's weights. This supersedes 0006's reconciliation table and the README's weights and publishing sections. | user |
| D25 | **Cheap weight uploads** (§6):<br>(1) one reproducible `COPY --link --chmod=0644` layer per checkpoint;<br>(2) a base image without weights plus a weights stack, so the weights list is not in `Dockerfile.exporter`;<br>(3) remove the `init_cfg` backbone checkpoints (`cspnext-m_…`, `rtmpose-{m,x}_simcc-ucoco_…`, about 578 MB) if P7 proves exports do not read them. | user |
| D29 | **Weights are never lost on rebuild.** A rebuild gets each missing weight from the existing image first (local `df-<sha>`, else `latest`), and downloads only what is still missing. | user (review 5) |
| D30 | **Only manifest weights are baked.** A weight is baked only when `download_files.py` lists it and its sha256 matches the filename prefix. Other files in `pth/` are ignored with a warning. They never cause a rebuild and are never published. | user (review 6) |
| D32 | **Machines that build and publish the image use Docker Desktop's containerd image store.** A build on the classic store stops with setup instructions. Pull-only machines need no change. | user (review 3) |
| D31 | **The image workflow runs only when the container is needed:** an export, or a source pass that cannot be reused. `--dry-run` reports what it would do and changes nothing. `--render-reports` and `--benchmark-only` never touch Docker. A build or publish happens after argument checks and after the run claim, so a failure writes a "run failed" summary. Only an export or a source pass can trigger a rebuild and publish. The one exception is `--rebuild-docker`, an explicit request: it rebuilds and publishes even when the run needs no container. `--rebuild-docker` with `--dry-run` or `--render-reports` exits 2. | user (review 4) |

### skellybench and the source library

| # | Decision | Source |
|---|---|---|
| D19 | skellybench probes only the **ONNX Runtime** side: the host, its Python environment, the ORT providers and the CUDA devices. It does not run in or probe the container. | user |
| D20 | The exporter validates the source model and collects the **source library** environment (the container). It gives the results to skellybench as plain data (§4). | user |
| D4 | **The source model is always scored with the source library's own benchmark tool.** For mmdet and mmpose this is `tools/test.py`, run by `eval_pth.py` with mmdet's pipeline and decode, and scored in the container by `_eval_common.evaluate_pkl` (pycocotools). Back-ported to the prompt §6.17. | user, 0002, 0010 |
| D21 | The source pass gives **metrics and a predictions file**. skellybench stores the predictions file and does not score it again. | user |
| D22 | skellybench scores the **ONNX passes** (faster-coco-eval, person category), because that is what a deployment gets. | user |
| D23 | Model reports get two optional fields, `accuracy_notes` and `performance_notes`. They tell why the model can differ from the source benchmark. Rules: ASD-STE100 Simplified Technical English, short technical sentences, each note includes a measured value. The adapter supplies them as plain data. Back-ported to the prompt §6.18. | user |

### Families, accuracy and lineage

| # | Decision | Source |
|---|---|---|
| D6 | **Pose families are export only for now: `rtmw-wholebody` and `rtmo-body7`.** They produce fp32/fp16 artifacts and the sidecar. No accuracy passes, no performance passes, no model reports until skellybench has pose support. | user |
| D26 | **RTMO joins the export matrix** as the `rtmo-body7` family (§8): `body7` t (416×416), s, m, l (640×640). Today it is a sidecar-only family (0020). 0020's contract applies: in-graph NMS (`selection: none`), `fit` resize, `normalization: none`, BGR, `dets` + `keypoints` outputs. | user, 0020 |
| D5 | Lineage checkpoint → fp32 → fp16. fp32 vs source: fail when \|ΔAP\| > 0.005. fp16 vs fp32: fail when \|ΔAP\| > 0.01. Warn threshold = fail threshold, so there is no warn band. A fail blocks the sidecar entry and its descendants, and the run exits 1. | user, 0011 |
| D11 | **Reuse source passes.** A run reuses an earlier source accuracy report when its source key is equal (§5.3). A changed key or `--force` runs the pass again. `eval_cache/` is replaced by this lookup over the stored schema-3 reports. The published-AP gate (0002) applies to each new source pass. | user |
| D14 | No TF32 change: ORT defaults, TF32 on (0012). | 0012 |

### Export, runtime, CLI

| # | Decision | Source |
|---|---|---|
| D9 | Raw = mmdeploy dynamic export in the container → host NMS cut (0008, RTMDet only) → batch specialization, written to `build/raw/`. The published fp32 is a byte-identical copy (prompt §6.3). Each step is a creation step. | 0008 + prompt |
| D10 | **Reuse raw exports.** A raw export in `build/raw/` is reused when its export key is equal (§5.4). Its creation record is stored beside it, so a model report can name the run that made each step. `--force` makes a fresh export. | user |
| D12 | One ONNX-side decoder for RTMDet accuracy and throughput: the ORT `NonMaxSuppression` graph from `exporter/nms_decode.py`, on the provider of the pass. torchvision CUDA NMS (0014) goes away. | 0017, 0018 |
| D13 | **No torch on the host.** A new skellybench probe reads the CUDA device UUIDs through the CUDA driver API with `ctypes` (standard library only). `pipeline/devices.py` maps the ORT `device_id` to that list. `torch`, `torchvision` and `pycocotools` move to an optional `evidence` group. **Every ORT session is created after `ort.preload_dlls()`.** Without it, the CUDA provider cannot load `cublasLt64_13.dll` when torch is absent (0019). Verified 2026-10-21: with `preload_dlls()`, a CUDA session runs with torch not loaded. | user, D12, D22, review 12 |
| D8 | Performance reports use `timing_scope: "end_to_end"`: preprocess + inference + the sidecar NMS decode at the runtime threshold, with the letterbox excluded. This applies to every provider, not only CPU. The protocol block records the letterbox exclusion (`params.excluded_stages: ["letterbox"]`), so cross-family charts can show it. | 0018, review 11 |
| D15 | Default precision `fp16` (implies fp32). **Default batch `3`.** Default providers: none. | user, prompt §15 |
| D16 | Dataset lookup: `--coco-root`, then `OPENMMLAB_EXPORTER_DATA_ROOT`, then `../_datasets/coco_data/coco_val2017`. | prompt §15 |
| D17 | Keep `--detectors` / `--pose` (`--pose` selects RTMW and RTMO). **A size key selects that size in every selected family** (`--pose --sizes m` gives RTMW-M and RTMO-M), as the legacy CLI did for `medium` (0015). Size keys need not be unique across families. | user (2026-10-21) |
| D18 | Do not migrate legacy reports. Back up `exports/`, delete the old reports, re-export with `--force` (prompt §14). | prompt |
| D27 | `--force` means: make a fresh raw export, run a fresh source pass, publish again, and supersede the old reports. It ignores both reuse caches (D10, D11). | prompt + D10, D11 |
