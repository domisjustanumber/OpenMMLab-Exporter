# Plan: migrate OpenMMLab-Exporter to the skellybench schema-3 architecture

Status: agreed, 2026-10-21. Nothing is implemented yet. Reviewed once (§12). Start at P0.

Spec: `../RoboFlow-Exporter/plans/exporter-architecture-reimplementation-prompt.md` (the "prompt").
It was revised 2026-10-20 and back-ported 2026-10-21 with D4 and D23 (prompt §6.17, §6.18).
Reference: `../RoboFlow-Exporter` at `c64fd2a`.
Prior decisions: [`notes/decisions/`](../notes/decisions/README.md) 0001–0020. 0019 (real RTMW export)
and 0020 (RTMO sidecar contract) are uncommitted work from 2026-10-21. This plan builds on them.

Precedence: the newer rule wins unless a decision below says otherwise. Decisions 0001–0017 are
orthogonal to the prompt or are overridden as listed. 0018 (end-to-end FPS), 0019 and 0020 are newer
than the prompt and are kept.

Compatibility: only this project and skellybench matter. RF-DETR and the other exporters will be
updated to the new skellybench later, so skellybench changes here do not need to stay
backward-compatible.

## 1. Decisions for this migration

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

## 2. Target layout

```text
export_all.py                 thin CLI (replaces exporter/export_all.py)
report_core/                  io (write_json_once, atomic), hashing, timestamps, formatting   ← reference
onnx_runtime/                 contract, session (strict EP, preload_dlls), providers,
                              preprocess (letterbox copy), inference, throughput,
                              decode_nms (ORT NMS boxes+scores decode)
onnx_convert/                 fp16 (reference repairs + our topo sort), batch (specialize_batch)
pipeline/                     family (adapter protocol), run_context, devices, artifacts, accuracy,
                              benchmark, reports, reuse (D10/D11 lookups), sidecar, coco_dataset,
                              orchestrator
rtmdet_person/                adapter: identity, export, nms_cut, preprocess, benchmark_contract,
                              source_validation, model_report (incl. notes), sidecar
rtmw/                         adapter: identity, export, preprocess, model_report, sidecar,
                              keypoints (from wholebody_schema.py)
rtmo/                         adapter for family rtmo-body7: identity, export, preprocess,
                              model_report, sidecar, keypoints (from coco17_schema.py)
exporter/                     Docker bridge: docker_runner.py, models.py (Docker constants only),
                              worker/
mmdeploy-convert/             configs and download_files.py (+ RTMO entries); Dockerfile.exporter
                              loses the weights COPY (D25); backbone checkpoints may leave (P7)
notes/decisions/              decision log (kept, new entries from 0021)
tests/
```

Module mapping:

| Today | Goes to |
|---|---|
| `exporter/models.py` | Registry, sizes, `published_ap`, checkpoint URL, config source URL, channel order, NMS `test_cfg` → `<family>/identity.py`. Docker constants stay (D3). Dataset resolution → `pipeline/coco_dataset.py`. |
| `exporter/export_onnx.py` | `<family>/export.py` (`run_worker(export_fp32.py)`). `specialize_batch` → `onnx_convert/batch.py`. Export keys → `pipeline/reuse.py`. |
| `exporter/nms_cut.py` | `onnx_convert/nms_cut.py`, called by `rtmdet_person/export.py`. It runs the graph once in onnxruntime to read dynamic shapes, and adapters may not import onnxruntime. |
| `exporter/quantize.py` | `onnx_convert/fp16.py` (merge with the reference repairs, `full_check`, float32 I/O assert, output names as a parameter) |
| `exporter/preprocess.py` | `rtmdet_person/preprocess.py` (letterbox/normalize parameters + numpy reference) and `onnx_runtime/preprocess.py` (independent runtime copy) |
| `exporter/onnx_eval.py`, `exporter/nms_decode.py` | `onnx_runtime/session.py`, `onnx_runtime/preprocess.py`, `onnx_runtime/decode_nms.py` |
| `exporter/benchmark.py` | `onnx_runtime/throughput.py` + `pipeline/benchmark.py` |
| `exporter/validation.py` | `rtmdet_person/source_validation.py` (runs the container validation, D20) + `pipeline/accuracy.py`, `pipeline/reports.py` (the published-AP gate is generic: `identity.reference_ap` + tolerance) |
| `exporter/report.py` | deleted (skellybench renders every page) |
| `exporter/sidecar.py` (incl. 0020's RTMO support), `wholebody_schema.py`, `coco17_schema.py` | `<family>/sidecar.py`, `rtmw/keypoints.py`, `rtmo/keypoints.py`; writing and gating → `pipeline/sidecar.py` |

## 3. Adapter interface (`pipeline/family.py`)

The reference pipeline imports `rf_detr` directly. Here three families share one pipeline, so
`pipeline/family.py` defines a `FamilyAdapter` protocol. `export_all.py` passes the adapter
objects in. `pipeline` has no family branches.

- `family`, `family_dir(exports_root)`, `identities()`, `size_rank`, `precisions`.
- `capabilities`: `{"accuracy": bool, "performance": bool}`. RTMW and RTMO: both false (D6).
- `checkpoint(identity)`: URL, `md5: None`, the sha256 from the image's weights label (§6), and the config sidecar (upstream URL + sha256 of the local config).
- `export_key(identity, batch)` and `export_raw(identity, batch, build_root)`: the D10 key (§5.4), then the path and the creation steps.
- `validate_artifact(model, batch)`: the artifact contract (§7).
- `source_key(identity, batch, dataset)` and `run_source_validation(identity, batch, image_ids, build_root)` (D4, D11, D20, D21) return plain data:
  - metrics: the twelve COCO stats, plus the scorer tool and version;
  - per-image detections, with category ids mapped through the sorted COCO ids (0001);
  - the wall-clock timing;
  - the container environment (python, every package, image reference) and the GPU UUID.
- `onnx_decode`: a decoder key plus parameters for `onnx_runtime` (for example `"nms_boxes_scores"` with the sidecar `nms` block). `onnx_runtime` does not import the adapter.
- `subject_blocks`, `model_block`, `variant_block`, `evaluation`, `method` (§4), `thresholds` (D5), `reference_ap`.
- `notes(precision)`: `accuracy_notes` / `performance_notes` (D23).
- `sidecar(artifacts)`: the family YAML as plain data.

The image workflow (§6) is shared OpenMMLab code in `exporter/docker_runner.py`. All three
adapters use the same image. The pipeline calls it at most once per run, when D31 says the
container is needed.

## 4. skellybench plain-data API (D19–D23, D11, D13)

### What already works in skellybench 0.2.0

The public builders already take plain dicts:

- `blocks.build_environment(local, host)` builds the block from a probe-shaped dict.
- `build_benchmark_report(environment=…, execution=…, accuracy=…)` takes any valid dicts.
- `accuracy.metrics.tool` is a free string, so `"pycocotools"` with its version is valid.
- `write_benchmark_predictions(...)` stores the columns without scoring them.
- `blocks.build_execution(runtime="torch", gpu_uuid=…)` builds the source pass device block.

### What blocks this plan

| Gap | Effect today |
|---|---|
| The environment block has no field for its origin or for a container image. `host.container` describes only the process that runs skellybench. | A container environment looks like a host environment. The image digest is lost. |
| `validate_accuracy_pair` requires an equal `run.run_id`. | A reused source pass (D11) cannot be a parent. |
| `validate_accuracy_pair` requires an equal `accuracy.evaluation`. | The source pass (mmdet decode, pycocotools) and the ONNX pass (sidecar decode, faster-coco-eval) cannot pair if the decode or scorer is in `evaluation`. |
| `score_columns` always uses every GT category. | Person-only AP (0001) is not possible. |
| No notes fields. | D23 cannot be recorded. |
| No CUDA device probe; the reference gets the UUID from torch. | D13 needs torch. |

### Changes (skellybench feature branch, new minor version, then pin)

These do not need to stay backward-compatible (see "Compatibility" above). Bump the skellybench
version, and list the changes in its changelog for the other exporters.

1. **External environment.** Add `blocks.build_external_environment(*, python, packages, package_sources=None, container=None, collected_by)`.
   - It returns the normal `environment` block plus two fields:
     - `collected_by`, for example `"exporter:docker"`;
     - `container`: `{image, tag, digest, dockerfile_sha256, published}`.
   - The fingerprint covers both fields.
   - The benchmark page shows them.
2. **Pass method vs shared evaluation.** Split the accuracy settings into two blocks:
   - `accuracy.evaluation` holds only what both passes of a pair share: annotation, `category_ids`, IoU type, `max_dets`, image selection. Pairs compare it.
   - The new required `accuracy.method` holds the per-pass parts, compared by nobody: `{decode, scorer: {tool, version}, scored_by: "skellybench" | "source_tool"}`.
   - The model page shows both methods side by side.
3. **Pairs across runs.** `validate_accuracy_pair` drops the `run.run_id` equality. It keeps dataset hashes, batch, evaluation and physical device.
   - The model report records `accuracy.parent_run_id` when it differs from `created_run_id`.
   - The model page marks the parent as reused.
4. **Category filter.** Add `score_columns(..., category_ids=None)`. It sets `catIds` and is recorded in `evaluation.category_ids`.
5. **Notes.** Add optional `accuracy_notes` and `performance_notes` (strings) to the model report schema, its validator, `build_model_report`, the model page and the family overview (as a marker with hover text).
6. **CUDA device probe.** Add `probes/local.py: cuda_devices()`.
   - It uses `ctypes` and the CUDA driver API (`nvcuda.dll` / `libcuda.so.1`: `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetUuid_v2`, `cuDeviceGetName`, `cuDeviceGetPCIBusId`).
   - It returns `[{cuda_index, uuid: "GPU-…", name, pci_bus_id}]` in CUDA enumeration order, or `None` without a driver.
   - Standard library only, as the probe rules require. `collect()` includes it.
   - Verified 2026-10-21 on the host and in the container: the UUID matches `nvidia-smi`.
7. **Protocol params.** Accept `params.excluded_stages` in the performance protocol and show it on the charts (D8).
8. **Capabilities** lists all of the above. Then pin the merged commit with `skellybench[scoring]`.

The exporter keeps the rule "only skellybench imports `faster_coco_eval`". pycocotools runs only in the container.

## 5. Source validation, reuse and the container boundary (rtmdet-person)

### 5.1 Worker flags (D2)

| Worker | Flag | Purpose |
|---|---|---|
| `eval_pth.py` | `--image-ids FILE` | Evaluate these image ids in this order (stride subset and `--limit`), through the derived config. |
| `eval_pth.py` | `--predictions-out PATH` (under `build/`) | Dump the `tools/test.py` detections (image id, xyxy, score, label) before scoring. |
| `eval_pth.py` / `_eval_common.evaluate_pkl` | `metrics.json` content | All twelve `stats` of the person-restricted COCOeval run, and the pycocotools version. |
| `collect_env.py` | `--all-packages` | Every installed distribution and version (prompt §6.8), not the curated `PACKAGES` list. |
| `collect_env.py` | `--gpu-uuid` | The UUID of CUDA device 0 through the CUDA driver API with `ctypes`, the same calls as the skellybench probe. torch 2.0.0 in the image has no `uuid` property; verified 2026-10-21. Also record the cuDNN version from torch. |

### 5.2 Host flow (`pipeline/accuracy.py`)

1. Write the image-id list.
2. Look up a reusable source report (§5.3). If there is none, call `adapter.run_source_validation`. It runs `eval_pth.py` and `collect_env.py` in the container.
3. Encode the detections into columns and write the predictions file.
4. Give skellybench the metrics, the `method`, the external environment, the device UUID and the predictions reference. It writes the `torch-cuda` accuracy report (`.b<batch>`) and does not score it again (D21).
5. The ONNX passes run host-side on `cuda`, over the same image ids and batch chunks. The decoder is `onnx_runtime/decode_nms.py` (sidecar rules, 0009). skellybench scores them (D22).

There is one container run per batch, because `tools/test.py` loads the model per invocation.

### 5.3 Source pass reuse (D11)

The **source key** is a hash of:
- the checkpoint sha256;
- the base image Dockerfile sha256 (not the image digest, which changes when any checkpoint is added);
- the sha256 of the worker files (`eval_pth.py`, `_eval_common.py`);
- the model config sha256;
- the dataset annotation and image-list sha256;
- the batch size;
- the evaluation block;
- the physical GPU UUID.

The source report stores its key in `protocol.params`.

`pipeline/reuse.py` scans the family's benchmark folder for a measured source accuracy report with
the same key, and uses the newest one. With `--limit` there is no reuse lookup and no model report.

Any edit to `Dockerfile.exporter`, even a comment, changes the key. It then invalidates every cached
source pass and raw export, and triggers a rebuild and publish. This is intended: the Dockerfile
defines the toolchain.

### 5.4 Raw export reuse (D10)

The **export key** is a hash of:
- the checkpoint sha256;
- the model config and deploy config sha256;
- the base image Dockerfile sha256;
- the sha256 of `export_fp32.py`;
- the family's graph version (for RTMDet, `DETECTOR_GRAPH_VERSION` of the NMS cut);
- the host `onnx` version (the NMS cut and batch specialization serialize with it);
- the size and the batch.

`build/raw/<stem>.onnx` has a sidecar `<stem>.creation.json`: `{export_key, run, host, environment, steps}`, all from the run that made it.

On reuse, the new model report has `created_run_id` = this run. Its export steps keep their `run_id`
from the creation record, and the publish step belongs to this run. `build/` stays disposable:
without the files, the run exports again.

### 5.5 Notes for `rtmdet-person` (D23, ASD-STE100)

Draft. P7 supplies the missing value.

- `accuracy_notes`: "The source score uses the mmdet decode. This decode keeps the top candidates of each feature level and clamps the boxes before NMS. The ONNX score uses the sidecar decode. This decode keeps all candidates and clamps the boxes after NMS. Measured AP difference: 0.0002 or less. The source score uses pycocotools. The ONNX score uses faster-coco-eval. Measured AP difference: <P7 value>."
- `performance_notes`: "The end-to-end time includes the ONNX NonMaxSuppression decode at score threshold 0.7. Measured decode time: 0.1 ms to 0.3 ms per image on CPU. At score threshold 0.05, the measured decode time is approximately 0.6 ms per image. The time does not include the letterbox resize."

## 6. Published image workflow (D24, D25, D28–D31)

- **Registry:** `domscott/openmmlab-exporter` on Docker Hub (`exporter/models.DOCKER_REPOSITORY`).
- **Tag:** `df-<sha256(Dockerfile.exporter)[:12]>`, plus `latest` on every publish (`docker_runner.image_ref()`, D28). A checkout always wants the tag of its own Dockerfile, so branches with different Dockerfiles do not overwrite each other.
- **Labels set at build time:**
  - `openmmlab-exporter.dockerfile-sha256` (exists today);
  - new: `openmmlab-exporter.weights-sha256`, a JSON `{filename: sha256}` index of `/data/pth`.

  The weights label is readable locally (`docker image inspect`) and in the registry (`docker buildx imagetools inspect`) without a pull or a `docker run`.

**Image structure.** Today all 1.9 GB of checkpoints are one 2.01 GB layer. The new build has two parts.

1. **Base image:** `Dockerfile.exporter` without the weights `COPY`. Add `# syntax=docker/dockerfile:1.4` or later. The `df-<sha>` hash covers only this file. Its own layers are about 180 MB. The `openmmlab/mmdeploy` base is mounted from its source repository, so it is not uploaded.
2. **Weights stack:** one `COPY --link --chmod=0644 mmdeploy-convert/pth/<file> /data/pth/<file>` per manifest checkpoint (D30), in sorted name order, plus the two labels. `--chmod` removes the file-mode difference between Windows and Linux build contexts.
3. **Reproducible layers:** `SOURCE_DATE_EPOCH=0` and `rewrite-timestamp=true` (BuildKit ≥ 0.13; this machine has 0.34). The same checkpoint then gives a byte-identical layer on every machine. On push, the registry answers "Layer already exists" for each unchanged checkpoint.

**Build mechanics: the containerd image store (D32).**
- With the classic store (`overlay2`), `docker push` recompresses the layers, which can break point 3.
- The containerd store keeps BuildKit's compressed blobs, and `docker push` sends exactly those.
- The two-part build works as written: the base image is in the same store as the weights stack.
- `docker_runner` checks the store before a build. With the classic store it stops with the setup instructions (P2a). Machines that only pull do not need the containerd store.

| Change | Upload |
|---|---|
| A checkpoint is added | that file only (4–370 MB) |
| The Dockerfile changes | about 180 MB of base layers; the weight layers are deduplicated |
| Nothing changes | nothing; no rebuild |

The run checks dedup on every push. It logs every weight layer that was uploaded although its file
was already in the previous image's weights label.

**Run flow**, when D31 says the container is needed:

1. **Local image?** Look for `image_ref()` locally.
2. **If absent, pull** that tag. A tag that is present means the Dockerfile has not changed.
3. **Compare weights.** Hash the manifest files in `pth/` (D30) and compare them with the image's weights label, by name and sha256.
   - Only the image's weights are ever used. `pth/` is read only to decide on a rebuild and as the build input.
   - A manifest file in `pth/` with the same name as a baked weight but different bytes stops the run.
   - If `pth/` has a manifest weight the image lacks, first pull the registry tag again: another machine may have published it.
4. **Rebuild when needed:** if the tag is absent in the registry, if `pth/` still has a manifest weight the image lacks, or with `--rebuild-docker`.
   1. **Recover from the image (D29):** for each manifest weight missing from `pth/`, copy it out of the existing image (`docker create` + `docker cp /data/pth/<file>`). Use the local `df-<sha>` image, else `latest` (pulled if needed). Verify each copied file against its filename hash.
   2. **Download the rest:** run `mmdeploy-convert/download_files.py` in its default mode. It fetches **only missing files** (`SKIP (exists)`) and verifies each sha256 prefix.
   3. A weight that is in neither the image nor the download source stops the run before the build, so a rebuild cannot silently drop a weight.
   4. Weights in the old image that are not in the manifest are dropped (removed models, 0005, 0017). The run lists them.
5. **Build** the base and the weights stack (mechanics per option A or B).
6. **Publish** both tags. On failure (no login, no rights, network): warn and continue with the local image. The next run retries the push while the local tag has no `RepoDigests` entry.
7. **Record the image** in every report that used the container, through the external environment (§4, change 1).

With `--dry-run`, the flow does steps 1–4 as checks only (`docker image inspect`, registry inspect)
and prints the actions. It does not pull, copy, download, build or push.

Keep `run_worker`, `container_weights_path`, the path helpers, `image_exists()` and
`image_weights_index()`. `download_files.py --verify` calls the last two.

Tests (hermetic, with a fake `docker` runner):
- every branch above, including recovery from the image before download;
- extra non-manifest files are ignored and never baked;
- the flags and their contradictions (`--rebuild-docker` with `--no-docker-build`, `--dry-run` or `--render-reports` exits 2);
- `--rebuild-docker` rebuilds and publishes when every export and source pass is reused;
- `--dry-run`, `--render-reports` and `--benchmark-only` make no Docker call that changes state;
- no download of files that already exist;
- a weight missing everywhere blocks the build;
- a failed push warns and continues, and the publish retry;
- one sorted `COPY --link --chmod=0644` per manifest file;
- the `df-<sha>` hash does not change when only `pth/` changes;
- the build command carries `SOURCE_DATE_EPOCH` and `rewrite-timestamp=true`.

## 7. Artifact contracts

`rtmdet-person`, checked on every new and reused artifact (also for `--benchmark-only`):

- Input `input`, float32, `[B, 3, H, W]` with static B, H, W equal to the identity.
- Outputs exactly `["boxes", "scores"]`, float32, `[B, A, 4]` and `[B, A]`, with A = 2100 (320) or 8400 (640).
- No `TopK` or `NonMaxSuppression` node.
- fp16: float32 I/O, `full_check` passes.

`rtmw-wholebody` (0019): input float32 `[B, 3, 256, 192]` or `[B, 3, 384, 288]`, outputs `simcc_x` and
`simcc_y`, float32, static batch. The keypoint and bin axes come from the graph.

`rtmo-body7` (0020): input float32 `[B, 3, 640, 640]` (`[B, 3, 416, 416]` for t), static batch.
Outputs `dets` `[B, Q, 5]` and `keypoints` `[B, Q, 17, 3]`, float32. `Q` is **dynamic**, because the
NMS is in the graph. The contract allows a dynamic row axis for this family only. This is an
exception to the prompt's "static shape on every input and output" (§6.16); a decision entry records it.

## 8. RTMO (`rtmo-body7`, D26)

Status today (0020, uncommitted): a sidecar-only family. `exporter/models.py` registers RTMO-M with
`sidecar_only=True`, and `exporter/sidecar.py` writes `rtmo-body7.yaml`. Only RTMO-M 640×640 fp32
was probed, from an ad-hoc export with weights outside the checkout.

The image already has mmpose 1.3.2 `configs/body_2d_keypoint/rtmo/body7/` and mmdeploy 1.3.1
`pose-detection_rtmo_onnxruntime_dynamic.py` with an `RTMOHead` rewrite.

Work in this migration (export only):
- Copy the four `body7` configs into `mmdeploy-convert/model_cfgs/` and record them in `CONFIG_SOURCES.md`.
- Add the 640 and 416 deploy configs.
- Add the four checkpoints to `download_files.py`. The image workflow (§6) bakes and publishes them: one new layer per checkpoint.
- Write the `rtmo/` adapter from 0020's sidecar code and `coco17_schema.py`: identity (t/s/m/l), export, contract (§7), sidecar (`fit`, `normalization: none`, BGR, `selection: none`, `confidence_threshold_default: 0.1`).
- Export t, s and l for the first time and confirm 0020's contract on each.

**Flagged for the full RTMO implementation (accuracy and performance, later):**
- **NMS caps.** The in-graph NMS uses mmdeploy's post-processing settings. 0007 found that a top-level `post_processing` is ignored and `base_static.py` defaults are baked in (`pre_top_k=5000`, `max_output_boxes_per_class=200`). 0008 measured −0.011 AP from such caps on RTMDet-person-medium. Check the caps on the RTMO graph before the first accuracy pass. Decide again between in-graph NMS and a cut (0008).
- **Dynamic rows.** The dynamic `Q` axis conflicts with the prompt's static-shape rule (§7). The skellybench predictions format and the throughput timing must handle a variable row count.
- **fp16.** fp16 conversion of a graph with in-graph `NonMaxSuppression` is untested.
- **The spec's `fit` text.** The detailed `input.resize` section of the skellytracker spec still omits `fit` (0020, Open).
- **Pose scoring.** OKS AP on COCO-17 keypoints in skellybench, and the source tool (`tools/test.py` with the bottom-up pipeline).

## 9. Phases

Each phase ends with `uv run pytest` green.

**P0 — prepare** — **done 2026-10-21:** today's work committed as `38ed76f` and tagged `pre-schema3`; branch `schema3-migration`; `exports/` backed up to `../_backups/OpenMMLab-Exporter/exports-pre-schema3-20261021`; agent instructions updated.
- Commit all of today's uncommitted work as its own changes before any migration change:
  - the sidecar spec alignment: `exporter/sidecar.py`, `tests/test_sidecar.py`, 0009, the decisions README, `Readme.md`;
  - 0019 (real RTMW export);
  - 0020 (RTMO sidecar-only family): `exporter/models.py`, `export_all.py`, `coco17_schema.py`, `rtmo-body7.yaml`, `scripts/rtmo_sidecar_probe.py`, `tests/test_models.py`, the scripts README.
- Tag that commit `pre-schema3`.
- Branch from `onnx-only`.
- Back up `exports/` outside the repo.
- **Update the agent instructions now, so agents do not follow stale rules during the migration:**
  - `CLAUDE.md`: point to this plan. Mark the constraints it changes: the fp16 gate is now vs fp32 (D5), source passes are reused (D11), torch leaves the host (D13), and the Docker flags and weights rules (D7, D24, D29, D30).
  - `.opencode/instructions.md`: the same pointer; mark `python -m exporter.export_all` as legacy.
  - `notes/decisions/README.md` "Open work": point to this plan for the items it resolves.

**P1 — skellybench** (§4, changes 1–8; feature branch, merge, pin) — **done 2026-10-21:** branch `exporter-plain-data-api` (7 commits, 0.3.0, not pushed), 93 tests pass; the CUDA probe matches `nvidia-smi`.
- Local clone: `../freemocap/skellybench` (clean `main` at `a1658a0`, 2026-10-21). Work on a new branch from `main`. Leave the old `report-redesign` branch alone.
- During development, this repo uses a temporary path source: `skellybench = { path = "../freemocap/skellybench", editable = true }`. Mark it temporary in `pyproject.toml` (prompt §3).
- Before P8, merge the branch, push it (with the user's OK), and replace the path source with the git pin of the merged commit. **Done 2026-10-21:** 0.4.0 (with the stage A changes) fast-forwarded to `main` at `ad43c97`, pushed, and pinned.

**P2 — generic packages** — **done 2026-10-21:** merged (`60e7dbb`). Parity with the legacy code: letterbox and normalization identical on 30 COCO images; NMS decode identical on CPU and CUDA without torch.
- Port `report_core/`, `onnx_runtime/`, `onnx_convert/` from the reference. Remove RF-DETR names.
- Merge in our fp16 topo sort and `specialize_batch`.
- `onnx_runtime/session.py` calls `ort.preload_dlls()` before every session (D13).
- Dependencies (D13):
  - remove `torch`, `torchvision` and `pycocotools`;
  - add the `evidence` group (torch cu130, torchvision, pycocotools) for `notes/decisions/scripts/`;
  - add the `benchmark` group (OpenVINO, TensorRT RTX EPs).

**P2a — published image workflow** (§6) — **done except the first publish, 2026-10-21:** merged (`fe0df1c`). The first real build found and fixed two bugs (`25dea66`, `221dcb1`). A `--no-cache` rebuild from a context with different mtimes gave the same image ID: layers are reproducible (0031). First publish 2026-10-21 with the user's OK: `df-dcab32049439` and `latest` = `sha256:fbe28447…` (registry digest verified; 14 layers uploaded, the base layers already existed in the repository).
- Machine setup, once per building machine (D32). **Done on this machine 2026-10-21:** the classic store was purged and the containerd store is active (`driver-type: io.containerd.snapshotter.v1`, no images, no build cache). Steps for another building machine:
  1. Confirm nothing exists only in Docker: the image's weights label equals `pth/`.
  2. Optional: push the current image under a safety tag.
  3. Purge the classic store: `docker system prune -a`.
  4. Docker Desktop → Settings → General → "Use containerd for pulling and storing images" → Apply & restart.
  5. Optional: compact the Docker Desktop disk to give the space back to Windows.
- **Consequence of the purge:** there is no local image now. The first P2a build pulls the `openmmlab/mmdeploy` base again and bakes all weights from `pth/` (11 of 11 present, so no recovery is needed). The old exporter cannot run until P2a publishes the first `df-<sha>` image, or until it is rebuilt by hand with the old command. P0 does not need the image.
- Rewrite the image lifecycle in `docker_runner.py`, with `image_ref()` (D28), recovery from the image (D29), the manifest filter (D30) and the store check (D32).
- Remove the weights `COPY` from `Dockerfile.exporter` and raise its syntax directive. Update its comments and `.dockerignore`.
- Change `download_files.py --verify` to `image_ref()`.
- Determinism check, done once by hand and recorded as decision evidence:
  1. Build the weights stack twice, from two folders with different mtimes (one copy made on Linux/WSL if possible), and compare the layer digests.
  2. Add one checkpoint, push, and confirm that only that layer uploads.
- Publish the first `df-<sha>` image and record its digest in the README.

**P3 — `rtmdet_person` adapter + worker flags** — **done 2026-10-21:** merged (`d59a892`). Real-container check: source pass on 24 images at batch 3 honours `--image-ids`, gives the twelve stats and the container GPU UUID (same as the host); raw nano b1/b3 exports meet the contract, and b1 is bit-identical to the pre-migration artifact. One shape bug fixed (`f7b72a7`: the environment `python` must be a mapping).
- Identity, export (D9, D10), `nms_cut`, preprocess.
- `benchmark_contract`: the mmdet version from the container env → `cuda:0`; fail closed on an unknown version.
- `source_validation` (§5), model_report with notes, sidecar.
- Worker flags (§5.1).

**P4 — `pipeline` + `export_all.py`** — **done 2026-10-21:** merged (`dd15788`), built by an Opus sub-agent; its deviations are listed in its merge and in 0028.
- The family interface is in `pipeline/family.py` (`f33437f`). Adapters satisfy it structurally and never import `pipeline`.
- Run context and run claim, devices (CUDA probe, D13), artifacts (byte-identical publish, fp16 from the published fp32), reuse (D10, D11), accuracy, benchmark (D8), reports (lineage, supersede, D5 gate, published-AP gate), sidecar gating.
- `--render-reports`, `--dry-run`, and `--benchmark-only` with the contract check; the Docker rules of D31.
- CLI per prompt §15 plus D7, D15, D16, D17, D27.

**P5 — `rtmw` adapter (export only, D6)** — **done 2026-10-21:** merged (`b30c70f`). Real m b1/b3 exports pass the contract after a fix (`68a6c6d`: the real keypoint axis is symbolic, the bin axis static); b1 is bit-identical to the 0019 export; the sidecar equals the legacy one for that export.
- Export, contract, sidecar.
- The run summary shows "accuracy and performance not implemented for pose" as the reason for the missing reports.

**P5a — `rtmo` adapter (export only, D6, D26)** (§8) — **done 2026-10-21:** merged. The contract accepts the real 0020 RTMO-M probe graph. Real t/s/l exports need the RTMO weights in the image (the next export run rebuilds and publishes).

**P6 — tests**
- The prompt §13 list, adapted. Plus:
  - reuse hits and misses for both keys;
  - `--force` ignores both caches;
  - a reused source pass pairs with a new fp32 pass;
  - the notes reach the model report;
  - the default batch is 3;
  - every ORT session creation calls `preload_dlls()` first;
  - the protocol records the letterbox exclusion.
- Import-boundary tests:
  - adapters must not import `onnx_runtime`, `onnxruntime` or `skellybench`;
  - `onnx_runtime`/`onnx_convert` must not import an adapter or `skellybench`;
  - no `faster_coco_eval` outside skellybench;
  - no `torch` import on the host outside `notes/decisions/scripts/`.
- Port the guards that still apply: `test_models` size/channel order vs configs (add RTMO t/s/l), `test_nms_cut`, `test_nms_decode`, `test_sidecar` (incl. 0020's RTMO cases), `test_download_files`, `test_config_sources`.
- Replace the old reconciliation tests in `test_docker_runner.py` with the §6 tests.

**P7 — smoke and evidence** — **detector part done 2026-10-21** (scratch exports root):
  - `--limit 8`: all reports validate, no local paths, complete batches only (6 images), no model reports.
  - Full val2017, nano b3, all four providers: source 0.4033 (published 0.403), fp32 0.4036 (ΔAP +0.0004 ok), fp16 0.4036 (ΔAP −0.0001 ok); matches 0017. TensorRT RTX ~280, CUDA ~255, CPU ~235, OpenVINO iGPU ~125 images/s.
  - Reuse: the raw export (D10) and the source pass (D11) are reused with no Docker call; a republished fp32 pairs with the reused source pass through `parent_run_id`, and the old model reports move to `superseded/`.
  - Scorer parity: identical AP to 6 decimals (0029). Pages checked by headless screenshot.
  - Open: the pose export-only run (it adds the RTMO weights, so the image rebuilds and publishes), the backbone check, the prompt back-port.
- Scratch exports root, `--limit 8`.
- Then `nano`, batch 3, fp32 + fp16, full val2017, providers `cpu,cuda,tensorrt-rtx,openvino-gpu`.
- Run it again and confirm that the raw export and the source pass are reused.
- **Scorer parity:** score the source predictions file with pycocotools (container) and faster-coco-eval (skellybench). Record the ΔAP in a decision entry and in `accuracy_notes`.
- `--pose --sizes <one RTMW>,<RTMO t> --skip-validation`.
- **Backbone check** (D25 point 3):
  1. Build a scratch image without `cspnext-m_…` and the three `rtmpose-{m,x}_simcc-ucoco_…` files. Give it a local scratch tag, never `df-<sha>` or `latest`, and do not push it.
  2. Export `rtmdet-person-nano`, `rtmdet-person-medium`, one RTMW from each of the `rtmw-x` and `rtmw-dw` config lines, and one RTMO. Run one `tools/test.py` source pass.
  3. Compare the raw graph sha256 and the source AP with the full image.
  - **If identical:** remove those files from `download_files.py`, `pth/` and the image.
  - **If not:** keep them.
- Headless screenshots of every page into `temp/playwright/`.
- Back-port D10, D11, D13 and §4 change 3 to the prompt (ASD-STE100). Back up the prompt first: it is gitignored.

**Remaining work is ordered in [`RESUME-schema3-PLAN.md`](RESUME-schema3-PLAN.md)**: report updates (stage timings, dataset) come before the P8 re-export.

**P8 — cutover** — **done 2026-10-21** (`5a35ddd`, 0033, 0035): legacy modules removed, docs, AGENTS.md and contracts rewritten in ASD-STE100; the four backbone checkpoints left the manifest and the image (0032). The full `--force` re-export made all 66 artifacts again (0035), the pre-schema-3 reports in `exports/` and `eval_cache/` are removed.
- Delete the old reports, overviews, `eval_cache/`, and the legacy `exporter/*` modules except the Docker bridge (D3).
- Evidence scripts (review 13): port `color_order.py` to the adapters. The scripts README says that `make_variants.py`, `run_baselines.py` and `bench_ingraph_nms.py` run at tag `pre-schema3`.
- Re-export with `--force`:
  - the person matrix: nano, medium × batch 1, 2, 3 × fp32, fp16;
  - RTMW and RTMO, export only.
- Rewrite the docs (ASD-STE100):
  - `Readme.md`;
  - `notes/rtm-export-overview.md` (or mark it historical);
  - AGENTS.md;
  - the module contracts: `pipeline/ARTIFACT_CONTRACT.md`, `pipeline/REPORT_CONTRACT.md`, `rtmdet_person/ACCURACY_CONTRACT.md`, `rtmdet_person/DECODE_RULES.md` (two decoders by design, D4), `onnx_convert/FP16_CONTRACT.md`.
- Rewrite `CLAUDE.md` and `.opencode/instructions.md` for the new CLI and package layout; remove the P0 migration pointers.

## 10. Decision log changes

New entries start at 0021, after today's 0019 and 0020.

| Entry | Content |
|---|---|
| 0021 | Adopt the schema-3 architecture |
| 0022 | skellybench/exporter split for environment and validation (D19–D22, §4) |
| 0023 | Source pass via the source library's benchmark tool; notes (D4, D23) |
| 0024 | Comparison gate (D5; supersedes 0011's "vs PyTorch" for fp16 and its "not enforced" note) |
| 0025 | Pose families export only; RTMO joins the matrix with a dynamic-row contract (D6, D26, §7; extends 0020) |
| 0026 | CLI changes (D7, D15–D17, D27, D31) |
| 0027 | One ONNX decoder; no torch, torchvision or pycocotools on the host; `preload_dlls` (D12, D13; supersedes 0014) |
| 0028 | Raw export and source pass reuse (D10, D11; amends 0002) |
| 0029 | Scorer parity, pycocotools vs faster-coco-eval (P7 evidence) |
| 0030 | Published image workflow: tags, weight recovery, manifest-only baking (D24, D28–D30; supersedes 0006's reconciliation table) |
| 0031 | Per-checkpoint image layers: containerd image store, determinism evidence, backbone check result (D25, D32) |

Mark 0015, 0017 and 0018 evidence as legacy-report-format: the numbers stay valid, the files are deleted.

## 11. Open items and risks

- **D29 recovery source after the purge:** with the classic store purged, recovery uses `latest` from the registry until the first `df-<sha>` image exists. The registry's `latest` is the 2026-10-16 image, which has an older weight set. Every weight is also in `pth/` today, so the first build needs no recovery. Keep `pth/` complete until the first `df-<sha>` image is published.
- **Full RTMO implementation:** the flagged items in §8.
- **Prompt back-port after P7:** D10, D11, D13 and §4 change 3. The prompt still says "fresh raw export in the same run", "pair by run" and "UUID from torch".
- **Layer determinism:** D25 depends on BuildKit producing byte-identical layers. A Docker or BuildKit upgrade can cause one full re-upload. The dedup check in §6 makes that visible.
- **First publish:** the first push in the new structure uploads every weight layer once (about 1.9 GB, or about 1.3 GB without the backbones, plus the four RTMO checkpoints).
- **Registry access:** pulling needs the repository to be public, or a `docker login` on each machine.
- **Pose in skellybench:** this needs a keypoint predictions format, OKS AP, the metric (COCO-17 body vs COCO-WholeBody 133) and the person-box source. All are deferred.
- **Pose lineage checks:** without model reports, a reused RTMW or RTMO fp16 cannot be checked against its fp32 parent. `--force` re-exports both.
- **Source `--limit`:** this needs `tools/test.py` to honour an image subset through the derived config (`--image-ids`). Verify on the first smoke run.
- **Multi-GPU:** the container's CUDA device 0 must be the same physical GPU as the host ORT `cuda` device. The UUID check stops the run if not.
- **Sidecar `schema_version: vNEXT`** still waits for a released skellytracker version string.
- `../freemocap/skellytracker/plans/nms-tool-PLAN.md` (in-graph NMS variants) is out of scope. It conflicts with 0008/0016 unless it uses separate identities (prompt §12.3).

## 12. Review log

Review of 2026-10-21. The numbers refer to the review list.

| # | Finding | Resolution |
|---|---|---|
| 1 | Plan conflicted with uncommitted 0019/0020 work (numbering, RTMO facts, P0 scope) | Fixed: entries from 0021, `rtmo-body7` per 0020, P0 commits all work |
| 2 | torch 2.0 in the image has no device `uuid` | Fixed: CUDA driver API via `ctypes` (§5.1), verified |
| 3 | Two-step buildx build vs classic image store and push recompression | D32: containerd image store; setup in P2a |
| 4 | Image workflow ran for dry-run, render and benchmark-only | D31: only an export or a source pass can trigger a rebuild and publish |
| 5 | Rebuild could lose weights that cannot be downloaded | D29: recover from the image first |
| 6 | Unverified local files could be published | D30: manifest-only |
| 7, 8 | skellybench compatibility with RF-DETR | Not needed: all projects move to the new skellybench |
| 9 | Reuse keys missed the host `onnx` version | Fixed (§5.4); Dockerfile-edit invalidation stated (§5.3) |
| 10 | RTMO dynamic rows vs the static-shape rule | Contract exception (§7); flagged for full RTMO (§8) |
| 11 | `end_to_end` without the letterbox can mislead | Protocol records `excluded_stages` (D8, §4 change 7) |
| 12 | No torch needs `preload_dlls` | D13 + test |
| 13 | Evidence scripts break when legacy modules go | Accepted: tag `pre-schema3` + port `color_order.py` (P8) |
| 14 | Agent instructions stale during the migration | P0 pointers, P8 rewrite |
| 15 | `DOCKER_IMAGE` stops being a fixed name | D28: `image_ref()` |
