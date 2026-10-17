# Repository Architecture: `OpenMMLab-Exporter` (branch `onnx-only`)

This repo is **ONNX-only** — a single host-side Python package `exporter/` (ONNX at fp32/fp16/int8, fixed batch, COCO val2017 validation reports, skellytracker YAML sidecars). Feature-matched to the author's Ultralytics-Exporter project.

> The former **legacy TensorRT pipeline** (the `mmdeploy-convert/` scripts, root `*.ps1` drivers, TensorRT deploy configs, calibration/eval/summary tooling, and generated `output/` engines) has been **removed** so the repo only ever produces ONNX. The inputs still under `mmdeploy-convert/` — `pth/`, `model_cfgs/`, the `*_onnxruntime_dynamic-*.py` deploy cfgs, `Dockerfile.exporter` — are shared assets consumed by the ONNX pipeline. Per-file provenance (upstream URL, or "local only" where no upstream counterpart exists) is in `mmdeploy-convert/CONFIG_SOURCES.md`, guarded by `tests/test_config_sources.py`.

---

## 1. How exports happen

### Current pipeline (`exporter/` → ONNX only)

**Entry point:** `python -m exporter.export_all` (`exporter/export_all.py:115` `main()`). CLI flags: `--detectors/--pose`, `--sizes`, `--batch/--batches`, `--fp32/--fp16/--int8`, `--coco-cache`, `--exports-root`, `--skip-validation`, `--no-build`, `--dry-run` (`export_all.py:38-70`). Matrix = identities × batches × precisions (`build_matrix`, `export_all.py:73`).

**Model enumeration:** `exporter/models.py` — a frozen dataclass registry `RtmModelIdentity` (`models.py:91-130`) with 6 RTMDet + 5 RTMW entries hardcoded as `RTMDET_MODELS`/`RTMW_MODELS` tuples (`models.py:135-242`). Each identity carries: weights filename (`pth/`), model config (`model_cfgs/`, a `_no-nms.py` raw-head variant), a `baseline_model_cfg` (the NMS variant used only for the PyTorch baseline eval), deploy/shape config (`deploy_cfgs/`), input H/W, class count. Constants: `PRECISIONS = ("fp32","fp16","int8")`, `DEFAULT_PRECISION = "fp16"`, `DEFAULT_BATCH_SIZE = 2`, `DATASET_NAME = "coco_val2017"` (`models.py:45-59`).

**Control flow per variant** (`export_all.py:128-217`):
1. Skip if both `*.report.json`+`*.report.html` exist and parse (`report.reports_complete`, `report.py:70`) — resume-by-report.
2. `export_onnx.export_fp32_onnx()` (`export_onnx.py:91`) → dynamic fp32 ONNX, then `specialize_batch`.
3. `quantize.export_fp16` or `quantize.export_int8` from the fp32 artifact (host-side).
4. Validation + CPU benchmark (unless `--skip-validation`).
5. `report.build_report_payload` + `write_report_files` beside the artifact; sidecar rewritten.

**Docker / worker layer:**
- `exporter/docker_runner.py` — builds image `openmmlab-exporter` (`models.DOCKER_IMAGE`, `models.py:34`) from `mmdeploy-convert/Dockerfile.exporter` (base `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy` pinned by digest + `mmdet==3.3.0`, `mmpose==1.3.2`; no ENTRYPOINT); `run_worker()` (`docker_runner.py:84`) does `docker run --rm --entrypoint python3 -v <repo>:/repo -v <coco>:/repo/coco_cache:ro --gpus all openmmlab-exporter exporter/worker/<script> ...`.
- **Weights are baked into the image** (`Dockerfile.exporter` → `/data/pth`) because the upstream checkpoints may not stay downloadable, so the image — not the checkout — is the weights root: workers are handed `/data/pth/<name>` (`container_weights_path`), and `mmdeploy-convert/pth/` is only a build input. `ensure_image()` compares the two sets by name + sha256 before any export and returns a `WeightsSource`; it auto-rebuilds when the checkout holds weights the image lacks, and raises when the image holds weights the checkout lacks or the bytes differ (the image is their only copy) unless `--force` is given (`--use-image-weights` skips the comparison entirely).
- `exporter/worker/` scripts run **inside** the container:
  - `export_fp32.py` — merges mmdeploy's `backends/onnxruntime.py` with the repo shape config via mmengine (`_merge_deploy_cfg`, line 56), runs `mmdeploy/tools/deploy.py` (`_run_deploy`, line 73), copies out `*.onnx` + mmdeploy's `pipeline.json`, writes `env.json` via `collect_env.py`.
  - `eval_pth.py` / `eval_onnx.py` / `_eval_common.py` (validation, see §3).

**Output layout** — split by lifetime, so "clean the scratch" (`rm -rf build/`) and
"publish" (`exports/`) are different commands and a timestamped overview never
shares a directory with regenerable graphs. Roots `models.BUILD_ROOT` (`--build-root`)
and `models.EXPORTS_ROOT` (`--exports-root`):
```
build/                                                              # disposable
├── dynamic/<model_id>_<weights-sha>_<cfg-sha>_<deploy-sha>_<image-id>_fp32_dynamic.{onnx,pipeline.json,env.json}
└── metrics/<model_id>_{pth,<precision>}_b<N>_metrics.json

exports/                                                            # publishable
├── report-overview-<UTCstamp>.{json,html}                          # run-level aggregate
└── detectors/
    ├── object_detectors/rtmdet/        → rtmdet.yaml sidecar + rtmdet-<size>_b<N>_<prec>.onnx(+pipeline/env/report)
    └── keypoint_detectors/rtmw/wholebody/ → rtmw-wholebody.yaml + rtmw-wholebody-<size>_b<N>_<prec>.onnx(...)
```
The per-artifact `pipeline.json`/`env.json` stay in `exports/` because they describe
the artifact; only the *dynamic-graph* copies are intermediates. Cached PyTorch
baselines live in `models.EVAL_CACHE` (`eval_cache/`, not `model_cache/` — the
sibling Ultralytics project's `model_cache/` holds actual `.pt` weights).

Naming: `artifact_filename()` = `f"{model_id}_b{batch_size}_{precision}.onnx"` (`models.py:285-288`); sibling files via `report_json_path/report_html_path/pipeline_json_path/env_json_path` (`models.py:310-323`). Family branches from `_FAMILY_BRANCHES` (`models.py:49-52`).

> The former **legacy TensorRT pipeline** (the `mmdeploy-convert/` scripts `run.py` / `run_deploy.py` / `run_eval.py` / `build_engine.py` / `generate_calib.py`, the TensorRT deploy cfgs, the root `*.ps1` drivers, and the generated `output/` engines) has been **removed** from the repo. Only the ONNX pipeline described above remains.

---

## 2. How precision/quantisation conversion happens

### Current pipeline — all host-side, from the fp32 ONNX

**fp32:** exported by mmdeploy in-container at opset 11, dynamic batch (`deploy_cfgs/detection_onnxruntime_dynamic-*.py` set `dynamic_axes={0:'batch_size'}`). No precision change.

**fp16** (`exporter/quantize.py:67` `export_fp16`): `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` — graph weights/activations to fp16, model I/O stays fp32 (Ultralytics `quantize=16` behavior). Then `_sort_graph_nodes` (`quantize.py:32`, Kahn topological sort) because inserted Cast nodes can serialize after consumers; `onnx.checker` validation; atomic write.

**int8** (`quantize.py:130` `export_int8`): ONNX Runtime `quantize_static` with:
- `quant_format=QuantFormat.QDQ`, `activation_type=QuantType.QInt8`, `weight_type=QuantType.QInt8`, `per_channel=True`, `calibrate_method=CalibrationMethod.MinMax` (`quantize.py:177-186`)
- Calibration data: **500 images**, deterministic evenly-strided subset of COCO val2017 (`calib_image_paths`, `quantize.py:88`), preprocessed with the model's own mmdeploy `pipeline.json` params (`preprocess.load_preprocessing`, `preprocess.py:59`; letterbox pad 114, ImageNet mean/std, `bgr_to_rgb`).
- Opset handling: mmdeploy exports opset 11, but QDQ per-channel needs the `axis` attribute (opset ≥ 13) → `onnx.version_converter.convert_version(model, 13)` when needed; falls back to per-tensor weights if upgrade fails (`quantize.py:157-173`).

Precision selection is CLI-flag driven (`_selected_precisions`, `export_all.py:33`; default fp16). Calibration dataset source: the shared `../_coco_data/coco_val2017` dataset root, outside both checkouts (env `OPENMMLAB_EXPORTER_COCO_CACHE` / `--coco-cache` override; `models.py:31-83`) — nothing is downloaded.

**The pipeline emits no TensorRT anywhere** — only ONNX; `docs/quant-comparison.md` is a generic precision-theory explainer (FP32→FP16 safe, FP8, INT8 calibration, FP4), not pipeline code. The former TensorRT build-time precision path (backend configs `tensorrt*.py`, `calib_data.h5` histograms, `generate_calib.py`) has been **removed**.

---

## 3. How validation happens

### Current pipeline

**Orchestration:** `exporter/validation.py`, both evals run in-container against the mounted COCO val2017 (`/repo/coco_cache`), full 5,000 images, `drop_last=True` fixed-batch.

- **PyTorch baseline** — `get_or_create_source_baseline` (`validation.py:76`): worker `eval_pth.py` runs mmdet/mmpose `tools/test.py` with a derived config (`_eval_common.write_derived_cfg` repoints `test_dataloader` at the cache, sets `batch_size`/`drop_last`; pose switches to COCO 17-kpt `CocoDataset`). Uses the **NMS** model config (`baseline_model_cfg_path`). Result cached per (weights, batch) in `eval_cache/<weights-stem>.fp32_coco_val2017_b<N>.report.json`, keyed by `weights_fingerprint` (`validation.py`) — a sha256 over **every** checkpoint the model loads, i.e. the main weights plus the `init_cfg` backbone checkpoint named in the model config (`identity.all_weights`) — since fingerprinting `weights` alone missed part of what a run actually loaded. Shared across precisions.
- **ONNX eval** — `validate_onnx_artifact` (`validation.py:125`): worker `eval_onnx.py` builds an mmdeploy task processor with the ONNX backend model (`build_backend_model`), runs the test dataloader, then `_eval_common.evaluate_pkl` scores predictions with **pycocotools COCOeval** (`_eval_common.py:147`). Raw-head exports get consumer-side decoding first: `_consumer_nms` (score ≥ 0.05, class-wise NMS IoU 0.6, top 100; `_eval_common.py:123`). Person-only models headline-report person-category AP/AR (full-dataset kept in `metrics_detail`); pose maps Halpe-133 → COCO-17 keypoints (`WHOLEBODY133_TO_COCO17 = list(range(17))`, `_eval_common.py:23`).
- **Throughput** — `exporter/benchmark.py:65` `benchmark_onnx`: host-side CPU ONNX Runtime, 200-image deterministic subset (or seeded synthetic), 10 warmup batches, drop-last stats via `compute_drop_last_stats` (`benchmark.py:21`).

**Reporting:** `exporter/report.py` — `build_report_payload` (`report.py:141`) produces per-variant JSON with `artifact` (paths, filesize, sha256), `performance` (`pytorch`/`converted` AP/AR/FPS/ms-per-img + batching detail: full/evaluated/dropped counts), `environment` (host + in-container merged: GPU, CUDA/driver, ORT providers, package versions; `merge_environment`, `report.py:126`). `write_report_files` emits `<name>.onnx.report.{json,html}` beside the artifact; `write_overview` (`report.py:428`) emits `exports/report-overview-<UTCstamp>.{json,html}` with two rows per variant (PyTorch + ONNX), sortable HTML tables.

### Legacy pipeline

The former legacy TensorRT eval tooling (`run_eval.py`, `diff_metrics.py`, `summary.py`, reference-ONNX profiling) has been **removed**.

---

## 4. How batch size conversion happens

**Batch conversion is explicitly out of scope** in the current pipeline (`export_all.py:8`, `Readme.md:8`, `report.py:9` "no `batch_size_converts_successfully` anywhere", sidecar `batching` is just `{"batch_axis": 0}`).

Mechanism instead: **export dynamic once, pin per batch** —
1. In-container mmdeploy export produces a **dynamic-batch** graph (deploy cfgs carry `dynamic_axes {0:'batch_size'}`), cached at `build/dynamic/<model_id>_<weights-sha>_<cfg-sha>_<deploy-sha>_<image-id>_fp32_dynamic.onnx` (`export_onnx.py`, `dynamic_cache_stem`). The key covers the weights, both mmdeploy configs and the image ID, so swapping a checkpoint re-exports rather than silently reusing a graph traced from the previous one.
2. Host-side `specialize_batch` (`export_onnx.py:75`) sets `dim0` of every graph input/output to the fixed N (`_set_dim0`, `export_onnx.py:63`). So each batch size is a cheap dim-pin from the cached dynamic graph — **not** a re-export and not a graph rewrite of a sibling artifact.
3. Batch is encoded in folder/file naming `<model_id>_b<N>_<precision>.onnx`, in report fields `static_batch_size`/`batching_policy: "drop_last"`, and in the sidecar `sizes.<size>.onnx.batch_artifacts["<N>"]`. CLI `--batch` accepts ints ≥ 1, default `DEFAULT_BATCH_SIZE = 2`.

---

## 5. How sidecars are written

**Definition:** one **family-level YAML sidecar** per model family declaring the consumer-side runtime contract for the skellytracker ecosystem (revised spec). Not per-artifact.

**Writer:** `exporter/sidecar.py` — `build_sidecar` (`sidecar.py:249`) scans the family dir for well-formed artifacts (`models.find_family_artifacts`, regex `(?:ids)_b(\d+)_(fp32|fp16|int8)\.onnx$`, `models.py:339-361`), inspects each ONNX graph (`_graph_contract`, `sidecar.py:66` → input name/dtype/shape, per-output dtype/shape), and assembles:
- `schema_version: v2024.09.1019` (`sidecar.py:27`), `model_id`, `display_name`, `role`
- `input`: dtype **per precision** (read from actual graphs), layout NCHW, a **named** `normalization` mode (`imagenet_bgr` / `imagenet_rgb`, or a `custom` object if the preprocessing is not ImageNet), and `resize` (`letterbox` for detectors, `affine_person_crop` + `crop_policy` for the top-down pose family); the input `shape` is **not** top-level — it lives per size. Adds `normalization_by_precision: none` for int8/uint8 I/O
- `batching: {batch_axis: 0}` — deliberately nothing about batch conversion
- `outputs`: per-output dtype maps + spec semantics — detectors declare a single `detections` output (`fields: [x1,y1,x2,y2,score]`, `shape`/`rank`); pose declares `simcc_x`/`simcc_y` (with `keypoint_axis`/`keypoint_count`). The detector class-id tensor and the old `class_ids`/`keypoint_logits` semantics are gone (not in the spec's closed enum)
- `decode`: detectors only (top level) — `box_format`, `class_id_base`, `person_class_id`, `score_field`, `may_include_non_person_classes`, `requires_nms: true`, `confidence_threshold_default: 0.7`; `max_detections` is emitted only when derivable (never `null`). Pose decode lives under `pose.decode` (`{method: simcc}`)
- pose extras: `pose` (`estimator_type: top_down_single_person`, `requires_object_detector: true`, `landmark_schema: COCO_WholeBody`, 133 `tracked_points`, one named `wholebody` skeleton with **name-pair** edges from `exporter/wholebody_schema.py`) and `overlay` (a `skeleton` naming the connections entry + groups selecting edge subsets)
- `sizes`: per-size `input.shape` + `resize.target_size`, and `onnx.batch_artifacts` (batch → precision → filename; a per-batch `output_shapes` **array of arrays** parallel to `outputs`, added only when a size ships >1 batch)

`write_sidecar` (`sidecar.py:301`) atomically writes YAML (`yaml.safe_dump`, `explicit_start`) to `models.sidecar_path` — i.e. `exports/detectors/object_detectors/rtmdet/rtmdet.yaml` and `exports/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml` (`models.py:54-57`). Rewritten after **every** variant (and every skip) via `_safe_rewrite_sidecar` (`export_all.py:108`), so an interrupted run converges on the complete on-disk catalog; `SidecarError` is non-fatal. Tests in `tests/test_sidecar.py` cover detector/pose schema, family-contract mismatch, round-trip.

Note: sidecars do **not** carry mAP — metrics live only in the `*.report.json` files and overview JSONs. The report JSON does reference its sidecar path (`artifact.sidecar_path`).

---

## Overall architecture & docs

**Style:** hybrid config-and-code-driven. Model registry is code (frozen dataclasses in `models.py`), build configs are mmdeploy Python configs merged at runtime, everything else (paths, names, defaults) is centralized constants in `models.py`. Host-side orchestrator (`export_all.py`, plain stdlib + onnx/onnxruntime/onnxconverter-common/pyyaml, Python ≥ 3.14 via uv, `pyproject.toml`) delegates all mmdeploy/mmdet/mmpose work to short-lived **single-purpose Docker workers** (`exporter/worker/*`) spawned per step. Resume/idempotency: via report-file presence, shared across precisions. Errors: the pipeline aborts on worker failure. All writes are atomic (tmp + `os.replace`).

**Docs:**
- `Readme.md` — authoritative description of the current exporter: flags, output layout, precision mechanics (fp16 keep-io conversion, int8 QDQ MinMax per-channel on 500 images, opset 13 upgrade), validation report contents, sidecar contract, "batch conversion intentionally out of scope."
- `docs/quant-comparison.md` — precision-theory explainer (FP32/FP16/FP8/INT8/FP4 loss characteristics).
- `docs/RTMDet_readme.md`, `docs/RTMPose_readme.md` — trimmed upstream OpenMMLab model-zoo readmes (source-checkpoint provenance); `docs/Skellycam ONNX_MODEL_SOURCES.md` — lists the ONNX URLs skellytracker downloads (context for the sidecar consumers).

**Tests** (`tests/`, pytest): `test_export_cli.py` (CLI/matrix/resume pipeline), `test_export_onnx.py` (fp32 export + `specialize_batch` dim-pinning), `test_quantize.py` (fp16 keep-io conversion + int8 QDQ), `test_sidecar.py` (detector/pose schema, family-contract mismatch, round-trip), `test_validation.py`, `test_report.py`, `test_benchmark.py`, `test_docker_runner.py`, `test_models.py`, `test_preprocess.py`.

**Note for the report author:** the repo is now **ONNX-only**. The legacy TensorRT pipeline — and its `output/`, `calib_cache/`, `reference_onnx/` trees, `.pipeline_state/`, and the `full_run.ps1` / `subset_run.ps1` drivers — has been **removed**. Treat this repo as a single ONNX pipeline (host-side onnxruntime QDQ quantization, dynamic-graph dim-pinning for batch) when comparing architectures.