# Ultralytics-Exporter — Architecture Report

Repo root: `c:/Users/Dom/GitHub/Ultralytics-Exporter`. Flat, code-driven Python project: 7 top-level modules, no package dir, no Docker, no config files — all constants live in module-level Python. Managed by `uv` (Python ≥3.13, pinned deps in `pyproject.toml:6-14`: `ultralytics==8.4.173`, `onnxruntime==1.30.0`, `onnx==1.22.0`, `onnxslim==0.1.97`, `numpy==2.5.3`, `pyyaml`, plus `model-batch-converter` as a **local editable path dep** `../freemocap/model_batch_converter` at `pyproject.toml:20`).

Note: `main.py` is a stub (uv-init boilerplate printing "Hello from ultralytics-exporter!"). **The real entry point is `export_all.py:main()`** (`export_all.py:596`).

## 1. How exports happen

**Only ONNX is produced.** No TensorRT, no trtexec, no TensorRT Python API, no Docker (grep for `trtexec|tensorrt|\.engine|docker` across `*.py` finds nothing but a plan doc mention).

- Entry point: `export_all.py` CLI (`parse_args` at `export_all.py:552`, `main` at `:596`), run via `uv run python export_all.py`. Flags: `--detectors`, `--pose`, `--sizes`, `--batch/--batches`, `--fp32/--fp16/--int8`, `--test-conversion`.
- Model enumeration is hard-coded in `yolo_sidecar.py`: frozen dataclass `Yolo26ModelIdentity` (`yolo_sidecar.py:135`) with `size_key`, `display_name`, `weights`, `role`. Two tuples: `YOLO26_MODELS` (`:175`, nano→xlarge, weights `model_cache/yolo26{n,s,m,l,x}.pt`) and `YOLO26_POSE_MODELS` (`:183`, `-pose.pt`). 5 sizes × 2 roles.
- Export call chain: `_process_variant` (`export_all.py:352`) → `_export_onnx` (`:191`) → Ultralytics `YOLO(weights).export(...)` with kwargs built by `_export_kwargs` (`:138`): `format="onnx"`, `imgsz=IMGSZ` (640, `:43`), `batch=<n>`, plus `EXPORT_NMS_SETTINGS` (`:51-57`): `{"nms": False, "max_det": 300}` — selecting the YOLO26 one2one NMS-free end-to-end packed head. Result is copied from the Ultralytics output location into the target path (`shutil.copy2`, `:222-225`).
- FP16 post-processing: `_retoposort_onnx_file` (`:183`) + `_topologically_sort_onnx_graph` (`:161`) fix Ultralytics FP16 exports where input Cast nodes serialize after their consumers; runs only for fp16 (`:227-229`), validated with `onnx.checker`.
- Resume semantics: `reports_complete()` (`yolo_report.py:42`) — a variant is skipped only if both `*.report.json` and `*.report.html` exist and the JSON has `artifact.batch_size_converts_successfully`.
- **Exports layout** (constant `_ROLE_BRANCHES` at `yolo_sidecar.py:104-107`):
  - `exports/detectors/object_detectors/yolo26/` — detectors
  - `exports/detectors/keypoint_detectors/yolo26/body/` — pose
  - Naming: `artifact_filename()` (`yolo_sidecar.py:158`): `{model_id}_b{batch}_{precision}.onnx`, e.g. `yolo26-nano_b2_fp16.onnx`, `yolo26-body-large_b1_int8.onnx`. Regex-validated by `_ARTIFACT_NAME_RE` (`:206`). Each artifact has adjacent `*.report.json` / `*.report.html`. Run overviews at `exports/report-overview-<UTC timestamp>.{json,html}` (`overview_paths`, `yolo_report.py:33`). Observed on disk: b1/b2/b3 × fp32/fp16/int8 for nano→large in both branches. (No `yolo26.yaml` sidecars currently on disk — they're rewritten each run by `write_yolo26_sidecar`, see §5.)

## 2. How precision/quantisation conversion happens

All through the Ultralytics export API — no trtexec, no TensorRT calibration cache.

- `_export_kwargs` (`export_all.py:138-158`):
  - `fp32`: no extra args (default ONNX float32).
  - `fp16`: `quantize=16` (`:151-152`). Per README, Ultralytics keeps FP32 ONNX I/O boundaries and converts the graph internally to FP16; the exporter then re-toposorts the graph (§1).
  - `int8`: `quantize=8` **and** `data=str(coco_dataset[role_label])` (`:153-157`) — Ultralytics does calibration during export against the YOLO-format COCO data YAML. Raises if no dataset.
- Precision selection: `_selected_precisions` (`export_all.py:84`), default `("fp16",)`; `PRECISIONS = ("fp32", "fp16", "int8")` (`:46`).
- The COCO val2017 dataset root (`DATASET_ROOT`, `yolo_coco_dataset.py:14`) is a shared path outside the checkout — `../_datasets/coco_data/coco_val2017`, overridable with `YOLO_EXPORTER_DATA_ROOT` (it was a repo-local `calibration_cache/` before the dataset was moved out). It is **not** a TensorRT calib cache: downloads `val2017.zip` + `annotations_trainval2017.zip` from cocodataset.org (`:15-16`), extracts, hard-links images into `coco-detection/` and `coco-pose/`, generates YOLO txt labels from `instances_val2017.json` / `person_keypoints_val2017.json` (`_write_detection_labels:178`, `_write_pose_labels:225`), and writes `coco.yaml` (80 COCO classes) + `coco-pose.yaml` (`kpt_shape: [17, 3]`, single `person` class). `ensure_coco_val_dataset()` (`:302`) returns `{"detection": yaml, "pose": yaml}`; called unconditionally at start of `main` (`export_all.py:599`).

## 3. How validation happens

COCO val2017 mAP via Ultralytics' own validators, **CPU-only** (`device="cpu"` everywhere).

- `yolo_validation.py`:
  - `validate_onnx_artifact` (`:258`): loads the ONNX through `YOLO(str(onnx_path), task="detect"|"pose")` and runs `model.val(data=yaml, imgsz=640, batch=n, device="cpu", validator=...)`. Reads the static batch from the ONNX graph via `get_onnx_static_batch_size` (`:117`, ORT session input dim 0). If static, uses `DropLastDetectionValidator`/`DropLastPoseValidator` (`:125`, `:139` — subclasses of Ultralytics' `DetectionValidator`/`PoseValidator` overriding `get_dataloader` with `drop_last=True`) and records drop-last stats (`compute_drop_last_stats:98`); if dynamic, records `batching_policy: "dynamic"` (`:293`) — but exports are always static.
  - PyTorch baseline: `validate_source_baseline` (`:161`) runs `model.val(...)` on the `.pt` weights, FP32 CPU (`SOURCE_RUNTIME = "fp32_cpu"`, `:21`), once per (weights, batch, role). Cached by `get_or_create_source_baseline` (`:191`) to `model_cache/<stem>.fp32_cpu_coco_val2017_b<n>.report.json` (`source_baseline_cache_path:32`), keyed by `build_source_baseline_cache_key:42` and invalidated by SHA-256 weights fingerprint (`weights_fingerprint:24`, `is_valid_source_baseline_cache:67`). Baselines are shared across precisions in one run (`source_baselines` dict in `export_all.py:602`).
  - Metrics extraction: `extract_validation_metrics` (`yolo_report.py:170`) pulls `box.map`/`box.mr` (+ `pose.map`/`pose.mr` for pose), averages into `ap`/`ar`, and computes `fps` from Ultralytics `speed` dict.
- Dataset: COCO val2017 in YOLO format from `yolo_coco_dataset.py` (§2); `DATASET_NAME = "coco_val2017"` (`yolo_report.py:22`).
- Results go into the per-variant report payload (`build_report_payload`, `yolo_report.py:232`) under `performance.pytorch` / `performance.converted`, each with a `validation` block (runtime, device, precision, batching policy, image counts, `from_cache`).

## 4. How batch size conversion happens

**Static batch only; each batch size is exported from scratch.** No dynamic-batch exports (`batch=<int>` always; `dynamic` appears only in test fixtures). Batch size is encoded three ways: filename `_b{n}`, ONNX graph dim 0 (`get_onnx_static_batch_size`), and `batch` metadata prop on the model.

There *is* a batch-rewrite path, but it is **test-only** (`--test-conversion`), not part of normal publishing:

- `build_batch_conversion_profile` (`yolo_sidecar.py:636-702`) builds an exporter-side profile dict consumed by the external `model_batch_converter` package (`model_batch_convert(...)`). Fields: `profile_id` (`yolo26-<role>-static-batch`), `source_batch_size`, `target_batch: {minimum: 1, axis: 0}`, `rewrite_rules` (`_BATCH_CONVERSION_REWRITE_RULES`, `:114-119`: `metadata_batch`, `leading_value_info_batch`, `int64_shape_first_dim`, `batch_offset_initializer`), `tensor_matchers` (int64 shape vectors and the batch-offset initializer, stride = `max_det`), `target_batch_one` (removes the batch-offset Add for b1; per-role offset initializer names `_BATCH_ONE_OFFSET_INITIALIZERS`, `:121-124`: `/model.23/Mul_3_output_0` det, `/model.23/Mul_4_output_0` pose), and `validation` input/output shapes. Returns `None` for batch-1 or dynamic sources.
- `_process_test_conversion_precision` (`export_all.py:440-536`): exports native b1/b2/b4 to a temp dir, converts b2→b1 and b2→b4 via `model_batch_convert`, then `validate_onnx_runtime_outputs_match` (`export_all.py:274`) compares converted vs native in ORT (CPU EP, seeded RNG 42, tolerances 1e-3 fp16 / 1e-5 otherwise). **Only the native b2 artifact is published** (`TEST_CONVERSION_BATCHES = (1,2,4)`, `TEST_CONVERSION_PUBLISH_BATCH = 2`, `export_all.py:47-48`). Mutually exclusive with `--batch` (`:585-591`).
- The report field `batch_size_converts_successfully` (`_batch_size_converts`, `export_all.py:266`) is computed live from whether the profile builds — README stresses batch conversion is *not* in the sidecar contract.
- `DEFAULT_BATCH_SIZE = 2` (`yolo_sidecar.py:27`).

## 5. How sidecars are written

`yolo_sidecar.py` — **one YAML sidecar per model family** (revised skellytracker sidecar spec), not per artifact:

- `write_yolo26_sidecar` (`yolo_sidecar.py:615`): rescans the family dir with `find_family_artifacts` (`:255`), rebuilds the full payload from *all* ONNX files present, and overwrites `<family_dir>/yolo26.yaml` (detectors) or `yolo26-body.yaml` (pose) — called after every variant (`export_all.py:375/392/465`) so resumed runs converge on a complete catalog. Serialized by `_dump_sidecar` (`:604`, `yaml.safe_dump`, explicit `---` start).
- Builders: `build_yolo26_sidecar` (`:487`) and `build_yolo26_pose_sidecar` (`:549`). Top-level fields: `schema_version: v2024.09.1019` (`:19`), `model_id` (`yolo26` / `yolo26-body`), `display_name`, `role` list, `input` contract (`_shared_input_contract:374` — name, per-precision `dtype` map, `layout: NCHW`, `normalization: unit_float`, letterbox resize `pad_value: 114`; quantized precisions get `normalization_by_precision: none`), `batching: {batch_axis: 0}`, `outputs` (`_output_contracts:436`, with per-precision dtypes and shapes), `decode` (`_detection_decode:467` — xyxy, `person_class_id: 0`, confidence defaults 0.7 det / 0.3 pose, `requires_nms`), `sizes` map (`_sizes_contract:397` — per-size input shape + `resize.target_size`, and `onnx.batch_artifacts` with **string** batch keys → `precision_artifacts.filename`; `output_shapes` added when a size ships >1 batch). Pose sidecar adds `pose` (`_pose_contract:515` — COCO17 `tracked_points`/`connections`, bottom-up, coordinate decode) and `overlay` (`_overlay_contract:531`). Family I/O consistency is enforced (`_inspect_family:315` — all artifacts must share input/output tensor names; batch dims must match filename, `_inspect_artifact:288`).
- Sidecars live **in the family directory next to the ONNX artifacts**; `filename` entries are relative to that dir. Note: no `.yaml` sidecars currently on disk under `exports/` (last run left only onnx + reports).
- **Reports** (`yolo_report.py`): per-variant `*.report.json` (`build_report_payload:232` — `artifact` block with model_id, precision, batch_size, filesize, `batch_size_converts_successfully`, `export_nms_settings`; `performance` block with PyTorch-vs-ONNX ap/ar/fps + validation details; `environment` block from `collect_environment:141` — GPU, package versions, date, project version) and a self-contained sortable-table `*.report.html` (`write_report_html:642`). Run-wide `report-overview-<timestamp>.json/html` at the exports root (`build_overview_payload:348`, `write_overview_html:709`) with separate Detector/Pose sortable tables and both PyTorch and ONNX rows (`overview_rows_from_report:300`).

## Extra context for the comparison

- **Architecture style:** flat single-purpose modules, argparse-driven, code-driven constants (no YAML/JSON config), sequential per-variant pipeline in `_process_variant` (export → sidecar → baseline → validate → report), atomic writes everywhere (`_atomic_write_text`, `yolo_report.py:366`), resume-by-report-existence.
- **`plans/`** contains one design doc, `plans/performance_benchmarking.md` — a frontmatter-marked plan ("Validation Runtime Enforcement", all todos `pending`) proposing a future precision→runtime matrix: fp32 ONNX on CPU EP, fp16 ONNX via `onnxruntime-ep-nv-tensorrt-rtx`, int8 ONNX via `onnxruntime-ep-openvino`, with PyTorch baseline pinned to FP32 CPU. **Not implemented** — current code validates everything on CPU.
- **README.md** describes the intended pipeline exactly as built (ONNX-only, Ultralytics export API, 640×640, NMS-free end-to-end head, family sidecars, COCO val2017 CPU validation), including the explicit note that batch conversion is exporter-side only.
- **Tests** (`tests/`, pytest): `test_export_all_cli.py` (CLI/pipeline, incl. retoposort and test-conversion flow), `test_yolo_sidecar.py` (sidecar contract + skellytracker validation + batch profile), `test_yolo26_det/pose_batch_convert.py` (converter integration, incl. real b2→b1/b4 vs native comparisons), `test_yolo_validation.py`, `test_yolo_report.py`, `test_yolo_coco_dataset.py`.
- `model_cache/` also holds stray Ultralytics int8 byproducts (`yolo26*_int8.onnx`) and the baseline cache JSONs; calibration_cache/ holds ~1 GB COCO val2017.