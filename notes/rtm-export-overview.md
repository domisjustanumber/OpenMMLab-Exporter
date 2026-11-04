> **Historical (pre-schema-3).** This note describes the code before the schema-3 migration
> (the `exporter/` package, `python -m exporter.export_all`, `eval_cache/`). Those modules are
> removed. Commit `38ed76f` holds them. For the current layout read `Readme.md` and `AGENTS.md`.
> The text below is not updated.

# Repository Architecture: `OpenMMLab-Exporter` (branch `onnx-only`)

This repo is **ONNX-only**: a single host-side Python package, `exporter/`, that produces ONNX
at fp32/fp16 with fixed batch sizes, plus COCO val2017 validation reports and skellytracker
YAML sidecars. It is feature-matched to the author's Ultralytics-Exporter project.

It exports the **person-only RTMDet detectors** (nano 320, medium 640) and the **RTMW
wholebody** pose models. The decisions behind the current design, and the measurements that
justify them, are in [`decisions/`](../decisions/README.md); this file is the code map.

> The former **legacy TensorRT pipeline** has been **removed**: the old `mmdeploy-convert/`
> scripts, root `*.ps1` drivers, TensorRT deploy configs, calibration/eval/summary tooling and
> generated `output/` engines. The inputs still under `mmdeploy-convert/` (`pth/`,
> `model_cfgs/`, the `*_onnxruntime_dynamic-*.py` deploy configs, `Dockerfile.exporter`) are
> shared assets used by the ONNX pipeline. Per-file provenance is in
> `mmdeploy-convert/CONFIG_SOURCES.md`, guarded by `tests/test_config_sources.py`.

---

## 1. How exports happen

**Entry point:** `python -m exporter.export_all` (`main()`). CLI flags: `--detectors/--pose`,
`--sizes`, `--batch/--batches`, `--fp32/--fp16`, `--coco-cache`, `--exports-root`,
`--build-root`, `--skip-validation`, `--no-build`, `--rebuild-image`, `--force`,
`--use-image-weights`, `--dry-run`. The matrix is identities × batches × precisions
(`build_matrix`).

**Model registry:** `exporter/models.py`, a frozen-dataclass `RtmModelIdentity` with 2 RTMDet
person + 5 RTMW entries (`RTMDET_PERSON_MODELS`, `RTMW_MODELS`). Each identity carries:
- its weights filename (`pth/`) and any `backbone_weights` pulled in via `init_cfg`;
- its **upstream** model config (`model_cfgs/`, used for both the export and the PyTorch
  baseline; [0007](../decisions/entries/0007-upstream-configs-only.md));
- its deploy/shape config (`deploy_cfgs/`);
- its input H/W (true H×W; OpenMMLab configs write (w, h);
  [0003](../decisions/entries/0003-rtmw-height-width.md));
- its class count and `published_ap` ([0002](../decisions/entries/0002-published-ap-gate.md)).

Family-level contracts:
- `FAMILY_CHANNEL_ORDER` ([0004](../decisions/entries/0004-channel-order-per-family.md));
- `FAMILY_NMS`, the upstream `test_cfg` NMS that the sidecar declares
  ([0009](../decisions/entries/0009-detector-output-layout-and-decode.md)).

Constants: `PRECISIONS = ("fp32", "fp16")`, `DEFAULT_PRECISION = "fp16"`,
`DEFAULT_BATCH_SIZE = 2`, `DATASET_NAME = "coco_val2017"`.

**Control flow per variant** (`export_all.main`):
1. Skip if both `*.report.json` and `*.report.html` exist and parse
   (`report.reports_complete`): resume-by-report.
2. `export_onnx.export_fp32_onnx()`: get the dynamic fp32 graph (cached), then `specialize_batch`.
3. `quantize.export_fp16` from the fp32 artifact (host-side).
4. Unless `--skip-validation`:
   - PyTorch baseline (container, cached);
   - **rewrite the family sidecar**;
   - host-side ONNX eval on the GPU from that sidecar;
   - CPU FPS benchmark.
5. `report.build_report_payload` + `write_report_files` beside the artifact; sidecar rewritten.

**Docker / worker layer:**
- `exporter/docker_runner.py` builds image `openmmlab-exporter` from
  `mmdeploy-convert/Dockerfile.exporter`: the base `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy`
  pinned by digest, plus `mmdet==3.3.0`, `mmpose==1.3.2`, `mmpretrain==1.2.0`; no ENTRYPOINT.
  `run_worker()` runs `docker run --rm --entrypoint python3 -v <repo>:/repo
  -v <coco>:/repo/coco_cache:ro --gpus all openmmlab-exporter exporter/worker/<script> ...`.
  Workers can only write inside the repo (`/repo`).
- **Weights are baked into the image** (`/data/pth`), because upstream checkpoints may not stay
  downloadable. The image, not the checkout, is the weights root: workers get
  `/data/pth/<name>` (`container_weights_path`), and `mmdeploy-convert/pth/` is only a build input.
  `ensure_image()` compares the two by name and sha256, and also checks the image's
  **Dockerfile stamp** ([0006](../decisions/entries/0006-docker-image-dockerfile-stamp.md)). It
  auto-rebuilds when that cannot lose a baked weight, and refuses otherwise unless `--force`
  is given.
- `exporter/worker/` scripts run **inside** the container:
  - `export_fp32.py` merges mmdeploy's `backends/onnxruntime.py` with the repo shape config via
    mmengine, passes mmdeploy `input_shape` as (w, h), runs `mmdeploy/tools/deploy.py`, copies
    out the `*.onnx` and mmdeploy's `pipeline.json`, and writes `env.json` via `collect_env.py`.
  - `eval_pth.py` + `_eval_common.py`: the **PyTorch** baseline only (§3).
- **Host-side graph surgery** (`exporter/nms_cut.py`): for detectors, the worker writes
  mmdeploy's raw graph to `<stem>.mmdeploy.onnx`, and the host cuts its NMS tail off, leaving
  `boxes [N, A, 4]` + `scores [N, A]` (or `class_logits [N, A, C]` for a multi-class graph). It
  then deletes the raw graph ([0008](../decisions/entries/0008-cut-nms-tail.md)).

**Output layout.** Files are split by lifetime, so cleaning the scratch area (`rm -rf build/`)
and publishing (`exports/`) are different commands. The roots are `models.BUILD_ROOT`
(`--build-root`) and `models.EXPORTS_ROOT` (`--exports-root`):
```
build/                                                              # disposable
├── dynamic/<model_id>_<weights-sha>_<cfg-sha>_<deploy-sha>_<image-id>[_nmscut1]_fp32_dynamic.{onnx,pipeline.json,env.json}
└── metrics/<model_id>_{pth,<precision>}_b<N>_metrics.json

exports/                                                            # publishable
├── report-overview-<UTCstamp>.{json,html}                          # run-level aggregate
└── detectors/
    ├── object_detectors/rtmdet-person/ → rtmdet-person.yaml + rtmdet-person-<size>_b<N>_<prec>.onnx(...)
    └── keypoint_detectors/rtmw/wholebody/ → rtmw-wholebody.yaml + rtmw-wholebody-<size>_b<N>_<prec>.onnx(...)
```
- The per-artifact `pipeline.json`/`env.json` stay in `exports/` because they describe the
  artifact. Only the *dynamic-graph* copies are intermediates.
- Cached PyTorch baselines live in `models.EVAL_CACHE` (`eval_cache/`). The sibling Ultralytics
  project's `model_cache/` holds actual `.pt` weights instead.

**Naming:** `artifact_filename()` = `f"{model_id}_b{batch_size}_{precision}.onnx"`. Sibling
files come from `report_json_path`/`report_html_path`/`pipeline_json_path`/`env_json_path`, and
family folders from `_FAMILY_BRANCHES`.

---

## 2. How precision conversion happens

All host-side, from the fp32 ONNX:

- **fp32:** exported by mmdeploy in the container at opset 11, with a dynamic batch
  (`deploy_cfgs/detection_onnxruntime_dynamic-*.py` and the pose equivalents set
  `dynamic_axes={0: 'batch_size'}`). Detectors are then NMS-cut on the host.
- **fp16** (`exporter/quantize.export_fp16`):
  - converts with `onnxconverter_common.float16.convert_float_to_float16(model,
    keep_io_types=True)`, so model I/O stays fp32 (Ultralytics `quantize=16` behaviour);
  - retargets pre-existing `Cast` nodes, then topologically sorts the graph;
  - validates with `onnx.checker` (`full_check`) and writes atomically;
  - parity is in [0013](../decisions/entries/0013-fp16-and-batch-parity.md).

Precision selection is CLI-driven (default fp16). The COCO val2017 dataset is the shared
`../_datasets/coco_data/coco_val2017` root, outside both checkouts; override it with
`OPENMMLAB_EXPORTER_COCO_CACHE` or `--coco-cache`. Nothing is downloaded. **The pipeline emits
no TensorRT anywhere.** `docs/quant-comparison.md` is a generic precision explainer, not
pipeline code.

---

## 3. How validation happens

The split ([0010](../decisions/entries/0010-validation-split.md)): the **PyTorch source model** is evaluated
in the container, and **every ONNX artifact** is evaluated host-side on the GPU. Both use the
full 5,000 images with fixed batches and `drop_last`.

- **PyTorch baseline:** `validation.get_or_create_source_baseline` runs worker `eval_pth.py`
  (mmdet/mmpose `tools/test.py` on a derived config that `_eval_common.write_derived_cfg`
  repoints at the COCO cache). `_eval_common.evaluate_pkl` scores the predictions with
  pycocotools:
  - category ids come from the sorted COCO ids ([0001](../decisions/entries/0001-coco-scorer-category-mapping.md));
  - person-only models report standard person-category AP/AR;
  - pose maps Halpe-133 to COCO-17.

  The result is cached per (weights fingerprint, batch, `BASELINE_SCORER_VERSION`) in
  `eval_cache/`, and `check_published_ap` fails the run if it is more than 0.01 from the model
  zoo ([0002](../decisions/entries/0002-published-ap-gate.md)).
- **ONNX eval:** `validation.validate_onnx_artifact` → `exporter/onnx_eval.evaluate_detector`.
  It reads the **family sidecar** and applies its letterbox and normalization, runs onnxruntime
  on the CUDA provider (GPU only, no CPU fallback), and decodes with `SidecarDecoder`
  (`selection: nms`: score threshold, class-wise torchvision NMS on CUDA, top-k, unproject,
  clamp). It then scores with COCOeval. The comparison with PyTorch is whole-run AP
  ([0011](../decisions/entries/0011-ap-only-comparison.md)). Pose has no host-side ONNX eval yet: it
  reports `ap: None`.
- **Throughput:** `exporter/benchmark.benchmark_onnx` runs CPU onnxruntime over a 200-image
  deterministic subset (or seeded synthetic images), with 10 warm-up batches and drop-last stats.
  FPS is end to end, `1000 / (preprocess + inference + postprocess)` per image, where
  postprocess is the sidecar's NMS decode with onnxruntime's `NonMaxSuppression`
  (`exporter/nms_decode.py`) at the runtime default threshold. That makes it comparable with
  NMS-free YOLO26 figures ([0018](../decisions/entries/0018-end-to-end-fps-with-onnx-nms.md)).

**Reporting:** `exporter/report.py`:
- `build_report_payload` produces the per-variant JSON:
  - `artifact`: paths, file size, sha256;
  - `performance`: PyTorch and converted AP/AR/FPS and batching detail;
  - `environment`: host and container merged.
- `write_report_files` emits `<name>.onnx.report.{json,html}` beside the artifact.
- `write_overview` emits `exports/report-overview-<UTCstamp>.{json,html}`, with two rows per
  variant.

---

## 4. How batch sizes are handled

Batch conversion is explicitly out of scope: the sidecar's `batching` is just
`{"batch_axis": 0}`. Instead, the graph is **exported dynamic once and pinned per batch**:

1. The container exports a **dynamic-batch** graph. For detectors, the host cuts it, keeping the
   dynamic batch dimension. The result is cached under `build/dynamic/`, keyed by the weights,
   both mmdeploy configs, the image ID and, for detectors, `DETECTOR_GRAPH_VERSION`.
2. Host-side `specialize_batch` pins dim 0 of every graph input and output. Batch-N graphs are
   bit-identical to batch 1 on CPU ([0012](../decisions/entries/0012-tf32-left-on.md)).
3. The batch is encoded in the file name `<model_id>_b<N>_<precision>.onnx`, the report fields,
   and the sidecar `sizes.<size>.onnx.batch_artifacts["<N>"]`.

---

## 5. How sidecars are written

There is one **family-level YAML sidecar** per model family (`exporter/sidecar.py`), following
the skellytracker spec's proposed `vNEXT` revision
([0009](../decisions/entries/0009-detector-output-layout-and-decode.md)). `build_sidecar` scans the family
folder (`models.find_family_artifacts`), inspects each graph, and assembles:

- `schema_version: vNEXT`, `model_id`, `display_name`, `role`;
- `input`:
  - dtype per precision, layout NCHW, `color_format` (from the family), and a named
    `normalization`;
  - `resize`: detectors use mmdet's letterbox (`sidecar.DETECTOR_RESIZE`: `top_left`,
    `half_up`, pad 114, linear), not mmdeploy's `pipeline.json` stretch; the pose family uses
    `affine_person_crop`;
  - an artifact whose preprocessing contradicts its family's channel order is rejected;
- `batching: {batch_axis: 0}`;
- `outputs`:
  - detectors: `boxes` (`semantic: boxes`) + `scores` (`semantic: scores`), with the row
    dimension `-1` because it varies by size;
  - pose: `simcc_x`/`simcc_y`;
- `decode` (detectors): `selection: nms`, `boxes_output`, `scores_output`, `is_person_only`,
  `confidence_threshold_default: 0.7`, `clamp_boxes`, and `nms` from `models.FAMILY_NMS`.
  Pose decode lives under `pose.decode` (`{method: simcc}`);
- pose extras: `pose` (top-down, COCO-WholeBody, 133 `tracked_points`, a named `wholebody`
  skeleton) and `overlay`;
- `sizes`: per-size `input.shape` + `resize.target_size`, and `onnx.batch_artifacts` with
  `output_shapes` when a size ships more than one batch.

`write_sidecar` writes the YAML atomically to `models.sidecar_path`: `rtmdet-person.yaml` and
`rtmw-wholebody.yaml`. It runs after every variant (and before each ONNX eval) via
`_safe_rewrite_sidecar`, so an interrupted run converges on the complete on-disk catalog. Sidecars
do **not** carry mAP; metrics live only in the report JSONs.

---

## Overall architecture & docs

**Style:**
- Hybrid config-and-code. The model registry is code, build configs are the upstream
  mmdet/mmpose configs plus small mmdeploy shape configs, and paths and defaults are constants
  in `models.py`.
- The host-side orchestrator needs Python ≥ 3.14 via uv, on Windows or Linux x86_64. Its
  dependencies are onnx, onnxconverter-common, onnxruntime-gpu, CUDA torch/torchvision,
  OpenCV, pycocotools and pyyaml ([0014](../decisions/entries/0014-dependencies-onnxruntime-gpu-torch.md)).
- mmdeploy/mmdet/mmpose work is delegated to short-lived single-purpose Docker workers.
- Resume via report presence. Workers that fail abort the run. All writes are atomic.

**Docs:**
- `Readme.md`: flags, output layout, precision mechanics, validation report contents, the
  sidecar contract.
- `CLAUDE.md`: an agent entry point that defers to the decision log.
- `notes/decisions/`: the decision log and the scripts behind its evidence.
- `docs/quant-comparison.md`: a precision explainer.
- `docs/RTMDet_readme.md`, `docs/RTMPose_readme.md`: trimmed upstream model-zoo readmes.
- `docs/Skellycam ONNX_MODEL_SOURCES.md`: the ONNX URLs skellytracker downloads.

**Tests** (`tests/`, pytest):
- `test_export_cli.py`, `test_export_onnx.py`, `test_nms_cut.py`, `test_quantize.py`,
  `test_sidecar.py`, `test_validation.py`, `test_onnx_eval.py`, `test_report.py`,
  `test_benchmark.py`, `test_docker_runner.py`, `test_models.py`, `test_preprocess.py`,
  `test_config_sources.py`, `test_download_files.py`.
- `tests/_graphs.py` holds a synthetic mmdeploy-style detector graph.
- The GPU decoder tests skip without CUDA.
