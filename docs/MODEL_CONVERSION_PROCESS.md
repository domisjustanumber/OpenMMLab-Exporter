# RTMDet/RTMW Model Conversion Process

This document describes the pipeline for converting PyTorch models (RTMDet for person detection, RTMW for pose estimation) into TensorRT inference engines at multiple precision levels for the FreeMoCap ecosystem.

---

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with NVIDIA Container Toolkit (`--gpus all` support)

### Build Image

```sh
docker build -t rtmdet-cloud mmdeploy-convert/
```

The 7-layer build bakes in COCO val2017, annotations, checkpoints, configs, comparison samples, and scripts — no external downloads at runtime.

### Command Cheat Sheet

| Task | Command |
|------|---------|
| Build INT8 calibration data | `docker run --gpus all rtmdet-cloud calib` |
| Build FP32 engines (all models) | `docker run --gpus all rtmdet-cloud convert --quant fp32` |
| Build INT8 engines (single model) | `docker run --gpus all rtmdet-cloud convert --model rtmdet_nano --quant int8` |
| Quick eval (200 samples) | `docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8` |
| Full eval (5000 images) | `docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8 --full` |
| End-to-end (calib → convert) | `docker run --gpus all rtmdet-cloud all --quant int8` |
| End-to-end + full eval | `docker run --gpus all rtmdet-cloud all --quant int8 --full-eval` |
| Reference ONNX evaluation | `docker run --gpus all rtmdet-cloud eval --reference-onnx` |
| Generate summary HTML | `docker run rtmdet-cloud summary --chart` |

### Common Workflows

**Development iteration** (fast, catches errors):
```sh
docker run --gpus all rtmdet-cloud calib --model rtmdet_nano --use-comparison-samples
docker run --gpus all rtmdet-cloud convert --model rtmdet_nano --quant int8
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8
```

**Production release** (best accuracy):
```sh
docker run --gpus all rtmdet-cloud calib --model rtmdet_nano
docker run --gpus all rtmdet-cloud convert --model rtmdet_nano --quant int8
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8 --full
# Or end-to-end:
docker run --gpus all rtmdet-cloud all --model rtmdet_nano --quant int8 --full-eval
```

> Legacy `.ps1` scripts (`convert.ps1`, `eval.ps1`, `generate_calib.ps1`) are superseded by the unified Python CLI (`run.py`). Use the Docker commands above.

---

## Architecture Overview

### Pipeline

```
PyTorch .pth  ──[Export to ONNX (FP32)]──>  ONNX .onnx  ──[TensorRT build]──>  .engine
  (FP32)             standard ops          (FP32, opset 11)    (fp32 / fp16 / int8)
                                              ↑                            │
                                              │     calib_data.h5          │
                       COCO images ──[calibration]──> (INT8 only)
                                                          │
                                                     [Evaluation]
                                                     quick: 200 comparison samples
                                                     full:  5000 COCO val2017 images
                                                     └── diff_metrics.py → report.json + .html
```

### CLI Design (`run.py`)

`run.py` is the single container entrypoint (`ENTRYPOINT ["python3", "/data/run.py"]`). It exposes 6 subcommands:

| Subcommand | Purpose | Internal Calls |
|-----------|---------|----------------|
| `select` | Generate 200 stratified comparison samples from COCO-WholeBody val2017 | `select_comparison_samples.py` |
| `calib` | Generate INT8 calibration data | `generate_calib.py` → `run_deploy.py --create-calib` |
| `convert` | Build ONNX + TensorRT engines at specified precision(s) | `run_deploy.py` → `mmdeploy/tools/deploy.py` |
| `eval` | Evaluate built engines vs PyTorch (quick + full + reference ONNX) | `run_eval.py` → `diff_metrics.py` → `report.json` + `.html`; also `reference_onnx_report.py` / `reference_onnx_ep_profile.py` |
| `all` | End-to-end: calib → convert [+ eval if `--full-eval`], optional reference ONNX | Composes calib + convert + eval |
| `summary` | Generate per-run sortable HTML summary + chart from existing reports | `summary.py` → `report_table.py`, `report_html.py` |

### Key Concepts

- **Shape configs** (`deploy_cfgs/*.py`) define task type and input dimensions only — no backend or precision.
- **Backend configs** (`tensorrt.py`, `tensorrt-fp16.py`, `tensorrt-int8.py`) from mmdeploy define precision flags.
- **`run_deploy.py`** loads both, merges them via `mmengine.Config` dict merge, and writes a temporary merged config before invoking `deploy.py`.
- All models use batch size **1** with fully static input shapes for maximum TensorRT optimization.
- **Comparison samples**: 200 stratified JPEGs from COCO-WholeBody val2017, selected deterministically (seed=42) and baked into the Docker image. Used by `eval` quick mode for fast per-image inference. The `select` subcommand is **only needed to regenerate** them with different parameters (seed, count); the baked-in samples are ready immediately.
- All assets (COCO dataset, checkpoints, configs, scripts) are baked into the Docker image across 7 layers — no external mounts or downloads at runtime.

---

## Workflow

### Select Comparison Samples (`select`)

**Optional** — 200 samples are already baked into the Docker image (seed=42). Only run `select` to regenerate with different parameters.

The 200 comparison samples are selected via stratified sampling from COCO-WholeBody val2017:

| Stratum | Buckets |
|---------|---------|
| Person count | 1, 2–5, 6+ |
| Person size (bbox area) | S (<1024 px²), M (1024–9216), L (>9216) |
| Occlusion ratio | low (<10%), med (10–30%), high (>30%) |

To regenerate, edit `SEED` or `N_IMAGES` in `select_comparison_samples.py` and run:

```sh
docker run rtmdet-cloud select --force
```

> The baked-in `annotations.json` and `person_bboxes.json` are in COCO-WholeBody format (133-keypoint pose). When used for calibration via `--use-comparison-samples`, the calibration dataloader overrides apply correctly for pose models (which require `bbox_file`) and person-only detection models, but **not for 80-class detection models** — see the Calibration caveat below.

### Generate Calibration Data (`calib`)

INT8 quantization requires calibration — running representative images through the model to record activation histograms so TensorRT can choose optimal per-tensor scale factors. **FP32 and FP16 do not require this step.**

```sh
# All models
docker run --gpus all rtmdet-cloud calib

# Single model
docker run --gpus all rtmdet-cloud calib --model rtmdet_nano

# Use comparison samples (faster, fewer images)
docker run --gpus all rtmdet-cloud calib --use-comparison-samples

# Re-generate
docker run --gpus all rtmdet-cloud calib --force
```

**What happens inside:**
1. `run.py calib` iterates requested models and calls `generate_calib.py`.
2. `generate_calib.py` detects pose models (checks for `bbox_file` in the model config) and generates an overridden model config if using comparison samples.
3. Calls `run_deploy.py --quant int8 --create-calib`.
4. `run_deploy.py` composes the INT8 deploy config (merging shape + backend), sets calibration to use `/tmp/calib_file.h5` (avoids Docker volume HDF5 lock issues), then copies it to `calib_data.h5` after `deploy.py` completes.
5. mmdeploy's `deploy.py` exports the model to ONNX, runs the val2017 dataloader, records activation histograms, and writes calibration data.
6. The resulting H5 is copied to `calib_cache/<output_name>/calib_data.h5` for reuse by `convert`.

**`--use-comparison-samples` caveat for 80-class models:**

The 200 comparison samples use COCO-WholeBody annotations (person-only). For 80-class detection models (rtmdet_tiny, s, l, x), the mmdet dataloader will only find images with person annotations and silently skip the rest, producing calibration data from a small biased subset. Pose models and person-only detection models (rtmdet_nano, rtmdet_m) are unaffected.

### Build TensorRT Engines (`convert`)

Builds TensorRT engines at the requested precision levels. The ONNX export is always FP32; quantization (FP16, INT8) happens during the TensorRT build phase.

```sh
# Single precision
docker run --gpus all rtmdet-cloud convert --quant fp32
docker run --gpus all rtmdet-cloud convert --quant int8

# Multiple precisions in one run
docker run --gpus all rtmdet-cloud convert --quant fp32 fp16 int8

# Specific model
docker run --gpus all rtmdet-cloud convert --model rtmdet_nano --quant int8

# Multiple batch sizes (separate engine per batch)
docker run --gpus all rtmdet-cloud convert --batch-size 1 4

# Dynamic batch range (min=1, opt=4, max=8)
docker run --gpus all rtmdet-cloud convert --batch-size "1,4,8"

# Rebuild (overwrite existing)
docker run --gpus all rtmdet-cloud convert --force
```

**What happens inside (per model × quant):**
1. Creates output directory `output/<model_name>_<quant>/`.
2. If INT8: copies cached `calib_data.h5` from `calib_cache/` (fails if missing).
3. `run_deploy.py` loads shape config + backend config, merges them, and writes a temporary deploy config.
4. mmdeploy's `deploy.py` performs:
   - **PyTorch → ONNX**: Exports `.pth` to FP32 ONNX (opset 11, static shapes).
   - **ONNX → TensorRT**: Builds the engine at the chosen precision.
   - **Generates metadata**: `deploy.json`, `pipeline.json`, `detail.json`.
5. Post-build: renames `end2end.engine` → `<folder_name>.engine`, saves `deploy_cfg_<quant>.py`, writes `build_info.txt`.

**Output files (per model × quant):**

| File | Description |
|------|-------------|
| `<name>.onnx` | ONNX model (FP32, opset 11) |
| `<name>.engine` | TensorRT engine |
| `deploy_cfg_<quant>.py` | Full merged deploy config used for this build |
| `build_info.txt` | Summary: quantization, device, batch size, config paths |
| `stages.json` | Pipeline stage timings: pytorch2onnx, calibration, to_backend, total |
| `deploy.json` / `pipeline.json` / `detail.json` | mmdeploy metadata artifacts |
| `calib_data.h5` | Calibration data (INT8 only) |
| `quick_pth.json` / `quick_engine.json` | Quick eval raw predictions |
| `perf_quick_pth.json` / `perf_quick_engine.json` | Performance metrics + VRAM + system info |
| `pth_results.pkl` / `engine_results.pkl` | Full eval COCO results (if `--full`) |
| `perf_full_pth.json` / `perf_full_engine.json` | Full eval perf metrics (if `--full`) |
| `report_quick.json` + `.html` / `report_full.json` + `.html` | Evaluation reports with pass/fail verdict (JSON + companion HTML) |
| `.error.json` | Error details if any step failed |

### Evaluate Engines (`eval`)

Evaluates accuracy of built TensorRT engines against original PyTorch checkpoints. Two modes:

| Mode | Images | Duration | Metrics |
|------|--------|----------|---------|
| Quick (default) | 200 comparison samples | Minutes | Per-keypoint pixel deviation (pose), bbox IoU (detection) |
| Full (`--full`) | 5000 COCO val2017 | Hours | COCO AP/AR, AP delta vs PyTorch |

```sh
# Quick mode (200 samples)
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8

# Full mode (5000 images)
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8 --full

# Multiple models and quants
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano rtmw-m --quant fp32 int8 --full

# Skip PyTorch eval (re-use cached quick_pth.json)
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8 --skip-pth

# Custom deviation thresholds
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8 --threshold 2.0 --ap-delta 0.05
```

**What happens inside:**
1. Runs PyTorch inference → `quick_pth.json` (or `pth_results.pkl` for full) + `perf_*.json`.
2. Runs TensorRT inference → `quick_engine.json` (or `engine_results.pkl` for full) + `perf_*.json`.
3. `diff_metrics.py` compares the two and writes `report_quick.json` + companion `report_quick.html` (or `report_full.json` + `report_full.html`) with pass/fail verdict.

### Reference ONNX Evaluation (`--reference-onnx`)

Compares self-built TensorRT engines against official ONNX models from the Cocktail14 table. Evaluates ONNX models via full standalone AP/AR on 5,000 val2017 images using `mmdeploy/tools/test.py` with ONNX Runtime backend. Results are standalone ONNX metrics — no PyTorch baseline comparison.

```sh
docker run --gpus all rtmdet-cloud eval --reference-onnx
```

| Model | ONNX File |
|-------|-----------|
| rtmdet_m | `rtmdet_m_640-8xb32_coco-person.onnx` |
| rtmdet_nano | `rtmdet_nano_320-8xb32_coco-person.onnx` |
| rtmw-m | `end2end.onnx` |
| rtmw-l-256 | `end2end.onnx` |
| rtmw-l | `end2end.onnx` |

The pipeline also profiles ONNX Runtime execution provider placement per model via `reference_onnx_ep_profile.py`, recording CPU/GPU node assignments to `onnxruntime_ep_profile.json`. Results written to `output/reference_onnx/<model>/report_onnx.json` + `.html`.

### End-to-End (`all`)

Combines calib + convert [+ eval] in a single invocation.

```sh
# calib + convert (no eval)
docker run --gpus all rtmdet-cloud all --model rtmdet_nano --quant int8

# calib + convert + eval (full mode)
docker run --gpus all rtmdet-cloud all --model rtmdet_nano --quant int8 --full-eval

# All models, all quants, full eval
docker run --gpus all rtmdet-cloud all --quant fp32 fp16 int8 --full-eval
```

`--full-eval` triggers full eval mode (both quick + 5000-image). Without it, eval is skipped entirely. Reference ONNX evaluation always runs first via `--reference-onnx`, independent of the main pipeline — results are written to `output/reference_onnx/` and included in the auto-generated summary.

### Per-Run Summary (`summary`)

Generates a sortable HTML summary from all existing `report_*.json` (and legacy `report_*.md`) files in the output directory. Includes best model recommendations per type (pose vs detection), total job run time, and an interactive Plotly scatter plot (FPS vs Score).

```sh
docker run rtmdet-cloud summary
docker run rtmdet-cloud summary --chart
```

The summary is also auto-generated after every `convert`, `eval`, or `all` run (including chart).

---

## Configuration Reference

### Cross-Cutting Flags

| Flag | Applies To | Effect |
|------|------------|--------|
| `--force` | select, calib, convert, eval, all | Delete existing output before re-running |
| `--continue-on-error` | calib, convert, eval, all | Log per-model failure, continue to next, print summary at end (default: on; use `--stop-on-error` to abort at first failure) |
| `--model <name> ...` | calib, convert, eval, all | Filter to specific model(s) from `models.json` |
| `--quant <type> ...` | convert, eval, all | Precision(s) to build/evaluate (default: fp32). Choices: fp32, fp16, int8 |
| `--batch-size <spec> ...` | convert, eval, all | Batch size(s): `N` (fixed) or `"min,opt,max"` (dynamic). Default: `1`. Calib always uses batch 1. |
| `--dev-output-dir <path>` | all subcommands (top-level) | Override output directory (mounts to `/data/output` in Docker) |
| `--use-comparison-samples` | calib, all | Use 200 comparison samples instead of full val2017 for calibration |
| `--full` | eval | Full COCO eval (5000 images) instead of quick mode (200 samples) |
| `--full-eval` | all | Run full eval after conversion (implies `--full`) |
| `--skip-pth` | eval | Skip PyTorch baseline inference (re-use cached results) |
| `--reference-onnx` | eval, all | Evaluate reference ONNX models via full standalone AP/AR + EP profile |
| `--threshold <px>` | eval | Per-keypoint pixel deviation threshold (default: 1.0) |
| `--ap-delta` | eval | Max allowed COCO AP drop (default: 0.02) |
| `--chart` | summary | Include interactive Plotly score-vs-FPS chart |

### Deploy Configuration

Deploy configs define only the task type and input shape. The backend and precision are injected at runtime by `run_deploy.py`.

#### Shape Configs

| Config | Task | Input Shape (H×W) | Output Names |
|--------|------|-------------------|-------------|
| `detection_tensorrt_static-320x320.py` | Object detection | 320×320 | `dets`, `labels` |
| `detection_tensorrt_static-640x640.py` | Object detection | 640×640 | `dets`, `labels` |
| `pose-detection_simcc_tensorrt_static-256x192.py` | Pose estimation (SimCC) | 256×192 | `simcc_x`, `simcc_y` |
| `pose-detection_simcc_tensorrt_static-384x288.py` | Pose estimation (SimCC) | 384×288 | `simcc_x`, `simcc_y` |

Inherit from mmdeploy's `base_static.py` (detection) or `pose-detection_static.py` (pose).

#### Backend Configs (from mmdeploy)

| Config | Precision | Flags |
|--------|----------|-------|
| `tensorrt.py` | FP32 | `fp16_mode=False` |
| `tensorrt-fp16.py` | FP16 | `fp16_mode=True` |
| `tensorrt-int8.py` | INT8 | `int8_mode=True, fp16_mode=True` |

#### Merged Config Properties

All merged configs share:
- **Backend**: `tensorrt`
- **Static shapes**: Batch size = 1, all dimensions fixed
- **Workspace**: 1 GB (`max_workspace_size = 1 << 30`)

Example merged config (FP32, detection, 640×640):
```python
backend_config = dict(
    type='tensorrt',
    common_config=dict(fp16_mode=False, max_workspace_size=1 << 30),
    model_inputs=[dict(input_shapes=dict(
        input=dict(min_shape=[1,3,640,640],
                   opt_shape=[1,3,640,640],
                   max_shape=[1,3,640,640])))])
onnx_config = dict(input_shape=(640, 640))
```

### Model Registry

#### Object Detection — RTMDet

| Model | Input | Shape Config | Checkpoint |
|-------|-------|-------------|------------|
| `rtmdet_nano` | 320×320 | `detection_tensorrt_static-320x320.py` | `rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth` |
| `rtmdet_tiny` | 640×640 | `detection_tensorrt_static-640x640.py` | `rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth` |
| `rtmdet_s` | 640×640 | `detection_tensorrt_static-640x640.py` | `rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth` |
| `rtmdet_m` | 640×640 | `detection_tensorrt_static-640x640.py` | `rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth` |
| `rtmdet_l` | 640×640 | `detection_tensorrt_static-640x640.py` | `rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth` |
| `rtmdet_x` | 640×640 | `detection_tensorrt_static-640x640.py` | `rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth` |

#### Pose Estimation — RTMW

| Model | Input | Shape Config | Checkpoint |
|-------|-------|-------------|------------|
| `rtmw-m` | 256×192 | `pose-detection_simcc_tensorrt_static-256x192.py` | `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth` |
| `rtmw-l-256` | 256×192 | `pose-detection_simcc_tensorrt_static-256x192.py` | `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth` |
| `rtmw-x-256` | 256×192 | `pose-detection_simcc_tensorrt_static-256x192.py` | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth` |
| `rtmw-l` | 384×288 | `pose-detection_simcc_tensorrt_static-384x288.py` | `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth` |
| `rtmw-x-384` | 384×288 | `pose-detection_simcc_tensorrt_static-384x288.py` | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth` |

`rtmdet_nano` and `rtmdet_m` use custom model configs (`*_coco-person.py`) that override the base config to set `num_classes=1` (person-only detection). `rtmw-x-256` and `rtmw-x-384` share the same `rtmw-x` base model config with different checkpoint files — the input shape is determined by the deploy config, not the model config.

---

## Technical Reference

### ONNX Export

| Parameter | Value | Description |
|-----------|-------|-------------|
| `opset_version` | **11** | ONNX operator set version |
| `export_params` | `true` | Trained weights embedded as constant nodes |
| `keep_initializers_as_inputs` | `false` | Weight constants folded into the graph |
| `optimize` | `true` | ONNX export optimization passes enabled |
| `input_names` | `["input"]` | Single input tensor |
| Dynamic axes | **None** | All dimensions fixed (static shapes) |
| Output (detection) | `["dets", "labels"]` | Bounding box detections and class labels |
| Output (pose) | `["simcc_x", "simcc_y"]` | SimCC X and Y coordinate heatmaps |

**The ONNX file is always FP32.** No quantization or precision reduction occurs at this stage. The exported model uses only standard ONNX operators — no TensorRT custom ops, plugins, or mmdeploy-specific extensions.

### INT8 Calibration

INT8 quantization requires calibration because integer precision lacks an exponent — values must be linearly mapped from the floating-point range into 256 discrete buckets. Without calibration, outliers get clipped or the central mass loses resolution.

The calibration process operates on the **FP32 ONNX model**:
1. Runs the val2017 dataloader through the exported FP32 ONNX model.
2. Records activation histograms at every tensor into `calib_data.h5`.
3. During the TensorRT engine build, TensorRT reads these histograms to compute optimal per-tensor scale factors that minimize information loss when quantizing FP32 activations down to INT8.

Cached `calib_data.h5` files enable deterministic, bit-for-bit reproducible INT8 engine builds without re-running the full calibration.

> **Accuracy note**: Calibration data from COCO val2017 may not perfectly match production runtime data. For optimal INT8 accuracy in a specific deployment environment, regenerate calibration using images representative of the actual workload.

### TensorRT Engine Build

During the ONNX → TensorRT engine build, TensorRT's builder parses the standard ONNX graph and maps each operator to its own optimized layer implementations:

- **Standard ONNX ops** (`Conv`, `BatchNorm`, `Relu`, etc.) are mapped to equivalent TensorRT layers.
- **Operator fusion** — TensorRT can fuse adjacent operations (e.g., `Conv` + `BatchNorm` + `Relu`) into a single layer.
- **Precision** is applied per the chosen backend (FP32, FP16, or INT8 with FP16 fallback).
- For INT8: **calibration scales** are applied to each tensor, guided by the histograms in `calib_data.h5`.

No mmdeploy or TensorRT custom plugins are required — the standard ONNX operator set at opset 11 is sufficient for TensorRT's parser.

### Evaluation Metrics

| Mode | Metric | Pass/Fail Threshold |
|------|--------|---------------------|
| Quick (pose) | Per-keypoint Euclidean pixel deviation | 1.0 pixel default (`--threshold`) |
| Quick (detection) | Bounding box IoU between pth vs engine | 1.0 pixel default (`--threshold`) |
| Full (pose + detection) | COCO AP/AR at IoU=0.5:0.95 | 0.02 AP delta default (`--ap-delta`) |
| Full (combined) | (AP + AR) / 2 | Included in report for side-by-side comparison |

### Build Stage Timing

`run_deploy.py` parses deploy.py pipeline output and writes `stages.json` with per-stage durations:

| Stage | Key | Description |
|-------|-----|-------------|
| pth → ONNX | `pytorch2onnx` | PyTorch model export |
| Calibration | `create_calib_input_data` | INT8 activation histogram collection (INT8 only) |
| ONNX → TRT | `to_backend` | TensorRT engine build |
| Total | `total_wall_sec` | Wall-clock time from deploy.py start to finish |

The `report.json` (and companion `.html`) includes a "Total time to produce" row combining build + validation times.

### Utility Scripts

| Script | Purpose |
|--------|---------|
| `download_files.py` | One-time download of checkpoints, COCO annotations, and reference ONNX models |
| `build_engine.py` | Standalone TensorRT engine builder from an existing deploy config (not used by main pipeline) |

### Dependencies

| Component | Version | Purpose |
|-----------|---------|---------|
| mmdeploy | 1.3.1 | Conversion toolkit |
| mmdet | ≥3.3.0 | Detection model definitions |
| mmpose | ≥1.3.0 | Pose model definitions |
| mmcv | 2.1.0 | Computer vision library |
| CUDA | 11.8 | GPU compute |
| TensorRT | (via mmdeploy) | Engine builder |
| ONNX Runtime | (via mmdeploy) | Reference ONNX evaluation |
| Docker | — | Containerized execution |
| h5py | — | HDF5 calibration data I/O (INT8 only) |
| Plotly | 2.27.0 (CDN) | Interactive summary charts |

---

## Best Practices

### Calibration Sources

The pipeline supports two calibration sources:

| Source | Duration | Use Case |
|--------|----------|----------|
| Full COCO val2017 (default) | Hours | Production — best accuracy |
| 200 comparison samples (`--use-comparison-samples`) | Minutes | Development iteration |

### Evaluation Modes

| Mode | Use When |
|------|----------|
| **Quick** (200 samples, default) | Development smoke test, CI checks, catching regressions. Fast and cheap. |
| **Full** (`--full`, 5000 images) | Final accuracy sign-off before deployment, comparing precision levels (FP32 vs INT8), publishing metrics. |

### Bias from Comparison Samples

The 200 comparison samples are **person-only** (stratified from COCO-WholeBody). Using them for calibration (`--use-comparison-samples`) means TensorRT's scale factors are computed from person-image activations only. For 80-class detection models, non-person class logits may be poorly quantized, degrading accuracy on those classes.

Additionally, if the same 200 images are used for **both** calibration and quick eval, the INT8 scales are overfitted to those exact inputs — quick eval pass/fail will look better than real-world performance.

The defaults are production-safe; only opt into `--use-comparison-samples` when iterating quickly.

### Recommended Workflow

| Phase | Development (fast iteration) | Production (best accuracy) |
|-------|-----------------------------|---------------------------|
| **Calibration** | `--use-comparison-samples` (minutes) | Default full val2017 (hours) |
| **Eval (smoke test)** | Quick mode (no `--full`, minutes) | Quick mode (no `--full`) |
| **Eval (final)** | — | `--full` (5000 images, hours) |

---

## Appendix: Directory Layout

```
mmdeploy-convert/
├── Dockerfile                     # 7-layer Docker image definition
├── run.py                         # Unified Python CLI (container entrypoint)
├── run_deploy.py                  # Deploy config composer + deploy.py runner
├── run_eval.py                    # Evaluation runner (5 modes including quick-onnx)
├── generate_calib.py              # Calibration wrapper
├── select_comparison_samples.py   # Stratified sampling
├── diff_metrics.py                # Compare pth vs engine → report.json + .html
├── summary.py                     # Per-run HTML summary + chart
├── reference_onnx_report.py       # Reference ONNX report builder
├── reference_onnx_ep_profile.py   # ONNX Runtime execution provider profiler
├── perf_report.py                 # Performance metrics helpers
├── report_table.py                # Report column/row definitions
├── report_html.py                 # HTML report rendering helpers
├── coco_metrics_table.py          # COCO AP/AR metric pairing
├── download_files.py              # Utility: download checkpoints/annotations
├── build_engine.py                # Standalone engine builder from existing deploy cfg
├── models.json                    # Model registry (11 entries)
│
├── pth/                           # 16 PyTorch checkpoints (~3.2 GB)
├── model_cfgs/                    # 9 MMDetection/MMPose model configs
├── deploy_cfgs/                   # 4 shape configs (no backend)
├── calib_cache/                   # Cached calib_data.h5 per model
├── data/
│   ├── coco/
│   │   ├── val2017/               # 5,000 COCO val JPEGs (~1 GB)
│   │   ├── annotations/           # COCO + WholeBody annotation JSONs
│   │   └── person_detection_results/
│   └── comparison_samples/        # 200 JPEGs + annotations.json + person_bboxes.json
├── reference_onnx/                # 5 reference ONNX models (for comparison)
└── output/                        # Generated engines, ONNX, metadata
    ├── <model>_<quant>_b<batch>/
    │   ├── <name>.engine / <name>.onnx
    │   ├── stages.json / build_info.txt
    │   ├── deploy.json / pipeline.json / detail.json
    │   ├── deploy_cfg_<quant>.py
    │   ├── calib_data.h5 (INT8 only)
    │   ├── quick_pth.json / quick_engine.json
    │   ├── perf_*.json
    │   ├── pth_results.pkl / engine_results.pkl
    │   ├── report_quick.json + report_quick.html / report_full.json + report_full.html
    │   └── .error.json
    ├── reference_onnx/<model>/
    │   ├── report_onnx.json + report_onnx.html
    │   └── onnxruntime_ep_profile.json
    └── summary_<timestamp>.html
```
