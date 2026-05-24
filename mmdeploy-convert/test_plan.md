# TensorRT Engine Export, Testing & Validation — Documentation

---

## Architecture

```
run.py {select,calib,convert,eval,all,summary}
  │
  ├── select          — Stratified 200-image comparison sample selection
  ├── calib           — INT8 calibration data generation
  ├── convert         — PyTorch → ONNX → TensorRT engine build
  ├── eval            — Quick (200-imgs) + Full (5000-imgs) validation
  │   ├── quick-pth     — PyTorch inference on comparison samples  
  │   ├── quick-engine  — TensorRT engine inference on comparison samples
  │   ├── quick-onnx    — ONNX Runtime inference on comparison samples (reference ONNX)
  │   ├── full-pth      — test.py on val2017 (COCO AP/AR)
  │   └── full-engine   — mmdeploy test.py on val2017 (COCO AP/AR)
  ├── all             — End-to-end: calib → convert → eval
  └── summary         — Generate sortable HTML summary from existing reports
```

All commands accept `--dev-output-dir` for output extraction and `--continue-on-error` for non-stop execution.

---

## Unified CLI (`run.py`)

### `run.py select`
Selects 200 stratified comparison images. Uses seed=42 for determinism.

```
run.py select [--force]
```
- Outputs `data/comparison_samples/`: 200 JPEGs + `annotations.json` + `person_bboxes.json` + `index.json`
- Also run via Docker entrypoint: `docker run ... select`

### `run.py calib`
Generates INT8 calibration data. Only needed for INT8 — skipped when `--quant` doesn't include `int8`.

```
run.py calib --quant int8 [--model <names>] [--use-comparison-samples] [--force]
```
- `--use-comparison-samples`: calibrate on 200 images instead of full val2017
- Writes `calib_data.h5` to `calib_cache/<model>_int8/`

### `run.py convert`
Converts PyTorch checkpoints to TensorRT engines.

```
run.py convert [--quant fp32|fp16|int8] [--model <names>] [--batch-size N ...] [--force]
```
- `--quant` defaults to `fp32`. Multiple values produce separate engines.
- `--batch-size` accepts multiple values: `1`, `"1,4,8"` (dynamic), `1 4 "1,4,8"` (3 engines)
- Each `<model>_<quant>_b<batch>` combination produces a unique output directory
- For INT8: copies cached calib from `calib_cache/<model>_int8/`

### `run.py eval`
Validates engines against PyTorch baselines.

```
run.py eval [--model <names>] [--quant fp32|fp16|int8] [--batch-size N ...]
            [--full] [--skip-pth] [--reference-onnx]
            [--threshold 1.0] [--ap-delta 0.02] [--force]
```
- Quick mode always runs on 200 comparison images
- Full mode (`--full`) runs on 5,000 val2017 images (requires `data/coco/val2017/`)
- `--reference-onnx`: evaluates reference ONNX models with full AP/AR via `test.py`
- `--skip-pth`: skip PyTorch baseline (reuse existing)
- Fails if comparison samples or val2017 images are missing
- Produces `report_quick.md`, `report_full.md`, `report_onnx.md`, and summary files

### `run.py all`
End-to-end pipeline.

```
run.py all [--quant fp32 int8] [--batch-size 1] [--use-comparison-samples] [--full-eval]
```
- Runs calib (if int8 in quant), convert, eval (if `--full-eval`)

### `run.py summary`
Generate per-run summary HTML.

```
run.py summary [--chart]
```
- Reads all `report_*.md` files from output directory
- Produces `output/summary.html` with sortable tables
- `--chart`: includes interactive Chart.js score-vs-FPS scatter plot

---

## Batch Size Support

`--batch-size` accepts any number of values:

| Input | Result |
|-------|--------|
| `--batch-size 1` | Fixed batch=1 engine |
| `--batch-size 1 4` | Two engines: batch=1 and batch=4 |
| `--batch-size "1,4,8"` | One dynamic-range engine (min=1, opt=4, max=8) |
| `--batch-size 1 "1,4,8"` | Two engines: fixed b1 + dynamic b1-4-8 |

Output naming: `output/<model>_<quant>_b<slug>/`
- Slug format: `b1` (fixed), `b1-4-8` (dynamic)

---

## Reference ONNX Evaluation

Compares self-built TensorRT engines against official ONNX models from the Cocktail14 table:

```
run.py eval --reference-onnx
```

Maps 5 models from `reference_onnx/`:
| Model | ONNX File | Type |
|-------|-----------|------|
| rtmdet_m | `rtmdet_m_640-8xb32_coco-person.onnx` | Detection |
| rtmdet_nano | `rtmdet_nano_320-8xb32_coco-person.onnx` | Detection |
| rtmw-m | `end2end.onnx` | Pose |
| rtmw-l-256 | `end2end.onnx` | Pose |
| rtmw-l | `end2end.onnx` | Pose |

Evaluation runs as standalone full AP/AR on 5,000 val2017 images using `mmdeploy/tools/test.py` with ONNX Runtime backend. Results written to `output/reference_onnx/<model>/report_onnx.md`. No PyTorch baseline comparison — pure ONNX metrics.

---

## Performance Metrics

Every eval mode writes `perf_<mode>.json`:

```json
{
    "system": {
        "cpu_model": "x86_64",
        "gpu_model": "NVIDIA GeForce RTX 3070",
        "gpu_driver": "595.79",
        "cuda_version": "11.8",
        "tensorrt_version": "8.6.1"
    },
    "eval": {
        "mode": "quick-engine",
        "num_images": 200,
        "total_time_sec": 2.72,
        "images_per_sec": 73.6,
        "batch_size": 1,
        "precision": "int8",
        "results_exist": true,
        "vram_mb": 420
    }
}
```

- `vram_mb`: peak GPU memory during inference (via `torch.cuda.max_memory_allocated()`)
- Quick modes collect VRAM directly; full modes report 0 (subprocess-owned GPU)

---

## Build Stage Timings

`run_deploy.py` parses deploy.py pipeline output and writes `stages.json`:

```json
{
    "pytorch2onnx": 5.2,
    "create_calib_input_data": 0.04,
    "to_backend": 120.5,
    "total_wall_sec": 126.8
}
```

`report.md` includes a "Build Stages" section with pth→ONNX, Calibration, ONNX→TRT, and Total wall clock times. A "Total time to produce" row combines build + validation times.

---

## Per-Run Summary (`summary.html`)

Generated automatically after any `convert` or `eval` run, or via `run.py summary`:

- **Sortable tables** by score (descending) and FPS (descending)
- **Best model recommendations** per type (pose vs detection) based on combined score+FPS
- **Total job run time** displayed at top
- **Interactive Chart.js scatter plot** (with `--chart`): FPS vs Score per model
- Clickable plot points open per-model report
- Clickable model names link to per-model `report_*.md` files

---

## Per-Model Report (`report.md` / `report_quick.md` / `report_full.md`)

| Section | Quick Mode | Full Mode |
|---------|-----------|-----------|
| Performance | FPS, total time, speedup, VRAM (pth vs engine) | Same |
| Build Stages | pth→ONNX, Calib, ONNX→TRT, Total wall, Total to produce | Same |
| Accuracy | Per-keypoint deviation (pose) or Detection IoU (det) | COCO AP/AR metrics |
| Combined Score | — | (AP+AR)/2 combined metric |
| System | CPU, GPU, Driver, CUDA, TensorRT versions | Same |
| Verdict | PASS/FAIL with threshold detail | Same |

---

## Efficiency

| Scenario | Quick pth | Quick engine | Full pth | Full engine |
|----------|-----------|--------------|----------|-------------|
| First run | 2 min | 2 min | 30 min | 40 min |
| Re-run (no changes) | Skip (cached) | Skip (cached) | Skip (cached) | Skip (cached) |
| Engine rebuilt | Skip | Run | Skip | Run |
| `--force` | Run | Run | Run | Run |

Cache invalidation: results are skipped when the output file is newer than the source file (pth checkpoint, engine file, or ONNX file).

---

## Calibration on Comparison Samples

```
run.py calib --use-comparison-samples
```

Uses the same 200 comparison images for calibration and quick eval:
- `generate_calib.py` writes a temp model config overriding `val_dataloader` with `data_root=''` and paths to `data/comparison_samples/`
- For pose models: includes `bbox_file` pointing to `data/comparison_samples/person_bboxes.json` (pre-filtered subset of `COCO_val2017_detections_AP_H_56_person.json`)
- HDF5 file locking on Windows Docker mounts is mitigated by writing calib to `/tmp/` inside container, then copying to output

---

## Quant Suffix Convention

All output and cache paths include the quantization level:

| Path | Format |
|------|--------|
| Calib output | `output/<model>_int8/` |
| Calib cache | `calib_cache/<model>_int8/` |
| Convert output | `output/<model>_<quant>_b<batch>/` |
| Eval results | `output/<model>_<quant>_b<batch>/` |

Multiple quants never collide — each writes to its own directory.

---

## Cocktail14 Baseline Reference

| Model | Whole AP | Whole AR |
|-------|----------|----------|
| RTMW-m 256×192 | 0.582 | 0.673 |
| RTMW-l 256×192 | 0.660 | 0.746 |
| RTMW-x 256×192 | 0.672 | 0.752 |
| RTMW-l 384×288 | 0.701 | 0.780 |
| RTMW-x 384×288 | 0.702 | 0.781 |

| Model | Person AP |
|-------|-----------|
| RTMDet-nano 320 | 0.403 |
| RTMDet-m 640 | 0.625 |

---

## Repository File Layout

```
mmdeploy-convert/
├── run.py                          ← Unified CLI (replaces .ps1 scriptsz)
├── run_deploy.py                   ← PyTorch → ONNX → TRT conversion + stage timing
├── run_eval.py                     ← 5 eval modes: quick-pth/engine/onnx, full-pth/engine
├── diff_metrics.py                 ← Comparison + report.md generation
├── generate_calib.py               ← INT8 calibration orchestration
├── generate_calib.ps1              ← PowerShell wrapper for generate_calib.py
├── select_comparison_samples.py    ← Stratified 200-image selection (seed=42)
├── select_comparison_samples.ps1  ← PowerShell wrapper
├── summary.py                      ← Per-run HTML summary + chart
├── models.json                     ← Single source of truth for 11 models
├── Dockerfile                      ← Container with mmdeploy + mmdet + mmpose + data
├── test_plan.md                    ← This file
├── model_cfgs/                     ← 9 model configs (6 det + 3 pose)
├── deploy_cfgs/                    ← 4 shape configs
├── pth/                            ← 16 checkpoints (~3.2 GB)
├── reference_onnx/                 ← 5 reference ONNX models
├── calib_cache/                    ← INT8 calibration data (per-model)
├── data/
│   ├── comparison_samples/         ← 200 JPEGs + annotations + bboxes + index
│   └── coco/                       ← val2017 images + annotations + bbox file
└── output/
    ├── <model>_<quant>_b<batch>/
    │   ├── <basename>.engine
    │   ├── <basename>.onnx
    │   ├── deploy_cfg_<quant>.py
    │   ├── build_info.txt
    │   ├── calib_data.h5           ← int8 only
    │   ├── stages.json             ← build pipeline timings
    │   ├── quick_pth.json / perf_quick_pth.json
    │   ├── quick_engine.json / perf_quick_engine.json
    │   ├── pth_results.pkl / perf_full_pth.json       ← if --full
    │   ├── engine_results.pkl / perf_full_engine.json  ← if --full
    │   ├── report_quick.md / report_full.md
    │   └── .error.json             ← if step failed
    ├── reference_onnx/
    │   └── <model>/report_onnx.md
    └── summary.html
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| `run.py` as unified CLI | Single entry point, no orchestration duplication between .ps1/.py |
| Quick mode always, full opt-in | Quick provides fast feedback (2 min/model). Full for official metrics |
| Comparison samples shared for calib + testing | Same 200 images used for both INT8 calibration and quick eval — ensures consistency and speed |
| `models.json` as single source of truth | Adding/removing models requires updating one file |
| Calib cache path includes `_int8` | Explicit quantization suffix on all output paths |
| `/tmp` workaround for HDF5 | Docker Desktop on Windows doesn't support fcntl on NTFS mounts |
| `_base_` overrides for calibration configs | mmengine Config.dump() yapf formatting unreliable; manual Python overrides more robust |
| Persistent engine loading for quick modes | `build_task_processor` + `model.test_step()` avoids per-image engine reload overhead |
| Batch size slug `b<spec>` in output paths | Multiple batch sizes per model require unique directories |
| `--dev-output-dir` for output extraction | Override output directory to any host path |
| `--continue-on-error` for all commands | Run through all models even if some fail |