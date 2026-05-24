# TensorRT Engine Testing & Validation Plan

---

## Architecture (final)

```
convert.ps1 -Quant <q> [-Eval] [-FullEval]
  │
  └── if -Eval or -FullEval:
      └── eval.ps1 [-Full] [-SkipPth] [-Force] -Models <names> -Quant <q>
            │
            ├── PHASE 0 — Collect & validate ALL required files. Print every
            │   missing file, exit 1 before any inference if any missing.
            │
            ├── PHASE 1 — Quick mode (always). Per-image inference on 200
            │   comparison images. Per-keypoint pixel deviation comparison.
            │   Failures tracked per model, reported at end.
            │
            └── PHASE 2 — Full mode (only if -Full). test.py on 5,000 val2017
                images. COCO AP/AR delta comparison. Failures tracked per
                model, reported at end.
```

Both eval modes track failures per model×quant but continue through all
models before reporting. Exit code 1 if any model exceeds thresholds.

---

## Performance Metrics

`run_eval.py` writes `perf_full_pth.json` / `perf_full_engine.json` alongside
evaluation results. Format:

```json
{
    "system": {
        "cpu_model": "Intel(R) Core(TM) i7-11700 @ 2.50GHz",
        "gpu_model": "NVIDIA GeForce RTX 3060",
        "gpu_driver": "536.40",
        "cuda_version": "11.8",
        "tensorrt_version": "8.6.1"
    },
    "eval": {
        "mode": "full-engine",
        "num_images": 5000,
        "total_time_sec": 52.3,
        "images_per_sec": 95.6,
        "batch_size": 1,
        "precision": "int8",
        "results_exist": true
    }
}
```

System info is collected once per `run_eval.py` invocation via `nvidia-smi`,
`platform.processor()`, `torch.version.cuda`, and `tensorrt.__version__`.
Falls back to `"unknown"` for any field that can't be collected.

### `report.md` — single summary file per engine

`diff_metrics.py` consumes results + perf files and writes `report.md` to the
engine's output directory. One report per model×quant:

```
output/<model>_<quant>/report.md
```

Report sections:
1. **Performance** — images/sec comparison with speedup factor
2. **Accuracy** — per-keypoint deviation table (quick mode) or COCO metric table (full mode)
3. **System** — CPU, GPU, driver, CUDA, TensorRT versions
4. **Verdict** — PASS/FAIL with specific thresholds and summary stats

Report is overwritten each run — always reflects the latest comparison.

---

## Current code: what exists vs what's needed

### What exists and works

| File | Status | Notes |
|------|--------|-------|
| `run_deploy.py` | ✓ Working | Converts pth→ONNX→TRT. Handles int8/fp16/fp32. Outputs `<basename>.engine`. Doesn't write deploy.json (writes build_info.txt instead). |
| `convert.ps1` | ✓ Working | Iterates 11 models × quants. Copies cached calib for int8. Calls run_deploy.py. Has `-Eval` flag for quick eval. |
| `generate_calib.ps1` | ✓ Working | Generates INT8 calibration via `run_deploy.py --create-calib`. |
| `generate_calib.py` | ✓ Working | Calls `run_deploy.py --create-calib` then copies calib to cache. |
| `select_comparison_samples.py` | ✓ Working | Uses `seed=42` to select 200 representative images. Ran successfully. |
| `data/comparison_samples/` | ✓ Created | 200 JPEGs + index.json + annotations.json |

### What's broken or needs building

| File | Issue |
|------|-------|
| `run_eval.py` | **(a)** Mode renamed from `pth`/`engine` → `full-pth`/`full-engine`. **(b)** Now writes `perf_full_pth.json` / `perf_full_engine.json` with system info + images/sec. **(c)** No quick modes yet. |
| `diff_metrics.py` | **(a)** Now uses `--mode full` explicitly. **(b)** Takes `--perf-pth`/`--perf-engine` for performance data. **(c)** Writes `report.md` with performance + accuracy + system + verdict sections. **(d)** No quick mode yet. |
| `eval.ps1` | **(a) Fixed:** engine path now uses `<out>_<q>.engine`. **(b)** Failure accumulation: collects all errors in `$errors` array, prints at end. **(c)** Passes perf JSON paths + report-dir to `diff_metrics.py`.**(d)** No `-Full` switch or Phase 0–1–2 yet. |
| `convert.ps1` | **(a)** `-Eval` flag calls eval.ps1 but no `-FullEval` flag. **(b)** Model names are passed as comma-joined string (line 83) — PowerShell may not split into `[string[]]` correctly on the receiving end. **(c)** Only passes `-Models` and `-Quant` but not `-Force`. |
| `test_plan.md` | **(a)** References stale deploy.json task type fix (was removed from run_deploy.py). **(b)** References `end2end.engine` everywhere. **(c)** Shows `-EvalMode quick|full` which doesn't exist in any code. **(d)** No mention of engine rename or build_info.txt. |

---

## Implementation plan (ordered by priority)

### 1. Fix `run_eval.py` — add quick modes, fix engine path

**Add `--mode` choices:** `quick-pth`, `quick-engine`, `full-pth`, `full-engine`.
Backwards-compatible: rename existing `pth`→`full-pth`, `engine`→`full-engine`.

**`quick-pth` mode:**
1. Verify `data/comparison_samples/annotations.json` exists → fail if not
2. Load .pth checkpoint
3. For each of 200 images in `comparison_samples/`:
   a. Apply model config's `test_pipeline` transforms
   b. Run model forward pass
   c. Collect raw predictions (keypoints for pose, bboxes+scores for detection)
4. Save `quick_pth.json` to `<work_dir>/`
5. Cache skip: if `.json` newer than checkpoint, skip unless `--force`

**`quick-engine` mode:**
1. Verify engine file + annotations exist → fail if not
2. Load TensorRT engine via mmdeploy
3. For each of 200 images:
   a. Apply same transforms (via mmdeploy pipeline)
   b. Run engine forward pass
   c. Collect predictions
4. Save `quick_engine.json` to `<work_dir>/`
5. Cache skip: if `.json` newer than engine, skip unless `--force`

**`full-pth` / `full-engine` mode:** Unchanged from current code, just renamed.

**Engine path fix:** The engine file is now `<basename>.engine`, not `end2end.engine`.
`run_eval.py` receives `--engine <path>` from `eval.ps1`, so as long as `eval.ps1`
passes the correct path, this is fine. The fix is in `eval.ps1`, not `run_eval.py`.

### 2. Fix `diff_metrics.py` — explicit mode, JSON support

**Add `--mode quick|full`** flag. Remove auto-detection.

**`--mode quick`:**
- Reads `--pth` and `--engine` as `.json` files
- Each file: `{"filename": [kx1,ky1,kc1, kx2,ky2,kc2, ...]}`
- For pose: keypoints are xy or xyc. Compare xy only.
- For detection: bboxes are [x1,y1,x2,y2,score]. Compare box IoU.
- Output per-keypoint/per-box deviation stats
- `--threshold` in pixels for pose, IoU for detection
- Exit 1 if any exceeds threshold

**`--mode full`:**
- Reads `--pth` and `--engine` as `.pkl` files (existing behavior)
- `--ap-delta` threshold for AP drop
- Exit 1 if exceeded

### 3. Rewrite `eval.ps1` — three phases, failure accumulation

**Phase 0 — preflight (runs first, fails fast):**

All checks before any Docker call:

```
$errors = @()

# Quick mode prereqs
Check: data/comparison_samples/annotations.json exists
Check: data/comparison_samples/*.jpg count >= 1

# Full mode prereqs (only if -Full)
if ($Full) {
    Check: data/coco/val2017/*.jpg count >= 1
    Check: data/coco/annotations/coco_wholebody_val_v1.0.json exists
    Check: data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json exists
}

# Per-model×quant
foreach name in Models:
    foreach q in Quant:
        enginePath = output/<out>_<q>/<out>_<q>.engine
        Check: enginePath exists
        if not SkipPth:
            Check: pth/<pth> exists

if errors:
    Print all errors
    exit 1
```

**Phase 1 — quick mode (always):**

```
$quickFails = @()
foreach name in Models:
    foreach q in Quant:
        enginePath = output/<out>_<q>/<out>_<q>.engine
        workDir = /data/output/<out>_<q>

        docker run run_eval.py --mode quick-path ...
        docker run run_eval.py --mode quick-engine ...

        docker run diff_metrics.py --mode quick
            --pth quick_pth.json --engine quick_engine.json
            --threshold 1.0

        if LASTEXITCODE != 0:
            $quickFails += "$name [$q] quick"

if quickFails:
    print failures (don't exit yet if -Full is coming)
```

**Phase 2 — full mode (if `-Full`):**

```
$fullFails = @()
foreach name in Models:
    foreach q in Quant:
        docker run run_eval.py --mode full-pth ...
        docker run run_eval.py --mode full-engine ...
        docker run diff_metrics.py --mode full --ap-delta 0.02 ...

        if LASTEXITCODE != 0:
            $fullFails += "$name [$q] full"
```

**Report:**
```
if quickFails:  print each failure
if fullFails:   print each failure
exit (quickFails.any() or fullFails.any())
```

### 4. Fix `convert.ps1` — add `-FullEval`, fix model passing

**New params:**
```powershell
[switch]$FullEval   # run full COCO evaluation after conversion
```

**Post-conversion eval calls (always quick, full opt-in):**
```powershell
if ($Eval -or $FullEval) {
    $modelNames = $models | ForEach-Object { $_.name }

    # Always run quick eval after conversion
    $quickArgs = @("-Models") + $modelNames + @("-Quant") + $Quant + @("-Threshold", $EvalThreshold)
    & "$PROJECT_DIR\eval.ps1" @quickArgs

    if ($FullEval) {
        $fullArgs = @("-Models") + $modelNames + @("-Quant") + $Quant + @("-Full", "-ApDelta", $EvalApDelta)
        & "$PROJECT_DIR\eval.ps1" @fullArgs
    }
}
```

**Model name passing fix:** Instead of `($modelNames -join ',')`, pass each name as a separate argument using array concatenation. This guarantees `[string[]]$Models` on the receiving side gets individual elements.

### 5. Update `test_plan.md` — sync with code

- Remove deploy.json task type section (obsolete — run_deploy.py no longer writes it)
- Update all engine file references from `end2end.engine` to `<basename>.engine`
- Document engine renaming in run_deploy.py and its impact
- Document build_info.txt output format
- Remove `-EvalMode` references (doesn't exist in any code)
- Add Phase 0–2 architecture diagram

---

## Efficiency guarantees

| Scenario | Quick pth | Quick engine | Full pth | Full engine |
|----------|-----------|--------------|----------|-------------|
| First run | 2 min | 2 min | 30 min | 40 min |
| Re-run (no changes) | Skip (cached) | Skip (cached) | Skip (cached) | Skip (cached) |
| Engine rebuilt | Skip | Run | Skip | Run |
| `-Force` | Run | Run | Run | Run |

---

## Potential issues (in addition to the broken/missing items above)

### Issue 1 — mmdeploy test.py may need deploy.json

`run_deploy.py` no longer writes `deploy.json` (writes `build_info.txt` instead).
`mmdeploy/tools/test.py` used in engine eval may require `deploy.json` to
determine backend type and load the engine. If it fails without it, `run_eval.py`
must write a deploy.json before calling test.py.

**Workaround:** `run_eval.py` writes a minimal deploy.json before calling test.py:
```python
import json
with open(os.path.join(args.work_dir, 'deploy.json'), 'w') as f:
    json.dump({'version': '1.3.1', 'task': 'PoseDetector' if is_pose else 'ObjectDetector',
               'models': [{'name': 'end2end', 'net': os.path.basename(args.engine),
                           'backend': 'tensorrt', 'precision': 'FP16', 'batch_size': 1}]}, f)
```

### Issue 2 — ~~Model map duplication~~ RESOLVED

`convert.ps1`, `generate_calib.ps1`, and `eval.ps1` previously each hardcoded
the 11-model array. This is now extracted to `models.json` — a single source
of truth. All three scripts load it via:
```powershell
$models = Get-Content "$PROJECT_DIR\models.json" | ConvertFrom-Json
```
Adding a model requires only updating `models.json`. No code changes needed.

### Issue 3 — Windows timestamp resolution

`run_eval.py` uses `os.path.getmtime()` for cache validation. On Windows, NTFS
timestamps have 100ns resolution, so this works. But `os.system(cmd)` then
`sys.exit(ret)` means the script can't update timestamps on `.pkl` files if the
underlying test.py writes to a temp file then renames. Any failure here just
means re-evaluation (not data loss).

### Issue 4 — Quick mode needs mmpose/mmdet inference API

`run_eval.py` quick modes need to load models and run per-image inference without
going through `test.py`. Options:
- `mmpose.apis.inference_topdown(model, img)` for pose
- `mmdet.apis.inference_detector(model, img)` for detection
- mmdeploy's inference pipeline for engine mode

These APIs are available in the Docker image since mmpose≥1.3.0 and mmdet≥3.3.0
are installed.

### Issue 5 — Quick mode transform consistency

The pth and engine quick modes must apply identical preprocessing transforms
to ensure a fair comparison. The model config's `test_pipeline` defines these.
`run_eval.py` must:
- For pth: use mmpose's `Compose(test_pipeline)` directly
- For engine: use mmdeploy's pipeline (which reads `pipeline.json` from `deploy.json` + engine metadata)

Any difference in transforms will produce false positives in the deviation report.

**Note:** Calibration output/cache uses bare model names (no `_int8` suffix).
INT8 is the only precision that needs calibration, so the suffix adds no value.
`convert.ps1` reads from `calib_cache/<out>/calib_data.h5`.
`generate_calib.ps1` writes to `output/<out>/` and caches to `calib_cache/<out>/`.

---

## Cocktail14 baseline reference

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

## Repository file layout (after all fixes)

```
mmdeploy-convert/
├── convert.ps1           ← reads models.json, -FullEval flag
├── eval.ps1              ← Phase 0→1→2, failure accumulation, -Full flag
├── run_eval.py           ← full-pth/full-engine modes, writes perf JSON + results
├── diff_metrics.py       ← --mode quick|full, --perf-pth/--perf-engine, writes report.md
├── run_deploy.py         ← existing (no changes needed)
├── generate_calib.ps1    ← existing (no changes needed)
├── generate_calib.py     ← existing (no changes needed)
├── select_comparison_samples.ps1  ← existing
├── select_comparison_samples.py   ← existing
├── models.json           ← single source of truth for model list
├── test_plan.md          ← this file
├── data/
│   ├── comparison_samples/  ← 200 JPEGs + annotations.json
│   └── coco/                ← val2017 images + annotations
└── output/
    └── <model>_<quant>/
        ├── <basename>.engine           ← renamed by run_deploy.py
        ├── <basename>.onnx
        ├── deploy_cfg_<quant>.py
        ├── build_info.txt
        ├── calib_data.h5               ← int8 only
        ├── pth_results.pkl             ← full mode output
        ├── engine_results.pkl          ← full mode output
        ├── perf_full_pth.json          ← timing + system info
        ├── perf_full_engine.json       ← timing + system info
        └── report.md                   ← single summary file
```

---

## Unresolved: detection quick mode comparison

For pose models, quick mode compares keypoint coordinates (Euclidean distance).
For detection models (RTMDet-nano through RTMDet-x), the comparison should be
different — bbox IoU and class score difference.

Option: `run_eval.py` quick-pth/quick-engine saves bboxes as `[x1,y1,x2,y2,score]`
arrays. `diff_metrics.py --mode quick` detects the data shape and switches to
IoU comparison. If 4+ columns → bbox mode (IoU + score delta). If 2–3 columns →
keypoint mode (pixel distance). Both use `--threshold` appropriately (IoU threshold
default e.g. 0.95, pixel threshold default 1.0).
