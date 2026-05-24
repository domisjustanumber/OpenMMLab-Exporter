# Headless / Cloud GPU Deployment — Implementation Plan

## Goal

Replace the Docker-in-Docker Windows PowerShell workflow with a single self-contained Docker image.
One `docker run` command does everything — no host-side scripts, no volume mounts, no interactive prompts.

---

## Architecture

```
Single container image (rtmdet-cloud)
  ┌────────────────────────────────────────────┐
  │  /data/                                     │
  │    run.py            (unified orchestrator) │
  │    run_deploy.py     (conversion engine)    │
  │    run_eval.py       (evaluation engine)    │
  │    diff_metrics.py   (comparison)           │
  │    generate_calib.py (calibration gen)      │
  │    select_comparison_samples.py             │
  │    shrink_calib.py   (calib utility)        │
  │    build_engine.py   (ONNX→TRT utility)     │
  │    models.json       (model registry)       │
  │    deploy_cfgs/      (4 shape configs)      │
  │    model_cfgs/       (9 model configs)      │
  │    pth/              (16 checkpoints)       │
  │    data/coco/        (annotations + images) │
  └────────────────────────────────────────────┘
         │
  docker run --gpus all rtmdet-cloud all --full-eval --yes
```

Everything baked into the image. No host-side dependencies. No download-on-demand — missing file is a hard error.

---

## Dockerfile Layer Order (optimised for cache)

```
Layer 1 — COCO dataset              (ADD zip + unzip, COPY annotations/detections)
Layer 2 — Checkpoints (16 .pth)     (COPY pth/)
Layer 3 — Python packages           (pip install mmdet mmpose)
Layer 4 — Comparison samples +      (COPY comparison_samples/, model_cfgs/)
          Model configs (9 .py)
Layer 5 — Deploy configs (4 .py)    (COPY deploy_cfgs/)
Layer 6 — Registry                  (COPY models.json)
Layer 7 — Scripts                   (COPY run.py, run_deploy.py, etc.)
```

Layers 1–3 rarely change. Layers 4–6 occasionally change. Layer 7 changes most often.
Putting large stable assets first means they're almost always cached across rebuilds.

---

## Files to Create

### 1. `run.py` — Unified Python CLI

Single file, `#!/usr/bin/env python3`, `argparse` subparsers.

| Subcommand | Invocation | What it does |
|-----------|------------|-------------|
| `select` | `run.py select [--force]` | Calls `select_comparison_samples.py` to sample 200 COCO images |
| `calib` | `run.py calib [--model] [--force] [--continue-on-error]` | Calls `generate_calib.py` per model |
| `convert` | `run.py convert --quant <q> [--model] [--force] [--continue-on-error]` | Calls `run_deploy.py` per model×quant |
| `eval` | `run.py eval [--model] [--quant] [--full] [--force] [--continue-on-error]` | Calls `run_eval.py` + `diff_metrics.py` per model×quant |
| `all` | `run.py all [--quant] [--full-eval] [--force] [--continue-on-error]` | End-to-end: select → calib → convert → eval |

**Cross-cutting flags:**

| Flag | Effect |
|------|--------|
| `--force` | Overwrite existing outputs, re-run even if results exist |
| `--continue-on-error` | Log per-model×quant failures, continue to next, print summary at end |
| No `--yes` flag | Dropped — no download-on-demand. Missing file → hard error. |

**Failure reporting:**

At end of `--continue-on-error` runs:
```
═══ FAILURES ═══
  rtmdet_nano  [int8 ]  convert:   run_deploy.py exited with code 1
  rtmdet_m     [int8 ]  calib:     CUDA out of memory
────────────────────
2 of 22 model×quant steps FAILED
```

Each failing step also writes `output/<model>_<quant>/.error.json` for CI consumption.

---

## Files to Modify

### 2. `Dockerfile` — Replace Existing

```dockerfile
FROM openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy

# Layer 1 — COCO dataset (rarely changes)
ADD data/coco/val2017.zip /tmp/
RUN unzip -q /tmp/val2017.zip -d /data/data/coco/ && rm /tmp/val2017.zip
COPY data/coco/annotations/              /data/data/coco/annotations/
COPY data/coco/person_detection_results/ /data/data/coco/person_detection_results/

# Layer 2 — Checkpoints (rarely changes)
COPY pth/ /data/pth/

# Layer 3 — Python packages (rarely changes)
RUN pip3 install --no-cache-dir \
    mmdet>=3.3.0 \
    mmpose>=1.3.0

# Layer 4 — Comparison samples + model configs (occasionally changes)
COPY data/comparison_samples/ /data/data/comparison_samples/
COPY model_cfgs/ /data/model_cfgs/

# Layer 5 — Deploy configs (occasionally changes)
COPY deploy_cfgs/ /data/deploy_cfgs/

# Layer 6 — Registry (occasionally changes)
COPY models.json /data/

# Layer 7 — Scripts (CHANGES MOST OFTEN)
COPY run.py run_deploy.py run_eval.py generate_calib.py \
     diff_metrics.py select_comparison_samples.py \
     shrink_calib.py build_engine.py \
     /data/

WORKDIR /data/
ENTRYPOINT ["python3", "/data/run.py"]
```

### 3. `run_deploy.py`

| Change | Detail |
|--------|--------|
| Add `--force` | Delete existing engine/ONNX before starting if set |

### 4. `generate_calib.py`

| Change | Detail |
|--------|--------|
| Add `--force` | Delete cached `calib_data.h5` before re-generating |

### 5. `select_comparison_samples.py`

| Change | Detail |
|--------|--------|
| Add `--force` | Re-generate even if output already exists |
| Wrap module-level code | `if __name__ == '__main__':` with `argparse` |

### 6. `file_inventory.md`

Update architecture diagram and script counts to reflect `run.py`.

---

## Files NOT Included in the Image

| Path | Reason |
|------|--------|
| `reference_onnx/` | Reference only |
| `output/` | Generated at runtime |
| `calib_cache/` | Generated at runtime |
| `data/detection/` | Legacy synthetic calibration |
| `*.ps1` | Windows-only |
| `*.md` (except README) | Documentation |
| `demo.jpg` | Not needed |
| `downloads.json` | Dropped — no download-on-demand |

---

## Files Unchanged

`run_eval.py`, `diff_metrics.py`, `shrink_calib.py`, `build_engine.py`, `deploy_cfgs/*`, `model_cfgs/*`, `pth/*`, `data/coco/*`

---

## Build & Run

```bash
# Build
docker build -t rtmdet-cloud mmdeploy-convert/

# Run — end-to-end
docker run --gpus all --rm rtmdet-cloud all --full-eval --continue-on-error

# Single model
docker run --gpus all --rm rtmdet-cloud convert --quant int8 --model rtmdet_nano

# Overwrite existing outputs
docker run --gpus all --rm rtmdet-cloud convert --quant int8 --force
```
