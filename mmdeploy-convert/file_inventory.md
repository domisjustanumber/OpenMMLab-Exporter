# RTMDet/RTMW TensorRT Conversion — File Inventory

---

## Download Sources

Every externally-downloaded file in this project, with clickable source URLs.

### Key project repositories

| Project | GitHub |
|---------|--------|
| mmdeploy (conversion toolkit) | [https://github.com/open-mmlab/mmdeploy](https://github.com/open-mmlab/mmdeploy) |
| mmdetection (detection models) | [https://github.com/open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) |
| mmpose (pose models) | [https://github.com/open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) |
| COCO-WholeBody (pose annotations) | [https://github.com/jin-s13/COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) |
| COCO dataset | [https://cocodataset.org](https://cocodataset.org) |
| OpenMMLab deploy platform | [https://platform.openmmlab.com](https://platform.openmmlab.com) |

### Checkpoints (`pth/`)

All checkpoints from [download.openmmlab.com](https://download.openmmlab.com) as referenced in the [RTMDet GitHub Readme](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet#object-detection)

**Detection (8 files):**

| File | Download |
|------|----------|
| `rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth) |
| `rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth) |
| `rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth) |
| `rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth) |
| `rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth) |
| `rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth) |
| `rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth) |
| `cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth` | [download](https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth) |

Person-only checkpoints (rtmdet_nano, rtmdet_m person) served from the [mmpose](https://github.com/open-mmlab/mmpose) domain

**Pose (8 files total — 6 downloadable, 2 removed from server):**

6 RTMW models from [download.openmmlab.com/mmpose/v1/projects/rtmw/](https://download.openmmlab.com/mmpose/v1/projects/rtmw/) per the [Cocktail14 model table in the RTMPose GitHub Readme](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md).  
The 2 RTMPose backbone checkpoints use different paths (rtmposev1/); rtmpose-x variants have been **removed** from the download server.

| File | Download | Status |
|------|----------|--------|
| `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth) | ✅ |
| `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth) | ✅ |
| `rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth) | ✅ |
| `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth) | ✅ |
| `rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth) | ✅ |
| `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` | [download](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth) | ✅ (path fixed: rtmposev1/) |
| `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth` | ❌ removed from server | ❌ |
| `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth` | ❌ removed from server | ❌ |

### Reference ONNXs (`reference_onnx/`)

Downloaded from the [OpenMMLab deploee platform](https://platform.openmmlab.com) and [Cocktail14 model table in the RTMPose GitHub Readme](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md).

| Model | Source |
|-------|--------|
| rtmdet_nano_320 person | [OpenMMLab deploee](https://platform.openmmlab.com/deploee/onnx-detail?search=rtmdet%20person%20static) |
| rtmdet_m_640 person | [OpenMMLab deploee](https://platform.openmmlab.com/deploee/onnx-detail?search=rtmdet%20person%20static) |
| RTMW-m 256×192 | [Cocktail14 table on the RTMPose GitHub Readme](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md) |
| RTMW-l 256×192 | [Cocktail14 table on the RTMPose GitHub Readme](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md) |
| RTMW-l 384×288 | [Cocktail14 table on the RTMPose GitHub Readme](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md) |

Note the deploee site doesn't allow direct linking - you will need to visit those urls and manually download the files.

### COCO dataset (`data/coco/`)

| Path | Source |
|------|--------|
| `val2017/` (5000 JPEGs) | [cocodataset.org](https://images.cocodataset.org/zips/val2017.zip) |
| `annotations/instances_val2017.json` | [cocodataset.org](https://images.cocodataset.org/annotations/annotations_trainval2017.zip) |
| `annotations/coco_wholebody_val_v1.0.json` | [COCO-WholeBody GitHub](https://github.com/jin-s13/COCO-WholeBody/raw/main/annotations/coco_wholebody_val_v1.0.json) — try URL first; fallback: [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4) or [OpenXLab](https://openxlab.org.cn/datasets/OpenDataLab/COCO-WholeBody) |
| `person_detection_results/COCO_val2017_detections_AP_H_56_person.json` | ❌ removed from OpenMMLab — [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4) / [Google Drive](https://drive.google.com/file/d/1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb/view?usp=sharing) |
| `person_detection_results/COCO_test-dev2017_detections_AP_H_609_person.json` | ❌ removed from OpenMMLab — [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/ERBZUC6kSKlOjeO6MpVdZFYBKJD2LY5J4mgiQuhkGE3F3g?e=O7y4yh) / [Google Drive](https://drive.google.com/file/d/1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb/view?usp=sharing) |

### Docker base image

| Image | Source |
|-------|--------|
| `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy` | [Docker Hub](https://hub.docker.com/r/openmmlab/mmdeploy) |

---

## Architecture Overview

```
run.py ──→ select_comparison_samples.py ──→ data/comparison_samples/
  │                    │
  │  select       Stratified sampling of 200 images
  │               from COCO-WholeBody val2017
  │
  ├── calib ──→ generate_calib.py ──→ run_deploy.py --create-calib
  │                  │
  │            Saves calib_data.h5 → calib_cache/<model>/
  │
  ├── convert ──→ run_deploy.py ──→ mmdeploy/tools/deploy.py
  │                  │
  │  --quant fp32|fp16|int8   Merges backend cfg + shape cfg
  │  Per model × per quant    Verifies calib_data.h5 for INT8
  │  Copies cached calib      Supports --create-calib
  │
  ├── eval ──→ run_eval.py ──→ mmpose/mmdet/mmdeploy tools/test.py
  │               │
  │  --model      Quick mode: per-image inference on 200 comparison
  │  --quant      samples. Full mode: 5000 COCO val2017.
  │  [--full]     Writes quick_*.json / pth_results.pkl / perf_*.json
  │               └── diff_metrics.py ──→ report.md
  │                   Compares pth vs engine results (per-keypoint
  │                   deviation for pose, IoU for detection, AP delta)
  │
  └── all ──→ calib + convert [+ eval --full]
       End-to-end pipeline; --full-eval for full eval
```

`run.py` replaces the 4 `.ps1` orchestrators (`convert.ps1`, `generate_calib.ps1`, `eval.ps1`, `select_comparison_samples.ps1`) as a single Python CLI. It is the container entrypoint (`ENTRYPOINT ["python3", "/data/run.py"]`).

`run_deploy.py` replaces `patch_and_run.py`. It merges the backend config (chosen by `--quant`) with the shape config on the fly, producing a temporary deploy config. For INT8 it either validates the cached `calib_data.h5` or generates fresh data via `--create-calib`.

`eval.ps1` drives all evaluation: quick mode (200 comparison images, per-keypoint deviation for pose / bbox IoU for detection) and full mode (5000 COCO val2017 images, COCO AP/AR). `diff_metrics.py` reads the results and writes a `report.md` with performance, accuracy, and pass/fail verdict per engine.

---

## Model Configs (model_cfgs/) — 9 files

### Detection — RTMDet (6 files)

| File | Base | Notes |
|------|------|-------|
| `rtmdet_nano_320-8xb32_coco-person.py` | `mmdet::rtmdet/rtmdet_l_8xb32-300e_coco.py` | 320×320 person-only (scaled-down nano arch) |
| `rtmdet_tiny_8xb32-300e_coco.py` | `mmdet::rtmdet/rtmdet_tiny_8xb32-300e_coco.py` | 80-class COCO |
| `rtmdet_s_8xb32-300e_coco.py` | `mmdet::rtmdet/rtmdet_s_8xb32-300e_coco.py` | 80-class COCO |
| `rtmdet_m_640-8xb32_coco-person.py` | `mmdet::rtmdet/rtmdet_m_8xb32-300e_coco.py` | 640×640 person-only, backbone init_cfg → local pth |
| `rtmdet_l_8xb32-300e_coco.py` | `mmdet::rtmdet/rtmdet_l_8xb32-300e_coco.py` | 80-class COCO |
| `rtmdet_x_8xb32-300e_coco.py` | `mmdet::rtmdet/rtmdet_x_8xb32-300e_coco.py` | 80-class COCO |

Nano and m use person-detection configs from the RTMPose Cocktail14 pipeline table. The others use standard mmdet 80-class COCO configs. All use `mmdet::` / `mmpose::_base_/` registry paths resolving against the installed packages inside Docker. No URLs in any config — all `init_cfg.checkpoint` paths are local `/data/pth/...`.

### Pose — RTMW Cocktail14 WholeBody 133-keypoint (3 files)

| File | Input | Notes |
|------|-------|-------|
| `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | 192×256 | Official Cocktail14 config, backbone init → local pth |
| `rtmw-x_8xb704-270e_cocktail14-256x192.py` | 192×256 | Shared by RTMW-l and RTMW-x at 256×192 |
| `rtmw-x_8xb320-270e_cocktail14-384x288.py` | 288×384 | Shared by RTMW-l and RTMW-x at 384×288 |

All 3 are verbatim copies of the official mmpose Cocktail14 configs except: `_base_` uses `mmpose::_base_/default_runtime.py` (vs `../../../` relative), and `init_cfg.checkpoint` uses local `/data/pth/` paths. The val_dataloader in each expects:
- `data/coco/annotations/coco_wholebody_val_v1.0.json`
- `data/detection/coco/val2017/` (images)
- `data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json`

---

## Deploy (Shape) Configs (deploy_cfgs/) — 4 files

Backend (fp32/fp16/int8) is selected by `--quant` in `run_deploy.py`; the shape config only specifies input dimensions and TensorRT shape profiles.

| File | Input | Output | For |
|------|-------|--------|-----|
| `detection_tensorrt_static-320x320.py` | `[1,3,320,320]` static | dets, labels | rtmdet_nano |
| `detection_tensorrt_static-640x640.py` | `[1,3,640,640]` static | dets, labels | rtmdet_tiny/s/m/l/x |
| `pose-detection_simcc_tensorrt_static-256x192.py` | `[1,3,256,192]` static | simcc_x, simcc_y | rtmw-m, rtmw-l-256, rtmw-x-256 |
| `pose-detection_simcc_tensorrt_static-384x288.py` | `[1,3,384,288]` static | simcc_x, simcc_y | rtmw-l-384, rtmw-x-384 |

All use static batch=1 shapes and 1 GB workspace.

---

## Checkpoints (pth/) — 16 files, ~3.2 GB total

### Detection (8 files)

| Category | File | Size |
|----------|------|------|
| rtmdet_tiny (COCO 80-class) | `rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth` | 54.9 MB |
| rtmdet_s (COCO 80-class) | `rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth` | 87.2 MB |
| rtmdet_m (COCO 80-class, legacy) | `rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth` | 213.9 MB |
| rtmdet_m (person-only) | `rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth` | 94.4 MB |
| rtmdet_l (COCO 80-class) | `rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth` | 432.7 MB |
| rtmdet_x (COCO 80-class) | `rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth` | 377.3 MB |
| rtmdet_nano (person-only) | `rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth` | 4.0 MB |
| rtmdet_m backbone (pretrain) | `cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth` | 50.0 MB |

Note: `rtmdet_m_8xb32-300e_coco` (legacy 80-class) is not referenced by convert.ps1 — the m model uses the person-only checkpoint.

### Pose (8 files)

| Category | File | Size |
|----------|------|------|
| RTMW-m 256×192 model | `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth` | 123.8 MB |
| RTMW-l 256×192 model | `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth` | 219.1 MB |
| RTMW-x 256×192 model | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth` | 352.0 MB |
| RTMW-l 384×288 model | `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth` | 219.6 MB |
| RTMW-x 384×288 model | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth` | 352.6 MB |
| RTMW-m backbone (dw-ucoco) | `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` | 68.7 MB |
| RTMW-x 256 backbone | `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth` | 216.2 MB — ⚠️ removed from server |
| RTMW-x 384 backbone | `rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth` | 216.7 MB — ⚠️ removed from server |

The backbone `.pth` files are pretrained CSPNeXt weights referenced by `init_cfg.checkpoint` in the model configs. See [Download Sources](#download-sources) for URLs.

---

## Reference ONNX (reference_onnx/) — 5 models

8-bit-quantized ONNX models from the Cocktail14 table and RTMDet online deployment page, kept for comparison. See [Download Sources](#download-sources) for URLs.

| Model | Folder | ONNX | Pipeline JSONs |
|-------|--------|------|----------------|
| rtmdet_nano_320 person | `rtmdet_nano_320/` | 3.8 MB | deploy, detail, pipeline |
| rtmdet_m_640 person | `rtmdet_m_640x640/` | 104.3 MB | deploy, detail, pipeline |
| RTMW-m 256×192 | `rtmw-m_256x192/` | 59.5 MB | deploy, detail, pipeline |
| RTMW-l 256×192 | `rtmw-l_256x192/` | 218.1 MB | deploy, detail, pipeline |
| RTMW-l 384×288 | `rtmw-l_384x288/` | 218.7 MB | deploy, detail, pipeline |

Note: RTMW-x models have no ONNX downloads in the Cocktail14 table. RTMW folders include `output_onnxruntime.jpg` and `output_pytorch.jpg` sample outputs from the original SDK. RTMDet JSON files contain only user-provided data (preprocess transforms, postprocess NMS params, quant/sdk settings, training stats).

---

## Data (data/)

### Real COCO val2017 — fully present

| Path | Contents | Size | Source |
|------|----------|------|--------|
| `data/coco/val2017/` | 5,000 JPEG images | ~1 GB | [download](https://images.cocodataset.org/zips/val2017.zip) |
| `data/coco/annotations/instances_val2017.json` | COCO detection annotations | 19.1 MB | [download](https://images.cocodataset.org/annotations/annotations_trainval2017.zip) |
| `data/coco/annotations/coco_wholebody_val_v1.0.json` | COCO-WholeBody 133-keypoint val annotations | 126.8 MB | [try GitHub raw](https://github.com/jin-s13/COCO-WholeBody/raw/main/annotations/coco_wholebody_val_v1.0.json) — fallback: [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4) |
| `data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json` | Pre-computed person bboxes for val2017 | 15.6 MB | ❌ removed — [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/EQuxJ51ZSXVPv6EeGnLT65YBvkaVQLAMRYW6pnk6sobfPA?e=jjV2u4) |
| `data/coco/person_detection_results/COCO_test-dev2017_detections_AP_H_609_person.json` | Pre-computed person bboxes for test-dev2017 | 78.2 MB | ❌ removed — [OneDrive](https://connecthkuhk-my.sharepoint.com/:u:/g/personal/js20_connect_hku_hk/ERBZUC6kSKlOjeO6MpVdZFYBKJD2LY5J4mgiQuhkGE3F3g?e=O7y4yh) |

### Comparison samples (eval quick mode)

| Path | Contents | Size |
|------|----------|------|
| `data/comparison_samples/` | 200 stratified JPEGs from COCO-WholeBody val2017 | ~40 MB |
| `data/comparison_samples/annotations.json` | Minimal COCO-format annotations (subset) | ~0.5 MB |
| `data/comparison_samples/index.json` | Sample metadata (stratum, person count, etc.) | ~0.1 MB |

Selected by `select_comparison_samples.py` with seed=42. Strata: person count (1, 2–5, 6+) × size (S, M, L) × occlusion (L, M, H). Used by `run_eval.py --mode quick-*` for per-image inference.

### Synthetic calibration images (legacy)

| Path | Contents |
|------|----------|
| `data/detection/coco/val2017/calib_0001.jpg` – `calib_0020.jpg` | 20 generated dummy images (~10 KB each) |

Not used by current pipeline — real val2017 images are used instead.

## Calibration Cache (calib_cache/)

| Path | Contents |
|------|----------|
| `calib_cache/rtmdet_nano_320/calib_data.h5` | Pre-computed INT8 calibration data for rtmdet_nano_320 (~? MB) |

Generated by `generate_calib.ps1` → `generate_calib.py`. Copied to output by `convert.ps1` for INT8 builds.

### Directory layout (how model configs resolve paths)

```
mmdeploy-convert/data/
├── coco/
│   ├── annotations/
│   │   ├── instances_val2017.json
│   │   └── coco_wholebody_val_v1.0.json
│   ├── val2017/
│   │   ├── 000000000139.jpg
│   │   └── ... (4,999 more)
│   └── person_detection_results/
│       └── COCO_val2017_detections_AP_H_56_person.json
├── comparison_samples/
│   ├── annotations.json
│   ├── index.json
│   └── 000000005193.jpg – ... (200 files)
└── detection/
    └── coco/val2017/
        └── calib_*.jpg (20 files)
```

Detection models use `data_root='data/coco/'` via mmdet base configs. Pose models use `data_root='data/'` with paths prefixed `data/` — so `data/coco/annotations/...` resolves to `data/data/coco/...` from the `data/` root. The Docker mount makes the project root available at `/data`, so within Docker: `/data/data/coco/val2017/...`.

---

## Outputs (output/) — 16 directories

### Built engines (INT8, with calib_data.h5 and engine)

| Directory | Engine | ONNX | Calib H5 |
|-----------|--------|------|----------|
| `rtmdet_tiny_640x640_int8/` | 8.7 MB | 21.3 MB | 4.9 GB |
| `rtmdet_s_640x640_int8/` | 13.5 MB | 38.4 MB | 4.9 GB |
| `rtmdet_m_640x640_int8/` | 30.0 MB | 104.4 MB | 4.9 GB |
| `rtmdet_l_640x640_int8/` | 58.5 MB | 217.6 MB | 5.1 GB |
| `rtmdet_x_640x640_int8/` | 103.0 MB | 389.9 MB | 5.4 GB |
| `rtmw-m_256x192_int8/` | 36.9 MB | 123.1 MB | 112.6 MB |
| `rtmw_l_384x288_int8/` | 62.5 MB | 218.8 MB | 253.2 MB |

### Built engines (FP32, with engine only)

| Directory | Engine | ONNX |
|-----------|--------|------|
| `rtmdet_nano_320_fp32/` | 7.2 MB | 3.9 MB |
| `rtmw-m_256x192_fp32/` | 137.5 MB | 123.1 MB |

### Engines with eval results (built via convert.ps1 -Eval)

| Directory | Engine | ONNX | Eval Artifacts |
|-----------|--------|------|----------------|
| `rtmdet_nano_320/` | 4.3 MB | 3.9 MB | quick_*.json, perf_*.json, report.md, calib_file.h5 (1.3 GB) |

### ONNX-only (engine not built, legacy)

| Directory | ONNX |
|-----------|------|
| `rtmdet_m_640_int8/` | 104.2 MB |
| `rtmdet_nano_320_int8/` | 3.9 MB |
| `rtmw_l_256x192_int8/` | 218.2 MB |
| `rtmw_xl_256x192_int8/` | 351.1 MB |
| `rtmw_xl_384x288_int8/` | 351.7 MB |

### Legacy / intermediate directories

| Directory | Contents |
|-----------|----------|
| `rtmw-m_256x192/` | ONNX only (123.1 MB), calib_file.h5 (14.1 GB) — pre-refactor output |

---

## Scripts — 13 files (8 .py + 5 .ps1 + 1 Dockerfile = 14 total)

| File | Purpose |
|------|---------|
| `run.py` | **Unified Python CLI** replacing 4 `.ps1` orchestrators. Five subcommands: `select`, `calib`, `convert`, `eval`, `all`. Cross-cutting flags: `--force`, `--continue-on-error`, `--model`. Container entrypoint. |
| `convert.ps1` | *(Legacy)* Main orchestrator replaced by `run.py convert`. |
| `generate_calib.ps1` | *(Legacy)* Replaced by `run.py calib`. |
| `generate_calib.py` | Calls `run_deploy.py --create-calib` inside Docker, then copies resulting `calib_data.h5` to `calib_cache/<model>/`. |
| `run_deploy.py` | Main entry point for Docker. Merges backend config (fp32/fp16/int8) with shape config, validates calib file for INT8, supports `--create-calib` and `--force`, writes temporary deploy config, runs `mmdeploy/tools/deploy.py`. |
| `run_eval.py` | Main evaluation entry point inside Docker. Four modes: `quick-pth`, `quick-engine`, `full-pth`, `full-engine`. Writes prediction JSONs, COCO result .pkl, and `perf_*.json` with system info + timing. |
| `build_engine.py` | Standalone ONNX→TensorRT builder. Calls `onnx2tensorrt()` directly. Requires existing ONNX + deploy config. |
| `shrink_calib.py` | Reduces a `calib_data.h5` to N batches to speed up TRT calibration. |
| `diff_metrics.py` | Compares pth vs engine results. Quick mode: per-keypoint pixel deviation (pose) / bbox IoU (detection). Full mode: COCO AP/AR delta. Writes `report.md` with performance, accuracy, system info, and pass/fail verdict. |
| `select_comparison_samples.ps1` | *(Legacy)* Replaced by `run.py select`. |
| `select_comparison_samples.py` | Stratified sampling of 200 representative images from COCO-WholeBody val2017. Strata by person count × size × occlusion. Supports `--force` to regenerate. Outputs JPEGs, `index.json`, and `annotations.json` to `data/comparison_samples/`. |
| `eval.ps1` | *(Legacy)* Evaluation orchestrator replaced by `run.py eval`. |
| `Dockerfile` | Builds `rtmdet-cloud` from `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy` in 7 layers (COCO → checkpoints → packages → comparison samples + model cfgs → deploy cfgs → models.json → scripts). |
| `test_h5.py` | Simple h5py connectivity test inside Docker. Not included in image. |

### Supporting data files

| File | Purpose |
|------|---------|
| `models.json` | Model registry mapping 11 model names to their shape config, model config, checkpoint, and output directory. Used by `convert.ps1` and `eval.ps1`. |

### Documentation

| File | Purpose |
|------|---------|
| `test_plan.md` | Testing & validation plan. Documents eval architecture, performance metrics format, report.md structure, per-model×quant failure tracking, implementation status, and fix priority. |

### Legacy / superseded

| File | Status |
|------|--------|
| `patch_and_run.py` | No longer exists — replaced by `run_deploy.py` |
| `create_dummy_calib.py` | No longer exists — removed (no dummy calibration) |
| `test_dataset.py` | No longer exists |
| `calib_cfgs/` | No longer exists — `--create-calib` is now handled in `run_deploy.py` |
| top-level `pth/` | Deleted — configs merged into `model_cfgs/`, checkpoints already in `mmdeploy-convert/pth/` |

---

## Docker Image

| Image | Base | Base Source | Entrypoint | Size |
|-------|------|------------|------------|------|
| `rtmdet-cloud` | `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy` | [Docker Hub](https://hub.docker.com/r/openmmlab/mmdeploy) | `ENTRYPOINT ["python3", "/data/run.py"]` | ~25 GB |

7-layer build order (least-changing → most-changing):
1. **COCO dataset**: val2017 (from zip) + annotations + person detection results
2. **Checkpoints**: 16 `.pth` files under `/data/pth/`
3. **Packages**: `pip install mmdet mmpose`
4. **Model configs + comparison samples**: `/data/model_cfgs/` + `/data/data/comparison_samples/`
5. **Deploy configs**: `/data/deploy_cfgs/`
6. **Model registry**: `models.json`
7. **Scripts**: all `.py` files under `/data/`

---

## Model Coverage — Cocktail14 Complete

All 5 RTMW models and 2 RTMDet person-detection models from the official RTMPose table:

| Model | Config | pth | ONNX ref | Engine |
|-------|--------|-----|----------|--------|
| RTMW-m 256×192 | ✓ | 123.8 MB | 59.5 MB | 36.9 MB |
| RTMW-l 256×192 | ✓ | 219.1 MB | 218.1 MB | — |
| RTMW-x 256×192 | ✓ | 352.0 MB | (no SDK) | — |
| RTMW-l 384×288 | ✓ | 219.6 MB | 218.7 MB | 62.5 MB |
| RTMW-x 384×288 | ✓ | 352.6 MB | (no SDK) | — |
| RTMDet-nano 320 | ✓ | 4.0 MB | 3.8 MB | — |
| RTMDet-m 640 person | ✓ | 94.4 MB | 104.3 MB | 30.0 MB |

---

## Conversion Workflow

### Select comparison samples (one-time)

```sh
docker run rtmdet-cloud select
# → generates 200 JPEGs + annotations.json in data/comparison_samples/
```

### Generate calibration data (one-time per model)

```sh
docker run rtmdet-cloud calib --model rtmdet_nano_320
# → runs val_dataloader → saves calib_data.h5 → calib_cache/<model>/

# Using comparison samples for faster calibration:
docker run rtmdet-cloud calib --use-comparison-samples
```

### Convert to TensorRT

```sh
# INT8 (requires cached calib):
docker run rtmdet-cloud convert --quant int8 --model rtmdet_nano_320

# FP32/FP16 (no calibration needed):
docker run rtmdet-cloud convert --quant fp32 --model rtmdet_nano_320
dokcer run rtmdet-cloud convert --quant fp16

# All models, all quants:
docker run rtmdet-cloud convert --quant fp32 fp16 int8
```

### Evaluate engines

```sh
# Quick mode (200 comparison samples):
docker run rtmdet-cloud eval --model rtmdet_nano_320 --quant int8

# Full mode (5000 COCO val2017):
docker run rtmdet-cloud eval --model rtmdet_nano_320 --quant int8 --full
```

### End-to-end pipeline

```sh
docker run rtmdet-cloud all
# → select (if missing) + calib + convert + eval (if --full-eval)
```

### Cross-cutting flags

```sh
# Rebuild even if outputs exist:
docker run rtmdet-cloud convert --force

# Continue on per-model failure, print summary at end:
docker run rtmdet-cloud convert --continue-on-error
```

---

## Summary

| Category | Count | Total size |
|----------|-------|------------|
| Model configs (.py) | 9 | ~55 KB |
| Deploy/shape configs (.py) | 4 | ~2 KB |
| Checkpoints (.pth) | 16 | ~3.2 GB |
| Reference ONNX models | 5 | ~605 MB |
| Real COCO val2017 images | 5,000 | ~1 GB |
| Comparison sample images | 200 | ~40 MB |
| Annotation & bbox JSON files | 5 | ~240 MB |
| Built TensorRT engines | 10 | ~465 MB |
| Docker image | 1 | ~25 GB |
| Scripts (.ps1/.py/Dockerfile) | 14 | ~25 KB |
| Documentation (test_plan.md) | 1 | ~15 KB |
| Model registry (models.json) | 1 | ~2 KB |
