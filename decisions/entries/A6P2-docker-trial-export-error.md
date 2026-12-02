# A6P2 — Trial of the Docker export route: strict load and export error

**Status:** evidence; used by [Z73T](Z73T-export-environment.md), 2026-12-02 (measured).

## Decision

The trial of the test run (`exporter-guide/libraries/openmmlab-test-run.md` of skellyspecs, "Trial")
passed on the export route of [ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md): the old
OpenMMLab stack in Docker, with no `mmdeploy` in the export.

- Both checkpoints load with a strict load.
- Both ONNX files load on the CPU EP of the ONNX Runtime of skellytracker.
- Each maximum absolute difference is within its gate, at batch 1 and at batch 3.
- The YOLOX graph has no NMS node. The RTMW graph has two SimCC outputs.

## Evidence

**Scripts.** [`trial.Dockerfile`](../scripts/trial.Dockerfile),
[`trial_export.py`](../scripts/trial_export.py) and [`trial_compare.py`](../scripts/trial_compare.py).
Each one gives its command. The scripts ran from a copy in `temp/trial/`. The tracked copies add
only the run instructions in their first lines. One run of each, on 2026-12-02. The CPU path is
deterministic, so the run gives no spread.

**Environment.** The container is the toolchain part of `mmdeploy-convert/Dockerfile.exporter` on
`main`, without its weights layers. Python 3.8.10, torch 2.0.0+cu118, mmcv 2.1.0, mmengine 0.10.3,
mmdet 3.3.0, mmpose 1.3.2, mmpretrain 1.2.0, mmdeploy 1.3.1, onnx 1.13.1. Upstream clones: mmdet
`44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` (v3.3.0), mmpose `5408bc76f5b848cf925a0d1857899011d8c5b497`
(v1.3.2). The host comparison used ONNX Runtime 1.30.0 of the exporter environment
([ADR-2JE8](2JE8-skellytracker-path-source-and-folders.md)), CPU EP.

**Models** (mmpose metafiles at the commit above):

| Model | Config | Checkpoint SHA-256 |
|---|---|---|
| `rtmw-wholebody133` `l-256` | `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py` | `ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792` (`rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth`) |
| `yolox-person` `m` | `projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` | `c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4` (`yolox_m_8xb8-300e_humanart-c2c7a14a.pth`; the hash prefix in the name matches) |

**Method.** `mmengine.runner.load_checkpoint(..., strict=True)` after `init_model` and
`init_detector` with no checkpoint. Inputs: three images of `tests/data/coco/` of mmpose, through
the upstream test pipeline and the data preprocessor of each model (RTMW: one crop of the full
image each, shape `[3, 3, 256, 192]`; YOLOX: shape `[3, 3, 640, 640]`). The RTMW network is
`head(extract_feat(x))`. The YOLOX wrapper returns the box decode and the scores of
`YOLOXHead.predict_by_feat` before the NMS. `torch.onnx.export` with opset 17, a dynamic batch axis
on the input and each output, and `do_constant_folding=True`. `onnx.checker` passed. IR version 8
for both files.

**Results** (maximum absolute difference, ONNX Runtime against PyTorch fp32; batch 1 and batch 3
give the same values):

| Output | Difference | Gate |
|---|---|---|
| RTMW `simcc_x` | 6.75e-06 | 0.01 |
| RTMW `simcc_y` | 7.92e-06 | 0.01 |
| YOLOX `boxes` (pixels) | 1.22e-03 | 0.05 |
| YOLOX `scores` | 1.94e-06 | 0.0001 |

**Reported facts of the test run page.**

- Confirmed: the old container runs Python 3.8.10 with torch 2.0.0, `mmdeploy` 1.3.1, `mmdet`
  3.3.0, `mmpose` 1.3.2 and `mmcv` 2.1.0.
- Confirmed: the pose model needs no `mmdeploy`. The model forward gives the two SimCC outputs.
- Confirmed: the detector needs a small wrapper for the box decode. The graph then has no NMS.
- Not tested: the facts about Python 3.13, `mmcv` builds, `xtcocotools`, protobuf and
  `dynamo=True`. The Docker route of ADR-DBC7 does not use them.

## Not repeated

- The trial ran on the CPU. The fp16 files and the GPU placement check are phase 2 work.
- Opset 17 is the opset of the trial only. The real export uses the newest opset that torch 2.0.0
  and the ONNX Runtime of skellytracker both support.
