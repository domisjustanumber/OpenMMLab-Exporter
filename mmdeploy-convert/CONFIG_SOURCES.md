# Config provenance

Filenames in `model_cfgs/` and `deploy_cfgs/` are **upstream names wherever an
upstream file of that name exists**, so a missing or corrupted copy can be
re-fetched. Do not rename them.

Where a file is marked **local only** there is no upstream counterpart: it cannot
be re-fetched and must not be deleted as "unused". `tests/test_config_sources.py`
enforces that every config here is referenced by an identity in
`exporter/models.py`, and that every config an identity references exists.

Upstream refs match the pins in `Dockerfile.exporter`: mmdetection `v3.3.0`,
mmpose `v1.3.2`, and mmpretrain `1.2.0`. mmdeploy comes from the base image
(`MMDEPLOY_VERSION=main`).

## model_cfgs/

| File | Origin |
|---|---|
| `rtmdet_tiny_8xb32-300e_coco.py` | One-line shim, `_base_ = 'mmdet::rtmdet/rtmdet_tiny_8xb32-300e_coco.py'`, resolved from the pinned mmdet install. Inherited config: `https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py` |
| `rtmdet_s_8xb32-300e_coco.py` | Same, for `rtmdet_s`: `https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet_s_8xb32-300e_coco.py` |
| `rtmdet_m_8xb32-300e_coco.py` | One-line shim for the full COCO medium model: `https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet_m_8xb32-300e_coco.py` |
| `rtmdet_l_8xb32-300e_coco.py` | Same, for `rtmdet_l`: `https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet_l_8xb32-300e_coco.py` |
| `rtmdet_x_8xb32-300e_coco.py` | Same, for `rtmdet_x`: `https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py` |
| `rtmdet_x_p6_4xb8-300e_coco.py` | Local evaluation/export config using the mmdet x base plus the upstream P6 backbone/neck/head overrides and 1280x1280 test pipeline: `https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/rtmdet_x_p6_4xb8-300e_coco.py` |
| `rtmdet_l_convnext_b_4xb32-100e_coco.py` | Local inference config matching the upstream ConvNeXt-B architecture, with pretrained backbone path redirected into `/data/pth`: `https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/rtmdet_l_convnext_b_4xb32-100e_coco.py` |
| `rtmdet_l_swin_b_4xb32-100e_coco.py` | Local inference config matching the upstream Swin-B architecture, with pretrained backbone path redirected into `/data/pth`: `https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/rtmdet_l_swin_b_4xb32-100e_coco.py` |
| `rtmdet_l_swin_b_p6_4xb16-100e_coco.py` | Local inference config based on the local Swin-B config, with upstream P6 overrides and a 1280x1280 test pipeline: `https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/rtmdet_l_swin_b_p6_4xb16-100e_coco.py` |
| `rtmdet_tiny_8xb32-300e_coco_no-nms.py` | **local only.** Inherits the tiny shim and overrides `test_cfg` (`nms.iou_threshold=1.0`, `score_thr=0.0`, `max_per_img=100000`) so the export is a raw head. |
| `rtmdet_s_8xb32-300e_coco_no-nms.py` | **local only.** As above, for `rtmdet_s`. |
| `rtmdet_m_8xb32-300e_coco_no-nms.py` | **local only.** Raw-head override of the full COCO medium config. |
| `rtmdet_l_8xb32-300e_coco_no-nms.py` | **local only.** As above, for `rtmdet_l`. |
| `rtmdet_x_8xb32-300e_coco_no-nms.py` | **local only.** As above, for `rtmdet_x`. |
| `rtmdet_x_p6_4xb8-300e_coco_no-nms.py` | **local only.** Raw-head override of the X-P6 config. |
| `rtmdet_l_convnext_b_4xb32-100e_coco_no-nms.py` | **local only.** Raw-head override of the ConvNeXt-B config. |
| `rtmdet_l_swin_b_4xb32-100e_coco_no-nms.py` | **local only.** Raw-head override of the Swin-B config. |
| `rtmdet_l_swin_b_p6_4xb16-100e_coco_no-nms.py` | **local only.** Raw-head override of the Swin-B-P6 config. |
| `rtmdet_m_640-8xb32_coco-person.py` | Filename matches mmpose's RTMPose person config; content adapted locally (the backbone `init_cfg` points at `/data/pth`). Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/rtmdet/person/rtmdet_m_640-8xb32_coco-person.py` |
| `rtmdet_nano_320-8xb32_coco-person.py` | Filename matches mmpose's RTMPose person config; content adapted locally. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py` |
| `rtmdet_m_640-8xb32_coco-person_no-nms.py` | **local only.** Raw-head override of the medium person config. |
| `rtmdet_nano_320-8xb32_coco-person_no-nms.py` | **local only.** Raw-head override of the nano person config. |
| `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | Full copy of the mmpose RTMW training config with the backbone `init_cfg` checkpoint repointed at `/data/pth`. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py` |
| `rtmw-x_8xb704-270e_cocktail14-256x192.py` | Same, for `rtmw-x` 256x192. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb704-270e_cocktail14-256x192.py` |
| `rtmw-x_8xb320-270e_cocktail14-384x288.py` | Same, for `rtmw-x` 384x288. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb320-270e_cocktail14-384x288.py` |

`rtmdet_m_640-8xb32_coco-person.py` inherits MMDetection's built-in full RTMDet-M
config through the `mmdet::` config registry. The separately exported 80-class
medium model uses the vendored `rtmdet_m_8xb32-300e_coco.py` shim.

## deploy_cfgs/

| File | Origin |
|---|---|
| `detection_onnxruntime_dynamic-320x320.py` | **local only.** 13 lines: `_base_` = mmdeploy `configs/mmdet/_base_/base_static.py`, a fixed `input_shape`, and a dynamic `batch_size` axis. Derived from mmdeploy's `configs/mmdet/detection/detection_onnxruntime_dynamic.py`, which carries no shape suffix. |
| `detection_onnxruntime_dynamic-640x640.py` | **local only.** As above, at 640x640. |
| `detection_onnxruntime_dynamic-1280x1280.py` | **local only.** As above, at 1280x1280 for the two P6 variants. |
| `pose-detection_onnxruntime_dynamic-256x192.py` | **local only.** 11 lines: `_base_` = mmdeploy `configs/mmpose/pose-detection_static.py` plus `input_shape`, `output_names=['simcc_x', 'simcc_y']` and a dynamic batch axis. |
| `pose-detection_onnxruntime_dynamic-384x288.py` | **local only.** As above, at 384x288. |

## Removed

`rtmdet-m-onnx-nms-deploy.py` and `rtmdet-m-onnx-no-mns-deploy.py` were referenced
by no identity and existed in no upstream tree; they were left over from the
removed TensorRT pipeline. The guard test now fails if an unreferenced config
reappears.
