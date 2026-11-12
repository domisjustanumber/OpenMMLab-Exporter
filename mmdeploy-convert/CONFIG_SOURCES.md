# Config provenance

Filenames in `model_cfgs/` and `deploy_cfgs/` are **upstream names wherever an
upstream file of that name exists**, so a missing or corrupted copy can be
re-fetched. Do not rename them.

Where a file is marked **local only** there is no upstream counterpart: it cannot
be re-fetched and must not be deleted as "unused". `tests/test_config_sources.py`
enforces that every config here is referenced by an identity in
`rtmdet_person/identity.py`, `yolox_person/identity.py`, `rtmw/identity.py`, `rtmo/identity.py`,
`rtmpose/identity.py` or `dwpose/identity.py`, and that every config an identity references exists.

Upstream refs match the pins in `Dockerfile.exporter`: mmdetection `v3.3.0`,
mmpose `v1.3.2`, and mmpretrain `1.2.0`. mmdeploy comes from the base image
(`MMDEPLOY_VERSION=main`).

## model_cfgs/

| File | Origin |
|---|---|
| `rtmdet_m_640-8xb32_coco-person.py` | Byte copy of mmpose's RTMPose person config. The backbone `init_cfg` keeps its upstream URL: the export does not read it (decision 0032). Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/rtmdet/person/rtmdet_m_640-8xb32_coco-person.py` |
| `rtmdet_nano_320-8xb32_coco-person.py` | Filename matches mmpose's RTMPose person config; content adapted locally. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py` |
| `rtmw-m_8xb1024-270e_cocktail14-256x192.py` | Copy of the mmpose RTMW training config. Changed: `_base_` uses `mmpose::`, and the val image prefix is `data/coco/val2017/`. The backbone `init_cfg` keeps its upstream URL: the export does not read it (decision 0032). Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py` |
| `rtmw-x_8xb704-270e_cocktail14-256x192.py` | Same, for `rtmw-x` 256x192. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb704-270e_cocktail14-256x192.py` |
| `rtmw-x_8xb320-270e_cocktail14-384x288.py` | Same, for `rtmw-x` 384x288. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb320-270e_cocktail14-384x288.py` |
| `rtmw-l_8xb1024-270e_cocktail14-256x192.py` | Copy of the mmpose RTMW-L training config. Changed: `_base_` uses `mmpose::`, and the val image prefix is `data/coco/val2017/`. The backbone `init_cfg` keeps its upstream URL: the export does not read it (decision 0032). Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py` |
| `rtmw-l_8xb320-270e_cocktail14-384x288.py` | Same, for `rtmw-l` 384x288. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py` |
| `rtmo-t_8xb32-600e_body7-416x416.py` | Copy of the mmpose RTMO body7 config. Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMW configs). The backbone `init_cfg` URL is unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmo/body7/rtmo-t_8xb32-600e_body7-416x416.py` |
| `rtmo-s_8xb32-600e_body7-640x640.py` | Copy of the mmpose RTMO body7 config. Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMW configs). The backbone `init_cfg` URL is unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmo/body7/rtmo-s_8xb32-600e_body7-640x640.py` |
| `rtmo-m_16xb16-600e_body7-640x640.py` | Copy of the mmpose RTMO body7 config. Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMW configs). The backbone `init_cfg` URL is unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmo/body7/rtmo-m_16xb16-600e_body7-640x640.py` |
| `rtmo-l_16xb16-600e_body7-640x640.py` | Copy of the mmpose RTMO body7 config. Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMW configs). The backbone `init_cfg` URL is unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmo/body7/rtmo-l_16xb16-600e_body7-640x640.py` |
| `rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py` |
| `rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py` |
| `rtmpose-m_8xb512-700e_body8-halpe26-256x192.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py` |
| `rtmpose-l_8xb512-700e_body8-halpe26-256x192.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-256x192.py` |
| `rtmpose-m_8xb512-700e_body8-halpe26-384x288.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. The upstream file loads the val images with the petrel (S3) backend (`backend_args`). The copy keeps it. If an export of this config reads the val pipeline, it needs a petrel client. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-384x288.py` |
| `rtmpose-l_8xb512-700e_body8-halpe26-384x288.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-384x288.py` |
| `rtmpose-x_8xb256-700e_body8-halpe26-384x288.py` | Copy of the mmpose RTMPose Halpe26 config (body8, family `rtmpose-halpe26`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/body8/rtmpose-x_8xb256-700e_body8-halpe26-384x288.py` |
| `rtmpose-t_8xb64-270e_coco-ubody-wholebody-256x192.py` | Copy of the mmpose DWPose student config (COCO-WholeBody and UBody, family `dwpose-wholebody133-ubody`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/rtmpose-t_8xb64-270e_coco-ubody-wholebody-256x192.py` |
| `rtmpose-s_8xb64-270e_coco-ubody-wholebody-256x192.py` | Copy of the mmpose DWPose student config (COCO-WholeBody and UBody, family `dwpose-wholebody133-ubody`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/rtmpose-s_8xb64-270e_coco-ubody-wholebody-256x192.py` |
| `rtmpose-m_8xb64-270e_coco-ubody-wholebody-256x192.py` | Copy of the mmpose DWPose student config (COCO-WholeBody and UBody, family `dwpose-wholebody133-ubody`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/rtmpose-m_8xb64-270e_coco-ubody-wholebody-256x192.py` |
| `rtmpose-l_8xb64-270e_coco-ubody-wholebody-256x192.py` | Copy of the mmpose DWPose student config (COCO-WholeBody and UBody, family `dwpose-wholebody133-ubody`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/rtmpose-l_8xb64-270e_coco-ubody-wholebody-256x192.py` |
| `rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py` | Copy of the mmpose DWPose student config (COCO-WholeBody and UBody, family `dwpose-wholebody133-ubody`). Only line 1 differs: `_base_` is `mmpose::_base_/default_runtime.py` instead of the relative path `../../../_base_/default_runtime.py`, which does not resolve outside the mmpose tree (as in the RTMO configs). The val image prefix and the backbone `init_cfg` URL are unchanged. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/wholebody_2d_keypoint/rtmpose/ubody/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py` |
| `yolox_nano_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `n`). Do not change it. Its `_base_` is the sibling `./yolox_tiny_8xb8-300e_humanart.py`, so the file keeps its upstream name. The test pipeline resizes to 416x416. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_nano_8xb8-300e_humanart.py` |
| `yolox_tiny_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `t`). Do not change it. Its `_base_` is the sibling `./yolox_s_8xb8-300e_humanart.py`. The test pipeline resizes to 416x416, not to the 640x640 of the upstream README. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py` |
| `yolox_s_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `s`). Do not change it. Its `_base_` list has only `mmdet::` entries. The t, m, l and x configs inherit from it, and n inherits from it through t. An edit changes the export keys of all six sizes (decision 0058). Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py` |
| `yolox_m_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `m`). Do not change it. Its `_base_` is the sibling `./yolox_s_8xb8-300e_humanart.py`. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` |
| `yolox_l_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `l`). Do not change it. Its `_base_` is the sibling `./yolox_s_8xb8-300e_humanart.py`. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_l_8xb8-300e_humanart.py` |
| `yolox_x_8xb8-300e_humanart.py` | Byte copy of the mmpose RTMPose YOLOX HumanArt config (family `yolox-person`, size `x`). Do not change it. Its `_base_` is the sibling `./yolox_s_8xb8-300e_humanart.py`. Original: `https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py` |

`rtmdet_m_640-8xb32_coco-person.py` inherits MMDetection's built-in full RTMDet-M
config through the `mmdet::` config registry (resolved from the pinned mmdet install).

## deploy_cfgs/

| File | Origin |
|---|---|
| `detection_onnxruntime_dynamic-320x320.py` | **local only.** `_base_` = mmdeploy `configs/mmdet/_base_/base_static.py`, a fixed `input_shape`, and a dynamic `batch_size` axis. Derived from mmdeploy's `configs/mmdet/detection/detection_onnxruntime_dynamic.py`, which carries no shape suffix. |
| `detection_onnxruntime_dynamic-416x416.py` | **local only.** As above, at 416x416. The YOLOX n and t sizes use it (decision 0058). |
| `detection_onnxruntime_dynamic-640x640.py` | **local only.** As above, at 640x640. |
| `pose-detection_onnxruntime_dynamic-256x192.py` | **local only.** 11 lines: `_base_` = mmdeploy `configs/mmpose/pose-detection_static.py` plus `input_shape`, `output_names=['simcc_x', 'simcc_y']` and a dynamic batch axis. |
| `pose-detection_onnxruntime_dynamic-384x288.py` | **local only.** As above, at 384x288. |
| `pose-detection_rtmw_onnxruntime_dynamic-256x192.py` | **local only.** 12 lines: the lines of `pose-detection_onnxruntime_dynamic-256x192.py` plus `opset_version=17` in `onnx_config`. Only `rtmw-wholebody133` uses it ([ADR-69KK](../decisions/entries/69KK-rtmw-opset-17.md)). |
| `pose-detection_rtmw_onnxruntime_dynamic-384x288.py` | **local only.** As above, at 384x288. |
| `pose-detection_rtmo_onnxruntime_dynamic-640x640.py` | **local only.** 4 lines: `_base_` = mmdeploy `configs/mmpose/pose-detection_rtmo_onnxruntime_dynamic.py` (keeps `dets` and `keypoints`, the dynamic batch axis and the in-graph NMS) plus `input_shape`. Derived from that file, which carries no shape suffix. |
| `pose-detection_rtmo_onnxruntime_dynamic-416x416.py` | **local only.** 4 lines: `_base_` = mmdeploy `configs/mmpose/pose-detection_rtmo_onnxruntime_dynamic.py` (keeps `dets` and `keypoints`, the dynamic batch axis and the in-graph NMS) plus `input_shape`. Derived from that file, which carries no shape suffix. |

## Removed

`rtmdet-m-onnx-nms-deploy.py` and `rtmdet-m-onnx-no-mns-deploy.py` were referenced
by no identity and existed in no upstream tree; they were left over from the
removed TensorRT pipeline. The guard test now fails if an unreferenced config
reappears.

`rtmdet_x_p6_4xb8-300e_coco*.py`, `rtmdet_l_convnext_b_4xb32-100e_coco*.py`,
`rtmdet_l_swin_b_4xb32-100e_coco*.py`, `rtmdet_l_swin_b_p6_4xb16-100e_coco*.py` and
`detection_onnxruntime_dynamic-1280x1280.py` were removed with the RTMDet X-P6,
L-ConvNeXt-B, L-Swin-B and L-Swin-B-P6 models: their checkpoints were only ever
hosted on the third-party `orange0-jp/orange-weights` GitHub releases, which
now 404 (as does `mim download`, which saves the 404 body as the .pth), and no
mirror with a matching hash could be found.

The seven `rtmdet_*_no-nms.py` raw-head configs were removed when detectors switched
to exporting from the upstream configs unchanged. They overrode `test_cfg` to neutralize
mmdeploy's in-graph NMS, but mmdeploy still baked in its default caps (pre-NMS top 5000,
200 boxes per class) because the deploy configs' `post_processing` sat at the top level,
where mmdeploy never reads it. The exporter now cuts the NMS tail off the graph instead
(`onnx_convert/nms_cut.py`); everything the raw-head configs changed lay after that cut, so
the cut graphs are bit-identical with or without them. The unread `post_processing`
blocks were removed from the detection deploy configs at the same time.

The five COCO-80 shims `rtmdet_{tiny,s,m,l,x}_8xb32-300e_coco.py` were removed with the
COCO-80 `rtmdet` family: the exporter ships only the person-only detectors
([ADR-T05Z](../decisions/entries/T05Z-person-detectors-and-nms-cut.md)).
