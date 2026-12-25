# Model intake: rtmpose-coco17-body7

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`3d4fa6a97fed37bb2ad4e937dc3db4700326ac21`. The instruction text of the template is not copied.
Each table and each pre-filled row of the template is here, in the template order.

**State: draft.** The ONNX files do not exist yet. Each row that needs a graph, a score-map fit or a
parity run has the verdict `unverified` and names the run. The other rows have their evidence.

**Notation of this intake.** Each upstream citation is a GitHub permalink at the full SHA of the
release tag of its repo:

| Upstream | Release | SHA |
|---|---|---|
| open-mmlab/mmpose | `v1.3.2` | `5408bc76f5b848cf925a0d1857899011d8c5b497` |
| open-mmlab/mmcv | `v2.1.0` | `57c4e25e06e2d4f8a9357c84bcd24089a284dc88` |
| open-mmlab/mmengine | `v0.10.3` | `02f80e8bdd38f6713e04a872304861b02157905a` |

The export image `openmmlab-exporter-v2:df-626f75c0e9cd` installs mmpose 1.3.2, mmcv 2.1.0 and
mmengine 0.10.3 (OpenMMLab-Exporter ADR-Z73T). The comparison of the configs in the image with the
upstream files is `to run`.

**The seven configs.** A row that cites a config line cites the `m-256` config. The cited value is the
same in each size, unless the row says otherwise. A script compared the codec, the data preprocessor, the
head type, the `val_pipeline` and the input size of the seven upstream files (2026-12-25).

Each exporter citation is a permalink at the exporter commit
`1799f316f944e1cf36aaa2814108b629b265670d` of the branch `dom/more-models` of OpenMMLab-Exporter.

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/keypoint_detectors/rtmpose/coco17/rtmpose-coco17-body7-{t,s,m-256,l-256,m-384,l-384,x}_b{1,2,3,6}_{fp32,fp16}.onnx` (56 files) | `missing` (`to run`: the export) |
| Input B of the batch-conversion check | `batch/inputs/<size>.npy` of this payload | `missing` (the writer code makes it after the export) |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py`: codec [L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47), model [L50-L97](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L50-L97), `val_pipeline` [L135-L140](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L135-L140). The other sizes: row Header. | `found` |
| The upstream preprocessing code | `LoadImage` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)), `GetBBoxCenterScale` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52), [L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L77)), `bbox_xyxy2cs` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), `get_warp_matrix` ([L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)), `TopdownAffine` ([L56-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L118)), `PackPoseInputs` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | `RTMCCHead.predict` ([L163-L246](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L163-L246)), `SimCCLabel.decode` ([L170-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L170-L198)), `get_simcc_maximum` ([L41-L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L99)), `TopdownPoseEstimator.add_pred_to_datasample` ([L122-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L122-L159)). | `found` |
| One reference output of the upstream library on a known image | `parity/<size>.<precision>.npz` of this payload | `missing` (`to run`: parity) |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training sets: [L293-L372](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L293-L372) and [L377-L387](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L377-L387). The start checkpoints: row LC4. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `rtmpose-coco17-body7` |
| Sizes | `t`, `s`, `m-256`, `l-256` (input 256 x 192), `m-384`, `l-384`, `x` (input 384 x 288) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `dom/more-models` |
| Exporter commit | `1799f316f944e1cf36aaa2814108b629b265670d` (the family values; the export commit is `to run`) |
| Upstream library and version | mmpose 1.3.2, with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8) |
| Upstream config (file path, and upstream commit or release) | mmpose at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`): the table **Configs and checkpoints** |
| skellyspecs commit of the spec text that you read | `3d4fa6a97fed37bb2ad4e937dc3db4700326ac21` |
| skellytracker commit of the package that you ran | `76a96fe17732ebdcd45836c2fee7b4e7a1da25d6` (the schema draft and the keypoint block; the other runs are `to run`) |
| Spec version that you read | `2.0.0` |
| Date | 2026-12-25 |

**Configs and checkpoints.** Each checkpoint is at `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/`.

| Size | Config | Checkpoint | SHA-256 |
|---|---|---|---|
| `t` | [`rtmpose-t_8xb256-420e_body8-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb256-420e_body8-256x192.py) | `rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth` | `026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f` |
| `s` | [`rtmpose-s_8xb256-420e_body8-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb256-420e_body8-256x192.py) | `rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth` | `acd4a1efd8f01669cadd699ce0cceeebfc0f57a008074858e0d3063110c73c94` |
| `m-256` | [`rtmpose-m_8xb256-420e_body8-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py) | `rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth` | `e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2` |
| `l-256` | [`rtmpose-l_8xb256-420e_body8-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-256x192.py) | `rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth` | `4dba18fc4632f9a2abe11469c31b626311b7cc266170e21008d7c5bd2933e414` |
| `m-384` | [`rtmpose-m_8xb256-420e_body8-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-384x288.py) | `rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth` | `65e718c4ccb6af9b7b62168e2a63b6450a060192b3b04b5706d3c7b466245be3` |
| `l-384` | [`rtmpose-l_8xb256-420e_body8-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-384x288.py) | `rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth` | `3f5a14373b1937149765719f02a3033ad904782baf022e83559a077273e3c584` |
| `x` | [`rtmpose-x_8xb256-700e_coco-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py) | `rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth` | `71d7b7e957646a52c504bdaff511dfa37813f99b7725378c5530ba6eeaaab200` |

**ONNX files.** `to run`: one row for each file after the export.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `to run` | `to run` | `to run` | `to run` | `to run` | `to run` |

## Property table

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Exporter code: the export names the input `input`. | `common.input` | `input.name: input` | `unverified` | `to run`: the export. Expected: `exact`. |
| G2 | Input dtype | Exporter code: float32 I/O for each precision (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `unverified` | `to run`: the export. Expected: `exact`. |
| G3 | Input layout | mmpose gives NCHW to the model (row T11). | `common.input` | `not used` | `unverified` | `to run`: the export. Expected: `exact`. |
| G4 | Input dims for each size | The codec input size: `(192, 256)` for `t`, `s`, `m-256`, `l-256`, `(288, 384)` for `m-384`, `l-384`, `x` (w, h). | `common.sizes_and_artifacts`, `common.input` | `input.shape: [-1, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`); `[-1, 3, 384, 288]` (`m-384`, `l-384`, `x`) | `unverified` | `to run`: the export. Expected: `exact`. |
| G5 | Output 0: name, dtype and shape | `RTMCCHead.forward` returns `pred_x`, `pred_y` (row D1). The bins are the input side x `simcc_split_ratio` 2.0 ([L45](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L45)). | `common.outputs` | `simcc_x`, float32, `[3, 17, 384]` (`t`, `s`, `m-256`, `l-256`) and `[3, 17, 576]` (`m-384`, `l-384`, `x`) | `unverified` | `to run`: the export. Expected: `exact`. |
| G5b | Output 1: name, dtype and shape (added row) | As row G5. | `common.outputs` | `simcc_y`, float32, `[3, 17, 512]` (`t`, `s`, `m-256`, `l-256`) and `[3, 17, 768]` (`m-384`, `l-384`, `x`) | `unverified` | `to run`: the export. Expected: `exact`. |
| G6 | Batch of each file | Exporter code: one static graph for each batch. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3` | `unverified` | `to run`: the export. Expected: `exact`. |
| G6a | Batch axis | Dim 0 of the input and of each output. | `common.batching` | `not used` | `unverified` | `to run`: the export. Expected: `exact`. |
| G6b | Batch conversion | `to run`: the batch-conversion check. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `unverified` | `to run`: the export. Expected: `exact`. |
| G7 | I/O dtype for each precision | As row G2. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `unverified` | `to run`: the export. Expected: `exact`. |
| G8 | Normalization inside the graph | The upstream normalizes in the data preprocessor, outside the model ([L52-L56](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L52-L56)). The export wraps `head(extract_feat(x))` ([`topdown_simcc.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/topdown_simcc.py)). | `pre.normalize` | `input.normalization: imagenet` (the host normalizes; row T10) | `unverified` | `to run`: the export. Expected: `exact`. |
| G9 | NMS or TopK inside the graph | The model has no NMS and no TopK. | `post.object.decode` | `not used` (no object role) | `unverified` | `to run`: the export. Expected: `exact`. |
| G9a | Parameters of the NMS inside the graph | No object role (row F2). | `post.object.selection.none` | `not used` | `exact` | none |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "rtmpose-coco17-body7"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/__init__.py)). `{family}-{group}`; the user approved the name on 2026-12-25, through the coordinating skellytracker session. | `common.identity` | `model_id: rtmpose-coco17-body7` | `exact` | none |
| F2 | `role` | `type='TopdownPoseEstimator'` ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L51)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.identity` | `role: [keypoint_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size letter, with the input height when a letter has two input sizes. The sizes differ in `deepen_factor`, `widen_factor`, the channel counts, the input size, `sigma`, the training settings and the start checkpoint (a `diff` of the upstream files, 2026-12-25). | `common.sizes_and_artifacts` | `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x` | `exact` | none |
| F4 | One contract for all sizes | The seven configs have the same pipeline, normalization, codec type, split ratio and keypoint count (section Notation, "The seven configs"). | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `keypoint` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `rtmpose-coco17-body7-<size>_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "RTMPose Body (COCO 17)"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.identity` | `display_name: RTMPose Body (COCO 17)` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `LoadImage` ([L136](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L136)) is a `LoadImageFromFile` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)): `color_type='color'`, `imdecode_backend='cv2'` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)), default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `GetBBoxCenterScale` and `TopdownAffine(input_size=codec['input_size'])` ([L137-L138](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L137-L138)). `TopdownAffine` warps the box with `cv2.warpAffine` ([L104-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L104-L118)). | `common.input`, `pre.resize.affine_crop` | `input.resize.method: affine_crop` | `exact` | none |
| T3 | Target size `[height, width]` | `input_size` is (w, h): `(192, 256)` ([L43](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L43)) for `t`, `s`, `m-256`, `l-256` and `(288, 384)` for `m-384`, `l-384`, `x` (row Header, the config of each size); `w, h = self.input_size` ([L85](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L85)). | `common.input`, `common.sizes_and_artifacts` | `sizes.<size>.input.resize.target_size`: `[256, 192]` (`t`, `s`, `m-256`, `l-256`); `[384, 288]` (`m-384`, `l-384`, `x`) | `exact` | none |
| T4 | Scale factor | `bbox_xyxy2cs`: `scale = (x2 - x1, y2 - y1) * padding`, `center = (x1 + x2, y1 + y2) * 0.5` ([L66-L67](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L66-L67)); `_fix_aspect_ratio` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70), called at [L89-L90](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L89-L90)); `get_warp_matrix(center, scale, rot=0, output_size=(w, h))` ([L108](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L108); [L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)). | `pre.resize.affine_crop` | the matrix `M` of the section from the expanded, aspect-fixed box | `exact` | none. The parity run checks the crop. |
| T4a | Rounding of the scaled size | `affine_crop` warps to the fixed `input_size`. No size is rounded. | `pre.resize.letterbox` | `not used` | `exact` | none |
| T4b | Arithmetic of the scale and the offsets | `get_warp_matrix` stores the three points as float32 and calls `cv2.getAffineTransform` ([L432-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L432-L434)); `inference_topdown` makes float32 boxes ([L167-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L167-L176)). | `pre.resize.affine_crop` | the section arithmetic | `exact` | none. The parity run checks the crop. |
| T5 | Position of the image on the canvas | `affine_crop` centres the crop with `M` (row T4). | `pre.resize.letterbox` | `not used` | `exact` | none |
| T5a | `fit` geometry | The method is `affine_crop`. | `pre.resize.fit` | `not used` | `exact` | none |
| T6 | Border value, for each channel | `cv2.warpAffine(results['img'], warp_mat, warp_size, flags=cv2.INTER_LINEAR)` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): no `borderMode` and no `borderValue`, so `BORDER_CONSTANT` and 0 in each channel. | `pre.resize.affine_crop` (`crop_policy.pad_value`) | `crop_policy.pad_value: 0` | `exact` | none |
| T7 | Interpolation filter, and no antialias | `flags=cv2.INTER_LINEAR` ([L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L118)); `use_udp=False` by default ([L46](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L46)), and the config does not set it. | `pre.resize.interpolation` | `interpolation: linear` | `exact` | none |
| T7a | Resize call and its pixel-centre convention | `cv2.warpAffine` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): pixel centres at integer coordinates. The inverse has no 0.5 offset (row D11). | `pre.resize.affine_crop`, `pre.resize.interpolation` | `cv2.warpAffine` convention | `exact` | none. The parity run checks the crop. |
| T7b | Dtype of the image when the upstream warps it | `to_float32=False` ([L54](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54)); `TopdownAffine` warps the uint8 array; the cast comes later ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | `exact` | none |
| T8 | Crop policy | `GetBBoxCenterScale.__init__(self, padding: float = 1.25)` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52)); the `val_pipeline` gives no argument ([L137](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L137)). `_fix_aspect_ratio` grows the short side to `w / h` of `input_size` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70)). | `pre.resize.affine_crop` | `crop_policy: {expand_ratio: 1.25, maintain_aspect_ratio: true, pad_value: 0}` | `exact` | none |
| T8a | The person box of the crop: format and coordinate space (added row) | `inference_topdown(..., bbox_format='xyxy')` ([L134-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134-L176)); `bbox_xyxy2cs` takes `x1, y1, x2, y2` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), in source pixels. | `pre.resize.affine_crop` | `not used` (the section takes the box centre and size) | `exact` | none. The package takes an `xyxy` box (`roi_from_box`). |
| T9 | Channel order of the tensor that the model consumes | `bgr_to_rgb=True` ([L56](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L56)); mmengine swaps the channels before the normalization ([L262-L263](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L262-L263)). | `common.input`, `pre.normalize` | `input.color_format: rgb` | `exact` | none |
| T10 | Normalization for each precision | `mean=[123.675, 116.28, 103.53]`, `std=[58.395, 57.12, 57.375]` ([L54-L55](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L54-L55)); float32 `mean` and `std` ([L227-L230](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L227-L230)), the cast ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)) and `(x - mean) / std` ([L275](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L275)). The same for each precision (row G2). | `pre.normalize` | `input.normalization: imagenet` | `exact` | none |
| T11 | Layout change and cast to `input.dtype` | `PackPoseInputs` ([L139](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L139)) calls `image_to_tensor` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)), `permute(2, 0, 1)` ([L32](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L32)); the cast to float32 ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `common.input` | NCHW float32 | `exact` | none |
| T12 | Order of the steps | load (BGR uint8) → box to centre and scale → aspect step → warp (uint8) → CHW → BGR to RGB ([L262-L263](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L262-L263)) → float32 → `(x - mean) / std` ([L275](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L275)). | `pre.normalize` | the warp, then the normalization | `exact` | none. The layout change and the channel swap change no value. |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of output `simcc_x` | The x classification vectors of `RTMCCHead.forward` ([L161](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L161)). | `common.outputs` | `semantic: simcc_x` | `exact` | none |
| D1b | Semantic of output `simcc_y` (added row) | The y classification vectors ([L161](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L161)). | `common.outputs` | `semantic: simcc_y` | `exact` | none |
| D2 | Fields of a detection row and box format | No object role (row F2). | `post.object.outputs` | `not used` | `exact` | none |
| D3 | Box space | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D4 | Selection | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D5 | Score activation | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D6 | Score source and class source | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D7 | Thresholds | No object role. | `post.object.selection.nms` | `not used` | `exact` | none |
| D8 | Threshold comparison | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D9 | Row limits | No object role. | `post.object.selection.none` | `not used` | `exact` | none |
| D10 | Classes | No object role. | `post.object.decode` | `not used` | `exact` | none |
| D11 | Unprojection to the source image | `keypoints / input_size * input_scale + input_center - 0.5 * input_scale` ([L150-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L150-L156)): `M^-1` with no 0.5 offset. The decode gives model-input pixels: `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.unprojection`, `pre.resize.affine_crop` (Inverse), `post.keypoint.decode.simcc` | the `affine_crop` Inverse | `exact` | none. mmpose computes the closed form in float32; it differs from the Inverse of `M` only by float32 rounding. |
| D12 | Box clamp and box-size filter | No object role. | `post.object.decode` | `not used` | `exact` | none |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | `type='TopdownPoseEstimator'` ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L51)); the test set reads detector boxes (`bbox_file`, [L496-L497](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L496-L497)). | `post.keypoint.schema` | `estimator_type: top_down` | `exact` | none |
| K2 | `point_names` in native output order | The meta `configs/_base_/datasets/coco.py`: `keypoint_info` ids 0 to 16 ([L13-L128](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L13-L128)); `out_channels` is 17 ([L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L77)). `POINT_NAMES` of the exporter ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)) are these names in order. | `post.keypoint.schema` | the 17 names, `nose` … `right_ankle` | `exact` | none |
| K3 | Skeletons | `skeleton_info` of the meta: 19 links ([L129-L173](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L129-L173)). `LINKS` of the exporter are these links in order. | `post.keypoint.schema` | one skeleton `{name: body, edges: [19 name pairs]}` | `exact` | none. The skeleton name `body` is an exporter choice. |
| K4 | Output geometry, decode method and its parameters | Codec `SimCCLabel`, `simcc_split_ratio=2.0`, `normalize=False`, `use_dark=False` ([L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47)). `decode` calls `get_simcc_maximum` ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)), then `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.keypoint.schema`, `post.keypoint.decode.simcc` | `geometry: 2d`, `decode: {method: simcc}` | `exact` | none. The spec scale `input_width / X_bins` is 192 / 384 = 0.5 px, which is `1 / simcc_split_ratio`. |
| K5 | Keypoint axis and keypoint count | `out_channels` is 17 ([L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L77)). The graph read is `to run`. | `post.keypoint.schema` | `keypoint_axis` and `keypoint_count` omitted: the defaults are `1` and `len(point_names)` = 17 | `unverified` | `to run`: the export. Expected: `exact`. |
| K6 | Bottom-up row alignment | A top-down model (row K1). | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No detection output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score: its source, and its activation | `get_simcc_maximum(..., apply_softmax=False)` ([L41-L44](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L44)), called with no softmax ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)): `np.argmax` of each axis ([L90-L91](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L90-L91)), the smaller raw peak ([L96](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L96)), location `-1` for a score `<= 0` ([L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L99)). | `post.keypoint.decode.simcc` | `decode: {method: simcc}`; the score rule of Behaviour | `exact` | none |
| K10 | Overlay (optional) | A value that the exporter chooses (`keypoint_block` of [`rtmpose.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose.py)): the RTMW body colours. | `post.keypoint.overlay` | skeleton `body`, `keypoint_color: [0, 183, 235]`, one part `body` with `edge_color: [0, 200, 83]` and no `edges` | `exact` | none |
| K11 | Landmark schema | `new`. The convention is `dataset_name='coco'` of the meta ([L2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L2)). The registry of skellytracker `76a96fe1` has only `COCO_WholeBody`. | `post.keypoint.schema`, `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `landmark_schema: COCO17` | `exact` | none. The draft is `landmark_schemas/COCO17.yaml` of this payload. The canonical mapping has the definitions of `COCO_WholeBody` for the same points. |
| K12 | Score map | The fit procedure `score-map-fit-v1` for each of the seven sizes. The labelled set is COCO 2017 val person keypoints. The configs name no COCO val file for the training. | `post.keypoint.score_map` | `sizes.<size>.score_map` | `near-miss` | "Fit procedure" step 3 states when a part is labelled only for `COCO_WholeBody`, not for `COCO17`. The rule changes the fit set, so it can change `a` and `b`. The proposal draft is with the coordinating skellytracker session. The fit on the b3 files is `to run`. |

### License

The dataset licenses are the records of the landed `rtmw-wholebody133` sidecar, from the license
research of 2026-11-06 (OpenMMLab-Exporter ADR-6HJD). This intake did not read the license pages again.
All sizes share one list. The list is the union of the datasets of each size.

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.license` | `license: {model, training_data: [8 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); read on 2026-11-06). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none |
| LC3 | The datasets of the training run | COCO 2017 person keypoints, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18 ([L293-L372](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L293-L372), [L377-L387](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L377-L387)). Size `x`: the only upstream config trains on COCO only ([L190-L197](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py#L190-L197)). The upstream README marks the checkpoint `*` ([L218](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L218)), and `*` is a model that trained on the 7 datasets ([L200-L207](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L200-L207)). The file name says `body7`. | `common.license` | 7 entries with `use: training` | `exact` | none. For size `x`, the config and the checkpoint disagree upstream. The README and the file name support the 7 datasets. The list is the union, so it is the same for each reading. |
| LC4 | The datasets of each start checkpoint | The backbone `init_cfg` ([L68-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L68-L73)): `t` `cspnext-tiny_udp-body7_210e-256x192-a3775292_20230504.pth`; `s` `cspnext-s_udp-body7_210e-256x192-8c9ccbdb_20230504.pth`; `m-256` `cspnext-m_udp-body7_210e-256x192-e0c9327b_20230504.pth`; `l-256` `cspnext-l_udp-body7_210e-256x192-5e9558ef_20230504.pth`; `m-384` `cspnext-m_udp-body7_210e-384x288-b9bc2b57_20230504.pth`; `l-384` `cspnext-l_udp-body7_210e-384x288-b15bc30d_20230504.pth`; `x` `cspnext-x_udp-body7_210e-384x288-d28b58e6_20230529.pth`. The README marks each `cspnext-*_udp-body7` checkpoint `*` ([L433-L439](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L433-L439)): the 7 datasets. The `cspnext` configs of the sizes tiny to l start from an ImageNet-1k checkpoint (`m`: [L64-L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/pretrain_cspnext_udp/cspnext-m_udp_8xb256-210e_coco-256x192.py#L64-L68)). | `common.license` | `ImageNet-1k (ILSVRC 2012)`, `use: pretraining` | `exact` | none. mmpose has no config for `cspnext-x_udp-body7`, so the ImageNet start of size `x` is not stated upstream. The other sizes put ImageNet-1k in the list. |
| LC5 | License of each dataset | The license pages read on 2026-11-06, as the `url` of each entry gives. SPDX License List 3.29.0. | `common.license` | the 8 `license` objects of the sidecar | `exact` | none |
| LC6 | Each `unknown` value and its reason | `id: unknown` with `unknown_reason` for AI Challenger (human keypoint), CrowdPose, sub-JHMDB, Halpe-FullBody. Each reason names the sources and the date of the research. | `common.license` | 4 license objects `unknown` with `unknown_reason` | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/sidecar/writer.py) `build`. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0-alpha.1"`, quoted by the dumper. | `format.versioning` | `schema_version: "2.0.0-alpha.1"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build` with `score_maps`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx`, `score_map` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The writer writes no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `to run`: `load_sidecar` and `check_sidecar` on the written sidecar. | `format.composition` | spec keys only | `unverified` | `to run`: the sidecar. Expected: `exact`. |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check`. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source.name: openmmlab-exporter`; `source.version` is `to run` | `unverified` | `to run`: the sidecar. Expected: `exact`. |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/keypoint_detectors/rtmpose/coco17"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/families/rtmpose_coco17_body7/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/keypoint_detectors/rtmpose/coco17/rtmpose-coco17-body7.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/1799f316f944e1cf36aaa2814108b629b265670d/openmmlab_exporter/export/chain.py) writes the files to `FOLDER`. | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Person boxes | `bbox_file='data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json'` ([L496-L497](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L496-L497)) | none | `not used` | `out of scope` | An upstream person detector gives the boxes. The box is the input of the contract (`estimator_type: top_down`). |
| X2 | Metrics of the evaluator | `CocoMetric` ([L546-L548](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L546-L548)). | none | `not used` | `out of scope` | The evaluator reads the final keypoints, after the contract. |
| X3 | Flip test | `test_cfg=dict(flip_test=True)` ([L97](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L97)). `TopdownPoseEstimator.predict` runs a second pass on `inputs.flip(-1)` ([L102-L104](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L102-L104)); `RTMCCHead.predict` flips it back and averages ([L193-L208](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L193-L208)). | none | `not used` | `out of scope` | A test-time augmentation that runs the contract two times and combines the results (skellytracker ADR-R6J9). Parity and the score-map fit run with `flip_test=False`. |
| X4 | `keypoints_visible` | The codec does not set `decode_visibility` ([L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47); default `False`, [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L76)). `add_pred_to_datasample` sets `keypoints_visible` to the keypoint score ([L157-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L157-L159)). | none | `not used` | `out of scope` | A value that the upstream decode computes in addition to the final outputs. It changes no final output (skellytracker ADR-R6J9). |

## The sidecar, validation, parity, batch check

`to run`. These sections follow the template after the export.

## Proposals and reference files

**Proposals.**

| Intake rows | Issue, and its spec PR (or `none yet`) | Proposed section ID | New or changed section | Depends on |
|---|---|---|---|---|
| K12 | none yet | `post.keypoint.score_map` | changed: "Fit procedure" steps 1 and 3 | none |

The exporter has no host code.

## Final verdict

| Item | Value |
|---|---|
| Verdict | `pending` |
| Batch conversion | `to run` |
| Reason (one sentence) | Row K12 is a `near-miss`, and the export, the score-map fit and the parity run are not done. |
| Missing evidence and runs | the graph rows G1 to G9, K5, Y6 and Y7; the fit of row K12 |
| `out of scope` rows to tell the user | X1, X2, X3 (flip test), X4 (`keypoints_visible`) |
| Notes and questions to the maintainer | Row LC3: the upstream config of size `x` disagrees with its README row and its file name. |
