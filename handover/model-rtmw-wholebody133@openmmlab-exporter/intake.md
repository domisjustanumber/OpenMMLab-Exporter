# Model intake: rtmw-wholebody133

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`0901233bcf57c23a8c957056264ebf3a6115245b`. The instruction text of the template is not copied.
Each table and each pre-filled row of the template is here, in the template order.

**Notation of this intake.** Each upstream citation is a GitHub permalink at the full SHA of the
release tag of its repo:

| Upstream | Release | SHA |
|---|---|---|
| open-mmlab/mmpose | `v1.3.2` | `5408bc76f5b848cf925a0d1857899011d8c5b497` |
| open-mmlab/mmcv | `v2.1.0` | `57c4e25e06e2d4f8a9357c84bcd24089a284dc88` |
| open-mmlab/mmengine | `v0.10.3` | `02f80e8bdd38f6713e04a872304861b02157905a` |

The export image `openmmlab-exporter-v2:df-626f75c0e9cd` installs mmpose 1.3.2, mmcv 2.1.0 and
mmengine 0.10.3 (OpenMMLab-Exporter ADR-Z73T). On 2026-12-03, the SHA-256 of each cited upstream
module in the image equalled the SHA-256 of the same file at the SHA of the table:
`datasets/transforms/loading.py`, `topdown_transforms.py`, `common_transforms.py`,
`datasets/transforms/formatting.py`, `structures/bbox/transforms.py`, `rtmw_head.py`... of mmpose
(the full list: `apis/inference.py`, `codecs/simcc_label.py`, `codecs/utils/post_processing.py`,
`models/heads/coord_cls_heads/rtmcc_head.py`, `models/pose_estimators/topdown.py`,
`models/pose_estimators/base.py`, `models/data_preprocessors/data_preprocessor.py`);
`transforms/loading.py` and `image/io.py` of mmcv; `model/base_model/data_preprocessor.py` of
mmengine. The config `rtmw-m_8xb1024-270e_cocktail14-256x192.py` in the image (`.mim/configs`) has
the SHA-256 of the upstream file (`76080867…`, checked on 2026-12-08). Thus each permalink shows the code that ran.

Each exporter citation is a permalink at the exporter commit
`c5508669ec400991556a856e875b4e1b2d57c9b7` of the branch `v2` of OpenMMLab-Exporter. Later commits
of the branch add only the decision text and the hand-over payload. Each `ADR-<ID>` of
OpenMMLab-Exporter is the file `decisions/entries/<ID>-*.md` at that commit or later on `v2`.

**This version.** This is a new export of the family by the rebuild of OpenMMLab-Exporter (branch
`v2`, the first run of the exporter guide of skellyspecs). It replaces version 7 (size `l-256`, no
response); version 6 is the landed version. It has one size, `m` (OpenMMLab-Exporter ADR-M007), the
size that the built-in pipeline `yolox-rtmw-wholebody` pins. The new ONNX files change each SHA-256,
and the score map is a new fit on the new files. The skeleton and the overlay equal the landed
example (OpenMMLab-Exporter ADR-XG3E item 5).

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133-m_b{1,2,3,6}_{fp32,fp16}.onnx` (8 files). One run of the export chain made all of them (OpenMMLab-Exporter ADR-1MZ7, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs/m.npy` of this bundle: shape `[6, 3, 256, 192]`, float32. The first person of the first 6 images with a person of the standard parity set, made by `preprocess_image` of the skellytracker package on the sidecar (https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/inputs.py `input_b`; OpenMMLab-Exporter ADR-XG3E item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py`: codec [L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53), model [L56-L117](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L56-L117), `val_pipeline` [L157-L162](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L157-L162). | `found` |
| The upstream preprocessing code | `LoadImage` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)), `GetBBoxCenterScale` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52), [L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L77)), `bbox_xyxy2cs` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), `get_warp_matrix` ([L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)), `TopdownAffine` ([L56-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L118)), `PackPoseInputs` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | `RTMWHead.predict` ([L197-L244](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L197-L244)), `SimCCLabel.decode` ([L170-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L170-L198)), `get_simcc_maximum` ([L41-L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L99)), `TopdownPoseEstimator.add_pred_to_datasample` ([L122-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L122-L159)). | `found` |
| One reference output of the upstream library on a known image | `parity/m.fp32.npz` and `parity/m.fp16.npz` of this bundle: the upstream final keypoints and scores of 53 persons, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_upstream.py) in the export image (the mmpose top-down pipeline and `model.predict` with `flip_test=False`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training config: `train_datasets` and `train_dataloader` ([L559-L574](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L559-L574)). The start checkpoint: the backbone `init_cfg` ([L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L72-L77)). The license pages of the datasets: row LC5. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `rtmw-wholebody133` |
| Sizes | `m` (input 256 x 192) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `v2` |
| Exporter commit (`git rev-parse HEAD` in the exporter repo, or `none (no git repo)`) | `c5508669ec400991556a856e875b4e1b2d57c9b7` (the code, the sidecar values, the score-map fit and the parity scripts). A later commit of `v2` adds the parity results to OpenMMLab-Exporter ADR-537T and the hand-over payload; the manifest field `source_commit` names it. |
| Upstream library and version | mmpose 1.3.2, with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8) |
| Upstream config (file path, and upstream commit or release) | mmpose `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py` at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`). Checkpoint `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256 `6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf` (OpenMMLab-Exporter ADR-M007). |
| skellyspecs folder that you read (normally `../freemocap/skellyspecs`) | `../freemocap/skellyspecs` |
| skellyspecs commit of the spec text that you read | `0901233bcf57c23a8c957056264ebf3a6115245b` (`git status --porcelain` lists no file that this intake read) |
| skellytracker commit of the package that you ran | `d6da1085addc7507b9718bf2d2292cc6808648cf` (the package in the exporter environment: each file equals the file of this commit). The batch check ran in the checkout at `68c30652` (section Batch conversion check); the commits between change only the model sources and the catalogs. |
| Spec version that you read | `2.0.0` |
| Date | 2026-12-08 |

**ONNX files.** The b1, b2 and b6 files are verification-only. Each SHA-256 equals the record of
`lineage.json` and the record of `batch/report.json`. The folder is
`exports/detectors/keypoint_detectors/rtmw/wholebody133/` of the exporter.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `rtmw-wholebody133-m_b1_fp32.onnx` | `m` | 1 (verification batch) | fp32 | verification-only | `ebef13299bb94305b314dbb2e7821d9b6e4aa73a703ab995441fbf22bf7a6107` |
| `rtmw-wholebody133-m_b2_fp32.onnx` | `m` | 2 (verification batch) | fp32 | verification-only | `31513192a8604677dae5714a599477fbd2f42a9d523774e5f8506042b23413cc` |
| `rtmw-wholebody133-m_b3_fp32.onnx` | `m` | 3 | fp32 | published | `a4217e059956eba4f0efc7aa23528fb98188fa2509bf05341d61f44a1056313b` |
| `rtmw-wholebody133-m_b6_fp32.onnx` | `m` | 6 (verification batch) | fp32 | verification-only | `4264440889b7bf47860558c7262197a4b04d5546a0eaf597a9a8465ed25f249c` |
| `rtmw-wholebody133-m_b1_fp16.onnx` | `m` | 1 (verification batch) | fp16 | verification-only | `35e432e3d976c20b81756ccc0d26e2f8d27cd41f767739bba15c351da5707f4b` |
| `rtmw-wholebody133-m_b2_fp16.onnx` | `m` | 2 (verification batch) | fp16 | verification-only | `11acd3accc580f80111c89a766e42b4a33f6a5fdb83f465ee8a768f10a9572b1` |
| `rtmw-wholebody133-m_b3_fp16.onnx` | `m` | 3 | fp16 | published | `f7548b60b4742fa2dd0697dee45bc78d12d548bc4481760ee3ea5a84be403715` |
| `rtmw-wholebody133-m_b6_fp16.onnx` | `m` | 6 (verification batch) | fp16 | verification-only | `ad7d9722fffced72f7629be0c920522244d86b6fb8bd98c548587b819e07ce25` |

## Property table

**Graph read.** The graph rows read the two b3 files with `onnx` 1.22.0 (the onnx of skellytracker
`d6da108`) on 2026-12-08: the input, the outputs, the consumers of the input, the producers of the
outputs and the op counts. The batch-conversion check read the b1, b2 and b6 files.

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Graph read: the one input of each file is `input`. | `common.input` | `input.name: input` | `exact` | none |
| G2 | Input dtype | Graph read: `input` is `FLOAT` in both files. In the fp16 file, the consumer of `input` is the `Cast` node `input_cast_to_/backbone/stem/stem.0/conv/Conv` (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `exact` | none |
| G3 | Input layout | Graph read: `input` is `[3, 3, 256, 192]` (NCHW). No conversion: the `torch.onnx.export` of the mmpose model gives NCHW. | `common.input` | `not used` | `exact` | none |
| G4 | Input dims for each size | Graph read: `[B, 3, 256, 192]`, each dim a static `dim_value`. | `common.sizes_and_artifacts`, `common.input` | `sizes.m.input.shape: [-1, 3, 256, 192]` | `exact` | none |
| G5 | Output 0: name, dtype and shape | Graph read: `simcc_x`, `FLOAT`, `[B, 133, 384]`; 384 = 192 x `simcc_split_ratio` 2.0 ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L51)). The producer is `/head/cls_x/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[0]: {name: simcc_x, dtype: {fp32: float32, fp16: float32}, semantic: simcc_x}`; `output_shapes[0]: [3, 133, 384]` | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `simcc_y`, `FLOAT`, `[B, 133, 512]`; 512 = 256 x 2.0. The producer is `/head/cls_y/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[1]: {name: simcc_y, dtype: {fp32: float32, fp16: float32}, semantic: simcc_y}`; `output_shapes[1]: [3, 133, 512]` | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name (OpenMMLab-Exporter ADR-1MZ7). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis | Graph read: dim 0 of `input`, `simcc_x` and `simcc_y`. `batch/report.json` V3 changed only dim 0, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 6 tuples, V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `simcc_x` and `simcc_y` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the input goes to the stem `Conv` (fp32) or to a `Cast` and then the stem `Conv` (fp16). The graph has 0 `Sub` nodes; no `Div` or `Mul` reads the input. The upstream normalizes in the data preprocessor, outside the model ([L58-L62](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L58-L62)); the export wraps `head(extract_feat(x))` (OpenMMLab-Exporter ADR-M007 item 10). | `pre.normalize` | `input.normalization: imagenet` (the host normalizes; row T10) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. | `post.object.decode` | `not used` (no object role) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No NMS. | `post.object.selection.none` | `not used` | `exact` | none |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "rtmw-wholebody133"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/__init__.py)). `{family}-{group}` with the group `wholebody133` (133 keypoints, [L4](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L4)). | `common.identity` | `model_id: rtmw-wholebody133` | `exact` | none |
| F2 | `role` | `type='TopdownPoseEstimator'` ([L57](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L57)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.identity` | `role: [keypoint_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size name is `m` (`rtmw-m_…`); mmpose 1.3.2 has one `m` checkpoint, with the input 256x192 (`input_size = (192, 256)`, [L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L5)). The `m` config differs from the `l` config only in `deepen_factor`, `widen_factor`, the channel counts, the start checkpoint and the weight decay ([L67-L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L67-L68), [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L76), [L80](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L80), [L92](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L92), [L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L20)). | `common.sizes_and_artifacts` | `m` | `exact` | none. `m` is the size name of the landed family and of the built-in pipeline `yolox-rtmw-wholebody`. The scope of the rebuild has one size (OpenMMLab-Exporter ADR-M007); the package sidecar has `m`, `l-256`, `x-256`, `l-384` and `x-384`. |
| F4 | One contract for all sizes | One size. | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `keypoint` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `rtmw-wholebody133-m_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "RTMW WholeBody"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.identity` | `display_name: RTMW WholeBody` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `LoadImage` ([L158](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L158)) is a `LoadImageFromFile` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)): `color_type='color'`, `imdecode_backend='cv2'` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)), default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `GetBBoxCenterScale` and `TopdownAffine(input_size=codec['input_size'])` ([L159-L160](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L159-L160)). `TopdownAffine` warps the box with `cv2.warpAffine` ([L104-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L104-L118)). | `common.input`, `pre.resize.affine_crop` | `input.resize.method: affine_crop` | `exact` | none |
| T3 | Target size `[height, width]` | `input_size = (192, 256)` (w, h) ([L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L5)); `w, h = self.input_size` ([L85](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L85)). | `common.input`, `common.sizes_and_artifacts` | `sizes.m.input.resize.target_size: [256, 192]` | `exact` | none |
| T4 | Scale factor | `bbox_xyxy2cs`: `scale = (x2 - x1, y2 - y1) * padding`, `center = (x1 + x2, y1 + y2) * 0.5` ([L66-L67](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L66-L67)); `_fix_aspect_ratio` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70), called at [L89-L90](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L89-L90)); `get_warp_matrix(center, scale, rot=0, output_size=(w, h))` ([L108](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L108); [L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)). | `pre.resize.affine_crop` | the matrix `M` of the section from the expanded, aspect-fixed box | `exact` | none. Parity: the crop of the package matrix, warped by the OpenCV of the export image, equals the upstream crop for each of 53 persons (difference 0 levels). |
| T4a | Rounding of the scaled size | `affine_crop` warps to the fixed `input_size`. No size is rounded. | `pre.resize.letterbox` | `not used` | `exact` | none |
| T4b | Arithmetic of the scale and the offsets | `get_warp_matrix` stores the three points as float32 and calls `cv2.getAffineTransform` ([L432-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L432-L434)); `inference_topdown` makes float32 boxes ([L167-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L167-L176)). | `pre.resize.affine_crop` | the section arithmetic | `exact` | none. Parity: matrix effect 0 levels on each of 53 persons (row T4). |
| T5 | Position of the image on the canvas | `affine_crop` centres the crop with `M` (row T4). | `pre.resize.letterbox` | `not used` | `exact` | none |
| T5a | `fit` geometry | The method is `affine_crop`. | `pre.resize.fit` | `not used` | `exact` | none |
| T6 | Border value, for each channel | `cv2.warpAffine(results['img'], warp_mat, warp_size, flags=cv2.INTER_LINEAR)` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): no `borderMode` and no `borderValue`, so `BORDER_CONSTANT` and 0 in each channel. | `pre.resize.affine_crop` (`crop_policy.pad_value`) | `crop_policy.pad_value: 0` | `exact` | none |
| T7 | Interpolation filter, and no antialias | `flags=cv2.INTER_LINEAR` ([L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L118)); `use_udp=False` by default ([L46](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L46)), and the config does not set it. | `pre.resize.interpolation` | `interpolation: linear` | `exact` | none |
| T7a | Resize call and its pixel-centre convention | `cv2.warpAffine` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): pixel centres at integer coordinates. The inverse has no 0.5 offset (row D11). | `pre.resize.affine_crop`, `pre.resize.interpolation` | `cv2.warpAffine` convention | `exact` | none. The same matrix gives other pixels in OpenCV 4.5.4 (export image) and OpenCV 5.1.0 (host): up to 6 levels, 0.105 after the normalization (ADR-537T). The cause is outside the spec and the model (Parity step 4). |
| T7b | Dtype of the image when the upstream warps it | `to_float32=False` ([L54](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54)); `TopdownAffine` warps the uint8 array; the cast comes later ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | `exact` | none |
| T8 | Crop policy | `GetBBoxCenterScale.__init__(self, padding: float = 1.25)` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52)); the `val_pipeline` gives no argument ([L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L159)). `_fix_aspect_ratio` grows the short side to `w / h` of `input_size` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70)). | `pre.resize.affine_crop` | `crop_policy: {expand_ratio: 1.25, maintain_aspect_ratio: true, pad_value: 0}` | `exact` | none |
| T8a | The person box of the crop: format and coordinate space (added row) | `inference_topdown(..., bbox_format='xyxy')` ([L134-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134-L176)); `bbox_xyxy2cs` takes `x1, y1, x2, y2` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), in source pixels. | `pre.resize.affine_crop` | `not used` (the section takes the box centre and size) | `exact` | none. The package takes an `xyxy` box (`roi_from_box`). |
| T9 | Channel order of the tensor that the model consumes | `bgr_to_rgb=True` ([L62](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L62)); mmengine swaps the channels before the normalization ([L262-L263](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L262-L263)). | `common.input`, `pre.normalize` | `input.color_format: rgb` | `exact` | none |
| T10 | Normalization for each precision | `mean=[123.675, 116.28, 103.53]`, `std=[58.395, 57.12, 57.375]` ([L60-L61](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L60-L61)); float32 `mean` and `std` ([L227-L230](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L227-L230)), the cast ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)) and `(x - mean) / std` ([L275](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L275)). The same for each precision (row G2). | `pre.normalize` | `input.normalization: imagenet` | `exact` | none |
| T11 | Layout change and cast to `input.dtype` | `PackPoseInputs` ([L161](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L161)) calls `image_to_tensor` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)), `permute(2, 0, 1)` ([L32](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L32)); the cast to float32 ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `common.input` | NCHW float32 | `exact` | none |
| T12 | Order of the steps | load (BGR uint8) → box to centre and scale → aspect step → warp (uint8) → CHW → BGR to RGB ([L262-L263](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L262-L263)) → float32 → `(x - mean) / std` ([L275](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L275)). | `pre.normalize` | the warp, then the normalization | `exact` | none. The layout change and the channel swap change no value. |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of output `simcc_x` | The x classification vectors of `RTMWHead.forward` ([L244](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L244)). | `common.outputs` | `semantic: simcc_x` | `exact` | none |
| D1b | Semantic of output `simcc_y` (added row) | The y classification vectors ([L244](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L244)). | `common.outputs` | `semantic: simcc_y` | `exact` | none |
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
| K1 | Estimator type | `type='TopdownPoseEstimator'` ([L57](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L57)); the test set reads detector boxes (`bbox_file`, [L587-L588](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L587-L588)). | `post.keypoint.schema` | `estimator_type: top_down` | `exact` | none |
| K2 | `point_names` in native output order | The meta `configs/_base_/datasets/coco_wholebody.py`: `keypoint_info` ids 0 to 132 ([L13-L890](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L13-L890)); `out_channels=num_keypoints` ([L93](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L93)). `POINT_NAMES` of the writer equal the 133 names of the metainfo in order (a read of the config in the export image, 2026-12-03; OpenMMLab-Exporter ADR-XG3E evidence). | `post.keypoint.schema` | the 133 names, `nose` … `right_pinky_finger4` | `exact` | none. The names equal the points of `COCO_WholeBody.yaml` of the package, in order. |
| K3 | Skeletons | `skeleton_info` of `coco_wholebody.py`: 65 links ([L891-L1135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L891-L1135)). `LINKS` of the writer equal them in order. No link of `skeleton_info` has a face point. The 65 face edges are an exporter choice: the iBUG 300-W 68-point outlines of dlib v19.24 ([`render_face_detections.h:38-76`](https://github.com/davisking/dlib/blob/6097093ab329fcd19aed03a8fe67949f6971a65d/dlib/image_processing/render_face_detections.h#L38-L76), secondary) on `face-0` to `face-67`: jaw 16, brows 4 + 4, nose bridge 3, lower nose 6 (closed at 30-35), eyes 6 + 6 (closed), outer lips 12 (closed), inner lips 8 (closed) (`FACE_OUTLINES` of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py); OpenMMLab-Exporter ADR-XG3E item 5). | `post.keypoint.schema` | one skeleton `{name: wholebody, edges: [130 name pairs]}`: the 65 links in their order, then the 65 face edges | `exact` | none. The skeleton name `wholebody` and the 65 face edges are exporter choices; they equal the landed example (version 6). Each end is a name of `point_names` (`V-post.keypoint.schema-5`). |
| K4 | Output geometry, decode method and its parameters | Codec `SimCCLabel`, `simcc_split_ratio=2.0`, `normalize=False`, `use_dark=False` ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53)). `decode` calls `get_simcc_maximum` ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)), then `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.keypoint.schema`, `post.keypoint.decode.simcc` | `geometry: 2d`, `decode: {method: simcc}` | `exact` | none. The spec scale `input_width / X_bins` is 192 / 384 = 0.5 px, which is `1 / simcc_split_ratio`. |
| K5 | Keypoint axis and keypoint count | `out_channels=num_keypoints` ([L93](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L93)), `num_keypoints = 133` ([L4](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L4)); graph read: axis 1 is 133. | `post.keypoint.schema` | `keypoint_axis` and `keypoint_count` omitted: the defaults are `1` and `len(point_names)` = 133 | `exact` | none. The landed example writes the two values. |
| K6 | Bottom-up row alignment | A top-down model (row K1). | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No detection output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score: its source, and its activation | `get_simcc_maximum(..., apply_softmax=False)` ([L41-L44](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L44)), called with no softmax ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)): `np.argmax` of each axis ([L90-L91](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L90-L91)), the smaller raw peak ([L96](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L96)), location `-1` for a score `<= 0` ([L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L99)). Graph read: the outputs come straight from a `MatMul`. | `post.keypoint.decode.simcc` | `decode: {method: simcc}`; the score rule of Behaviour | `exact` | none |
| K10 | Overlay (optional) | A value that the exporter chooses (`keypoint_block` of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py); OpenMMLab-Exporter ADR-XG3E item 5): skeleton `wholebody`, `keypoint_color` `[0, 183, 235]`, parts `body` (the first 25 links, `[0, 200, 83]`), `face` (the 65 face edges, `[255, 255, 255]`, the color of the face points in the mmpose metainfo, [L170-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L170-L176)), `left_hand` (links 26 to 45, `[0, 130, 200]`) and `right_hand` (links 46 to 65, `[255, 82, 82]`), each with explicit `edges`. | `post.keypoint.overlay` | the block of the writer | `exact` | none. The block equals the overlay of the landed example (version 6). |
| K11 | Landmark schema | `dataset_name='coco_wholebody'` ([L2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L2)). The registry has `COCO_WholeBody.yaml`, whose point names equal row K2. | `post.keypoint.schema`, `post.keypoint.landmark_schema` | `landmark_schema: COCO_WholeBody` | `exact` | none |
| K12 | Score map | The fit procedure `score-map-fit-v1` on COCO-WholeBody v1.0 val (6352 persons, GT boxes, no flip test; the weights did not train on val), on the b3 files (the method of OpenMMLab-Exporter ADR-SW09; the run is ADR-CVN8). Check-split ECE of the final map: 0.0062 (fp32), 0.0061 (fp16). fp16 check: `pass` (ECE difference 0.0001, limit 0.005; p99 of `|p_fp16 - p_fp32|` 0.004, limit 0.02). | `post.keypoint.score_map` | `sizes.m.score_map: {method: logistic, a: 8.1172, b: -4.1211, groups: {body: {a: 8.6143, b: -4.357}, feet: {a: 8.7898, b: -3.9829}}, fit: {dataset: COCO-WholeBody v1.0, split: val, recipe: score-map-fit-v1}}` | `exact` | none. The groups are the groups with a check-split ECE above 0.02 for the size pair. |

### License

The `license` block is the block of the package sidecar `rtmw-wholebody133` 0.4.0, from the
license research of this exporter of 2026-11-06 (OpenMMLab-Exporter ADR-XG3E item 8). The rebuild
checked the dataset list against the training config on 2026-12-03. It did not read the license
pages again. The user accepted this for the rebuild on 2026-12-08 (OpenMMLab-Exporter ADR-XG3E item 8).

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.license` | `license: {model, training_data: [16 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); read on 2026-11-06). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none |
| LC3 | The datasets of the training run | `train_datasets = [dataset_wb, dataset_body, dataset_face, dataset_hand]` ([L559](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L559)): COCO-WholeBody, Halpe and UBody ([L478-L481](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L478-L481)); AI Challenger, CrowdPose, MPII, sub-JHMDB, PoseTrack18 and Human-Art ([L486-L500](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L486-L500)); WFLW, 300W, COFW and LaPa ([L501-L530](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L501-L530)); InterHand2.6M ([L551-L555](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L551-L555)). | `common.license` | 14 entries with `use: training` | `exact` | none |
| LC4 | The datasets of each start checkpoint | The backbone `init_cfg` loads `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` ([L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L72-L77)). The research of 2026-11-06 followed the start checkpoint of each size, `m` included (landed version 6, row LC4), to COCO 2017 person keypoints and ImageNet-1k. | `common.license` | `COCO 2017 (person keypoints)` and `ImageNet-1k (ILSVRC 2012)`, `use: pretraining` | `exact` | none. The rebuild did not follow the chain again. |
| LC5 | License of each dataset | The license pages read on 2026-11-06, as the `url` of each entry gives. SPDX License List 3.29.0. | `common.license` | the 16 `license` objects of the sidecar | `exact` | none |
| LC6 | Each `unknown` value and its reason | `id: unknown` with `unknown_reason` for AI Challenger, CrowdPose, sub-JHMDB, Halpe-FullBody and WFLW. Each reason names the sources and the date of the research. | `common.license` | 5 license objects `unknown` with `unknown_reason`; `training_data` is an array | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/writer.py) `build`. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; `sizes.m.onnx.precision_artifacts` and `output_shapes` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0"`, quoted by the dumper. | `format.versioning` | `schema_version: "2.0.0"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build` with `score_maps`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx`, `score_map` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The sidecar has no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `load_sidecar` of skellytracker `d6da108` loads the sidecar. | `format.composition` | spec keys only | `exact` | none |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check`. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source: {name: openmmlab-exporter, version: 1.0.0}`; `sha256` on each `filename` | `exact` | none |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/keypoint_detectors/rtmw/wholebody133"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/export/chain.py) writes the files to `FOLDER`. | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Person boxes | `bbox_file='data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json'` ([L587-L588](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L587-L588)) | none | `not used` | `out of scope` | An upstream person detector gives the boxes. The box is the input of the contract (`estimator_type: top_down`). |
| X2 | Instance score and OKS NMS of the evaluator | `val_evaluator = dict(type='CocoWholeBodyMetric', ...)` ([L612-L614](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L612-L614)) | none | `not used` | `out of scope` | The evaluator rescores each pose and removes duplicate poses, after the contract. |
| X3 | Flip test | `test_cfg=dict(flip_test=True)` ([L117](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L117)). `TopdownPoseEstimator.predict` runs a second pass on `inputs.flip(-1)` ([L102-L104](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L102-L104)); `RTMWHead.predict` flips it back and averages ([L230-L242](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L230-L242)). | none | `not used` | `out of scope` | A test-time augmentation that runs the contract two times and combines the results (skellytracker ADR-R6J9). Parity and the score-map fit run with `flip_test=False`. |
| X4 | `keypoints_visible` | `decode_visibility` is not set in the codec ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53); default `False`, [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L76)). `add_pred_to_datasample` sets `keypoints_visible` to the keypoint score ([L157-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L157-L159)). | none | `not used` | `out of scope` | A value that the upstream decode computes in addition to the final outputs. The sidecar does not declare it, and it changes no final output (skellytracker ADR-R6J9). |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3` |
| Differences from the spec reference example of the same family | The landed example (version 6) has five sizes, and `keypoint_axis` and `keypoint_count` on each output. This sidecar has the size `m` only, the default `keypoint_axis` and `keypoint_count`, new SHA-256 values, a new score map and `source.version: 1.0.0`. The `input` block, the `keypoint` block (130 edges and the overlay) and the `license` block have the same values. |
| Rows that are `unverified` | none |

**Draft.** none (the writer code writes the sidecar).

## Validation checklist

`load_sidecar` of skellytracker `d6da1085addc7507b9718bf2d2292cc6808648cf` loads the sidecar with
`schema_version: "2.0.0"` (2026-12-08). This package version implements the open target, so the
note of the template about `SidecarModel` does not apply to it. "Package" below means this load.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.composition-1` to `V-format.composition-6`, `V-common.identity-1`, `V-common.identity-7`, `V-common.identity-8` | pass | package; `sidecar_refs.py --check` of skellyspecs `0901233` |
| Identity and composition | `V-format.versioning-2` | `n/a until a final release loads the target` | the workflow rule |
| License | `V-common.license-1` to `V-common.license-7` | pass | by hand, rows LC1 to LC6 |
| Sizes and artifacts | `V-common.sizes_and_artifacts-3`, `-8`, `-10`, `-12`, `V-common.batch_conversion-1` to `-3` | pass | package; `intake_gate.py batch` |
| Input, resize, normalization | `V-common.input-1`, `V-pre.resize.affine_crop-1` to `-3`, `V-pre.resize.interpolation-1`, `V-pre.resize.interpolation-2` | pass | package |
| Outputs (common) | `V-common.outputs-4` | pass | package |
| Detection | not used | not used | no object role |
| Pose | `V-post.keypoint.schema-6`, `-7`, `-8`, `-10`, `V-post.keypoint.landmark_schema-1`, `-4`, `V-post.keypoint.score_map-1`, `-3`, `-4` | pass | package |
| Overlay | `V-post.keypoint.overlay-1`, `-2`, `-4`, `-5` | pass | package; by hand: `skeleton: wholebody` names the one skeleton; 4 parts with `edges` and `edge_color`, no `prefix`; each of the 25 + 65 + 20 + 20 part edges is a skeleton edge; each color has length 3 |
| Overlay | `V-post.keypoint.overlay-3` | not used | no `edge_thickness` |

**Checks of the exporter.**

| Check | Script or command (path and commit) | Result |
|---|---|---|
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `c550866` | pass (5 tests) |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("rtmw-wholebody133@openmmlab-exporter", user_root="exports")` in the parity run | pass |

## Parity proof

The ONNX host is the skellytracker package (path source, commit `d6da108`). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`, `roi_from_box`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The full results are OpenMMLab-Exporter ADR-537T.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Crop geometry: the crop of the package warp matrix, warped by the OpenCV of the export image, equals the upstream crop (difference 0) for each person (pass gate; Parity step 4, a cause outside both sides for the build difference, which the run records). Keypoints: `{bins: 1, outlier_fraction: 0.15}`, the median over the persons (pass gate; parity.md default). `raw_limit`: 0.01 for each SimCC output (parity.md default). |
| Test images, and the branch that each image runs | The persons of the standard parity set (`stop_gap: true`) by the list rule (Parity step 2): 53 persons, with boxes at each image edge (border pixels), tall boxes and 12 wide boxes (box `w * T_h > h * T_w`). |
| Branches that no real image reaches | A SimCC score `<= 0` (a missing keypoint), a tie and a NaN: the package tests of skellytracker `d6da108`. |
| Upstream reference | mmpose 1.3.2, config `rtmw-m_8xb1024-270e_cocktail14-256x192.py`, the `val_pipeline` and `model.predict` with `flip_test=False` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_upstream.py) `infer` |
| Export error | SimCC outputs on the upstream tensors, max abs difference: 1.40e-5 (fp32), 0.00699 (fp16) |
| Preprocessed input | Not 0: up to 0.105 after the normalization (4 to 6 levels before it) for each person. Cause: OpenCV 4.5.4 (export image) and OpenCV 5.1.0 (host) give other pixels for `cv2.warpAffine` with the same matrix. With one OpenCV, the package matrix gives the upstream crop (difference 0 for each of 53 persons). |
| Row count for each image | one person for each box, 53 on both sides |
| Boxes, scores and classes in source-image coordinates | not used (no object role) |
| Keypoints and keypoint scores in source-image coordinates | Outlier fraction for each person (keypoints more than 1 bin from the upstream keypoint): min 0, median 0.120, max 0.850 (fp32); 0, 0.135, 0.865 (fp16). Largest raw keypoint-score difference: 0.066 (fp32 and fp16). In fp32, 8 of the 10 largest fractions are persons of image `coco_000000077460`, and their crops differ by 4 or 5 levels between the two OpenCV builds. |
| Final outputs of another role | not used |
| Result | `pass` (fp32 and fp16) |
| Script path in the exporter repo | [`decisions/scripts/parity_reference_m.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_reference_m.py), which runs [`decisions/scripts/parity_reference.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_reference.py) with the rtmw size `m`, with [`decisions/scripts/parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_upstream.py) |
| Exporter commit of the script | `c5508669ec400991556a856e875b4e1b2d57c9b7` (the scripts refuse to run when they differ from `HEAD`) |
| Command | `PYTHONPATH=. uv run python decisions/scripts/parity_reference_m.py exports ../_datasets/coco_data/coco_val2017/coco temp/parity-work-m handover` (one run, 2026-12-08, ONNX Runtime 1.30.0, CPU EP, seed 0) |

## Batch conversion check

| Item | Value |
|---|---|
| Verdict | `converts` |
| Forced fallback form | `null` |
| No static graph | `null` |
| Reason, for `to run` | `null` |
| Failed tuples | none |
| Published batch form | b3 |
| Dynamic check (V6) | `not used` (no `dynamic` file) |
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project ../freemocap/skellytracker --no-sync python -B ../freemocap/skellytracker/tools/intake_gate.py batch --fields <fields file> --out handover/model-rtmw-wholebody133@openmmlab-exporter/batch`; skellytracker `68c306526e9d379953b96f2cf49449249d572f58` (the batch tool runs in the checkout, which had no uncommitted change); onnx 1.22.0, onnxruntime 1.30.0 |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 (each of the 8 files; the lineage records) |
| Newest opset that the export tool and the pinned ONNX Runtime both support | 18 (`torch.onnx.export` of torch 2.0.0 supports opset 18 at most; ONNX Runtime 1.30.0 supports it) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp16 file, GPU EP and batch form | 0 on `cuda` and 0 on `trt-rtx`, for b1, b2, b3 and b6 (OpenMMLab-Exporter ADR-1MZ7) |
| How you got the counts | [`final_files_check.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/final_files_check.py), ONNX Runtime 1.30.0 of skellytracker `d6da108` (OpenMMLab-Exporter ADR-1MZ7) |

## Proposals and reference files

**Proposals.**

| Intake rows | Proposal bundle ID | Proposed section ID | New or changed section | Depends on |
|---|---|---|---|---|
| none | none | none | none | none |

**Reference implementations.** none (pre-release host): the ONNX host is the skellytracker package,
and the exporter has no host code.

| Section ID | Host code | Reference file in the bundle | Vector result | Parity result unchanged | Departures of the host code from the text |
|---|---|---|---|---|---|
| none | none | none | none | none | none |

## Final verdict

| Item | Value |
|---|---|
| Verdict | `describes` |
| Batch conversion | `converts` |
| Reason (one sentence) | Each row is `exact` or `out of scope`, the batch check gives `converts`, and the parity gates pass for fp32 and fp16. |
| Missing evidence and runs | none |
| `out of scope` rows to tell the user | X1, X2, X3 (flip test), X4 (`keypoints_visible`) |
| Spec defects that you found and did not propose | none |
| Findings of earlier responses | none open: response r9 to version 6 is `landed` with no open finding. Version 7 has no response. |
| Notes and questions to the skellytracker session | (1) The bundle has one size, `m`. A landing as it is removes the sizes `l-256`, `x-256`, `l-384` and `x-384` from the package sidecar (user ruling of 2026-12-08, OpenMMLab-Exporter ADR-M007). The built-in pipeline `yolox-rtmw-wholebody` pins `m`, so it keeps its size. (2) The new ONNX files and the new score map change the sidecar hash, so the package sidecar and the pinned `sidecar_sha256` of the node `wholebody` of the built-in pipeline `yolox-rtmw-wholebody` change at landing. The bundle `model-yolox-person@openmmlab-exporter` version 6 changes the node `person` of the same pipeline; please land the two together. (3) The keypoint gate passes with less margin than in version 7 (median 0.120 fp32 and 0.135 fp16, gate 0.15). The cause is the OpenCV build difference of row T7a; the crop geometry is the same on both sides. (4) The user accepted the license block of the research of 2026-11-06 for the rebuild on 2026-12-08 (OpenMMLab-Exporter ADR-XG3E item 8). (5) This version replaces version 7, which was not reviewed. |
