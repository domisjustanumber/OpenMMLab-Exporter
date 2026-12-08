# Model intake: yolox-person

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`0901233bcf57c23a8c957056264ebf3a6115245b`. The instruction text of the template is not copied.
Each table and each pre-filled row of the template is here, in the template order.

**Notation of this intake.** Each upstream citation is a GitHub permalink at the full SHA of the
release tag of its repo:

| Upstream | Release | SHA |
|---|---|---|
| open-mmlab/mmdetection | `v3.3.0` | `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` |
| open-mmlab/mmpose | `v1.3.2` | `5408bc76f5b848cf925a0d1857899011d8c5b497` |
| open-mmlab/mmcv | `v2.1.0` | `57c4e25e06e2d4f8a9357c84bcd24089a284dc88` |
| open-mmlab/mmengine | `v0.10.3` | `02f80e8bdd38f6713e04a872304861b02157905a` |

The export image `openmmlab-exporter-v2:df-626f75c0e9cd` installs mmdet 3.3.0, mmpose 1.3.2, mmcv
2.1.0 and mmengine 0.10.3 (OpenMMLab-Exporter ADR-Z73T). On 2026-12-03, the SHA-256 of each cited
upstream module in the image equalled the SHA-256 of the same file at the SHA of the table:
`yolox_head.py`, `single_stage.py`, `data_preprocessor.py`, `csp_darknet.py`, `point_generator.py`,
`coco.py`, `apis/inference.py`, `datasets/transforms/formatting.py` and `datasets/transforms/loading.py`
of mmdet; `transforms/loading.py`, `transforms/processing.py`, `image/io.py`, `image/geometric.py`
and `ops/nms.py` of mmcv; `model/base_model/data_preprocessor.py` of mmengine. Thus each permalink
shows the code that ran. The configs are read from the mmpose package in the image (`.mim/configs`).

Each exporter citation is a permalink at the exporter commit
`c5508669ec400991556a856e875b4e1b2d57c9b7` of the branch `v2` of OpenMMLab-Exporter. Later commits
of the branch add only the decision text and the hand-over payload. Each `ADR-<ID>` of
OpenMMLab-Exporter is the file `decisions/entries/<ID>-*.md` at that commit or later on `v2`.

**This version.** This is a new export of the family by the rebuild of OpenMMLab-Exporter (branch
`v2`, the first run of the exporter guide of skellyspecs). It replaces version 5, which has no
response; version 4 is the landed version. It has one size, `m` (OpenMMLab-Exporter ADR-M007),
the size that the built-in pipeline `yolox-rtmw-wholebody` pins. The ONNX files are byte-equal to
the files of version 5; the new ONNX files change each SHA-256 against version 4. Version 6 adds
note (3) and the user rulings of 2026-12-08, and runs parity and the batch check again.

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/object_detectors/yolox-person/yolox-person-m_b{1,2,3,6}_{fp32,fp16}.onnx` (8 files). One run of the export chain made all of them with the same commit and settings (OpenMMLab-Exporter ADR-1MZ7, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs/m.npy` of this bundle: shape `[6, 3, 640, 640]`, float32. The first 6 images of the standard parity set (`parity-images.yaml` of skellyspecs), made by `preprocess_image` of the skellytracker package on the sidecar (https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/inputs.py `input_b`; OpenMMLab-Exporter ADR-XG3E item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` ([L1-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L1-L8)) inherits `yolox_s_8xb8-300e_humanart.py`: model and `test_cfg` [L9-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L9-L70), `test_pipeline` [L137-L149](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L137-L149). | `found` |
| The upstream preprocessing code | mmcv `LoadImageFromFile` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `Resize._resize_img` and `Pad._pad_img` ([L167-L194](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L167-L194), [L358-L385](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L358-L385)), `imrescale`, `rescale_size`, `_scale_size`, `imresize` and `impad` (`mmcv/image/geometric.py`), mmdet `PackDetInputs` ([L75-L84](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/datasets/transforms/formatting.py#L75-L84)), `DetDataPreprocessor` ([L77-L97](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/data_preprocessors/data_preprocessor.py#L77-L97)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | mmdet `YOLOXHead.predict_by_feat` and `_bbox_post_process` ([L231-L397](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L231-L397)), mmcv `batched_nms` and `nms` ([L216-L334](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L216-L334)), mmdet `SingleStageDetector.predict` ([L81-L115](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/detectors/single_stage.py#L81-L115)). | `found` |
| One reference output of the upstream library on a known image | `parity/m.fp32.npz` and `parity/m.fp16.npz` of this bundle: the upstream final boxes and scores of 16 images, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_upstream.py) in the export image (the mmdet test pipeline and `model.predict`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training config: `train_dataset` and `train_dataloader` of `yolox_s_8xb8-300e_humanart.py` ([L121-L135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L121-L135), [L151-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L151-L156)); size `m` inherits them. Start checkpoints: none (row LC4). The license pages of the datasets: row LC5. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `yolox-person` |
| Sizes | `m` (input 640 x 640) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `v2` |
| Exporter commit (`git rev-parse HEAD` in the exporter repo, or `none (no git repo)`) | `c5508669ec400991556a856e875b4e1b2d57c9b7` (the code, the sidecar and the parity scripts). A later commit of `v2` adds the parity results to OpenMMLab-Exporter ADR-537T and the hand-over payload; the manifest field `source_commit` names it. |
| Upstream library and version | mmdet 3.3.0 (inference code), with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8). The config and the checkpoint come from mmpose 1.3.2. |
| Upstream config (file path, and upstream commit or release) | mmpose `projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`). Checkpoint `yolox_m_8xb8-300e_humanart-c2c7a14a.pth`, SHA-256 `c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4` (OpenMMLab-Exporter ADR-T1VK). |
| skellyspecs folder that you read (normally `../freemocap/skellyspecs`) | `../freemocap/skellyspecs` |
| skellyspecs commit of the spec text that you read | `0901233bcf57c23a8c957056264ebf3a6115245b` (`git status --porcelain` lists no file that this intake read) |
| skellytracker commit of the package that you ran | `d6da1085addc7507b9718bf2d2292cc6808648cf` (the package in the exporter environment: each file equals the file of this commit). The batch check ran in the checkout at `68c30652` (section Batch conversion check); the commits between change only the model sources and the catalogs. |
| Spec version that you read | `2.0.0` |
| Date | 2026-12-08 |

**ONNX files.** The b1, b2 and b6 files are verification-only. Each SHA-256 equals the record of
`lineage.json` and the record of `batch/report.json`.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `yolox-person-m_b1_fp32.onnx` | `m` | 1 (verification batch) | fp32 | verification-only | `87ef12526a971004a1f178dd30121af18e661451648ccb57e146d0123e0f0636` |
| `yolox-person-m_b2_fp32.onnx` | `m` | 2 (verification batch) | fp32 | verification-only | `4fa8386acff2a5e4ade76b4a2e3d7745e147ce59a28a020ed51cf321dc8f3396` |
| `yolox-person-m_b3_fp32.onnx` | `m` | 3 | fp32 | published | `4a29c2f0a323d25d6ce5605dc43a1d2cc4a995454872a8a52df143395d059fea` |
| `yolox-person-m_b6_fp32.onnx` | `m` | 6 (verification batch) | fp32 | verification-only | `c36f9773f40ddfe23cb8ae048f57256c974132701d746185253217bda87ea573` |
| `yolox-person-m_b1_fp16.onnx` | `m` | 1 (verification batch) | fp16 | verification-only | `9ed6754387c8d9b44be6381a9ad20e8e8d6638c6d55a8ca4fd991e9f5aeea4a7` |
| `yolox-person-m_b2_fp16.onnx` | `m` | 2 (verification batch) | fp16 | verification-only | `2c3a34b1fa3f708ba04923d2a6a97a8ab7f2b54e09e8690a63fbf98ed6367348` |
| `yolox-person-m_b3_fp16.onnx` | `m` | 3 | fp16 | published | `1a28b355810ae1e3de973efc5c69addb09349843920452e8b3fdedb4463f13db` |
| `yolox-person-m_b6_fp16.onnx` | `m` | 6 (verification batch) | fp16 | verification-only | `545b8493b87d7c2da1229a7bc23937527bcb9cc344164f1d80245410396d68f8` |

The folder is `exports/detectors/object_detectors/yolox-person/` of the exporter.

## Property table

**Graph read.** The graph rows read the two b3 files with `onnx` 1.22.0 (the onnx of skellytracker
`d6da108`) on 2026-12-08: the input, the outputs, the consumers of the input, the producers of the
outputs and the op counts. The batch-conversion check read the b1, b2 and b6 files.

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Graph read: the one input of each file is `input`. | `common.input` | `input.name: input` | `exact` | none |
| G2 | Input dtype | Graph read: `input` is `FLOAT` in the fp32 file and in the fp16 file. In the fp16 file, the consumers of `input` are the `Cast` nodes `input_cast_to_/backbone/stem/Slice` and `input_cast_to_/backbone/stem/Slice_3` (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `exact` | none |
| G3 | Input layout | Graph read: `input` is `[3, 3, 640, 640]` (NCHW). No conversion: the `torch.onnx.export` of the mmdet model gives NCHW. | `common.input` | `not used` | `exact` | none |
| G4 | Input dims (batch, channels, height, width) for each size | Graph read: `[B, 3, 640, 640]`, each dim a static `dim_value`; `B` is the batch of the file name. | `common.sizes_and_artifacts`, `common.input` | `sizes.m.input.shape: [-1, 3, 640, 640]` | `exact` | none |
| G5 | Output 0: name, dtype and shape | Graph read: `boxes`, `FLOAT`, `[B, 8400, 4]`. 8400 = 80² + 40² + 20² (strides 8, 16, 32). The producer is `/Concat_3` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[0]: {name: boxes, dtype: {fp32: float32, fp16: float32}, semantic: boxes}`; `output_shapes[0]: [3, 8400, 4]` | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `scores`, `FLOAT`, `[B, 8400]`. The producer is `/Where` (fp32) or `/Where_cast_to_scores` (fp16). | `common.outputs` | `outputs[1]: {name: scores, dtype: {fp32: float32, fp16: float32}, semantic: scores}`; `output_shapes[1]: [3, 8400]` | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name. The chain exports b3 and converts it to b1, b2 and b6 (OpenMMLab-Exporter ADR-1MZ7). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis: dim 0 of each input and each output | Graph read: dim 0 of `input`, `boxes` and `scores`. `batch/report.json` V3: `static-batch-v1` changed only dim 0 of these tensors, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 6 tuples (fp32 and fp16 x `N` = 1, 2, 6), V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `boxes` and `scores` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the consumers of `input` are `/backbone/stem/Slice` and `/backbone/stem/Slice_3` (fp32), the Focus stem of `CSPDarknet`. No `Sub`, `Div` or `Mul` reads the input. The 2 `Sub` and 2 `Div` nodes are in the box decode near the outputs. The upstream does not normalize: `DetDataPreprocessor` has no `mean` and no `std` (config [L11-L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L11-L20)), so mmengine sets `_enable_normalize = False` ([L231-L232](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L231-L232)). | `pre.normalize` | `not used` (row T10 gives `normalization: none`) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. The export wrapper returns the box decode and the scores of `YOLOXHead.predict_by_feat` before the NMS (OpenMMLab-Exporter ADR-T1VK item 4; [`model.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/model.py)). | `post.object.decode` (Selection behaviour) | `object.decode.selection: nms` (row D4) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No NMS in the graph (row G9). | `post.object.selection.none` | `not used` | `exact` | none |
| G10 | Person score inside the graph (added row) | Graph read: `/ArgMax` (`axis=-1`, `keepdims=0`, `select_last_index=0`) reads `/Sigmoid_output_0`, the 80 sigmoid class scores. `/Equal` compares it with the scalar 0. `/Where` gives `scores`: `/Mul` (`sigmoid(cls)[0] * sigmoid(obj)`) where the argmax is 0, else `/ConstantOfShape` with the shape `[]` (a scalar 0). The user approved this graph change in the graph review (OpenMMLab-Exporter ADR-CD9M). Row D6 compares it with the upstream. | `post.object.outputs`, `post.object.decode` | `not used` (the host reads `scores` as the final person score) | `exact` | none |
| G11 | Prior grid inside the graph (added row) | The prior grid of `MlvlPointGenerator` ([L131](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L131)) is a constant of the static input size, computed by the upstream `grid_priors` in float32 (OpenMMLab-Exporter ADR-NE8G, user approval in the graph review). | none | `not used` | `exact` | none. The values do not change: the raw export against the new graph, `boxes` max abs diff 0.0 (ADR-NE8G). |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "yolox-person"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/__init__.py)). The id has the form `<model>-person` of the landed family. | `common.identity` | `model_id: yolox-person` | `exact` | none. The model is an object detector, so the keypoint detector rule does not apply. |
| F2 | `role` | The upstream model is a detector (`type='YOLOX'`, config [L10](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L10)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.identity` | `role: [object_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size name is the config token `m` (`yolox_m_8xb8-300e_humanart.py`). It changes only the widths of the backbone, the neck and the head ([L4-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L4-L8)). The test input size is 640 ([s L6](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L6), [L139](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139)). | `common.sizes_and_artifacts` | `m` | `exact` | none. The scope of the rebuild has one size (OpenMMLab-Exporter ADR-M007). The package sidecar has the sizes `n`, `t`, `s`, `m`, `l` and `x`. |
| F4 | One contract for all sizes | One size. Size `m` inherits `data_preprocessor`, `test_cfg`, `num_classes` and the test pipeline of `s` ([L1](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L1)). | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `object` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `yolox-person-m_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "YOLOX Person"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.identity` | `display_name: YOLOX Person` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `test_pipeline[0]` `LoadImageFromFile` (config [L138](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L138)): `color_type='color'`, `imdecode_backend='cv2'`, `to_float32=False` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)) with the default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `Resize(scale=img_scale, keep_ratio=True)` and `Pad(pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0)))` ([L139-L143](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139-L143)). `_resize_img` calls `mmcv.imrescale` ([L167-L194](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L167-L194); [L258-L288](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L258-L288)). `Pad._pad_img` pads to the square of the long side ([L358-L385](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L358-L385)). `DetDataPreprocessor` pads to a multiple of `pad_size_divisor=32` ([L13](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L13); [L277-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L277-L279)). | `common.input`, `pre.resize.letterbox` | `input.resize.method: letterbox` | `exact` | none. The long side always rounds to 640 (row T4a), and 640 is a multiple of 32, so the canvas is 640 x 640. |
| T3 | Target size `[height, width]` | `img_scale = (640, 640)` ([L6](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L6)), `Resize(scale=img_scale)` ([L139](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139)). | `common.input`, `common.sizes_and_artifacts` | `sizes.m.input.resize.target_size: [640, 640]` | `exact` | none |
| T4 | Scale factor | `rescale_size`: `min(max_long_edge / max(h, w), max_short_edge / min(h, w))` with both edges 640 ([L241-L245](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L241-L245)): `640 / max(h, w)`. | `pre.resize.letterbox` | `s = min(T_w / src_w, T_h / src_h)` | `exact` | none |
| T4a | Rounding of the scaled size | `_scale_size`: `int(w * float(scale) + 0.5)` ([L33](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L33)), `floor(x + 0.5)` for a positive value. | `pre.resize.letterbox` | `rounding: half_up` | `exact` | none for an image that the upstream can process. When the short side scales below 0.5 px (aspect ratio above 1280:1), mmcv gives the size 0 and `cv2.resize` raises an error; the spec gives 1. |
| T4b | Arithmetic of the scale, the scaled size and the offsets | Python float64: `640 / max(h, w)` ([L244-L245](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L244-L245)), then `w * scale + 0.5` and `int` ([L33](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L33)). The offsets are 0 (row T5). | `pre.resize.letterbox` | the section formula in float64, in the same order | `exact` | none. Parity: preprocessed input difference 0 on each of 16 images, also on the made images with a fraction of exactly 0.5 (`256x101`, 252.5) and near 0.5. |
| T5 | Position of the image on the canvas | `impad(shape=...)`: `padding = (0, 0, width, height)` ([L533-L536](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L533-L536), [L564-L571](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L564-L571)). | `pre.resize.letterbox` | `pad_position: top_left` | `exact` | none |
| T5a | `fit` geometry | Not used: the upstream does not warp (row T2). | `pre.resize.fit` | `not used` | `exact` | none |
| T6 | Pad value, for each channel | `pad_val=dict(img=(114.0, 114.0, 114.0))` ([L141-L143](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L141-L143)); `cv2.copyMakeBorder` gets one value for each channel ([L564-L571](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L564-L571)). | `common.input` (`pad_value`) | `pad_value: 114` | `exact` | none |
| T7 | Interpolation filter, and no antialias | `Resize` default `interpolation='bilinear'` ([L139](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L139)), `cv2.INTER_LINEAR` ([L36-L42](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L36-L42)); plain `cv2.resize` ([L116-L117](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L116-L117)). | `pre.resize.interpolation` | `interpolation: linear` | `exact` | none |
| T7a | Resize call and its pixel-centre convention | `cv2.resize` ([L116-L117](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L116-L117)). The inverse divides by the scale factor with no 0.5 offset ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)). | `pre.resize.letterbox`, `pre.resize.interpolation` | `letterbox` (`cv2.resize`, half-pixel centres) | `exact` | none. Parity: the host `cv2.resize` (OpenCV 5.1.0) and the upstream (OpenCV 4.5.4) gave difference 0 on 16 images. |
| T7b | Dtype of the image when the upstream resizes and pads it | `to_float32=False` ([L54](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54)); the cast comes later ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | `exact` | none |
| T8 | Crop policy | Not used: no crop. | `pre.resize.affine_crop` | `not used` | `exact` | none |
| T9 | Channel order of the tensor that the model consumes | `DetDataPreprocessor` default `bgr_to_rgb=False` ([L86](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/data_preprocessors/data_preprocessor.py#L86)); the config does not set it ([L11-L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L11-L20)); `_channel_conversion` is False ([L233](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L233)). | `common.input`, `pre.normalize` | `input.color_format: bgr` | `exact` | none |
| T10 | Normalization for each precision | No `mean` and no `std` ([L11-L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L11-L20)): `_enable_normalize = False` ([L231-L232](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L231-L232)). The only arithmetic is `_batch_input.float()` ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). The same for each precision (row G2). | `pre.normalize` | `input.normalization: none` | `exact` | none |
| T11 | Layout change and cast to `input.dtype` | `PackDetInputs`: `img.transpose(2, 0, 1)` ([L75-L84](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/datasets/transforms/formatting.py#L75-L84)); the cast to float32 ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)) is exact for 0 to 255. | `common.input`, `pre.normalize` | NCHW; the mode `none` casts to `float32` | `exact` | none |
| T12 | Order of the steps | decode (BGR uint8) → `Resize` (uint8) → `Pad` (114) → `LoadAnnotations` (no effect, row X2) → `PackDetInputs` (CHW) → `.float()` → pad to a multiple of 32 (no effect) ([L137-L149](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L137-L149); [L258-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L258-L279)). | `pre.normalize` | resize, pad, normalization `none` (cast), CHW | `exact` | none. Parity: difference 0. |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of output `boxes` | The decoded box of each prior, the upstream `flatten_bboxes` ([L303](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L303)). | `common.outputs`, `post.object.outputs` | `semantic: boxes`; `object.decode.boxes_output: boxes` | `exact` | none |
| D1b | Semantic of output `scores` (added row) | The person score of each prior (rows G10, D6). Its shape is the shape of `boxes` without the last dim. | `common.outputs`, `post.object.outputs` | `semantic: scores`; `object.decode.scores_output: scores` | `exact` | none |
| D2 | Fields of a detection row and box format | `_bbox_decode` returns `[tl_x, tl_y, br_x, br_y]` ([L343-L349](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L343-L349)). | `post.object.outputs`, `post.object.decode` | no `fields` (a `boxes` output); `box_format: xyxy` | `exact` | none |
| D3 | Box space | `xys = bbox_preds[..., :2] * stride + prior`, `whs = exp(...) * stride` ([L340-L341](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L340-L341)), priors with `offset=0` ([L131](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L131)): pixels of the model input. | `post.object.decode`, `post.unprojection` | `box_space: pixel` | `exact` | none |
| D4 | Selection | No NMS in the graph (row G9). The upstream runs `batched_nms(bboxes, scores, labels, cfg.nms)` ([L391-L396](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L391-L396)) with `nms=dict(type='nms', iou_threshold=0.65)` ([L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L70)), per class ([L216-L295](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L216-L295)). | `post.object.decode`, `post.object.selection.nms` | `selection: nms`; `nms.class_agnostic: false` | `exact` | none. The sidecar has no class source, so per-class NMS and class-agnostic NMS are equal. |
| D4a | NMS coordinate space and IoU form (added row) | The upstream runs the NMS on boxes in source pixels, after the division by `scale_factor` ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)); the CPU kernel suppresses when `inter / union > threshold`; `offset=0` ([L77-L82](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L77-L82)). | `post.object.selection.nms` | NMS in model-input pixels, IoU `> 0.65`, no +1 | `exact` | none in exact arithmetic. With `pad_position: top_left`, the map to source pixels scales each axis by a positive factor with no offset, so each IoU stays the same. In float32, the two IoU values can differ in the last bits. Parity: equal row counts on each image. |
| D5 | Score activation | `sigmoid()` of the class scores and of the objectness ([L298-L300](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L298-L300)) is in the graph (`/Sigmoid`, `/Sigmoid_1`, row G10). | `post.object.decode` | not used (`scores` is already a probability) | `exact` | none |
| D6 | Score source and class source | Upstream: `max_scores, labels = torch.max(sigmoid(cls), 1)`, score `max_scores * sigmoid(obj)` ([L307-L313](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L307-L313)). Graph: the person score where the argmax is 0, else 0 (row G10). For a prior with the upstream label 0, the graph score is the upstream score. | `post.object.decode` | `scores_output: scores`; no `score_field`, no `class_field`, no `class_logits_output` | `exact` | none. A score 0 never passes `nms.score_threshold` 0.01. On a tie of class 0 with another class, the ONNX `ArgMax` gives class 0, and `torch.max` does not promise an index; the score value is the same (ADR-CD9M). |
| D7 | Thresholds from the upstream test config | `test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.65))` ([L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L70)). No `min_bbox_size`, `nms_pre` or `max_per_img`; `_bbox_post_process` has no size filter ([L351-L397](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L351-L397)). No final confidence step. Exporter value: `OBJECT` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/sidecar.py)). | `post.object.selection.nms`, `post.object.decode` | `nms.iou_threshold: 0.65`, `nms.score_threshold: 0.01`; no `min_box_size`; `min_score: 0.7` | `exact` | none. `min_score` is host policy; 0.7 is the host default, not an upstream value (OpenMMLab-Exporter ADR-XG3E item 6). |
| D8 | Threshold comparison, its dtype, and the tie order | `valid_mask = flatten_objectness[img_id] * max_scores >= cfg.score_thr` ([L308-L309](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L308-L309)): `>=` in float32. mmcv sorts the scores before the NMS, with no fixed order of equal scores. | `post.object.decode` (Selection behaviour) | strict `>` (`score > 0.01`); tie order: the lower row first | `out of scope` | The upstream keeps a score equal to `score_thr`; the spec drops it. This changes only a candidate whose float32 score is exactly float32(0.01). The verdict is `out of scope` by the user ruling of 2026-11-06 (OpenMMLab-Exporter ADR-8QD0 item 3 on `main`, [permalink](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/96da6e69eedfe5978f133f29d8b6a76c7bf25392/decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)), with no proposal. The rebuild keeps the ruling (OpenMMLab-Exporter ADR-XG3E item 7): the property and the spec text did not change. The user confirmed it for the rebuild on 2026-12-08. |
| D9 | Row limits | No `max_per_img` (row D7). `batched_nms` returns all survivors; 8400 rows are below `split_thr` 10000 ([L299-L334](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L299-L334)). | `post.object.selection.nms` | no `max_detections`, no `top_k`, no `nms.post_nms_top_k` | `exact` | none |
| D10 | Classes | Label 0 is `person` ([L17-L19](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/datasets/coco.py#L17-L19)); the head has `num_classes=80` ([L42](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L42)). The graph gives only the class-0 score (row G10). | `post.object.decode` | `object.classes: [person]`; no `keep_classes` | `exact` | none. One class and no class source (`V-post.object.decode-9`). Row X3 gives the labels 1 to 79. |
| D11 | Unprojection to the source image | `results.bboxes /= scale_factor.repeat((1, 2))` ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)), `w_scale = new_w / w`, `h_scale = new_h / h` ([L180-L183](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L180-L183)). With the offsets 0: `x_src = x * src_w / n_w`. | `post.unprojection`, `pre.resize.letterbox` (Inverse) | the `letterbox` inverse with `left = top = 0` | `exact` | none in exact arithmetic. The upstream divides by float32(`n_w / src_w`); the host multiplies by `src_w / n_w`. Parity covers the effect (Parity proof). |
| D12 | Box clamp and box-size filter | `_bbox_post_process` only rescales and runs the NMS ([L386-L397](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L397)); `_bbox_decode` does not clip ([L326-L349](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L326-L349)); `SingleStageDetector.predict` adds no clip ([L81-L115](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/detectors/single_stage.py#L81-L115)). No step drops a small box. | `post.object.decode` | `clamp_boxes: false`; `min_box_size` omitted | `exact` | none |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | No pose output (role `object_detector` only, row F2). | `post.keypoint.schema` | `not used` | `exact` | none |
| K2 | `point_names` | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K3 | Skeletons | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K4 | Output geometry, decode method and its parameters | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K5 | Keypoint axis and keypoint count | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K6 | Bottom-up row alignment | No pose output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No pose output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score | No pose output. | `post.keypoint.decode.simcc` | `not used` | `exact` | none |
| K10 | Overlay (optional) | No pose output. | `post.keypoint.overlay` | `not used` | `exact` | none |
| K11 | Landmark schema | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K12 | Score map | No `simcc` output. | `post.keypoint.score_map` | `not used` | `exact` | none |

### License

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.license` | `license: {model, training_data: [2 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); URL `https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE`, read on 2026-11-06 by the license research of this exporter). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none. The rebuild did not read the page again (OpenMMLab-Exporter ADR-XG3E item 8). |
| LC3 | The datasets of the training run | One training set: `CocoDataset` with `ann_file='HumanArt/annotations/training_humanart_coco.json'` ([L121-L135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L121-L135)); `train_dataloader` uses only it ([L151-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L151-L156)). Size `m` inherits it ([L1](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L1)). The Human-Art README says that the file is the assembly of COCO and Human-Art (secondary; read on 2026-11-09). | `common.license` | `COCO 2017 (train2017, person annotations)` and `Human-Art`, `use: training` | `exact` | none. The rebuild checked the config on 2026-12-03 (OpenMMLab-Exporter ADR-XG3E item 8). |
| LC4 | The datasets of each start checkpoint | No start checkpoint and no teacher: the configs have no `load_from`, no checkpoint `init_cfg` and no teacher; `default_runtime.py` sets `load_from = None` ([L23](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/configs/_base_/default_runtime.py#L23)); `CSPDarknet` starts from a Kaiming init ([L192-L198](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/backbones/csp_darknet.py#L192-L198)). | `common.license` | no `use: pretraining` entry | `exact` | none |
| LC5 | License of each dataset | COCO 2017: the COCO terms of use (`https://cocodataset.org/#termsofuse`, read on 2026-11-06): CC BY 4.0 for the annotations; the images follow the Flickr Terms of Use. Human-Art: the "Data license" document of the download form (read on 2026-11-06): CC BY-NC-SA 4.0 for the annotations. SPDX License List 3.29.0. | `common.license` | `CC-BY-4.0 AND LicenseRef-COCO-Images`; `CC-BY-NC-SA-4.0` | `exact` | none. The rebuild did not read the pages again (OpenMMLab-Exporter ADR-XG3E item 8). The user accepted this for the rebuild on 2026-12-08. |
| LC6 | Each `unknown` value and its reason | No value is `unknown`. | `common.license` | no `unknown` | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/writer.py) `build`: `batching.batch` from the published lineage records; `precision_artifacts` and `output_shapes` from the published files. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; `sizes.m.onnx.precision_artifacts` and `sizes.m.onnx.output_shapes` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0"` and a dumper that quotes it. | `format.versioning` | `schema_version: "2.0.0"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`; `published` refuses a `null` lineage value. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The sidecar has no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `load_sidecar` of skellytracker `d6da108` (its typed model forbids an undeclared key) loads the sidecar. | `format.composition` | spec keys only | `exact` | none |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check` of skellyspecs. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source: {name: openmmlab-exporter, version: 1.0.0}`; `sha256` on each `filename` | `exact` | none |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/object_detectors/yolox-person"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/object_detectors/yolox-person/yolox-person.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | The export chain writes the files to `FOLDER` ([`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/export/chain.py)). | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Image decode | `LoadImageFromFile` with the `cv2` decoder ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)). | none | `not used` | `out of scope` | A step before the runtime contract. Parity gives both sides the same decoded pixels (the upstream pipeline with `mmdet.LoadImageFromNDArray`). |
| X2 | `LoadAnnotations`, the meta keys of `PackDetInputs` and the evaluator | Config [L144-L148](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L144-L148). | none | `not used` | `out of scope` | Steps of the evaluation. They change no input pixel and no detection. |
| X3 | Upstream detections with a label from 1 to 79 | The head has 80 classes ([L42](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L42)); the upstream gives each row its argmax label ([L307-L314](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L307-L314)). The training data has person boxes only (row LC3). | none | `not used` | `out of scope` | A step after the runtime contract: a consumer of a person detector keeps the label 0. The graph keeps it (row G10). The upstream NMS is per class, so the person rows do not change. Parity: 0 of 209 upstream final rows on 16 images have another label. |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/object_detectors/yolox-person/yolox-person.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/openmmlab_exporter/families/yolox_person/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3` |
| Differences from the spec reference example of the same family | The landed example (version 4) has six sizes. This sidecar has the size `m` only, new SHA-256 values and `source.version: 1.0.0`. The `input`, `outputs`, `object` and `license` blocks have the same values. |
| Rows that are `unverified` | none |

**Draft.** none (the writer code writes the sidecar).

## Validation checklist

`load_sidecar` of skellytracker `d6da1085addc7507b9718bf2d2292cc6808648cf` loads the sidecar with
`schema_version: "2.0.0"` (2026-12-08). This package version implements the open target, so the
note of the template about `SidecarModel` does not apply to it. "Package" below means this load.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.versioning-2`, `V-format.composition-1` to `V-format.composition-6`, `V-common.identity-1`, `V-common.identity-7`, `V-common.identity-8` | pass (`V-format.versioning-1`: `n/a until a final release loads the target`) | package; `sidecar_refs.py --check` of skellyspecs `0901233` |
| License | `V-common.license-1` to `V-common.license-7` | pass | by hand, rows LC1 to LC6 |
| Sizes and artifacts | `V-common.sizes_and_artifacts-3`, `-8`, `-10`, `-12`, `V-common.batch_conversion-1` to `-3` | pass | package; `intake_gate.py batch` |
| Input, resize, normalization | `V-common.input-1`, `V-pre.resize.letterbox-1`, `V-pre.resize.interpolation-1`, `V-pre.resize.interpolation-2` | pass | package |
| Outputs (common) | `V-common.outputs-4` | pass | package |
| Detection | `V-post.object.selection.nms-1`, `V-post.object.decode-9` | pass | package; `V-post.object.decode-9` by hand (row D10) |
| Pose | not used | not used | no pose output |
| Overlay | not used | not used | no overlay |

**Checks of the exporter.**

| Check | Script or command (path and commit) | Result |
|---|---|---|
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `c550866` | pass (5 tests) |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("yolox-person@openmmlab-exporter", user_root="exports")` in the parity run | pass |

## Parity proof

The ONNX host is the skellytracker package (path source, commit `d6da108`). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The full results are OpenMMLab-Exporter ADR-537T.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Preprocessed input: max abs difference 0 for each image (pass gate; Parity step 4). Final boxes and scores: the check of step 3 of "The gate on the reference files", with `final_limit` = the export error in the final quantity (the upstream decode of the ONNX outputs on the upstream tensors against the upstream finals; box in model-input pixels, scaled to source pixels for each image) (pass gate). `raw_limit`: boxes 0.05 and scores 0.0001 (fp32), 1.0 and 0.002 (fp16) (parity.md defaults). A draft run used `final_limit` = the raw export error and failed fp16 on one image by an NMS winner change; ADR-537T records the replaced gate. |
| Test images, and the branch that each image runs | The 13 images of the standard parity set (`stop_gap: true`): upscale (612 and 320 px), portrait and landscape, odd pad gaps (427, 181), two images with no person, many persons. 3 made images (`cv2.resize`, `INTER_AREA`; `pixels_sha256` in `parity.yaml`): downscale with a fraction below 0.5 (`1001x751`, 480.1598), above 0.5 (`1001x669`, 427.7323), upscale with a fraction of exactly 0.5 (`256x101`, 252.5). |
| Branches that no real image reaches | A score exactly equal to `nms.score_threshold`, an NMS tie and a NaN: the package tests of skellytracker `d6da108`. |
| Upstream reference | mmdet 3.3.0, config `yolox_m_8xb8-300e_humanart.py`, the test pipeline (with `mmdet.LoadImageFromNDArray`) and `model.predict` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/c5508669ec400991556a856e875b4e1b2d57c9b7/decisions/scripts/parity_upstream.py) `infer` |
| Export error | Raw outputs on the candidate rows: box 0.000671 px, score 9.30e-6 (fp32); 0.623 px, 0.0150 (fp16). Final quantity: box 0.000519 model px, score 4.77e-7 (fp32); 2.757 model px, 0.000257 (fp16). |
| Preprocessed input | 0.0 for each of 16 images, fp32 and fp16 |
| Row count for each image | equal on each image: 51 rows on 16 images (rows with a score above `min_score` 0.7) |
| Boxes, scores and classes in source-image coordinates | Largest box difference divided by the tolerance of its image: 1.0 (fp32), 0.99999953 (fp16). Largest score difference: 4.77e-7 (fp32), 0.000257 (fp16). Unpaired rows: 0. Each class is `person`. |
| Keypoints and keypoint scores | not used (no keypoint role) |
| Final outputs of another role | not used |
| Result | `pass` (fp32 and fp16). The fp32 box check passes with no margin: the largest box difference equals the export error of the same quantity. The ratio is 1.0 because, on the worst image, the package decode and the upstream decode of the same ONNX outputs give bit-identical boxes: the package adds no error to the export error. |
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
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project ../freemocap/skellytracker --no-sync python -B ../freemocap/skellytracker/tools/intake_gate.py batch --fields <fields file> --out handover/model-yolox-person@openmmlab-exporter/batch`; skellytracker `68c306526e9d379953b96f2cf49449249d572f58` (the batch tool runs in the checkout, which had no uncommitted change); onnx 1.22.0, onnxruntime 1.30.0 |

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
| `out of scope` rows to tell the user | D8 (the `>=` score comparison; kept user ruling of 2026-11-06), X1, X2, X3 |
| Spec defects that you found and did not propose | none |
| Findings of earlier responses | none open: response r6 to version 4 is `landed` with no open finding. Version 5 has no response. |
| Notes and questions to the skellytracker session | (1) The bundle has one size, `m`. A landing as it is removes the sizes `n`, `t`, `s`, `l` and `x` from the package sidecar (user ruling of 2026-12-08, OpenMMLab-Exporter ADR-M007). The built-in pipeline `yolox-rtmw-wholebody` pins `m`, so it keeps its size. (2) The new ONNX files change the sidecar hash, so the package sidecar and the pinned `sidecar_sha256` of the node `person` of the built-in pipeline `yolox-rtmw-wholebody` change at landing. The bundle `model-rtmw-wholebody133@openmmlab-exporter` version 8 changes the node `wholebody` of the same pipeline; please land the two together. (3) The fp32 box check passes with no margin (largest difference / tolerance = 1.0). The package decode and the upstream decode of the same ONNX outputs give bit-identical boxes on the worst image, and a rerun measures both numbers again on the same machine. The user ruled to keep the gate as it is (2026-12-08). (4) The user confirmed row D8 (`out of scope`) and the license blocks of the research of 2026-11-06 for the rebuild on 2026-12-08 (OpenMMLab-Exporter ADR-XG3E items 7 and 8). (5) This version replaces version 5, which was not reviewed. |
