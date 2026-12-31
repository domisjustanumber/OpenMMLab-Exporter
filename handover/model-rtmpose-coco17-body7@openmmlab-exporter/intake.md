# Model intake: rtmpose-coco17-body7

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`1afdfa1ec4c22b30463aa90953e4821aa6da359e`. The instruction text of the template is not copied.
Each table and each pre-filled row of the template is here, in the template order.

**Notation of this intake.** Each upstream citation is a GitHub permalink at the full SHA of the
release tag of its repo:

| Upstream | Release | SHA |
|---|---|---|
| open-mmlab/mmpose | `v1.3.2` | `5408bc76f5b848cf925a0d1857899011d8c5b497` |
| open-mmlab/mmcv | `v2.1.0` | `57c4e25e06e2d4f8a9357c84bcd24089a284dc88` |
| open-mmlab/mmengine | `v0.10.3` | `02f80e8bdd38f6713e04a872304861b02157905a` |

The export image `openmmlab-exporter-v2:df-626f75c0e9cd` installs mmpose 1.3.2, mmcv 2.1.0 and
mmengine 0.10.3 (OpenMMLab-Exporter ADR-Z73T). On 2026-12-25, the SHA-256 of each of the seven configs and of the dataset meta
in the image equalled the SHA-256 of the file at the SHA of the table.

**The seven configs.** A row that cites a config line cites the `m-256` config. The cited value is the
same in each size, unless the row says otherwise. A script compared the codec, the data preprocessor, the
head type, the `val_pipeline` and the input size of the seven upstream files (2026-12-25).

Each exporter citation is a permalink at the exporter commit `7dab7f6dbee063f4ca1c1f8f41a150ed5b855382` of the branch
`dom/more-models` of OpenMMLab-Exporter. Each `ADR-<ID>` of OpenMMLab-Exporter is the file
`decisions/entries/<ID>-*.md` at that commit or later on the branch.

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/keypoint_detectors/rtmpose/coco17/rtmpose-coco17-body7-{t,s,m-256,l-256,m-384,l-384,x}_b{1,2,3,6}_{fp32,fp16}.onnx` (56 files). One run of the export chain made all of them (OpenMMLab-Exporter ADR-CQ20, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs.yaml`: the script [`inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/sidecar/inputs.py), its commit and the SHA-256 of `<size>.npy` for each size. Shape `[6, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`) or `[6, 3, 384, 288]` (`m-384`, `l-384`, `x`), float32: the first person of the first 6 images with a person of the standard parity set, made by `preprocess_image` of the skellytracker package on the sidecar. The bundle does not hold the files (OpenMMLab-Exporter ADR-EJF8 item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py`: codec [L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47), model [L50-L97](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L50-L97), `val_pipeline` [L135-L140](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L135-L140). The other sizes: row Header. | `found` |
| The upstream preprocessing code | `LoadImage` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)), `GetBBoxCenterScale` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52), [L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L77)), `bbox_xyxy2cs` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), `get_warp_matrix` ([L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)), `TopdownAffine` ([L56-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L118)), `PackPoseInputs` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | `RTMCCHead.predict` ([L163-L246](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L163-L246)), `SimCCLabel.decode` ([L170-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L170-L198)), `get_simcc_maximum` ([L41-L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L99)), `TopdownPoseEstimator.add_pred_to_datasample` ([L122-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L122-L159)). | `found` |
| One reference output of the upstream library on a known image | `parity/<size>.<precision>.npz` of this bundle for each size: the upstream final keypoints and scores of 53 persons, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_upstream.py) in the export image (the mmpose top-down pipeline and `model.predict` with `flip_test=False`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training sets: [L293-L372](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L293-L372) and [L377-L387](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L377-L387). The start checkpoints: row LC4. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `rtmpose-coco17-body7` |
| Sizes | `t`, `s`, `m-256`, `l-256` (input 256 x 192), `m-384`, `l-384`, `x` (input 384 x 288) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `dom/more-models` |
| Exporter commit | `8e5ad17a0fb7d08522ccf041682b7b01d2dd06f3`: the check scripts of the final runs. The code of the family, the sidecar and the ONNX files did not change after `7dab7f6dbee063f4ca1c1f8f41a150ed5b855382`, the commit of the permalinks. A later commit adds the results (OpenMMLab-Exporter ADR-GSM8) and the payload; the field `source_commit` of the fields file names the commit of this row. |
| Upstream library and version | mmpose 1.3.2, with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8) |
| Upstream config (file path, and upstream commit or release) | mmpose at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`): the table **Configs and checkpoints** |
| skellyspecs commit of the spec text that you read | `1afdfa1ec4c22b30463aa90953e4821aa6da359e` |
| skellytracker commit of the package that you ran | `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51` (a git source with this commit in `pyproject.toml`; OpenMMLab-Exporter ADR-G9SM) |
| Spec version that you read | `2.0.0`, the open target. The sidecar format version is `2.0.0-alpha.2` |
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

**ONNX files.** The b1, b2 and b6 files are verification-only. Each SHA-256 equals the record of `lineage.json`.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `rtmpose-coco17-body7-t_b1_fp32.onnx` | `t` | 1 (verification batch) | fp32 | verification-only | `17152b84b1f2262b19e8fd6df57234ca4f56e51de8b620fa97dcf879c8290bf2` |
| `rtmpose-coco17-body7-t_b1_fp16.onnx` | `t` | 1 (verification batch) | fp16 | verification-only | `c3d8a2e1674b9b27135baf39838a79c70b6e008f4c73462074ae5471b3a4eb2a` |
| `rtmpose-coco17-body7-t_b2_fp32.onnx` | `t` | 2 (verification batch) | fp32 | verification-only | `70e16ee82c86b4ea722c399767b3e8573b7e353402e9072ea9866e116289a236` |
| `rtmpose-coco17-body7-t_b2_fp16.onnx` | `t` | 2 (verification batch) | fp16 | verification-only | `66bd89a1afa2a0e89da1e224faf0f1509b1d182d9dc01aa580871973fb02bb36` |
| `rtmpose-coco17-body7-t_b3_fp32.onnx` | `t` | 3 | fp32 | published | `abe9bd1f449b860a2145e6011e7f6cabff4f9c588275bf0deb3b12883cd0c38c` |
| `rtmpose-coco17-body7-t_b3_fp16.onnx` | `t` | 3 | fp16 | published | `83e15d8b522c6cc2da71d654d5fa012cce4cd1f80bb8b41d6166d21132d52b9f` |
| `rtmpose-coco17-body7-t_b6_fp32.onnx` | `t` | 6 (verification batch) | fp32 | verification-only | `4f2169d68ab094d0916790138aa8bd2b203b07e83b6210120fea003716f3ed6f` |
| `rtmpose-coco17-body7-t_b6_fp16.onnx` | `t` | 6 (verification batch) | fp16 | verification-only | `105afe828ca78f2dc2a5f7832bc23e3e756ff6111576f8dba9aefb391536a6ff` |
| `rtmpose-coco17-body7-s_b1_fp32.onnx` | `s` | 1 (verification batch) | fp32 | verification-only | `50a002fb011a409debf3395a740b27674a271329c63d7f88daf8673c28088c76` |
| `rtmpose-coco17-body7-s_b1_fp16.onnx` | `s` | 1 (verification batch) | fp16 | verification-only | `d1037f0a0a336826ca4ec937f63c219e70492b9d3badc188d987a7e2c9bc0fca` |
| `rtmpose-coco17-body7-s_b2_fp32.onnx` | `s` | 2 (verification batch) | fp32 | verification-only | `d78dfa449f89e62b727236c047d4587c68ced1534f3968c5fddd59924b145bb9` |
| `rtmpose-coco17-body7-s_b2_fp16.onnx` | `s` | 2 (verification batch) | fp16 | verification-only | `b1bfdc359c1c6aca73608a46ea6e9ce4596b26b0b0e89d5a9a64bc647b4ac3c3` |
| `rtmpose-coco17-body7-s_b3_fp32.onnx` | `s` | 3 | fp32 | published | `a257e73107c82e468ee3ebc49fec71bb2f334faf6077fc0f623db1de544f6508` |
| `rtmpose-coco17-body7-s_b3_fp16.onnx` | `s` | 3 | fp16 | published | `3289bb8bad13a3ad6a46c3b9f6ab67236fd1269e03271211d633595eb8e348fa` |
| `rtmpose-coco17-body7-s_b6_fp32.onnx` | `s` | 6 (verification batch) | fp32 | verification-only | `52a9cfcae8f70c746f914a8d3d585c8945e69df6511095d19da44bc9ef1f16af` |
| `rtmpose-coco17-body7-s_b6_fp16.onnx` | `s` | 6 (verification batch) | fp16 | verification-only | `c1631a2d49347b6faa4fc8c5800409aff0059a6cfea22beef3141143dd4102b9` |
| `rtmpose-coco17-body7-m-256_b1_fp32.onnx` | `m-256` | 1 (verification batch) | fp32 | verification-only | `3f6604d7c7e46cd0c3f09acf2ccc950147a11efbda2611230bd373accf2eebe8` |
| `rtmpose-coco17-body7-m-256_b1_fp16.onnx` | `m-256` | 1 (verification batch) | fp16 | verification-only | `bcd90f818e24519720ab0211b995351437e1b7d1318ac71ff2adcc30b072c789` |
| `rtmpose-coco17-body7-m-256_b2_fp32.onnx` | `m-256` | 2 (verification batch) | fp32 | verification-only | `934cf92f17c4c6ce12870d2df15302d038cf9227a3fffb9f62fb385ed9cace51` |
| `rtmpose-coco17-body7-m-256_b2_fp16.onnx` | `m-256` | 2 (verification batch) | fp16 | verification-only | `9e736331b3df2e486b38378c2c84e456b711c239fa53f5ebe907df35c6c60446` |
| `rtmpose-coco17-body7-m-256_b3_fp32.onnx` | `m-256` | 3 | fp32 | published | `b27110fa54d6036eb85f009aceb582a8d0ebcb7d912cbc8e78052b33e9715140` |
| `rtmpose-coco17-body7-m-256_b3_fp16.onnx` | `m-256` | 3 | fp16 | published | `12f79706c3c18233f4963bd853923ee5e2e41ee832c55d1d180e3171e95c1828` |
| `rtmpose-coco17-body7-m-256_b6_fp32.onnx` | `m-256` | 6 (verification batch) | fp32 | verification-only | `a15224f3a7744f20286869b169b1f72a330758054476abd9e43e06d684ecd423` |
| `rtmpose-coco17-body7-m-256_b6_fp16.onnx` | `m-256` | 6 (verification batch) | fp16 | verification-only | `8d351dd0f39f2995a902cf88e708bb4e7d79adf9a31197db161e25e1d4a7b7d8` |
| `rtmpose-coco17-body7-l-256_b1_fp32.onnx` | `l-256` | 1 (verification batch) | fp32 | verification-only | `59cf06bab5bcdeac9b2e707b11604da9954f6e5a474dec89b971ab911e59720e` |
| `rtmpose-coco17-body7-l-256_b1_fp16.onnx` | `l-256` | 1 (verification batch) | fp16 | verification-only | `31a69f7e17df3b249013df04aebf55fdcdc051bce496ae358be57f091d6a2562` |
| `rtmpose-coco17-body7-l-256_b2_fp32.onnx` | `l-256` | 2 (verification batch) | fp32 | verification-only | `53009d5ad252220cf895df9f7b14be47f311fd78081d1f4e1e85aa229ffb7779` |
| `rtmpose-coco17-body7-l-256_b2_fp16.onnx` | `l-256` | 2 (verification batch) | fp16 | verification-only | `681025d93f9c2f029c5c892ff15d44644ff7e6e95cf231dc2bc854f10dd64e9c` |
| `rtmpose-coco17-body7-l-256_b3_fp32.onnx` | `l-256` | 3 | fp32 | published | `22429997f1cdd963c2cb970640ee98b8363888debc2d3b42c8f1c8c5f3ddaf4c` |
| `rtmpose-coco17-body7-l-256_b3_fp16.onnx` | `l-256` | 3 | fp16 | published | `7fe96a5a9ba72c2915315496cc0d7257ce5dbaf7475116c3c974842de215c5cc` |
| `rtmpose-coco17-body7-l-256_b6_fp32.onnx` | `l-256` | 6 (verification batch) | fp32 | verification-only | `659fbc80bca1b3189f65237974d723e744e32c4fa3a8c7367abcd0f855f9934d` |
| `rtmpose-coco17-body7-l-256_b6_fp16.onnx` | `l-256` | 6 (verification batch) | fp16 | verification-only | `d196374500b361fb68a195ee649a6833c75b91afb6cc4cf257c2ab670f206f47` |
| `rtmpose-coco17-body7-m-384_b1_fp32.onnx` | `m-384` | 1 (verification batch) | fp32 | verification-only | `e0f0de2ac918418d1bf4fce5caf342832ed50c070854a5a919ff8ed21775cc2a` |
| `rtmpose-coco17-body7-m-384_b1_fp16.onnx` | `m-384` | 1 (verification batch) | fp16 | verification-only | `e55091973a3156aaf0d3d7b51d218e20718d4bdd00fd9476639bb886feb600db` |
| `rtmpose-coco17-body7-m-384_b2_fp32.onnx` | `m-384` | 2 (verification batch) | fp32 | verification-only | `a979ea136a9c047434221f3aa7b0847c49a74f137852c6206d46b60f096e6722` |
| `rtmpose-coco17-body7-m-384_b2_fp16.onnx` | `m-384` | 2 (verification batch) | fp16 | verification-only | `bbcd47fdfed552de32e3403a5cf354e7e4c5135253387cc55b3d82bc3bd39c29` |
| `rtmpose-coco17-body7-m-384_b3_fp32.onnx` | `m-384` | 3 | fp32 | published | `d4abe626a84a0c2d4fa78dd372376d2785abcb288da6c9daedda2ec2c7b6391d` |
| `rtmpose-coco17-body7-m-384_b3_fp16.onnx` | `m-384` | 3 | fp16 | published | `5a2fded8ee51579febbc2ebfa4e3bceb9af0b439755184b239f1dceaef32138c` |
| `rtmpose-coco17-body7-m-384_b6_fp32.onnx` | `m-384` | 6 (verification batch) | fp32 | verification-only | `40ad298e98d8ed46e721068a331bc8997377dd94460d8fa40fc8f6a6065245bb` |
| `rtmpose-coco17-body7-m-384_b6_fp16.onnx` | `m-384` | 6 (verification batch) | fp16 | verification-only | `84457e2607401f3a95454462484d8faab9de628b8ab9de262a4623605c7cb2ad` |
| `rtmpose-coco17-body7-l-384_b1_fp32.onnx` | `l-384` | 1 (verification batch) | fp32 | verification-only | `8be8a926c2a50e8695575788b3504a70bb55e1a20c36f7c19937191ca2d8ce71` |
| `rtmpose-coco17-body7-l-384_b1_fp16.onnx` | `l-384` | 1 (verification batch) | fp16 | verification-only | `d3672c8ab82788ee88d1dbcc6f3ac77da5edc8d9598a57bc4b0468144adb6271` |
| `rtmpose-coco17-body7-l-384_b2_fp32.onnx` | `l-384` | 2 (verification batch) | fp32 | verification-only | `99b059109359b89030996fdd5788c2b6e0f3a48a3f403a8a51142a4f0dc26d9f` |
| `rtmpose-coco17-body7-l-384_b2_fp16.onnx` | `l-384` | 2 (verification batch) | fp16 | verification-only | `96ef4f47b6e1f1a92c79bc516f99069b2cf08c2a04810a81082c1f01731a064c` |
| `rtmpose-coco17-body7-l-384_b3_fp32.onnx` | `l-384` | 3 | fp32 | published | `528910a797738758335ec24ef9c1c475f59bfb5ecdba1f64567d91e4ea2700cb` |
| `rtmpose-coco17-body7-l-384_b3_fp16.onnx` | `l-384` | 3 | fp16 | published | `625c564f88935a6ec23ab10b7518fc40fd520e76377a2ca0808da2def343a016` |
| `rtmpose-coco17-body7-l-384_b6_fp32.onnx` | `l-384` | 6 (verification batch) | fp32 | verification-only | `338bb80735dfd182f0f5623a4967e7b847018252d5c20552eb95e6bba6c12114` |
| `rtmpose-coco17-body7-l-384_b6_fp16.onnx` | `l-384` | 6 (verification batch) | fp16 | verification-only | `325a362584edc61f63878f5d43841aab034ea6c11259d2d23113959169337269` |
| `rtmpose-coco17-body7-x_b1_fp32.onnx` | `x` | 1 (verification batch) | fp32 | verification-only | `1ad131f532f27a7b42e2e8e9953151889adb7866dadc25d762a44ee2b85270ce` |
| `rtmpose-coco17-body7-x_b1_fp16.onnx` | `x` | 1 (verification batch) | fp16 | verification-only | `9864122e54a46b197868964a3f22164804d9adb2342e11927738007ee61a8a62` |
| `rtmpose-coco17-body7-x_b2_fp32.onnx` | `x` | 2 (verification batch) | fp32 | verification-only | `86d68a1ee1fff6f67af6bcd3aa0b7596bd6ab541e846736e005a3d34e2ead046` |
| `rtmpose-coco17-body7-x_b2_fp16.onnx` | `x` | 2 (verification batch) | fp16 | verification-only | `441825209c624259672df859ce64221ab47fe20e01b5f009d91ecf13783588e9` |
| `rtmpose-coco17-body7-x_b3_fp32.onnx` | `x` | 3 | fp32 | published | `42edd44d8cd166c62e7614dc98610e1ac0077d0a48b45937ee3e92833296271d` |
| `rtmpose-coco17-body7-x_b3_fp16.onnx` | `x` | 3 | fp16 | published | `4db5c4fcfacadda247d6cff6845f9ca00ca52b9250f5cb0767f6fe6e4b8f2a5b` |
| `rtmpose-coco17-body7-x_b6_fp32.onnx` | `x` | 6 (verification batch) | fp32 | verification-only | `d66858b2945c6b32a9dd1c96c4132e682dc1f7c31a33dee49f6579a287297f2b` |
| `rtmpose-coco17-body7-x_b6_fp16.onnx` | `x` | 6 (verification batch) | fp16 | verification-only | `a6aaa1f58fc0f6d0dfd9f4951730fe04eb51eba69b4a41178b241233424591c7` |

## Property table

**Graph read.** The graph rows read the 14 b3 files with `onnx` 1.22.0 on 2026-12-25: the input, the outputs, the consumers of the input, the
producers of the outputs and the op counts. The batch-conversion check read the b1, b2 and b6 files.

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Graph read: the one input of each file is `input`. | `common.input` | `input.name: input` | `exact` | none |
| G2 | Input dtype | Graph read: `input` is `FLOAT` in both files. In the fp16 file, the consumer of `input` is the `Cast` node `input_cast_to_/backbone/stem/stem.0/conv/Conv` (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `exact` | none |
| G3 | Input layout | Graph read: `input` is `[3, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`) and `[3, 3, 384, 288]` (`m-384`, `l-384`, `x`), NCHW. No conversion: the `torch.onnx.export` of the mmpose model gives NCHW. | `common.input` | `not used` | `exact` | none |
| G4 | Input dims for each size | Graph read: `[B, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`) and `[B, 3, 384, 288]` (`m-384`, `l-384`, `x`), each dim a static `dim_value`. | `common.sizes_and_artifacts`, `common.input` | `sizes.<size>.input.shape: [-1, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`) or `[-1, 3, 384, 288]` (`m-384`, `l-384`, `x`) | `exact` | none |
| G5 | Output 0: name, dtype and shape | Graph read: `simcc_x`, `FLOAT`, `[B, 17, 384]` (`t`, `s`, `m-256`, `l-256`) and `[B, 17, 576]` (`m-384`, `l-384`, `x`); 384 = 192 x `simcc_split_ratio` 2.0 and 576 = 288 x 2.0 ([L45](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L45)). The producer is `/head/cls_x/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `{name: simcc_x, dtype: {fp32: float32, fp16: float32}, semantic: simcc_x}`; `output_shapes`: `[3, 17, 384]` (`t`, `s`, `m-256`, `l-256`) and `[3, 17, 576]` (`m-384`, `l-384`, `x`) | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `simcc_y`, `FLOAT`, `[B, 17, 512]` (`t`, `s`, `m-256`, `l-256`) and `[B, 17, 768]` (`m-384`, `l-384`, `x`); 512 = 256 x `simcc_split_ratio` 2.0 and 768 = 384 x 2.0 ([L45](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L45)). The producer is `/head/cls_y/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `{name: simcc_y, dtype: {fp32: float32, fp16: float32}, semantic: simcc_y}`; `output_shapes`: `[3, 17, 512]` (`t`, `s`, `m-256`, `l-256`) and `[3, 17, 768]` (`m-384`, `l-384`, `x`) | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name (OpenMMLab-Exporter ADR-CQ20). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis | Graph read: dim 0 of `input`, `simcc_x` and `simcc_y`. `batch/report.json` V3 changed only dim 0, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 42 tuples (seven sizes x fp32 and fp16 x `N` = 1, 2, 6), V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `simcc_x` and `simcc_y` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the input goes to the stem `Conv` (fp32) or to a `Cast` and then the stem `Conv` (fp16). The graph has 0 `Sub` nodes; no `Div` or `Mul` reads the input. The upstream normalizes in the data preprocessor, outside the model ([L52-L56](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L52-L56)). The export wraps `head(extract_feat(x))` ([`topdown_simcc.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/topdown_simcc.py)). | `pre.normalize` | `input.normalization: imagenet` (the host normalizes; row T10) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. | `post.object.decode` | `not used` (no object role) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No object role (row F2). | `post.object.selection.none` | `not used` | `exact` | none |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "rtmpose-coco17-body7"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/__init__.py)). `{family}-{group}`; the user approved the name on 2026-12-25, through the coordinating skellytracker session. | `common.identity` | `model_id: rtmpose-coco17-body7` | `exact` | none |
| F2 | `role` | `type='TopdownPoseEstimator'` ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L51)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.identity` | `role: [keypoint_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size letter, with the input height when a letter has two input sizes. The sizes differ in `deepen_factor`, `widen_factor`, the channel counts, the input size, `sigma`, the training settings and the start checkpoint (a `diff` of the upstream files, 2026-12-25). | `common.sizes_and_artifacts` | `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x` | `exact` | none |
| F4 | One contract for all sizes | The seven configs have the same pipeline, normalization, codec type, split ratio and keypoint count (section Notation, "The seven configs"). | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `keypoint` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `rtmpose-coco17-body7-<size>_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "RTMPose Body (COCO 17)"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.identity` | `display_name: RTMPose Body (COCO 17)` | `exact` | none |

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
| T6 | Border value, for each channel, and the border mode | `cv2.warpAffine(results['img'], warp_mat, warp_size, flags=cv2.INTER_LINEAR)` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): no `borderMode` and no `borderValue`, so `BORDER_CONSTANT` and 0 in each channel. | `pre.resize.affine_crop` (`crop_policy.pad_value`, `crop_policy.border_mode`) | `crop_policy.pad_value: 0`; `crop_policy.border_mode` omitted: the default is `constant` | `exact` | none |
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
| D11 | Unprojection to the source image | `keypoints / input_size * input_scale + input_center - 0.5 * input_scale` ([L150-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L150-L156)): `M^-1` with no 0.5 offset. The decode gives model-input pixels: `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.unprojection`, `pre.resize.affine_crop` (Inverse), `post.keypoint.decode.simcc` | the `affine_crop` Inverse | `near-miss` | Accepted near-miss against the upstream library mmpose (the parity reference): [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 1. mmpose calculates in float64 and stores the result in a float32 array. The host applies the Inverse of `M` in float64 and gives float64. Measured effect: 52 or 53 of 53 persons in each size have a difference; the largest is 0.000063 source px and 0.0018 model-input px; the scores are equal ([`float32_postprocess_effect.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/scripts/float32_postprocess_effect.py)). The difference grows with the image size; no large image was measured. Parity passes with its limits. |
| D12 | Box clamp and box-size filter | No object role. | `post.object.decode` | `not used` | `exact` | none |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | `type='TopdownPoseEstimator'` ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L51)); the test set reads detector boxes (`bbox_file`, [L496-L497](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L496-L497)). | `post.keypoint.schema` | `estimator_type: top_down` | `exact` | none |
| K2 | `point_names` in native output order | The meta `configs/_base_/datasets/coco.py`: `keypoint_info` ids 0 to 16 ([L13-L128](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L13-L128)); `out_channels` is 17 ([L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L77)). `POINT_NAMES` of the exporter ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)) are these names in order. | `post.keypoint.schema` | the 17 names, `nose` … `right_ankle` | `exact` | none |
| K3 | Skeletons | `skeleton_info` of the meta: 19 links ([L129-L173](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L129-L173)). `LINKS` of the exporter are these links in order. | `post.keypoint.schema` | one skeleton `{name: body, edges: [19 name pairs]}` | `exact` | none. The skeleton name `body` is an exporter choice. |
| K4 | Output geometry, decode method and its parameters | Codec `SimCCLabel`, `simcc_split_ratio=2.0`, `normalize=False`, `use_dark=False` ([L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47)). `decode` calls `get_simcc_maximum` ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)), then `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.keypoint.schema`, `post.keypoint.decode.simcc` | `geometry: 2d`, `decode: {method: simcc}` | `exact` | none. The spec scale `input_width / X_bins` is 192 / 384 = 0.5 px, which is `1 / simcc_split_ratio`. |
| K5 | Keypoint axis and keypoint count | `out_channels` is 17 ([L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L77)). Graph read: axis 1 is 17. | `post.keypoint.schema` | `keypoint_axis` and `keypoint_count` omitted: the defaults are `1` and `len(point_names)` = 17 | `exact` | none |
| K6 | Bottom-up row alignment | A top-down model (row K1). | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No detection output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score: its source, and its activation | `get_simcc_maximum(..., apply_softmax=False)` ([L41-L44](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L44)), called with no softmax ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)): `np.argmax` of each axis ([L90-L91](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L90-L91)), the smaller raw peak ([L96](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L96)), location `-1` for a score `<= 0` ([L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L99)). Graph read: the outputs come straight from a `MatMul`. | `post.keypoint.decode.simcc` | `decode: {method: simcc}`; the score rule of Behaviour | `exact` | none |
| K10 | Overlay (optional) | A value that the exporter chooses (`keypoint_block` of [`rtmpose.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose.py)): the RTMW body colours. | `post.keypoint.overlay` | skeleton `body`, `keypoint_color: [0, 183, 235]`, one part `body` with `edge_color: [0, 200, 83]` and no `edges` | `exact` | none |
| K11 | Landmark schema | `COCO17`. The convention is `dataset_name='coco'` of the meta ([L2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L2)). The registry of skellytracker `54c3891f` has `COCO17.yaml`, whose point names equal row K2. | `post.keypoint.schema`, `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `landmark_schema: COCO17` | `exact` | none. The canonical mapping has the definitions of `COCO_WholeBody` for the same points. |
| K12 | Score map | The fit procedure `score-map-fit-v1` for each of the seven sizes. The labelled set is COCO 2017 val, `person_keypoints_val2017.json` (SHA-256 `788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14`). It annotates each point and has no validity flag. The configs name no COCO val file for the training. The sigmas are `sigmas` of the meta ([L178-L181](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco.py#L178-L181)). The run uses 6352 persons, GT boxes and no flip test, on the b3 files (OpenMMLab-Exporter ADR-0JVJ). Check-split ECE of the final map, fp32 and fp16: `t` 0.0276 and 0.0277; `s` 0.0314 and 0.0313; `m-256` 0.031 and 0.0307; `l-256` 0.0306 and 0.0304; `m-384` 0.031 and 0.0308; `l-384` 0.0262 and 0.0263; `x` 0.024 and 0.0236. fp16 check (step 9) on each deciding EP, with ONNX Runtime 1.30.0; the limit of the 99th percentile of `\|p_fp16 - p_fp32\|` (p99) is 0.02, and the limit of the ECE difference is 0.005. `cuda`: `pass` for each size; the ECE values are the values above, and p99 is `t` 0.0078; `s` 0.011; `m-256` 0.0092; `l-256` 0.0105; `m-384` 0.0111; `l-384` 0.0129; `x` 0.0126. `trt-rtx`: `pass` for each size; ECE fp32 and fp16, then p99: `t` 0.0278 and 0.0276, 0.0113; `s` 0.0316 and 0.0313, 0.0138; `m-256` 0.0311 and 0.0309, 0.0111; `l-256` 0.0306 and 0.0301, 0.011; `m-384` 0.0312 and 0.0311, 0.0127; `l-384` 0.0263 and 0.0263, 0.0139; `x` 0.0239 and 0.0238, 0.0104. `coreml`: `to run`. It runs only on macOS, and no Mac was available. Record on `directml`, which is not a deciding EP (NVIDIA GeForce RTX 3070, driver 610.88, ONNX Runtime 1.30.0, DirectML 1.15.4); it is valid for that GPU only; ECE fp32 and fp16, then p99: `t` 0.0276 and 0.0271, 0.0118; `s` 0.0311 and 0.031, 0.0154; `m-256` 0.0308 and 0.0302, 0.0164; `l-256` 0.0306 and 0.0303, 0.0128; `m-384` 0.0308 and 0.0304, 0.0257 (above the limit); `l-384` 0.0262 and 0.0265, 0.019; `x` 0.0239 and 0.0231, 0.0148. The `trt-rtx` and `directml` runs are OpenMMLab-Exporter ADR-G0WY. Script: [`topdown_score_map_fit.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/topdown_score_map_fit.py). | `post.keypoint.score_map` | `sizes.t.score_map: {method: logistic, a: 7.3339, b: -3.4629}`; `sizes.s.score_map: {method: logistic, a: 7.5947, b: -3.6447}`; `sizes.m-256.score_map: {method: logistic, a: 7.9953, b: -3.9471}`; `sizes.l-256.score_map: {method: logistic, a: 8.1163, b: -4.1795}`; `sizes.m-384.score_map: {method: logistic, a: 8.5246, b: -4.2781}`; `sizes.l-384.score_map: {method: logistic, a: 8.9822, b: -4.6977}`; `sizes.x.score_map: {method: logistic, a: 9.0628, b: -5.0563}`; each with `fit: {dataset: COCO 2017, split: val, recipe: score-map-fit-v1, unannotated_points: []}` | `exact` | none |
| K13 | Keypoint clamp to the source image | The upstream does not clamp a keypoint after the unprojection ([L150-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L150-L156)). | `post.keypoint.schema` | `not used` | `exact` | none |
| K14 | Crop score of a top-down model | Graph read: the outputs are `simcc_x` and `simcc_y`. No crop score. | `post.keypoint.schema` | `not used` | `exact` | none |
| K15 | Binary class of a top-down model | Graph read: the outputs are `simcc_x` and `simcc_y`. No class. | `post.keypoint.schema` | `not used` | `exact` | none |
| K16 | Depth `z` of a `3d` model | `geometry: 2d`: no depth. | `post.keypoint.schema` | `not used` | `exact` | none |

### License

The dataset licenses are the records of the landed `rtmw-wholebody133` sidecar, from the license
research of 2026-11-06 (OpenMMLab-Exporter ADR-6HJD). This intake did not read the license pages again.
All sizes share one list. The list is the union of the datasets of each size.

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py)). | `common.license` | `license: {model, training_data: [8 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); read on 2026-11-06). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none |
| LC3 | The datasets of the training run | COCO 2017 person keypoints, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18 ([L293-L372](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L293-L372), [L377-L387](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L377-L387)). Size `x`: the only upstream config trains on COCO only ([L190-L197](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py#L190-L197)). The upstream README marks the checkpoint `*` ([L218](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L218)), and `*` is a model that trained on the 7 datasets ([L200-L207](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L200-L207)). The file name says `body7`. | `common.license` | 7 entries with `use: training` | `exact` | none. For size `x`, the config and the checkpoint disagree upstream. The README and the file name support the 7 datasets. The list is the union, so it is the same for each reading. |
| LC4 | The datasets of each start checkpoint | The backbone `init_cfg` ([L68-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L68-L73)): `t` `cspnext-tiny_udp-body7_210e-256x192-a3775292_20230504.pth`; `s` `cspnext-s_udp-body7_210e-256x192-8c9ccbdb_20230504.pth`; `m-256` `cspnext-m_udp-body7_210e-256x192-e0c9327b_20230504.pth`; `l-256` `cspnext-l_udp-body7_210e-256x192-5e9558ef_20230504.pth`; `m-384` `cspnext-m_udp-body7_210e-384x288-b9bc2b57_20230504.pth`; `l-384` `cspnext-l_udp-body7_210e-384x288-b15bc30d_20230504.pth`; `x` `cspnext-x_udp-body7_210e-384x288-d28b58e6_20230529.pth`. The README marks each `cspnext-*_udp-body7` checkpoint `*` ([L433-L439](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L433-L439)): the 7 datasets. The `cspnext` configs of the sizes tiny to l start from an ImageNet-1k checkpoint (`m`: [L64-L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/pretrain_cspnext_udp/cspnext-m_udp_8xb256-210e_coco-256x192.py#L64-L68)). | `common.license` | `ImageNet-1k (ILSVRC 2012)`, `use: pretraining` | `exact` | none. mmpose has no config for `cspnext-x_udp-body7`, so the ImageNet start of size `x` is not stated upstream. The other sizes put ImageNet-1k in the list. |
| LC5 | License of each dataset | The license pages read on 2026-11-06, as the `url` of each entry gives. SPDX License List 3.29.0. | `common.license` | the 8 `license` objects of the sidecar | `exact` | none |
| LC6 | Each `unknown` value and its reason | `id: unknown` with `unknown_reason` for AI Challenger (human keypoint), CrowdPose, sub-JHMDB, Halpe-FullBody. Each reason names the sources and the date of the research. | `common.license` | 4 license objects `unknown` with `unknown_reason` | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/sidecar/writer.py) `build`. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0-alpha.2"`, quoted by the dumper. | `format.versioning` | `schema_version: "2.0.0-alpha.2"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build` with `score_maps`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx`, `score_map` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The writer writes no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `load_sidecar` and `check_sidecar` of skellytracker `54c3891f` on the written sidecar: no failure. | `format.composition` | spec keys only | `exact` | none |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check`. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source.name: openmmlab-exporter`; `source.version: 1.2.0-alpha.1`; the SHA-256 of each b3 file | `exact` | none |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/keypoint_detectors/rtmpose/coco17"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/keypoint_detectors/rtmpose/coco17/rtmpose-coco17-body7.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/export/chain.py) writes the files to `FOLDER`. | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Person boxes | `bbox_file='data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json'` ([L496-L497](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L496-L497)) | none | `not used` | `out of scope` | An upstream person detector gives the boxes. The box is the input of the contract (`estimator_type: top_down`). |
| X2 | Metrics of the evaluator | `CocoMetric` ([L546-L548](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L546-L548)). | none | `not used` | `out of scope` | The evaluator reads the final keypoints, after the contract. |
| X3 | Flip test | `test_cfg=dict(flip_test=True)` ([L97](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L97)). `TopdownPoseEstimator.predict` runs a second pass on `inputs.flip(-1)` ([L102-L104](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L102-L104)); `RTMCCHead.predict` flips it back and averages ([L193-L208](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L193-L208)). | none | `not used` | `out of scope` | A test-time augmentation that runs the contract two times and combines the results (skellytracker ADR-R6J9). Parity and the score-map fit run with `flip_test=False`. |
| X4 | `keypoints_visible` | The codec does not set `decode_visibility` ([L41-L47](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py#L41-L47); default `False`, [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L76)). `add_pred_to_datasample` sets `keypoints_visible` to the keypoint score ([L157-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L157-L159)). | none | `not used` | `out of scope` | A value that the upstream decode computes in addition to the final outputs. It changes no final output (skellytracker ADR-R6J9). |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/keypoint_detectors/rtmpose/coco17/rtmpose-coco17-body7.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_coco17_body7/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3 rtmpose-coco17-body7` |
| Differences from the spec reference example of the same family | The spec has no example of this family. The nearest example is `rtmw-wholebody133`: the same keys, with another `model_id`, `display_name`, `license`, `keypoint` and `sizes`. |
| Rows that are `unverified` | none |

**Draft.** none (the writer code writes the sidecar).

## Validation checklist

`load_sidecar` of `skellytracker/core/model_spec/loader.py` loads the sidecar with
`schema_version: "2.0.0-alpha.2"`, and `check_sidecar` of `skellytracker/core/model_spec/rules.py` gives no
failure (skellytracker `54c3891f`, 2026-12-27; row Header). "Package" below means these two checks.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.composition-1` to `V-format.composition-6`, `V-common.identity-1`, `V-common.identity-7`, `V-common.identity-8` | pass | package; `sidecar_refs.py --check` of skellyspecs `1afdfa1e` |
| Identity and composition | `V-format.versioning-2` | `n/a until a final release loads the target` | the workflow rule |
| License | `V-common.license-1` to `V-common.license-7` | pass | by hand, rows LC1 to LC6 |
| Sizes and artifacts | `V-common.sizes_and_artifacts-3`, `-8`, `-10`, `-12`, `V-common.batch_conversion-1` to `-3` | pass | package; `intake_gate.py batch` |
| Input, resize, normalization | `V-common.input-1`, `V-pre.resize.affine_crop-1` to `-3`, `V-pre.resize.interpolation-1`, `V-pre.resize.interpolation-2` | pass | package |
| Outputs (common) | `V-common.outputs-4` | pass | package |
| Detection | not used | not used | no object role |
| Pose | `V-post.keypoint.schema-6`, `-7`, `-8`, `-10`, `V-post.keypoint.landmark_schema-1`, `-4`, `V-post.keypoint.score_map-1` to `-8` | pass | package; by hand for `V-post.keypoint.score_map-7`: the list is empty |
| Overlay | `V-post.keypoint.overlay-1`, `-2`, `-4`, `-5` | pass | package; by hand: `skeleton: body` names the one skeleton; one part `body` with `edge_color`, no `edges` and no `prefix`; each color has length 3 |
| Overlay | `V-post.keypoint.overlay-3` | not used | no `edge_thickness` |

**Checks of the exporter.**

| Check | Script or command (path and commit) | Result |
|---|---|---|
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `8e5ad17` | pass |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("rtmpose-coco17-body7@openmmlab-exporter==1.2.0-alpha.1", user_root="exports")` in the parity run, for each size | pass |

## Parity proof

The ONNX host is the skellytracker package (commit `54c3891f`; row Header). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`, `roi_from_box`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The final run is OpenMMLab-Exporter ADR-GSM8. The earlier results, with the same values, are OpenMMLab-Exporter ADR-7R5N, OpenMMLab-Exporter ADR-BF7B, OpenMMLab-Exporter ADR-0JVJ. The run covers each size and each precision, and `parity/` holds one
array file for each. The largest file has 147801 bytes.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Crop geometry: the crop of the package warp matrix, warped by the OpenCV of the export image, equals the upstream crop (difference 0) for each person (pass gate; Parity step 4, a cause outside both sides for the build difference, which the run records). Keypoints: `{bins: 1, outlier_fraction: 0.15}`, the median over the persons, with whole bins (pass gate; parity.md, skellyspecs ADR-DF79). `raw_limit`: 0.01 for each SimCC output (parity.md default). |
| Test images, and the branch that each image runs | The persons of the standard parity set (`stop_gap: true`) by the list rule (Parity step 2): 53 persons, with boxes at each image edge (border pixels), tall boxes and 12 wide boxes (box `w * T_h > h * T_w`). |
| Branches that no real image reaches | A SimCC score `<= 0` (a missing keypoint), a tie and a NaN: the package tests of skellytracker `54c3891f`. |
| Upstream reference | mmpose 1.3.2, the config of each size (row Header), the `val_pipeline` and `model.predict` with `flip_test=False` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_upstream.py) `infer` |
| Chain reference | none: the upstream library gets the image and gives the output of this model |
| Chain run | not applicable |
| Negative controls of the chain run | not applicable |
| Export error | SimCC outputs on the upstream tensors, max abs difference, fp32 and fp16: `t` 1.59e-05 and 0.0159; `s` 1.4e-05 and 0.0295; `m-256` 9.57e-06 and 0.0262; `l-256` 8.87e-06 and 0.0111; `m-384` 1.11e-05 and 0.0283; `l-384` 1e-05 and 0.0297; `x` 7.67e-06 and 0.00745. |
| Preprocessed input | Not 0: up to 0.105 after the normalization (up to 6 levels before it). Cause: OpenCV 4.5.4 (export image) and OpenCV 5.1.0 (host) give other pixels for `cv2.warpAffine` with the same matrix. With one OpenCV, the package matrix gives the upstream crop (difference 0 for each of 53 persons, in each size). |
| Row count for each image | one person for each box, 53 on both sides |
| Boxes, scores and classes in source-image coordinates | not used (no object role) |
| Keypoints and keypoint scores in source-image coordinates | Outlier fraction for each person (keypoints more than 1 whole bin from the upstream keypoint), median fp32 and fp16, gate 0.15: `t` 0.0588 and 0.0588; `s` 0 and 0; `m-256` 0 and 0; `l-256` 0 and 0; `m-384` 0.0588 and 0.0588; `l-384` 0 and 0; `x` 0.0588 and 0. The same count in float pixels, where rounding makes a difference of exactly 1 bin an outlier: `t` 0.176 and 0.235; `s` 0.176 and 0.235; `m-256` 0.118 and 0.176; `l-256` 0.118 and 0.118; `m-384` 0.235 and 0.294; `l-384` 0.118 and 0.176; `x` 0.235 and 0.176. Largest raw keypoint-score difference: `t` 0.244, `s` 0.201, `m-256` 0.0623, `l-256` 0.064, `m-384` 0.0995, `l-384` 0.0457, `x` 0.0863. |
| Final outputs of another role | not used |
| Result | `pass` (each size, fp32 and fp16) |
| Script path in the exporter repo | [`decisions/scripts/parity_format_2.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_format_2.py), which runs [`parity_topdown.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_topdown.py) with [`parity_reference.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_reference.py) for each size |
| Exporter commit of the script | `8e5ad17a0fb7d08522ccf041682b7b01d2dd06f3` (the scripts refuse to run when they differ from `HEAD`) |
| Command | `PYTHONPATH=. uv run python decisions/scripts/parity_format_2.py rtmpose-coco17-body7 exports ../_datasets/coco_data/coco_val2017/coco <work> handover` (one run, 2026-12-25, ONNX Runtime 1.30.0, CPU EP, seed 0) |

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
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project <skellytracker> --no-sync python -B <skellytracker>/skellytracker/tests/repo_tools/intake_gate.py batch --fields <fields file> --out handover/model-rtmpose-coco17-body7@openmmlab-exporter/batch`; a clean clone of skellytracker at `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`; onnx 1.22.0, onnxruntime 1.30.0; 42 tuples |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 (each of the 56 files; the lineage records) |
| Newest opset that the export tool and the pinned ONNX Runtime both support | 18 (`torch.onnx.export` of torch 2.0.0 supports opset 18 at most; ONNX Runtime 1.30.0 supports it) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp16 file, GPU EP and batch form | 0 on `cuda` and 0 on `trt-rtx`, for b1, b2, b3 and b6 (OpenMMLab-Exporter ADR-0JVJ); `coreml`: `to run`. It runs only on macOS, and no Mac was available. |
| How you got the counts | [`final_files_check.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/final_files_check.py), ONNX Runtime 1.30.0 (OpenMMLab-Exporter ADR-0JVJ) The run of ADR-BF7B counts 0 again for each b3 file. |
| fp16 against fp32 for each fp16 file and deciding EP | 654 persons (the 53 parity persons and COCO val2017 persons), b3, so 654 pairs. The model has no crop score, so each crop is a pair, and 0 of 654 detections fail, with 0 one-side detections. The kind of score is the keypoint score. Each cell gives the mean of `\|fp16 - fp32\|` (limit 0.05) and the keypoints that fail of all keypoints (limit 10 %). `t` `cuda`: 0.0015, 65 of 11118 (0.58%); `t` `trt-rtx`: 0.0022, 113 of 11118 (1.02%); `s` `cuda`: 0.0017, 74 of 11117 (0.67%); `s` `trt-rtx`: 0.0026, 116 of 11117 (1.04%); `m-256` `cuda`: 0.0014, 87 of 11117 (0.78%); `m-256` `trt-rtx`: 0.0019, 93 of 11117 (0.84%); `l-256` `cuda`: 0.0015, 70 of 11118 (0.63%); `l-256` `trt-rtx`: 0.002, 90 of 11118 (0.81%); `m-384` `cuda`: 0.0016, 85 of 11118 (0.76%); `m-384` `trt-rtx`: 0.002, 98 of 11118 (0.88%); `l-384` `cuda`: 0.0018, 123 of 11118 (1.11%); `l-384` `trt-rtx`: 0.0023, 96 of 11118 (0.86%); `x` `cuda`: 0.002, 103 of 11118 (0.93%); `x` `trt-rtx`: 0.0018, 74 of 11118 (0.67%). Lost inputs (limit 0): 0 of 654 for each file on `cuda` and on `trt-rtx`; each fp16 output value is finite ([`fp16_lost_inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/11dc1ab512400ae190c440ab955e18839119d20f/decisions/scripts/fp16_lost_inputs.py), OpenMMLab-Exporter ADR-7R5N). Result: each file passes on `cuda` and on `trt-rtx`. `coreml`: `to run`. It runs only on macOS, and no Mac was available. Script: [`fp16_gpu_limits.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/9e48a68fd1b6a3a451c195b837813f74e7c5d879/decisions/scripts/fp16_gpu_limits.py) (OpenMMLab-Exporter ADR-BF7B). Record on `directml`, which is not a deciding EP (NVIDIA GeForce RTX 3070, driver 610.88, ONNX Runtime 1.30.0, DirectML 1.15.4); it is valid for that GPU only; the mean, then the keypoints that fail: `t` 0.0024, 97 of 11118 (0.87%); `s` 0.0027, 130 of 11117 (1.17%); `m-256` 0.0025, 122 of 11117 (1.10%); `l-256` 0.002, 98 of 11118 (0.88%); `m-384` 0.0037, 207 of 11118 (1.86%); `l-384` 0.0028, 164 of 11118 (1.48%); `x` 0.0026, 93 of 11118 (0.84%). Each size is in the limits. Each fp16 output is finite there (OpenMMLab-Exporter ADR-G0WY). |
| fp32 on a GPU EP against fp32 on the CPU EP, for each fp32 file on each of `trt-rtx`, `cuda` and `directml` with an NVIDIA GPU | 153 persons (the 53 parity persons and 100 COCO val2017 persons), b3, with 3 different inputs in each batch. NVIDIA GeForce RTX 3070, ONNX Runtime 1.30.0. The limits are those of the row `fp16 against fp32`. Each cell gives the mean of the absolute score difference (limit 0.05), and the keypoints that fail of all keypoints (limit 10 %). `t` `trt-rtx`: 0.0011, 14 of 2601 (0.54%); `t` `cuda`: 0.00086, 9 of 2601 (0.35%); `t` `directml`: 1.2e-06, 0 of 2601 (0.00%); `s` `trt-rtx`: 0.0013, 23 of 2601 (0.88%); `s` `cuda`: 0.0011, 18 of 2601 (0.69%); `s` `directml`: 5.2e-07, 0 of 2601 (0.00%); `m-256` `trt-rtx`: 0.00061, 6 of 2600 (0.23%); `m-256` `cuda`: 0.00059, 6 of 2600 (0.23%); `m-256` `directml`: 3.9e-07, 0 of 2600 (0.00%); `l-256` `trt-rtx`: 0.00062, 9 of 2601 (0.35%); `l-256` `cuda`: 0.00054, 11 of 2601 (0.42%); `l-256` `directml`: 4.2e-07, 0 of 2601 (0.00%); `m-384` `trt-rtx`: 0.00077, 17 of 2601 (0.65%); `m-384` `cuda`: 0.00072, 12 of 2601 (0.46%); `m-384` `directml`: 6e-07, 0 of 2601 (0.00%); `l-384` `trt-rtx`: 0.00063, 10 of 2601 (0.38%); `l-384` `cuda`: 0.00059, 9 of 2601 (0.35%); `l-384` `directml`: 6.2e-07, 0 of 2601 (0.00%); `x` `trt-rtx`: 0.00048, 10 of 2601 (0.38%); `x` `cuda`: 0.00026, 3 of 2601 (0.12%); `x` `directml`: 6.6e-07, 0 of 2601 (0.00%). Lost inputs: 0. Values that are not finite: 0. Nodes on the CPU EP: 0. Result: `pass` for each size and EP (`checks.fp16 fp32`, OpenMMLab-Exporter ADR-7MDD). |
| Overflow test of each fp16 file | `t` 634.9 (`/head/mlp/mlp.0/Pow_1_output_0`); `s` 875.6 (`/head/mlp/mlp.0/Pow_1_output_0`); `m-256` 209.4 (`/backbone/stem/stem.2/conv/Conv_output_0`); `l-256` 236.0 (`/head/mlp/mlp.0/Pow_1_output_0`); `m-384` 416.9 (`/head/mlp/mlp.0/Pow_1_output_0`); `l-384` 453.6 (`onnx::Conv_1094`); `x` 461.4 (`onnx::Conv_1301`). The limit is 32752: each file passes. Each float16 tensor has a twin. The same script, `overflow` (OpenMMLab-Exporter ADR-0JVJ). |

## Proposals and reference files

**Proposals.**

| Intake rows | Issue, and its spec PR | Proposed section ID | New or changed section | Depends on |
|---|---|---|---|---|
| none | none | none | none | none |

**Reference implementations.** none (pre-release host): the ONNX host is the skellytracker package,
and the exporter has no host code.

| Section ID | Host code | Reference file in your payload | Vector result | Parity result unchanged | Departures of the host code from the text |
|---|---|---|---|---|---|
| none | none | none | none | none | none |

## Final verdict

| Item | Value |
|---|---|
| Verdict | `describes` |
| Batch conversion | `converts` |
| Reason (one sentence) | Each row is `exact`, `out of scope` or an accepted `near-miss`, the batch check gives `converts`, and the parity gates pass for fp32 and fp16. |
| Missing evidence and runs | No `unverified` row. `to run`: each check on the deciding EP `coreml` (step 9 of the score maps, the comparison of fp16 with fp32, the lost inputs and the nodes on the CPU EP). It runs only on macOS, and no Mac was available. |
| Accepted near-misses | D11: upstream library mmpose; [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 1; 52 or 53 of 53 persons in each size, at most 0.000063 source px. |
| `out of scope` rows to tell the user | X1, X2, X3 (flip test), X4 (`keypoints_visible`) |
| Spec defects that you found and did not propose | none. The earlier defect is closed: step 9 of `score-map-fit-v1` named no EP. skellyspecs ADR-S6PW now names the deciding EPs. |
| Notes and questions to the maintainer | (1) This family is new. (2) In the fp16 files, the ScaleNorm nodes of the head stay float32, because their sum passes the fp16 limit. In size `t`, one `Sigmoid` node of the backbone also stays float32, because its fp16 error on `cuda` moves the confidence more than step 9 of the fit procedure allows. The user decided both changes (OpenMMLab-Exporter ADR-CQ20). (3) The numbers of the score maps come from `cuda`. Row K12 gives step 9 on each EP. (4) Row LC3: the upstream config of size `x` disagrees with its README row and its file name. |
