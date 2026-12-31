# Model intake: rtmpose-halpe26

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
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/keypoint_detectors/rtmpose/halpe26/rtmpose-halpe26-{t,s,m-256,l-256,m-384,l-384,x}_b{1,2,3,6}_{fp32,fp16}.onnx` (56 files). One run of the export chain made all of them (OpenMMLab-Exporter ADR-CQ20, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs.yaml`: the script [`inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/sidecar/inputs.py), its commit and the SHA-256 of `<size>.npy` for each size. Shape `[6, 3, 256, 192]` (`t`, `s`, `m-256`, `l-256`) or `[6, 3, 384, 288]` (`m-384`, `l-384`, `x`), float32: the first person of the first 6 images with a person of the standard parity set, made by `preprocess_image` of the skellytracker package on the sidecar. The bundle does not hold the files (OpenMMLab-Exporter ADR-EJF8 item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py`: codec [L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L47-L53), model [L56-L103](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L56-L103), `val_pipeline` [L140-L145](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L140-L145). The other sizes: row Header. | `found` |
| The upstream preprocessing code | `LoadImage` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)), `GetBBoxCenterScale` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52), [L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L77)), `bbox_xyxy2cs` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), `get_warp_matrix` ([L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)), `TopdownAffine` ([L56-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L118)), `PackPoseInputs` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | `RTMCCHead.predict` ([L163-L246](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L163-L246)), `SimCCLabel.decode` ([L170-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L170-L198)), `get_simcc_maximum` ([L41-L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L99)), `TopdownPoseEstimator.add_pred_to_datasample` ([L122-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L122-L159)). | `found` |
| One reference output of the upstream library on a known image | `parity/<size>.<precision>.npz` of this bundle for each size: the upstream final keypoints and scores of 53 persons, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_upstream.py) in the export image (the mmpose top-down pipeline and `model.predict` with `flip_test=False`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training sets: [L247-L344](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L247-L344) and [L353-L363](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L353-L363). The start checkpoints: row LC4. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `rtmpose-halpe26` |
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
| `t` | [`rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py) | `rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth` | `6020f8a6746639c0144eb979df0be0baa707af428d0e20a2db8991cf7452e5d6` |
| `s` | [`rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py) | `rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth` | `7f1341650e9360d737dc7cb29193296625f2e93f9fba40850b13407b0d1e817c` |
| `m-256` | [`rtmpose-m_8xb512-700e_body8-halpe26-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py) | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth` | `4d3e73ddd31222b7b0db36caeda396af1d7630c3b5a60451bdfa99a79e8dbb90` |
| `l-256` | [`rtmpose-l_8xb512-700e_body8-halpe26-256x192.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-256x192.py) | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth` | `2abb7558f5bf2e7684f8d1a44bc3a515af52bd60e3b91410aa9684947b5c2a80` |
| `m-384` | [`rtmpose-m_8xb512-700e_body8-halpe26-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-384x288.py) | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth` | `89e6428b38901b5003d0f753619e94d269999e1f5a922349f9068430387863f2` |
| `l-384` | [`rtmpose-l_8xb512-700e_body8-halpe26-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-384x288.py) | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth` | `734182ce2409ba84e96ea2a6361aedb0eb40722f7ab52bb69331c73477d6a650` |
| `x` | [`rtmpose-x_8xb256-700e_body8-halpe26-384x288.py`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-x_8xb256-700e_body8-halpe26-384x288.py) | `rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` | `7fb6e239601082a06ca8442feb7a9774b8d77a1c37911b2ad0f27c1e84be4d21` |

**ONNX files.** The b1, b2 and b6 files are verification-only. Each SHA-256 equals the record of `lineage.json`.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `rtmpose-halpe26-t_b1_fp32.onnx` | `t` | 1 (verification batch) | fp32 | verification-only | `d174c99acd29149323c40c14b96cabfe98ae9d1669de245843744703914e6fb6` |
| `rtmpose-halpe26-t_b1_fp16.onnx` | `t` | 1 (verification batch) | fp16 | verification-only | `7bb79124d44dcfee7d25363c1cfd93d86064608ee1a6021b5cf5d10048709518` |
| `rtmpose-halpe26-t_b2_fp32.onnx` | `t` | 2 (verification batch) | fp32 | verification-only | `67e35da1c659288682ae3d2b9b285ee8d98280cf8a2ed427d86210ece3a25cab` |
| `rtmpose-halpe26-t_b2_fp16.onnx` | `t` | 2 (verification batch) | fp16 | verification-only | `25a1c5e2351fd4f636a8d923c8d42514bf1ec086e42552a30521a826ec5cb942` |
| `rtmpose-halpe26-t_b3_fp32.onnx` | `t` | 3 | fp32 | published | `394963cdc66ba76f42f0dfa29891a3583405b3f6052f6d5ea3bc960d3a2f0e64` |
| `rtmpose-halpe26-t_b3_fp16.onnx` | `t` | 3 | fp16 | published | `f61d3b54c12d3cef5301adab1eb375c8af71bf57c4096f8162c2dc4a9a66d54e` |
| `rtmpose-halpe26-t_b6_fp32.onnx` | `t` | 6 (verification batch) | fp32 | verification-only | `63a460c6f16f3baf0c24aca6d6626a0775992b2e50e346edfbcc2c316c7b915f` |
| `rtmpose-halpe26-t_b6_fp16.onnx` | `t` | 6 (verification batch) | fp16 | verification-only | `29913cf8b415cb396d252d9ed54edea4b9a9196be7d9cb4e0963a0d6060be8cb` |
| `rtmpose-halpe26-s_b1_fp32.onnx` | `s` | 1 (verification batch) | fp32 | verification-only | `50b25e7bce098d590ccbb132bb6ccd1e134f0cb5f7173211681464a7d84235ab` |
| `rtmpose-halpe26-s_b1_fp16.onnx` | `s` | 1 (verification batch) | fp16 | verification-only | `ec463bb1a7ede6fd53b77faa1df6407dc35b316ded4631ad18cc436f9e60fb0f` |
| `rtmpose-halpe26-s_b2_fp32.onnx` | `s` | 2 (verification batch) | fp32 | verification-only | `9f1d77c7e275926dd3e60633a623c8684b1716a1a34d468b68b2e44f39abcab7` |
| `rtmpose-halpe26-s_b2_fp16.onnx` | `s` | 2 (verification batch) | fp16 | verification-only | `67913c8a7de00a5366e002210bf9711bb01da32de5e99f89918074626ef06a2f` |
| `rtmpose-halpe26-s_b3_fp32.onnx` | `s` | 3 | fp32 | published | `d365b2aebcf1f5aef02ec804f029fce2b8b0726d0f6b66d5b316d5c2bd5b7613` |
| `rtmpose-halpe26-s_b3_fp16.onnx` | `s` | 3 | fp16 | published | `c72c2016734d4c11e21108bcc57dbca5492241fbc503b47bd092ef7ae1e2d673` |
| `rtmpose-halpe26-s_b6_fp32.onnx` | `s` | 6 (verification batch) | fp32 | verification-only | `119b79465a0f7362810a39e2470c68958bd23236c1941c37cbb9bafd833f7391` |
| `rtmpose-halpe26-s_b6_fp16.onnx` | `s` | 6 (verification batch) | fp16 | verification-only | `a54afb9bbd5e0f834d525c45f9c3d89309d22fe96676160b10d68fc06b62f670` |
| `rtmpose-halpe26-m-256_b1_fp32.onnx` | `m-256` | 1 (verification batch) | fp32 | verification-only | `9fe7d67716306bbf5716060c70081cab4c09ad7453a6f391572d08aa13fb0a82` |
| `rtmpose-halpe26-m-256_b1_fp16.onnx` | `m-256` | 1 (verification batch) | fp16 | verification-only | `bb561caa39a6c136a018e1ef45beea166e0fff8470a1858a968e74fd3c10cf49` |
| `rtmpose-halpe26-m-256_b2_fp32.onnx` | `m-256` | 2 (verification batch) | fp32 | verification-only | `036a84936bd035f10f65c4c94da5f3d9fe4ac16826c892b2bb7f87fd39eb3191` |
| `rtmpose-halpe26-m-256_b2_fp16.onnx` | `m-256` | 2 (verification batch) | fp16 | verification-only | `1f04c38e4a4edea149af9db0b2939c0b1556ddb51be2e30dac077360a7b25505` |
| `rtmpose-halpe26-m-256_b3_fp32.onnx` | `m-256` | 3 | fp32 | published | `63e85200cdbfe260f5431784faa1d4dd960d8d4645533b8bf1a715feaea094c2` |
| `rtmpose-halpe26-m-256_b3_fp16.onnx` | `m-256` | 3 | fp16 | published | `f581f5c7edb36568a04729e6722f392c00aa594218fd3c7cb2418e9301a6ae12` |
| `rtmpose-halpe26-m-256_b6_fp32.onnx` | `m-256` | 6 (verification batch) | fp32 | verification-only | `6b0f033c70fc2ff0fc1ad33359da81a24c5426ac286e7d7776467b08a1b803f4` |
| `rtmpose-halpe26-m-256_b6_fp16.onnx` | `m-256` | 6 (verification batch) | fp16 | verification-only | `c6d8dfa63f88335d6af8298d01de803e59b116c1ddee74214b544a0626a57e2b` |
| `rtmpose-halpe26-l-256_b1_fp32.onnx` | `l-256` | 1 (verification batch) | fp32 | verification-only | `77d3431dbb8e9462c9ec774d84eef1d6e21af3f38258a974198ebea739cd7cbf` |
| `rtmpose-halpe26-l-256_b1_fp16.onnx` | `l-256` | 1 (verification batch) | fp16 | verification-only | `a559b71ca0b4700e0609efdebd166a663ea7b197183bae003ac5192404963ea7` |
| `rtmpose-halpe26-l-256_b2_fp32.onnx` | `l-256` | 2 (verification batch) | fp32 | verification-only | `b3cee3a6511f7b11cde62784e675778902e4c9b0287c44d7a5068cac84e1f3b8` |
| `rtmpose-halpe26-l-256_b2_fp16.onnx` | `l-256` | 2 (verification batch) | fp16 | verification-only | `58671ebc7620dcd38624ff967bf391dfc4fb66888aaa777978ecb2eae96cbcab` |
| `rtmpose-halpe26-l-256_b3_fp32.onnx` | `l-256` | 3 | fp32 | published | `0d62f0917a0ed1c82d9f3ed2a74886315ca0081fab36b7bc50f0f32dc3300558` |
| `rtmpose-halpe26-l-256_b3_fp16.onnx` | `l-256` | 3 | fp16 | published | `6f3a7fffabc343ebb72417705879136e4c15244cc56cc68c8fe2c8f06e3f4762` |
| `rtmpose-halpe26-l-256_b6_fp32.onnx` | `l-256` | 6 (verification batch) | fp32 | verification-only | `c8ef84b93d85c80b37fc0707cf7cd5c7d2aaf149f4c58a5e503d0f776581ee68` |
| `rtmpose-halpe26-l-256_b6_fp16.onnx` | `l-256` | 6 (verification batch) | fp16 | verification-only | `d357ccab5782a846898ab00a65daaae125cb947cb6db92265087147c6e0af11f` |
| `rtmpose-halpe26-m-384_b1_fp32.onnx` | `m-384` | 1 (verification batch) | fp32 | verification-only | `fd9c0f1c50be5968329cfb73f00f46e0686d2d454e7a8a3bd0a3b6fb4c46cf6e` |
| `rtmpose-halpe26-m-384_b1_fp16.onnx` | `m-384` | 1 (verification batch) | fp16 | verification-only | `27f6e848412f70e83bb4a315241290ae7ce65c019486d0ec02164d3fd84fa5e9` |
| `rtmpose-halpe26-m-384_b2_fp32.onnx` | `m-384` | 2 (verification batch) | fp32 | verification-only | `7abda274720e22addeb0466bbb660545ac5cbd90764ea12018fac2ad173b61e4` |
| `rtmpose-halpe26-m-384_b2_fp16.onnx` | `m-384` | 2 (verification batch) | fp16 | verification-only | `de588be1b0d5be36269bed00aee1988c7306cc9c087c0a49a57eba8985bf8cb1` |
| `rtmpose-halpe26-m-384_b3_fp32.onnx` | `m-384` | 3 | fp32 | published | `33629c482919687469568a21bc9acd9b510ba2509948abdba2cb9bcc7a605071` |
| `rtmpose-halpe26-m-384_b3_fp16.onnx` | `m-384` | 3 | fp16 | published | `b3e7191aab562045ec8a22cdb0a5b21180ccd0261e83ccdd0c4b209de23ed075` |
| `rtmpose-halpe26-m-384_b6_fp32.onnx` | `m-384` | 6 (verification batch) | fp32 | verification-only | `7484dba10bd07ae8ff9ff2fd0e44443b34efb645e18e97736b4c86709d3706c3` |
| `rtmpose-halpe26-m-384_b6_fp16.onnx` | `m-384` | 6 (verification batch) | fp16 | verification-only | `da05c3e24a57deaaea53c3cbfafe1a0055b866acde4217d110e6bb482be54e9a` |
| `rtmpose-halpe26-l-384_b1_fp32.onnx` | `l-384` | 1 (verification batch) | fp32 | verification-only | `30884041e527d9fc4cc08f5717dabd94c49675540f8616072e3a96995b81b11f` |
| `rtmpose-halpe26-l-384_b1_fp16.onnx` | `l-384` | 1 (verification batch) | fp16 | verification-only | `4ed308e121608774e0499f560e273fc80ad905c9b296e6ab81a3faf5517a5ecd` |
| `rtmpose-halpe26-l-384_b2_fp32.onnx` | `l-384` | 2 (verification batch) | fp32 | verification-only | `a17832c4d30ea7599612af83dc1258f43fba055a03c9fb3a8eca5126c9ab1d12` |
| `rtmpose-halpe26-l-384_b2_fp16.onnx` | `l-384` | 2 (verification batch) | fp16 | verification-only | `219989af8ae36e63deaf308d67b04aecb4bd23d222c1364057db682130bdf4e7` |
| `rtmpose-halpe26-l-384_b3_fp32.onnx` | `l-384` | 3 | fp32 | published | `f7489851c3f7b03d3378362569167b656aab3d4fde982127874001a0efd69673` |
| `rtmpose-halpe26-l-384_b3_fp16.onnx` | `l-384` | 3 | fp16 | published | `eb46a498c85edf58b0043cab1fdef2e610ce60711273a6431854d9366a7f92de` |
| `rtmpose-halpe26-l-384_b6_fp32.onnx` | `l-384` | 6 (verification batch) | fp32 | verification-only | `dfc8f66913b2d902f2cabc3330444c45871d368578660fe5431e6225dfe20abb` |
| `rtmpose-halpe26-l-384_b6_fp16.onnx` | `l-384` | 6 (verification batch) | fp16 | verification-only | `fa45c37097f057dab68a4f2c1e3ff09254e9ba929805eec5d91e4c46fa0919e1` |
| `rtmpose-halpe26-x_b1_fp32.onnx` | `x` | 1 (verification batch) | fp32 | verification-only | `92ca4561b810008b7281e42cf4d1a81ea76a6fff69b47f51b2bde98509c064e6` |
| `rtmpose-halpe26-x_b1_fp16.onnx` | `x` | 1 (verification batch) | fp16 | verification-only | `1513e832e791cf182ef2b77b6b0fdff3fb6bd9fc946b67c5a707412e09dcca7f` |
| `rtmpose-halpe26-x_b2_fp32.onnx` | `x` | 2 (verification batch) | fp32 | verification-only | `6cc55e2fda8c3a2c799aebabe6800657f2a63ccc31e96363b964b58c69e93a6a` |
| `rtmpose-halpe26-x_b2_fp16.onnx` | `x` | 2 (verification batch) | fp16 | verification-only | `719bf298343bec7f7432df65c96f5a67ca3b82337a044503735280617c77f645` |
| `rtmpose-halpe26-x_b3_fp32.onnx` | `x` | 3 | fp32 | published | `e21b0908234d2c67d3bb0350af945f6c502bb96bbe934c8f17edda7eddba238c` |
| `rtmpose-halpe26-x_b3_fp16.onnx` | `x` | 3 | fp16 | published | `3ceab9733aae5054443c5de522e25ce94481d01388458609b7f22d4007cfd762` |
| `rtmpose-halpe26-x_b6_fp32.onnx` | `x` | 6 (verification batch) | fp32 | verification-only | `6b49344a48c6ed6d2ab55cd12bcfe8d789cbe13856e4959fa1b691087095e717` |
| `rtmpose-halpe26-x_b6_fp16.onnx` | `x` | 6 (verification batch) | fp16 | verification-only | `12a8cb7511c1df519e9abf6ca5c54dbced289f05e16d3f47774d40ac69945c4d` |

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
| G5 | Output 0: name, dtype and shape | Graph read: `simcc_x`, `FLOAT`, `[B, 26, 384]` (`t`, `s`, `m-256`, `l-256`) and `[B, 26, 576]` (`m-384`, `l-384`, `x`); 384 = 192 x `simcc_split_ratio` 2.0 and 576 = 288 x 2.0 ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L51)). The producer is `/head/cls_x/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `{name: simcc_x, dtype: {fp32: float32, fp16: float32}, semantic: simcc_x}`; `output_shapes`: `[3, 26, 384]` (`t`, `s`, `m-256`, `l-256`) and `[3, 26, 576]` (`m-384`, `l-384`, `x`) | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `simcc_y`, `FLOAT`, `[B, 26, 512]` (`t`, `s`, `m-256`, `l-256`) and `[B, 26, 768]` (`m-384`, `l-384`, `x`); 512 = 256 x `simcc_split_ratio` 2.0 and 768 = 384 x 2.0 ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L51)). The producer is `/head/cls_y/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `{name: simcc_y, dtype: {fp32: float32, fp16: float32}, semantic: simcc_y}`; `output_shapes`: `[3, 26, 512]` (`t`, `s`, `m-256`, `l-256`) and `[3, 26, 768]` (`m-384`, `l-384`, `x`) | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name (OpenMMLab-Exporter ADR-CQ20). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis | Graph read: dim 0 of `input`, `simcc_x` and `simcc_y`. `batch/report.json` V3 changed only dim 0, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 42 tuples (seven sizes x fp32 and fp16 x `N` = 1, 2, 6), V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `simcc_x` and `simcc_y` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the input goes to the stem `Conv` (fp32) or to a `Cast` and then the stem `Conv` (fp16). The graph has 0 `Sub` nodes; no `Div` or `Mul` reads the input. The upstream normalizes in the data preprocessor, outside the model ([L58-L62](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L58-L62)). The export wraps `head(extract_feat(x))` ([`topdown_simcc.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/topdown_simcc.py)). | `pre.normalize` | `input.normalization: imagenet` (the host normalizes; row T10) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. | `post.object.decode` | `not used` (no object role) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No object role (row F2). | `post.object.selection.none` | `not used` | `exact` | none |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "rtmpose-halpe26"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/__init__.py)). `{family}-{group}`; the user approved the name on 2026-12-25, through the coordinating skellytracker session. | `common.identity` | `model_id: rtmpose-halpe26` | `exact` | none |
| F2 | `role` | `type='TopdownPoseEstimator'` ([L57](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L57)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/sidecar.py)). | `common.identity` | `role: [keypoint_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size letter, with the input height when a letter has two input sizes. The sizes differ in `deepen_factor`, `widen_factor`, the channel counts, the input size, `sigma`, the training settings and the start checkpoint (a `diff` of the upstream files, 2026-12-25). | `common.sizes_and_artifacts` | `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x` | `exact` | none |
| F4 | One contract for all sizes | The seven configs have the same pipeline, normalization, codec type, split ratio and keypoint count (section Notation, "The seven configs"). | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `keypoint` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `rtmpose-halpe26-<size>_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "RTMPose Body (Halpe 26)"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/sidecar.py)). | `common.identity` | `display_name: RTMPose Body (Halpe 26)` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `LoadImage` ([L141](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L141)) is a `LoadImageFromFile` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)): `color_type='color'`, `imdecode_backend='cv2'` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)), default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `GetBBoxCenterScale` and `TopdownAffine(input_size=codec['input_size'])` ([L142-L143](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L142-L143)). `TopdownAffine` warps the box with `cv2.warpAffine` ([L104-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L104-L118)). | `common.input`, `pre.resize.affine_crop` | `input.resize.method: affine_crop` | `exact` | none |
| T3 | Target size `[height, width]` | `input_size` is (w, h): `(192, 256)` ([L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L5)) for `t`, `s`, `m-256`, `l-256` and `(288, 384)` for `m-384`, `l-384`, `x` (row Header, the config of each size); `w, h = self.input_size` ([L85](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L85)). | `common.input`, `common.sizes_and_artifacts` | `sizes.<size>.input.resize.target_size`: `[256, 192]` (`t`, `s`, `m-256`, `l-256`); `[384, 288]` (`m-384`, `l-384`, `x`) | `exact` | none |
| T4 | Scale factor | `bbox_xyxy2cs`: `scale = (x2 - x1, y2 - y1) * padding`, `center = (x1 + x2, y1 + y2) * 0.5` ([L66-L67](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L66-L67)); `_fix_aspect_ratio` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70), called at [L89-L90](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L89-L90)); `get_warp_matrix(center, scale, rot=0, output_size=(w, h))` ([L108](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L108); [L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)). | `pre.resize.affine_crop` | the matrix `M` of the section from the expanded, aspect-fixed box | `exact` | none. The parity run checks the crop. |
| T4a | Rounding of the scaled size | `affine_crop` warps to the fixed `input_size`. No size is rounded. | `pre.resize.letterbox` | `not used` | `exact` | none |
| T4b | Arithmetic of the scale and the offsets | `get_warp_matrix` stores the three points as float32 and calls `cv2.getAffineTransform` ([L432-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L432-L434)); `inference_topdown` makes float32 boxes ([L167-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L167-L176)). | `pre.resize.affine_crop` | the section arithmetic | `exact` | none. The parity run checks the crop. |
| T5 | Position of the image on the canvas | `affine_crop` centres the crop with `M` (row T4). | `pre.resize.letterbox` | `not used` | `exact` | none |
| T5a | `fit` geometry | The method is `affine_crop`. | `pre.resize.fit` | `not used` | `exact` | none |
| T6 | Border value, for each channel, and the border mode | `cv2.warpAffine(results['img'], warp_mat, warp_size, flags=cv2.INTER_LINEAR)` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): no `borderMode` and no `borderValue`, so `BORDER_CONSTANT` and 0 in each channel. | `pre.resize.affine_crop` (`crop_policy.pad_value`, `crop_policy.border_mode`) | `crop_policy.pad_value: 0`; `crop_policy.border_mode` omitted: the default is `constant` | `exact` | none |
| T7 | Interpolation filter, and no antialias | `flags=cv2.INTER_LINEAR` ([L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L118)); `use_udp=False` by default ([L46](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L46)), and the config does not set it. | `pre.resize.interpolation` | `interpolation: linear` | `exact` | none |
| T7a | Resize call and its pixel-centre convention | `cv2.warpAffine` ([L117-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L117-L118)): pixel centres at integer coordinates. The inverse has no 0.5 offset (row D11). | `pre.resize.affine_crop`, `pre.resize.interpolation` | `cv2.warpAffine` convention | `exact` | none. The parity run checks the crop. |
| T7b | Dtype of the image when the upstream warps it | `to_float32=False` ([L54](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54)); `TopdownAffine` warps the uint8 array; the cast comes later ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | `exact` | none |
| T8 | Crop policy | `GetBBoxCenterScale.__init__(self, padding: float = 1.25)` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52)); the `val_pipeline` gives no argument ([L142](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L142)). `_fix_aspect_ratio` grows the short side to `w / h` of `input_size` ([L56-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L70)). | `pre.resize.affine_crop` | `crop_policy: {expand_ratio: 1.25, maintain_aspect_ratio: true, pad_value: 0}` | `exact` | none |
| T8a | The person box of the crop: format and coordinate space (added row) | `inference_topdown(..., bbox_format='xyxy')` ([L134-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134-L176)); `bbox_xyxy2cs` takes `x1, y1, x2, y2` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), in source pixels. | `pre.resize.affine_crop` | `not used` (the section takes the box centre and size) | `exact` | none. The package takes an `xyxy` box (`roi_from_box`). |
| T9 | Channel order of the tensor that the model consumes | `bgr_to_rgb=True` ([L62](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L62)); mmengine swaps the channels before the normalization ([L262-L263](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L262-L263)). | `common.input`, `pre.normalize` | `input.color_format: rgb` | `exact` | none |
| T10 | Normalization for each precision | `mean=[123.675, 116.28, 103.53]`, `std=[58.395, 57.12, 57.375]` ([L60-L61](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L60-L61)); float32 `mean` and `std` ([L227-L230](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L227-L230)), the cast ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)) and `(x - mean) / std` ([L275](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L275)). The same for each precision (row G2). | `pre.normalize` | `input.normalization: imagenet` | `exact` | none |
| T11 | Layout change and cast to `input.dtype` | `PackPoseInputs` ([L144](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L144)) calls `image_to_tensor` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)), `permute(2, 0, 1)` ([L32](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L32)); the cast to float32 ([L266](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L266)). | `common.input` | NCHW float32 | `exact` | none |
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
| K1 | Estimator type | `type='TopdownPoseEstimator'` ([L57](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L57)). The `val_pipeline` starts from a person box ([L142](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L142)). | `post.keypoint.schema` | `estimator_type: top_down` | `exact` | none |
| K2 | `point_names` in native output order | The meta `configs/_base_/datasets/halpe26.py`: `keypoint_info` ids 0 to 25 ([L12-L175](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/halpe26.py#L12-L175)); `out_channels` is 26 ([L83](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L83)). `POINT_NAMES` of the exporter ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/sidecar.py)) are these names in order. rtmlib has the same 26 names and the same 27 links in the same order ([`halpe26.py`](https://github.com/Tau-J/rtmlib/blob/5ea82df885d6f2a66923f1de2d15c799af0ed732/rtmlib/visualization/skeleton/halpe26.py#L1-L260), a script compared the two lists on 2026-12-25). | `post.keypoint.schema` | the 26 names, `nose` … `right_heel` | `exact` | none |
| K3 | Skeletons | `skeleton_info` of the meta: 27 links ([L176-L238](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/halpe26.py#L176-L238)). `LINKS` of the exporter are these links in order. | `post.keypoint.schema` | one skeleton `{name: body, edges: [27 name pairs]}` | `exact` | none. The skeleton name `body` is an exporter choice. |
| K4 | Output geometry, decode method and its parameters | Codec `SimCCLabel`, `simcc_split_ratio=2.0`, `normalize=False`, `use_dark=False` ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L47-L53)). `decode` calls `get_simcc_maximum` ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)), then `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.keypoint.schema`, `post.keypoint.decode.simcc` | `geometry: 2d`, `decode: {method: simcc}` | `exact` | none. The spec scale `input_width / X_bins` is 192 / 384 = 0.5 px, which is `1 / simcc_split_ratio`. |
| K5 | Keypoint axis and keypoint count | `out_channels` is 26 ([L83](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L83)). Graph read: axis 1 is 26. | `post.keypoint.schema` | `keypoint_axis` and `keypoint_count` omitted: the defaults are `1` and `len(point_names)` = 26 | `exact` | none |
| K6 | Bottom-up row alignment | A top-down model (row K1). | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No detection output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score: its source, and its activation | `get_simcc_maximum(..., apply_softmax=False)` ([L41-L44](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L44)), called with no softmax ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)): `np.argmax` of each axis ([L90-L91](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L90-L91)), the smaller raw peak ([L96](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L96)), location `-1` for a score `<= 0` ([L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L99)). Graph read: the outputs come straight from a `MatMul`. | `post.keypoint.decode.simcc` | `decode: {method: simcc}`; the score rule of Behaviour | `exact` | none |
| K10 | Overlay (optional) | A value that the exporter chooses (`keypoint_block` of [`rtmpose.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose.py)): the RTMW body colours. | `post.keypoint.overlay` | skeleton `body`, `keypoint_color: [0, 183, 235]`, one part `body` with `edge_color: [0, 200, 83]` and no `edges` | `exact` | none |
| K11 | Landmark schema | `Halpe26`. The convention is `dataset_name='halpe26'` of the meta ([L2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/halpe26.py#L2)). The registry of skellytracker `54c3891f` has `Halpe26.yaml`, whose point names equal row K2. | `post.keypoint.schema`, `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `landmark_schema: Halpe26` | `exact` | none. The canonical mapping has the definitions of `COCO_WholeBody` for the same points. The mapping does not use the model points `head`, `neck` and `hip`: the upstream maps the top of the head of AI Challenger, CrowdPose, MPII and PoseTrack18 to `head`, and a mean of the ears is another place. The keypoint port keeps the three points, and the canonical form does not. |
| K12 | Score map | The fit procedure `score-map-fit-v1` for each of the seven sizes. The labelled set is Halpe val, `halpe_val_v1.json` (SHA-256 `334f780522edfe36f752ab2b8a0d26e47d3f24f63e93d1f34233cd70108f5503`), a decision of the user (OpenMMLab-Exporter ADR-3BPD). The configs use it only for the test. It has no validity flag. It has no label for `neck` and `hip`: `v` is 0 in each of the 11004 records. The sigmas are the first 26 of `halpecocotools` ([L245](https://github.com/HaoyiZhu/HalpeCOCOAPI/blob/228f425466dc6b0700c86601f8e075c45bdd1ad4/PythonAPI/halpecocotools/cocoeval.py#L245)), the tool of the Halpe authors; mmpose has other values for `head`, `neck`, `hip` and the feet. The run uses 5855 persons, GT boxes and no flip test, on the b3 files (OpenMMLab-Exporter ADR-0JVJ). Check-split ECE of the final map, fp32 and fp16: `t` 0.0257 and 0.0258; `s` 0.0324 and 0.0325; `m-256` 0.0339 and 0.0338; `l-256` 0.0251 and 0.0248; `m-384` 0.033 and 0.0335; `l-384` 0.019 and 0.019; `x` 0.0195 and 0.0197. fp16 check (step 9) on each deciding EP, with ONNX Runtime 1.30.0; the limit of the 99th percentile of `\|p_fp16 - p_fp32\|` (p99) is 0.02, and the limit of the ECE difference is 0.005. `cuda`: `pass` for each size; the ECE values are the values above, and p99 is `t` 0.013; `s` 0.0178; `m-256` 0.0111; `l-256` 0.013; `m-384` 0.0175; `l-384` 0.0158; `x` 0.0095. `trt-rtx`: `pass` for each size; ECE fp32 and fp16, then p99: `t` 0.0257 and 0.0252, 0.0155; `s` 0.0323 and 0.0325, 0.0193; `m-256` 0.034 and 0.0339, 0.0132; `l-256` 0.025 and 0.0244, 0.0122; `m-384` 0.0334 and 0.0334, 0.0167; `l-384` 0.019 and 0.0186, 0.0159; `x` 0.0194 and 0.0198, 0.0109. `coreml`: `to run`. It runs only on macOS, and no Mac was available. Record on `directml`, which is not a deciding EP (NVIDIA GeForce RTX 3070, driver 610.88, ONNX Runtime 1.30.0, DirectML 1.15.4); it is valid for that GPU only; ECE fp32 and fp16, then p99: `t` 0.0256 and 0.0249, 0.0164; `s` 0.0325 and 0.0325, 0.0232 (above the limit); `m-256` 0.034 and 0.0336, 0.0228 (above the limit); `l-256` 0.025 and 0.0243, 0.0162; `m-384` 0.0332 and 0.0327, 0.0291 (above the limit); `l-384` 0.0192 and 0.0182, 0.0203 (above the limit); `x` 0.0194 and 0.0191, 0.0152. The `trt-rtx` and `directml` runs are OpenMMLab-Exporter ADR-G0WY. Script: [`topdown_score_map_fit.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/topdown_score_map_fit.py). | `post.keypoint.score_map` | `sizes.t.score_map: {method: logistic, a: 7.2304, b: -3.2128, groups: {body: {a: 7.2899, b: -3.2822}, feet: {a: 6.7679, b: -2.744}}}`; `sizes.s.score_map: {method: logistic, a: 7.1706, b: -3.2933, groups: {body: {a: 7.1808, b: -3.3127}, feet: {a: 7.0276, b: -3.1278}}}`; `sizes.m-256.score_map: {method: logistic, a: 7.7512, b: -3.8616, groups: {body: {a: 7.7735, b: -3.8671}}}`; `sizes.l-256.score_map: {method: logistic, a: 8.1197, b: -4.3826, groups: {body: {a: 8.2761, b: -4.4478}, feet: {a: 7.0693, b: -3.8965}}}`; `sizes.m-384.score_map: {method: logistic, a: 8.503, b: -4.3363, groups: {body: {a: 8.5533, b: -4.3537}, feet: {a: 8.1384, b: -4.1878}}}`; `sizes.l-384.score_map: {method: logistic, a: 8.8985, b: -4.8872, groups: {feet: {a: 7.8847, b: -4.3384}}}`; `sizes.x.score_map: {method: logistic, a: 8.9662, b: -5.1481, groups: {body: {a: 9.1353, b: -5.2337}, feet: {a: 7.7621, b: -4.4879}}}`; each with `fit: {dataset: Halpe-FullBody, split: val, recipe: score-map-fit-v1, unannotated_points: [neck, hip]}` | `exact` | none |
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
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/sidecar.py)). | `common.license` | `license: {model, training_data: [9 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); read on 2026-11-06). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none |
| LC3 | The datasets of the training run | COCO-WholeBody, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18 ([L247-L344](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L247-L344), [L353-L363](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L353-L363)). | `common.license` | 7 entries with `use: training` | `exact` | none |
| LC4 | The datasets of each start checkpoint | The backbone `init_cfg` ([L74-L79](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L74-L79)): `t` `cspnext-tiny_udp-body7_210e-256x192-a3775292_20230504.pth`; `s` `rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth`; `m-256` `rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth`; `l-256` `rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth`; `m-384` `rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth`; `l-384` `rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth`; `x` `cspnext-x_udp-body7_210e-384x288-d28b58e6_20230529.pth`. The README marks each `cspnext-*_udp-body7` checkpoint `*` ([L433-L439](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L433-L439)): the 7 datasets. The `cspnext` configs of the sizes tiny to l start from an ImageNet-1k checkpoint (`m`: [L64-L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/pretrain_cspnext_udp/cspnext-m_udp_8xb256-210e_coco-256x192.py#L64-L68)). | `common.license` | `COCO 2017 (person keypoints)` and `ImageNet-1k (ILSVRC 2012)`, `use: pretraining` | `exact` | none. mmpose has no config for `cspnext-x_udp-body7`, so the ImageNet start of size `x` is not stated upstream. The other sizes put ImageNet-1k in the list. |
| LC5 | License of each dataset | The license pages read on 2026-11-06, as the `url` of each entry gives. SPDX License List 3.29.0. | `common.license` | the 9 `license` objects of the sidecar | `exact` | none |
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
| L1 | Sidecar path | `FOLDER = "detectors/keypoint_detectors/rtmpose/halpe26"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/keypoint_detectors/rtmpose/halpe26/rtmpose-halpe26.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/export/chain.py) writes the files to `FOLDER`. | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Person boxes | The `val_dataloader` gives no `bbox_file` ([L485-L506](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L485-L506)); the boxes come from the annotations. | none | `not used` | `out of scope` | The box is the input of the contract (`estimator_type: top_down`). |
| X2 | Metrics of the evaluator | `PCKAccuracy` ([L528-L529](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L528-L529)). | none | `not used` | `out of scope` | The evaluator reads the final keypoints, after the contract. |
| X3 | Flip test | `test_cfg=dict(flip_test=True)` ([L103](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L103)). `TopdownPoseEstimator.predict` runs a second pass on `inputs.flip(-1)` ([L102-L104](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L102-L104)); `RTMCCHead.predict` flips it back and averages ([L193-L208](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmcc_head.py#L193-L208)). | none | `not used` | `out of scope` | A test-time augmentation that runs the contract two times and combines the results (skellytracker ADR-R6J9). Parity and the score-map fit run with `flip_test=False`. |
| X4 | `keypoints_visible` | The codec does not set `decode_visibility` ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py#L47-L53); default `False`, [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L76)). `add_pred_to_datasample` sets `keypoints_visible` to the keypoint score ([L157-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L157-L159)). | none | `not used` | `out of scope` | A value that the upstream decode computes in addition to the final outputs. It changes no final output (skellytracker ADR-R6J9). |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/keypoint_detectors/rtmpose/halpe26/rtmpose-halpe26.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/openmmlab_exporter/families/rtmpose_halpe26/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3 rtmpose-halpe26` |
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
| Pose | `V-post.keypoint.schema-6`, `-7`, `-8`, `-10`, `V-post.keypoint.landmark_schema-1`, `-4`, `V-post.keypoint.score_map-1` to `-8` | pass | package; by hand for `V-post.keypoint.score_map-7`: `neck` and `hip` are names of the schema, each one time |
| Overlay | `V-post.keypoint.overlay-1`, `-2`, `-4`, `-5` | pass | package; by hand: `skeleton: body` names the one skeleton; one part `body` with `edge_color`, no `edges` and no `prefix`; each color has length 3 |
| Overlay | `V-post.keypoint.overlay-3` | not used | no `edge_thickness` |

**Checks of the exporter.**

| Check | Script or command (path and commit) | Result |
|---|---|---|
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `8e5ad17` | pass |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("rtmpose-halpe26@openmmlab-exporter==1.2.0-alpha.1", user_root="exports")` in the parity run, for each size | pass |

## Parity proof

The ONNX host is the skellytracker package (commit `54c3891f`; row Header). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`, `roi_from_box`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The final run is OpenMMLab-Exporter ADR-GSM8. The earlier results, with the same values, are OpenMMLab-Exporter ADR-7R5N, OpenMMLab-Exporter ADR-BF7B, OpenMMLab-Exporter ADR-0JVJ. The run covers each size and each precision, and `parity/` holds one
array file for each. The largest file has 159798 bytes.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Crop geometry: the crop of the package warp matrix, warped by the OpenCV of the export image, equals the upstream crop (difference 0) for each person (pass gate; Parity step 4, a cause outside both sides for the build difference, which the run records). Keypoints: `{bins: 1, outlier_fraction: 0.15}`, the median over the persons, with whole bins (pass gate; parity.md, skellyspecs ADR-DF79). `raw_limit`: 0.01 for each SimCC output (parity.md default). |
| Test images, and the branch that each image runs | The persons of the standard parity set (`stop_gap: true`) by the list rule (Parity step 2): 53 persons, with boxes at each image edge (border pixels), tall boxes and 12 wide boxes (box `w * T_h > h * T_w`). |
| Branches that no real image reaches | A SimCC score `<= 0` (a missing keypoint), a tie and a NaN: the package tests of skellytracker `54c3891f`. |
| Upstream reference | mmpose 1.3.2, the config of each size (row Header), the `val_pipeline` and `model.predict` with `flip_test=False` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_upstream.py) `infer` |
| Chain reference | none: the upstream library gets the image and gives the output of this model |
| Chain run | not applicable |
| Negative controls of the chain run | not applicable |
| Export error | SimCC outputs on the upstream tensors, max abs difference, fp32 and fp16: `t` 1.9e-05 and 0.0243; `s` 1.17e-05 and 0.0261; `m-256` 8.57e-06 and 0.0378; `l-256` 1.61e-05 and 0.0226; `m-384` 8.88e-06 and 0.0316; `l-384` 1.49e-05 and 0.0347; `x` 1.04e-05 and 0.0108. |
| Preprocessed input | Not 0: up to 0.105 after the normalization (up to 6 levels before it). Cause: OpenCV 4.5.4 (export image) and OpenCV 5.1.0 (host) give other pixels for `cv2.warpAffine` with the same matrix. With one OpenCV, the package matrix gives the upstream crop (difference 0 for each of 53 persons, in each size). |
| Row count for each image | one person for each box, 53 on both sides |
| Boxes, scores and classes in source-image coordinates | not used (no object role) |
| Keypoints and keypoint scores in source-image coordinates | Outlier fraction for each person (keypoints more than 1 whole bin from the upstream keypoint), median fp32 and fp16, gate 0.15: `t` 0 and 0.0385; `s` 0.0385 and 0.115; `m-256` 0 and 0.0385; `l-256` 0 and 0.0385; `m-384` 0.0385 and 0.0385; `l-384` 0.0385 and 0.0385; `x` 0.0385 and 0.0385. The same count in float pixels, where rounding makes a difference of exactly 1 bin an outlier: `t` 0.192 and 0.192; `s` 0.154 and 0.231; `m-256` 0.115 and 0.154; `l-256` 0.115 and 0.154; `m-384` 0.192 and 0.231; `l-384` 0.192 and 0.231; `x` 0.231 and 0.231. Largest raw keypoint-score difference: `t` 0.0791, `s` 0.11, `m-256` 0.0903, `l-256` 0.12, `m-384` 0.142, `l-384` 0.132, `x` 0.0689. |
| Final outputs of another role | not used |
| Result | `pass` (each size, fp32 and fp16) |
| Script path in the exporter repo | [`decisions/scripts/parity_format_2.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_format_2.py), which runs [`parity_topdown.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_topdown.py) with [`parity_reference.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/parity_reference.py) for each size |
| Exporter commit of the script | `8e5ad17a0fb7d08522ccf041682b7b01d2dd06f3` (the scripts refuse to run when they differ from `HEAD`) |
| Command | `PYTHONPATH=. uv run python decisions/scripts/parity_format_2.py rtmpose-halpe26 exports ../_datasets/coco_data/coco_val2017/coco <work> handover` (one run, 2026-12-25, ONNX Runtime 1.30.0, CPU EP, seed 0) |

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
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project <skellytracker> --no-sync python -B <skellytracker>/skellytracker/tests/repo_tools/intake_gate.py batch --fields <fields file> --out handover/model-rtmpose-halpe26@openmmlab-exporter/batch`; a clean clone of skellytracker at `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`; onnx 1.22.0, onnxruntime 1.30.0; 42 tuples |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 (each of the 56 files; the lineage records) |
| Newest opset that the export tool and the pinned ONNX Runtime both support | 18 (`torch.onnx.export` of torch 2.0.0 supports opset 18 at most; ONNX Runtime 1.30.0 supports it) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp16 file, GPU EP and batch form | 0 on `cuda` and 0 on `trt-rtx`, for b1, b2, b3 and b6 (OpenMMLab-Exporter ADR-0JVJ); `coreml`: `to run`. It runs only on macOS, and no Mac was available. |
| How you got the counts | [`final_files_check.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7dab7f6dbee063f4ca1c1f8f41a150ed5b855382/decisions/scripts/final_files_check.py), ONNX Runtime 1.30.0 (OpenMMLab-Exporter ADR-0JVJ) The run of ADR-BF7B counts 0 again for each b3 file. |
| fp16 against fp32 for each fp16 file and deciding EP | 654 persons (the 53 parity persons and COCO val2017 persons), b3, so 654 pairs. The model has no crop score, so each crop is a pair, and 0 of 654 detections fail, with 0 one-side detections. The kind of score is the keypoint score. Each cell gives the mean of `\|fp16 - fp32\|` (limit 0.05) and the keypoints that fail of all keypoints (limit 10 %). `t` `cuda`: 0.0023, 240 of 17003 (1.41%); `t` `trt-rtx`: 0.0029, 307 of 17003 (1.81%); `s` `cuda`: 0.0028, 306 of 17002 (1.80%); `s` `trt-rtx`: 0.0032, 325 of 17001 (1.91%); `m-256` `cuda`: 0.0016, 131 of 17004 (0.77%); `m-256` `trt-rtx`: 0.0022, 171 of 17004 (1.01%); `l-256` `cuda`: 0.0018, 166 of 17004 (0.98%); `l-256` `trt-rtx`: 0.002, 193 of 17004 (1.14%); `m-384` `cuda`: 0.0024, 294 of 17004 (1.73%); `m-384` `trt-rtx`: 0.0025, 264 of 17004 (1.55%); `l-384` `cuda`: 0.0021, 235 of 17004 (1.38%); `l-384` `trt-rtx`: 0.0025, 262 of 17004 (1.54%); `x` `cuda`: 0.0015, 181 of 17004 (1.06%); `x` `trt-rtx`: 0.0019, 191 of 17004 (1.12%). Lost inputs (limit 0): 0 of 654 for each file on `cuda` and on `trt-rtx`; each fp16 output value is finite ([`fp16_lost_inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/11dc1ab512400ae190c440ab955e18839119d20f/decisions/scripts/fp16_lost_inputs.py), OpenMMLab-Exporter ADR-7R5N). Result: each file passes on `cuda` and on `trt-rtx`. `coreml`: `to run`. It runs only on macOS, and no Mac was available. Script: [`fp16_gpu_limits.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/9e48a68fd1b6a3a451c195b837813f74e7c5d879/decisions/scripts/fp16_gpu_limits.py) (OpenMMLab-Exporter ADR-BF7B). Record on `directml`, which is not a deciding EP (NVIDIA GeForce RTX 3070, driver 610.88, ONNX Runtime 1.30.0, DirectML 1.15.4); it is valid for that GPU only; the mean, then the keypoints that fail: `t` 0.0028, 271 of 17003 (1.59%); `s` 0.0041, 397 of 17003 (2.33%); `m-256` 0.0034, 296 of 17004 (1.74%); `l-256` 0.0025, 209 of 17004 (1.23%); `m-384` 0.0043, 467 of 17004 (2.75%); `l-384` 0.0032, 350 of 17004 (2.06%); `x` 0.0026, 267 of 17004 (1.57%). Each size is in the limits. Each fp16 output is finite there (OpenMMLab-Exporter ADR-G0WY). On `directml` with an Intel UHD Graphics 770 (driver 32.0.101.7088), the fp32 file of `m-256` is wrong for 2 of the 3 persons of each batch (ADR-A3GM). |
| fp32 on a GPU EP against fp32 on the CPU EP, for each fp32 file on each of `trt-rtx`, `cuda` and `directml` with an NVIDIA GPU | 153 persons (the 53 parity persons and 100 COCO val2017 persons), b3, with 3 different inputs in each batch. NVIDIA GeForce RTX 3070, ONNX Runtime 1.30.0. The limits are those of the row `fp16 against fp32`. Each cell gives the mean of the absolute score difference (limit 0.05), and the keypoints that fail of all keypoints (limit 10 %). `t` `trt-rtx`: 0.0018, 30 of 3977 (0.75%); `t` `cuda`: 0.0018, 31 of 3977 (0.78%); `t` `directml`: 1.5e-06, 0 of 3977 (0.00%); `s` `trt-rtx`: 0.0014, 43 of 3976 (1.08%); `s` `cuda`: 0.0012, 39 of 3976 (0.98%); `s` `directml`: 5e-07, 0 of 3976 (0.00%); `m-256` `trt-rtx`: 0.00098, 25 of 3978 (0.63%); `m-256` `cuda`: 0.00083, 19 of 3978 (0.48%); `m-256` `directml`: 3.9e-07, 0 of 3978 (0.00%); `l-256` `trt-rtx`: 0.00062, 22 of 3978 (0.55%); `l-256` `cuda`: 0.00053, 21 of 3978 (0.53%); `l-256` `directml`: 4.7e-07, 0 of 3978 (0.00%); `m-384` `trt-rtx`: 0.00097, 23 of 3978 (0.58%); `m-384` `cuda`: 0.00092, 31 of 3978 (0.78%); `m-384` `directml`: 6.3e-07, 0 of 3978 (0.00%); `l-384` `trt-rtx`: 0.00078, 23 of 3978 (0.58%); `l-384` `cuda`: 0.00076, 20 of 3978 (0.50%); `l-384` `directml`: 6.8e-07, 0 of 3978 (0.00%); `x` `trt-rtx`: 0.00039, 14 of 3978 (0.35%); `x` `cuda`: 0.00029, 15 of 3978 (0.38%); `x` `directml`: 6.4e-07, 0 of 3978 (0.00%). Lost inputs: 0. Values that are not finite: 0. Nodes on the CPU EP: 0. Result: `pass` for each size and EP (`checks.fp16 fp32`, OpenMMLab-Exporter ADR-7MDD). |
| Overflow test of each fp16 file | `t` 335.2 (`/head/mlp/mlp.0/Pow_1_output_0`); `s` 414.6 (`/backbone/stem/stem.2/conv/Conv_output_0`); `m-256` 304.4 (`onnx::Conv_745`); `l-256` 255.9 (`/head/mlp/mlp.0/Pow_1_output_0`); `m-384` 248.7 (`/head/mlp/mlp.0/Pow_1_output_0`); `l-384` 543.8 (`onnx::Conv_1094`); `x` 427.1 (`/backbone/stage3/stage3.1/blocks/blocks.7/conv2/pointwise_conv/conv/Conv_output_0`). The limit is 32752: each file passes. Each float16 tensor has a twin. The same script, `overflow` (OpenMMLab-Exporter ADR-0JVJ). |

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
| Notes and questions to the maintainer | (1) This family is new. (2) In the fp16 files, the ScaleNorm nodes of the head stay float32, because their sum passes the fp16 limit. In size `t` and size `x`, one `Sigmoid` node of the backbone also stays float32, because its fp16 error on `cuda` moves the confidence more than step 9 of the fit procedure allows. The user decided both changes (OpenMMLab-Exporter ADR-CQ20). (3) The numbers of the score maps come from `cuda`. Row K12 gives step 9 on each EP. (4) `neck` and `hip` have no label in Halpe val, so no fit checked their score (row K12). The canonical form does not use `head`, `neck` and `hip` (row K11). |
