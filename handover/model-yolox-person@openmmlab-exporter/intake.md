# Model intake: yolox-person

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`1afdfa1ec4c22b30463aa90953e4821aa6da359e`. The instruction text of the template is not copied.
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
shows the code that ran. On 2026-12-25, the SHA-256 of each of the six configs in the image equalled the SHA-256 of
the file at the SHA of the table.

Each exporter citation is a permalink at the exporter commit `54940cc8991d3e7b7f43f84accdd1a511e4a8870` of the branch
`dom/more-models` of OpenMMLab-Exporter. Each `ADR-<ID>` of OpenMMLab-Exporter is the file
`decisions/entries/<ID>-*.md` at that commit or later on the branch.

**The six configs.** A row that cites the `m` or the `s` config cites a value that is the same in each size, unless
the row says otherwise. `s` is the base config. `tiny`, `m`, `l` and `x` inherit `s`, and `nano` inherits `tiny`.

**This version.** It adds the sizes `nano`, `tiny`, `s`, `l` and `x` (OpenMMLab-Exporter ADR-00EC). The 8 files of `m` are
byte-equal to the files of the landed version. `source.version` is `1.2.0-alpha.1`.

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/object_detectors/yolox-person/yolox-person-{nano,tiny,s,m,l,x}_b{1,2,3,6}_{fp32,fp16}.onnx` (48 files). One run of the export chain made all of them (OpenMMLab-Exporter ADR-1MZ7, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs.yaml`: the script [`inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/sidecar/inputs.py), its commit and the SHA-256 of `<size>.npy` for each size. Shape `[6, 3, 416, 416]` (`nano`, `tiny`) or `[6, 3, 640, 640]`, float32: the first 6 images of the standard parity set, made by `preprocess_image` of the skellytracker package on the sidecar. The bundle does not hold the files (OpenMMLab-Exporter ADR-EJF8 item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` ([L1-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L1-L8)) inherits `yolox_s_8xb8-300e_humanart.py`: model and `test_cfg` [L9-L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L9-L70), `test_pipeline` [L137-L149](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L137-L149). `tiny` replaces the `test_pipeline` ([L38-L50](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L38-L50)) with the scale 416, and `nano` inherits it. | `found` |
| The upstream preprocessing code | mmcv `LoadImageFromFile` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `Resize._resize_img` and `Pad._pad_img` ([L167-L194](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L167-L194), [L358-L385](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L358-L385)), `imrescale`, `rescale_size`, `_scale_size`, `imresize` and `impad` (`mmcv/image/geometric.py`), mmdet `PackDetInputs` ([L75-L84](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/datasets/transforms/formatting.py#L75-L84)), `DetDataPreprocessor` ([L77-L97](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/data_preprocessors/data_preprocessor.py#L77-L97)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | mmdet `YOLOXHead.predict_by_feat` and `_bbox_post_process` ([L231-L397](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L231-L397)), mmcv `batched_nms` and `nms` ([L216-L334](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L216-L334)), mmdet `SingleStageDetector.predict` ([L81-L115](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/detectors/single_stage.py#L81-L115)). | `found` |
| One reference output of the upstream library on a known image | `parity/<size>.<precision>.npz` of this bundle for each size: the upstream final boxes and scores of 17 images, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/parity_upstream.py) in the export image (the mmdet test pipeline and `model.predict`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training config: `train_dataset` and `train_dataloader` of `yolox_s_8xb8-300e_humanart.py` ([L121-L135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L121-L135), [L151-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L151-L156)); size `m` inherits them. Start checkpoints: none (row LC4). The license pages of the datasets: row LC5. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `yolox-person` |
| Sizes | `nano`, `tiny` (input 416 x 416); `s`, `m`, `l`, `x` (input 640 x 640) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `dom/more-models` |
| Exporter commit (`git rev-parse HEAD` in the exporter repo, or `none (no git repo)`) | `8e5ad17a0fb7d08522ccf041682b7b01d2dd06f3`: the check scripts of the final runs. In the code of the family, only comments changed after `54940cc8991d3e7b7f43f84accdd1a511e4a8870`, the commit of the permalinks. The sidecar and the ONNX files did not change. A later commit adds the results (OpenMMLab-Exporter ADR-GSM8) and the payload; the field `source_commit` of the fields file names the commit of this row. |
| Upstream library and version | mmdet 3.3.0 (inference code), with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8). The config and the checkpoint come from mmpose 1.3.2. |
| Upstream config (file path, and upstream commit or release) | mmpose `projects/rtmpose/yolox/humanart/yolox_<size>_8xb8-300e_humanart.py` at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`). Checkpoints: `nano` `yolox_nano_8xb8-300e_humanart-40f6f0d0.pth`, SHA-256 `40f6f0d0845b5e27c2235cbea7d47e585bac99147ebd627e4bf60295da361e7c`; `tiny` `yolox_tiny_8xb8-300e_humanart-6f3252f9.pth`, SHA-256 `6f3252f99ed04e36ff53ad080672e057a0737b12932f5abf656bc1f837fd094a`; `s` `yolox_s_8xb8-300e_humanart-3ef259a7.pth`, SHA-256 `3ef259a7eecc303c128b597822db4877952c262233f3e757614c8c87ab46ff0d`; `m` `yolox_m_8xb8-300e_humanart-c2c7a14a.pth`, SHA-256 `c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4`; `l` `yolox_l_8xb8-300e_humanart-ce1d7a62.pth`, SHA-256 `ce1d7a6206412626347e14c74a7bcd90aa0f82594e627c02622820ce8503464d`; `x` `yolox_x_8xb8-300e_humanart-a39d44ed.pth`, SHA-256 `a39d44ed1e9cfb429e675d85c400fdb2bdcb05ca411c6c7bee37297975735d30` (OpenMMLab-Exporter ADR-T1VK, ADR-4Y72). |
| skellyspecs commit of the spec text that you read | `1afdfa1ec4c22b30463aa90953e4821aa6da359e` |
| skellytracker commit of the package that you ran | `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51` (a git source with this commit in `pyproject.toml`; OpenMMLab-Exporter ADR-G9SM) |
| Spec version that you read | `2.0.0`, the open target. The sidecar format version is `2.0.0-alpha.2` |
| Date | 2026-12-25 |

**ONNX files.** The b1, b2 and b6 files are verification-only. Each SHA-256 equals the record of
`lineage.json` and the record of `batch/report.json`.

| File | Size | Batch (`3`, `1`, `dynamic`, or a verification batch) | Precision | `published` or `verification-only` | SHA-256 |
|---|---|---|---|---|---|
| `yolox-person-nano_b1_fp32.onnx` | `nano` | 1 (verification batch) | fp32 | verification-only | `33f29ee923c69a4177acb4bc76b1bdf6e7fe305429a9d78d2abaaf4cfe5a19f1` |
| `yolox-person-nano_b1_fp16.onnx` | `nano` | 1 (verification batch) | fp16 | verification-only | `a7e36e096357b7d5ddcd40fa3add59ce8826e52ebbc7e3d9ef4d0ff4dfa35edc` |
| `yolox-person-nano_b2_fp32.onnx` | `nano` | 2 (verification batch) | fp32 | verification-only | `484204a830723cfc3fbff3abf227f0d6e5c663746086ad5eadef83afea1f7ed3` |
| `yolox-person-nano_b2_fp16.onnx` | `nano` | 2 (verification batch) | fp16 | verification-only | `da0fb42f2e8773d1afeece3fb378eba2f467e527ab82415838e51c7a9337a07a` |
| `yolox-person-nano_b3_fp32.onnx` | `nano` | 3 | fp32 | published | `e61a4e517ec2d18a313e48a060e0bc38b5fcb03bb335ffabf518b8ad63711050` |
| `yolox-person-nano_b3_fp16.onnx` | `nano` | 3 | fp16 | published | `8d41d1b18dd63a9156e9119b61750e3b761b9cbc4bd8a853a10a873838edd2f3` |
| `yolox-person-nano_b6_fp32.onnx` | `nano` | 6 (verification batch) | fp32 | verification-only | `8c9a4a626cce969e33b2cab61d78b5679324b073ea8f813bdcbf758e851a9abd` |
| `yolox-person-nano_b6_fp16.onnx` | `nano` | 6 (verification batch) | fp16 | verification-only | `a8c566f2bab1f9370e37d4e53563ea34fc19bab8b706f10a1484f2df5adddb0a` |
| `yolox-person-tiny_b1_fp32.onnx` | `tiny` | 1 (verification batch) | fp32 | verification-only | `45be8dd4633e194d42f12112c9729d4735139d4878dc15657b1e363a23c321c8` |
| `yolox-person-tiny_b1_fp16.onnx` | `tiny` | 1 (verification batch) | fp16 | verification-only | `45874e25746d53a844bb009221476c6d739e2c072334ef1bcb8c116ee0b4381d` |
| `yolox-person-tiny_b2_fp32.onnx` | `tiny` | 2 (verification batch) | fp32 | verification-only | `818ed747d27f4f07c9c4ae652b77a1b6854361432665af2123be69cf699a4149` |
| `yolox-person-tiny_b2_fp16.onnx` | `tiny` | 2 (verification batch) | fp16 | verification-only | `fe628be06005b5d6fc75a45351aa2506c0eb184a46208ba887ced16662afc508` |
| `yolox-person-tiny_b3_fp32.onnx` | `tiny` | 3 | fp32 | published | `d1cd702613110cc5b41d30401c0552aab5141716533cd586d1dd258494f59e00` |
| `yolox-person-tiny_b3_fp16.onnx` | `tiny` | 3 | fp16 | published | `4b5e04d8d65b778ea47b5e84043d8c446fe307871099d95ae7ef73cd0b1ba0fa` |
| `yolox-person-tiny_b6_fp32.onnx` | `tiny` | 6 (verification batch) | fp32 | verification-only | `56c56d34506132f31209301ac46588dbc222291cb40b9d0f2c2959613bc65ac0` |
| `yolox-person-tiny_b6_fp16.onnx` | `tiny` | 6 (verification batch) | fp16 | verification-only | `959d96744351d8e70ccba5bcd2c670260115fb30c1caf0c2aaf95693467a7323` |
| `yolox-person-s_b1_fp32.onnx` | `s` | 1 (verification batch) | fp32 | verification-only | `36f860621243bfd64864fda08e255e18197f69bd1e3145bd78386284b4ca268f` |
| `yolox-person-s_b1_fp16.onnx` | `s` | 1 (verification batch) | fp16 | verification-only | `ed7a0c5ffdb2cb28ca18b31291bd88d7b468c271d28354e19082a606d5302547` |
| `yolox-person-s_b2_fp32.onnx` | `s` | 2 (verification batch) | fp32 | verification-only | `37b2b10a6f582cd0a5920b910f4a581578e6e8146a8386b73e63b1e7da5a72e2` |
| `yolox-person-s_b2_fp16.onnx` | `s` | 2 (verification batch) | fp16 | verification-only | `ea408feaddadf70eb46e040ef0659c07164cec17f8357e5026d9d9abfb28f0fd` |
| `yolox-person-s_b3_fp32.onnx` | `s` | 3 | fp32 | published | `b9810488910b2ade8da26f449b24a6deec6b6ced5c0a2d4a0c92049fe6931d4a` |
| `yolox-person-s_b3_fp16.onnx` | `s` | 3 | fp16 | published | `d41bc3a65e2fc12a4143a39f33a14f99f76817facb521c4ff45967c664ac517b` |
| `yolox-person-s_b6_fp32.onnx` | `s` | 6 (verification batch) | fp32 | verification-only | `7cf333fb00ae42ffcbf2d99baac327b225a273f8cda091c2a747972d376dfa9c` |
| `yolox-person-s_b6_fp16.onnx` | `s` | 6 (verification batch) | fp16 | verification-only | `59732dce5161f2b2a31d3c2bd92437a59412336d77c848ab7efa3aec956a14ab` |
| `yolox-person-m_b1_fp32.onnx` | `m` | 1 (verification batch) | fp32 | verification-only | `87ef12526a971004a1f178dd30121af18e661451648ccb57e146d0123e0f0636` |
| `yolox-person-m_b1_fp16.onnx` | `m` | 1 (verification batch) | fp16 | verification-only | `9ed6754387c8d9b44be6381a9ad20e8e8d6638c6d55a8ca4fd991e9f5aeea4a7` |
| `yolox-person-m_b2_fp32.onnx` | `m` | 2 (verification batch) | fp32 | verification-only | `4fa8386acff2a5e4ade76b4a2e3d7745e147ce59a28a020ed51cf321dc8f3396` |
| `yolox-person-m_b2_fp16.onnx` | `m` | 2 (verification batch) | fp16 | verification-only | `2c3a34b1fa3f708ba04923d2a6a97a8ab7f2b54e09e8690a63fbf98ed6367348` |
| `yolox-person-m_b3_fp32.onnx` | `m` | 3 | fp32 | published | `4a29c2f0a323d25d6ce5605dc43a1d2cc4a995454872a8a52df143395d059fea` |
| `yolox-person-m_b3_fp16.onnx` | `m` | 3 | fp16 | published | `1a28b355810ae1e3de973efc5c69addb09349843920452e8b3fdedb4463f13db` |
| `yolox-person-m_b6_fp32.onnx` | `m` | 6 (verification batch) | fp32 | verification-only | `c36f9773f40ddfe23cb8ae048f57256c974132701d746185253217bda87ea573` |
| `yolox-person-m_b6_fp16.onnx` | `m` | 6 (verification batch) | fp16 | verification-only | `545b8493b87d7c2da1229a7bc23937527bcb9cc344164f1d80245410396d68f8` |
| `yolox-person-l_b1_fp32.onnx` | `l` | 1 (verification batch) | fp32 | verification-only | `8c64a896e2c629100e9c9556836b661048044153e3b25438e2b7326e00f1cbed` |
| `yolox-person-l_b1_fp16.onnx` | `l` | 1 (verification batch) | fp16 | verification-only | `b504108c31b2b7f14bd9d1dd31ed52299c3e2810edb3697fa041b6c0bc3134f4` |
| `yolox-person-l_b2_fp32.onnx` | `l` | 2 (verification batch) | fp32 | verification-only | `29f6629140830c101103a057092996c01bb1d30655b461360e059245eebc4c02` |
| `yolox-person-l_b2_fp16.onnx` | `l` | 2 (verification batch) | fp16 | verification-only | `258fd2b794ee49b6a7ae2c84fd954fab66995b0f85eddd26ec6172a175162ddb` |
| `yolox-person-l_b3_fp32.onnx` | `l` | 3 | fp32 | published | `632b269b875155c7acc9d7cb965b4b62e87342a0ba06b6de84305dfbbfe737f7` |
| `yolox-person-l_b3_fp16.onnx` | `l` | 3 | fp16 | published | `19a428e782c862738a0ed9bd838f168c3a81ff782375f75af58c1ad0709cb47c` |
| `yolox-person-l_b6_fp32.onnx` | `l` | 6 (verification batch) | fp32 | verification-only | `b71062db60be54d5c44749dc5d180354297ebe20e4ab00da3d625a77d9ecb5ae` |
| `yolox-person-l_b6_fp16.onnx` | `l` | 6 (verification batch) | fp16 | verification-only | `2c1abc1d995e6e87478c449da22428fbc0bd5a986a247d24f86fa048deea8f44` |
| `yolox-person-x_b1_fp32.onnx` | `x` | 1 (verification batch) | fp32 | verification-only | `7324aac105de223a385bbcd4edff1a038394058c6b990ad805ecaa38500b9fbd` |
| `yolox-person-x_b1_fp16.onnx` | `x` | 1 (verification batch) | fp16 | verification-only | `947ba9cdbf75d17c9e071bd0555307f548110ac596179b1b6d377cd1c6669a1d` |
| `yolox-person-x_b2_fp32.onnx` | `x` | 2 (verification batch) | fp32 | verification-only | `832d35b8d7262255ab8506b877bb6e8b8198a54c8506b407bd9fd1c0eba9986a` |
| `yolox-person-x_b2_fp16.onnx` | `x` | 2 (verification batch) | fp16 | verification-only | `92e72030077464baa9f09579a41cf2634480ccbd1079cdcefe7895853b8b67f8` |
| `yolox-person-x_b3_fp32.onnx` | `x` | 3 | fp32 | published | `cde3a3ef4ebd01e833235d3110d2024e71eda010baf72428b756dec068151960` |
| `yolox-person-x_b3_fp16.onnx` | `x` | 3 | fp16 | published | `08eff228461301b4da33a0bb513ad07f552b88153bd4b082b7c4a2b6d07c537a` |
| `yolox-person-x_b6_fp32.onnx` | `x` | 6 (verification batch) | fp32 | verification-only | `1dd9379ffc5b359d1dc76d006a74d057f45abd255a97e455ddc9baa972eafa5a` |
| `yolox-person-x_b6_fp16.onnx` | `x` | 6 (verification batch) | fp16 | verification-only | `e4d6ad29958746e217b5dbf003e1253511e390587854f0e92963d95198925f68` |

The folder is `exports/detectors/object_detectors/yolox-person/` of the exporter.

## Property table

**Graph read.** The graph rows read the 12 b3 files with `onnx` 1.22.0 on 2026-12-25: the input, the outputs, the consumers of the input, the producers of the
outputs and the op counts. The batch-conversion check read the b1, b2 and b6 files.

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Graph read: the one input of each file is `input`. | `common.input` | `input.name: input` | `exact` | none |
| G2 | Input dtype | Graph read: `input` is `FLOAT` in the fp32 file and in the fp16 file. In the fp16 file, the consumers of `input` are the `Cast` nodes `input_cast_to_/backbone/stem/Slice` and `input_cast_to_/backbone/stem/Slice_3` (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `exact` | none |
| G3 | Input layout | Graph read: `input` is `[3, 3, 416, 416]` (`nano`, `tiny`) or `[3, 3, 640, 640]`, NCHW. No conversion: the `torch.onnx.export` of the mmdet model gives NCHW. | `common.input` | `not used` | `exact` | none |
| G4 | Input dims (batch, channels, height, width) for each size | Graph read: `[B, 3, 416, 416]` (`nano`, `tiny`) or `[B, 3, 640, 640]`, each dim a static `dim_value`; `B` is the batch of the file name. | `common.sizes_and_artifacts`, `common.input` | `sizes.<size>.input.shape: [-1, 3, 416, 416]` (`nano`, `tiny`) or `[-1, 3, 640, 640]` | `exact` | none |
| G5 | Output 0: name, dtype and shape | Graph read: `boxes`, `FLOAT`, `[B, R, 4]`, with R = 3549 (`nano`, `tiny`) or 8400. 3549 = 52² + 26² + 13² and 8400 = 80² + 40² + 20² (strides 8, 16, 32). The producer is `/Concat_3` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[0]: {name: boxes, dtype: {fp32: float32, fp16: float32}, semantic: boxes}`; `output_shapes[0]: [3, R, 4]` | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `scores`, `FLOAT`, `[B, R]` (R of row G5). The producer is `/Where` (fp32) or `/Where_cast_to_scores` (fp16). | `common.outputs` | `outputs[1]: {name: scores, dtype: {fp32: float32, fp16: float32}, semantic: scores}`; `output_shapes[1]: [3, R]` | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name. The chain exports b3 and converts it to b1, b2 and b6 (OpenMMLab-Exporter ADR-1MZ7). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis: dim 0 of each input and each output | Graph read: dim 0 of `input`, `boxes` and `scores`. `batch/report.json` V3: `static-batch-v1` changed only dim 0 of these tensors, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 36 tuples (six sizes x fp32 and fp16 x `N` = 1, 2, 6), V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `boxes` and `scores` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the consumers of `input` are `/backbone/stem/Slice` and `/backbone/stem/Slice_3` (fp32), the Focus stem of `CSPDarknet`. No `Sub`, `Div` or `Mul` reads the input. The 2 `Sub` and 2 `Div` nodes are in the box decode near the outputs. The upstream does not normalize: `DetDataPreprocessor` has no `mean` and no `std` (config [L11-L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L11-L20)), so mmengine sets `_enable_normalize = False` ([L231-L232](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L231-L232)). | `pre.normalize` | `not used` (row T10 gives `normalization: none`) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. The export wrapper returns the box decode and the scores of `YOLOXHead.predict_by_feat` before the NMS (OpenMMLab-Exporter ADR-T1VK item 4; [`model.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/model.py)). | `post.object.decode` (Selection behaviour) | `object.decode.selection: nms` (row D4) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No NMS in the graph (row G9). | `post.object.selection.none` | `not used` | `exact` | none |
| G10 | Person score inside the graph (added row) | Graph read: `/ArgMax` (`axis=-1`, `keepdims=0`, `select_last_index=0`) reads `/Sigmoid_output_0`, the 80 sigmoid class scores. `/Equal` compares it with the scalar 0. `/Where` gives `scores`: `/Mul` (`sigmoid(cls)[0] * sigmoid(obj)`) where the argmax is 0, else `/ConstantOfShape` with the shape `[]` (a scalar 0). The user approved this graph change in the graph review (OpenMMLab-Exporter ADR-CD9M). Row D6 compares it with the upstream. | `post.object.outputs`, `post.object.decode` | `not used` (the host reads `scores` as the final person score) | `exact` | none |
| G11 | Prior grid inside the graph (added row) | The prior grid of `MlvlPointGenerator` ([L131](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L131)) is a constant of the static input size, computed by the upstream `grid_priors` in float32 (OpenMMLab-Exporter ADR-NE8G, user approval in the graph review). | none | `not used` | `exact` | none. The values do not change: the raw export against the new graph, `boxes` max abs diff 0.0 (ADR-NE8G). |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "yolox-person"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/__init__.py)). The id has the form `<model>-person` of the landed family. | `common.identity` | `model_id: yolox-person` | `exact` | none. The model is an object detector, so the keypoint detector rule does not apply. |
| F2 | `role` | The upstream model is a detector (`type='YOLOX'`, config [L10](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L10)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.identity` | `role: [object_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | The upstream size name is the config token. The sizes change the depth and the widths of the backbone, the neck and the head (`nano` [L4-L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_nano_8xb8-300e_humanart.py#L4-L11), `tiny` [L12-L14](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L12-L14), `m` [L4-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L4-L8), `l` [L4-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_l_8xb8-300e_humanart.py#L4-L8), `x` [L4-L8](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py#L4-L8)). `nano` also uses depthwise convolutions. The test input size is 640 (`s` [L6](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L6), [L139](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139)), and 416 for `tiny` and `nano` (`tiny` [L40](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L40)). | `common.sizes_and_artifacts` | `nano`, `tiny`, `s`, `m`, `l`, `x` | `exact` | none. These are all sizes of the upstream project (OpenMMLab-Exporter ADR-00EC). |
| F4 | One contract for all sizes | Each size inherits `test_cfg`, `num_classes` and the preprocessor of `s`, except the training augment of `tiny` ([L5-L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L5-L11)). `tiny` and `nano` have the `test_pipeline` of `tiny`: only the scale differs. Graph read: the same names, dtypes and op types in each size. | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `object` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `yolox-person-{nano,tiny,s,m,l,x}_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "YOLOX Person"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.identity` | `display_name: YOLOX Person` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `test_pipeline[0]` `LoadImageFromFile` (config [L138](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L138)): `color_type='color'`, `imdecode_backend='cv2'`, `to_float32=False` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)) with the default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `Resize(scale=img_scale, keep_ratio=True)` and `Pad(pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0)))` ([L139-L143](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139-L143)). `_resize_img` calls `mmcv.imrescale` ([L167-L194](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L167-L194); [L258-L288](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L258-L288)). `Pad._pad_img` pads to the square of the long side ([L358-L385](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L358-L385)). `DetDataPreprocessor` pads to a multiple of `pad_size_divisor=32` ([L13](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L13); [L277-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L277-L279)). | `common.input`, `pre.resize.letterbox` | `input.resize.method: letterbox` | `exact` | none. The long side always rounds to the target size (row T4a). 640 and 416 are multiples of 32, so the canvas is the target size. |
| T3 | Target size `[height, width]` | `img_scale = (640, 640)` ([L6](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L6)), `Resize(scale=img_scale)` ([L139](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L139)). `tiny` and `nano`: `scale=(416, 416)` ([L40](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L40)). | `common.input`, `common.sizes_and_artifacts` | `sizes.<size>.input.resize.target_size: [416, 416]` (`nano`, `tiny`) or `[640, 640]` | `exact` | none |
| T4 | Scale factor | `rescale_size`: `min(max_long_edge / max(h, w), max_short_edge / min(h, w))` with both edges T (640 or 416) ([L241-L245](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L241-L245)): `T / max(h, w)`. | `pre.resize.letterbox` | `s = min(T_w / src_w, T_h / src_h)` | `exact` | none |
| T4a | Rounding of the scaled size | `_scale_size`: `int(w * float(scale) + 0.5)` ([L33](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L33)), `floor(x + 0.5)` for a positive value. | `pre.resize.letterbox` | `rounding: half_up` | `exact` | none for an image that the upstream can process. When the short side scales below 0.5 px (aspect ratio above 1280:1), mmcv gives the size 0 and `cv2.resize` raises an error; the spec gives 1. |
| T4b | Arithmetic of the scale, the scaled size and the offsets | Python float64: `T / max(h, w)` (T is 640 or 416) ([L244-L245](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L244-L245)), then `w * scale + 0.5` and `int` ([L33](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L33)). The offsets are 0 (row T5). | `pre.resize.letterbox` | the section formula in float64, in the same order | `exact` | none. Parity: preprocessed input difference 0 on each image and size, also on the made images with a fraction of exactly 0.5 (`256x101` at 640, `256x100` at 416) and near 0.5. |
| T5 | Position of the image on the canvas | `impad(shape=...)`: `padding = (0, 0, width, height)` ([L533-L536](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L533-L536), [L564-L571](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L564-L571)). | `pre.resize.letterbox` | `pad_position: top_left` | `exact` | none |
| T5a | `fit` geometry | Not used: the upstream does not warp (row T2). | `pre.resize.fit` | `not used` | `exact` | none |
| T6 | Pad value, for each channel | `pad_val=dict(img=(114.0, 114.0, 114.0))` ([L141-L143](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L141-L143)); `cv2.copyMakeBorder` gets one value for each channel ([L564-L571](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L564-L571)). | `common.input` (`pad_value`) | `pad_value: 114` | `exact` | none |
| T7 | Interpolation filter, and no antialias | `Resize` default `interpolation='bilinear'` ([L139](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L139)), `cv2.INTER_LINEAR` ([L36-L42](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L36-L42)); plain `cv2.resize` ([L116-L117](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L116-L117)). | `pre.resize.interpolation` | `interpolation: linear` | `exact` | none |
| T7a | Resize call and its pixel-centre convention | `cv2.resize` ([L116-L117](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/geometric.py#L116-L117)). The inverse divides by the scale factor with no 0.5 offset ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)). | `pre.resize.letterbox`, `pre.resize.interpolation` | `letterbox` (`cv2.resize`, half-pixel centres) | `exact` | none. Parity: the host `cv2.resize` (OpenCV 5.1.0) and the upstream (OpenCV 4.5.4) gave difference 0 on 17 images in each size. |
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
| D4 | Selection | No NMS in the graph (row G9). The upstream runs `batched_nms(bboxes, scores, labels, cfg.nms)` ([L391-L396](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L391-L396)) with `nms=dict(type='nms', iou_threshold=0.65)` ([L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L70)), per class ([L216-L295](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L216-L295)). | `post.object.decode`, `post.object.selection.nms` | `selection: nms`; `nms.class_agnostic: false`; `nms.method` omitted: the default is `hard` | `exact` | none. The sidecar has no class source, so per-class NMS and class-agnostic NMS are equal. The upstream drops the rows that overlap, and it merges no box: this is `hard`. |
| D4a | NMS coordinate space and IoU form (added row) | The upstream runs the NMS on boxes in source pixels, after the division by `scale_factor` ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)); the CPU kernel suppresses when `inter / union > threshold`; `offset=0` ([L77-L82](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L77-L82)). | `post.object.selection.nms` | NMS in model-input pixels, IoU `> 0.65`, no +1 | `near-miss` | Accepted near-miss against the upstream library mmdet (the parity reference): [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 2. The upstream compares float32 IoU values of boxes in source pixels. The host compares float64 IoU values of boxes in model-input pixels. In exact arithmetic they are equal, because the map scales each axis by a positive factor with no offset. Measured effect: 0 of 17 images in each size reach the difference; the two sides keep the same rows. Constructed input: an image of 500 x 375 and two boxes with an IoU of exactly 0.65, in `nano` and `tiny`. The host gives 2 rows and the upstream steps give 1. The upstream side of this case is a numpy copy of the mmdet and mmcv steps, not a run of mmcv; the copy gives the bytes of the saved upstream boxes on 17 of 17 images. In `s`, `m`, `l` and `x`, 300 constructed cases gave no difference ([`float32_postprocess_effect.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/scripts/float32_postprocess_effect.py)). Parity passes with its limits. |
| D5 | Score activation | `sigmoid()` of the class scores and of the objectness ([L298-L300](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L298-L300)) is in the graph (`/Sigmoid`, `/Sigmoid_1`, row G10). | `post.object.decode` | not used (`scores` is already a probability) | `exact` | none |
| D6 | Score source and class source | Upstream: `max_scores, labels = torch.max(sigmoid(cls), 1)`, score `max_scores * sigmoid(obj)` ([L307-L313](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L307-L313)). Graph: the person score where the argmax is 0, else 0 (row G10). For a prior with the upstream label 0, the graph score is the upstream score. | `post.object.decode` | `scores_output: scores`; no `score_field`, no `class_field`, no `class_logits_output` | `exact` | none. A score 0 never passes `nms.score_threshold` 0.01. On a tie of class 0 with another class, the ONNX `ArgMax` gives class 0, and `torch.max` does not promise an index; the score value is the same (ADR-CD9M). |
| D7 | Thresholds from the upstream test config | `test_cfg=dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.65))` ([L70](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L70)). No `min_bbox_size`, `nms_pre` or `max_per_img`; `_bbox_post_process` has no size filter ([L351-L397](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L351-L397)). No final confidence step. Exporter value: `OBJECT` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/sidecar.py)). | `post.object.selection.nms`, `post.object.decode` | `nms.iou_threshold: 0.65`, `nms.score_threshold: 0.01`; no `min_box_size`; `min_score: 0.7` | `exact` | none. `min_score` is host policy; 0.7 is the host default, not an upstream value (OpenMMLab-Exporter ADR-EJF8 item 6). |
| D8 | Threshold comparison, its dtype, and the tie order | `valid_mask = flatten_objectness[img_id] * max_scores >= cfg.score_thr` ([L308-L309](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L308-L309)): `>=` in float32. mmcv sorts the scores before the NMS, with no fixed order of equal scores. | `post.object.decode` (Selection behaviour) | strict `>` (`score > 0.01`); tie order: the lower row first | `out of scope` | The upstream keeps a score equal to `score_thr`; the spec drops it. This changes only a candidate whose float32 score is exactly float32(0.01). The verdict is `out of scope` by the user ruling of 2026-11-06 (OpenMMLab-Exporter ADR-8QD0 item 3 on `main`, [permalink](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/96da6e69eedfe5978f133f29d8b6a76c7bf25392/decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)), with no proposal. The rebuild keeps the ruling (OpenMMLab-Exporter ADR-EJF8 item 7): the property and the spec text did not change. The user confirmed it for the rebuild on 2026-12-08. |
| D9 | Row limits | No `max_per_img` (row D7). `batched_nms` returns all survivors; 3549 and 8400 rows are below `split_thr` 10000 ([L299-L334](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/ops/nms.py#L299-L334)). | `post.object.selection.nms` | no `max_detections`, no `top_k`, no `nms.post_nms_top_k` | `exact` | none |
| D10 | Classes | Label 0 is `person` ([L17-L19](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/datasets/coco.py#L17-L19)); the head has `num_classes=80` ([L42](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L42)). The graph gives only the class-0 score (row G10). | `post.object.decode` | `object.classes: [person]`; no `keep_classes` | `exact` | none. One class and no class source (`V-post.object.decode-9`). Row X3 gives the labels 1 to 79. |
| D11 | Unprojection to the source image | `results.bboxes /= scale_factor.repeat((1, 2))` ([L386-L389](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L386-L389)), `w_scale = new_w / w`, `h_scale = new_h / h` ([L180-L183](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/processing.py#L180-L183)). With the offsets 0: `x_src = x * src_w / n_w`. | `post.unprojection`, `pre.resize.letterbox` (Inverse) | the `letterbox` inverse with `left = top = 0` | `near-miss` | Accepted near-miss against the upstream library mmdet (the parity reference): [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 1. The upstream divides a float32 box by float32(`n_w / src_w`) and gives float32. The host multiplies by `src_w / n_w` in float64 and gives float64. The images are those with a difference in a row above `min_score`. Measured effect: 3 to 9 of 17 images in each size have a difference; the largest is 0.000071 source px and 0.000045 model-input px; the scores are equal ([`float32_postprocess_effect.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/scripts/float32_postprocess_effect.py)). The difference grows with the image size; no large image was measured. Parity passes with its limits. |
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
| K13 | Keypoint clamp to the source image | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K14 | Crop score of a top-down model | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K15 | Binary class of a top-down model | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |
| K16 | Depth `z` of a `3d` model | No pose output. | `post.keypoint.schema` | `not used` | `exact` | none |

### License

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/sidecar.py)). | `common.license` | `license: {model, training_data: [2 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); URL `https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE`, read on 2026-11-06 by the license research of this exporter). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none. The rebuild did not read the page again (OpenMMLab-Exporter ADR-XG3E item 8). |
| LC3 | The datasets of the training run | One training set: `CocoDataset` with `ann_file='HumanArt/annotations/training_humanart_coco.json'` ([L121-L135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L121-L135)); `train_dataloader` uses only it ([L151-L156](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L151-L156)). Each other size inherits it, for example `m` ([L1](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py#L1)). The Human-Art README says that the file is the assembly of COCO and Human-Art (secondary; read on 2026-11-09). | `common.license` | `COCO 2017 (train2017, person annotations)` and `Human-Art`, `use: training` | `exact` | none. The rebuild checked the config on 2026-12-03 (OpenMMLab-Exporter ADR-EJF8 item 8). |
| LC4 | The datasets of each start checkpoint | No start checkpoint and no teacher: the configs have no `load_from`, no checkpoint `init_cfg` and no teacher; `default_runtime.py` sets `load_from = None` ([L23](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/configs/_base_/default_runtime.py#L23)); `CSPDarknet` starts from a Kaiming init ([L192-L198](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/backbones/csp_darknet.py#L192-L198)). | `common.license` | no `use: pretraining` entry | `exact` | none |
| LC5 | License of each dataset | COCO 2017: the COCO terms of use (`https://cocodataset.org/#termsofuse`, read on 2026-11-06): CC BY 4.0 for the annotations; the images follow the Flickr Terms of Use. Human-Art: the "Data license" document of the download form (read on 2026-11-06): CC BY-NC-SA 4.0 for the annotations. SPDX License List 3.29.0. | `common.license` | `CC-BY-4.0 AND LicenseRef-COCO-Images`; `CC-BY-NC-SA-4.0` | `exact` | none. The rebuild did not read the pages again (OpenMMLab-Exporter ADR-EJF8 item 8). The user accepted this for the rebuild on 2026-12-08. |
| LC6 | Each `unknown` value and its reason | No value is `unknown`. | `common.license` | no `unknown` | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/sidecar/writer.py) `build`: `batching.batch` from the published lineage records; `precision_artifacts` and `output_shapes` from the published files. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; `sizes.<size>.onnx.precision_artifacts` and `sizes.<size>.onnx.output_shapes` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0-alpha.2"` and a dumper that quotes it. | `format.versioning` | `schema_version: "2.0.0-alpha.2"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`; `published` refuses a `null` lineage value. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The sidecar has no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `load_sidecar` of skellytracker `54c3891f` (its typed model forbids an undeclared key) loads the sidecar. | `format.composition` | spec keys only | `exact` | none |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check` of skellyspecs. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source: {name: openmmlab-exporter, version: 1.2.0-alpha.1}`; `sha256` on each `filename` | `exact` | none |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/object_detectors/yolox-person"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/object_detectors/yolox-person/yolox-person.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | The export chain writes the files to `FOLDER` ([`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/export/chain.py)). | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Image decode | `LoadImageFromFile` with the `cv2` decoder ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)). | none | `not used` | `out of scope` | A step before the runtime contract. Parity gives both sides the same decoded pixels (the upstream pipeline with `mmdet.LoadImageFromNDArray`). |
| X2 | `LoadAnnotations`, the meta keys of `PackDetInputs` and the evaluator | Config [L144-L148](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L144-L148). | none | `not used` | `out of scope` | Steps of the evaluation. They change no input pixel and no detection. |
| X3 | Upstream detections with a label from 1 to 79 | The head has 80 classes ([L42](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py#L42)); the upstream gives each row its argmax label ([L307-L314](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L307-L314)). The training data has person boxes only (row LC3). | none | `not used` | `out of scope` | A step after the runtime contract: a consumer of a person detector keeps the label 0. The graph keeps it (row G10). The upstream NMS is per class, so the person rows do not change. Parity: 0 of the upstream final rows of `m` on 16 images have another label (209 rows). |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/object_detectors/yolox-person/yolox-person.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/openmmlab_exporter/families/yolox_person/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3 yolox-person` |
| Differences from the spec reference example of the same family | The spec example has the sizes `m` and `source.version: 1.1.1-alpha.1`. This sidecar has the sizes `nano`, `tiny`, `s`, `m`, `l`, `x` and `source.version: 1.2.0-alpha.1`. The common sizes have the same values. These blocks have the same values: `schema_version`, `model_id`, `display_name`, `role`, `license`, `input`, `batching`, `outputs`, `object`. |
| Rows that are `unverified` | none |

**Draft.** none (the writer code writes the sidecar).

## Validation checklist

`load_sidecar` of `skellytracker/core/model_spec/loader.py`, at skellytracker
`54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`, loads the sidecar with
`schema_version: "2.0.0-alpha.2"` (2026-12-25). "Package" below means this load.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.versioning-2`, `V-format.composition-1` to `V-format.composition-6`, `V-common.identity-1`, `V-common.identity-7`, `V-common.identity-8` | pass (`V-format.versioning-2`: `n/a until a final release loads the target`) | package; `sidecar_refs.py --check` of skellyspecs `1afdfa1e` |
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
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `8e5ad17` | pass |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("yolox-person@openmmlab-exporter", user_root="exports")` in the parity run | pass |

## Parity proof

The ONNX host is the skellytracker package (commit `54c3891f`). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The final run is OpenMMLab-Exporter ADR-GSM8. The earlier results, with the same values, are OpenMMLab-Exporter ADR-7R5N, OpenMMLab-Exporter ADR-BF7B, OpenMMLab-Exporter ADR-XWZ1 and ADR-XP23. The run covers each size and each precision,
and `parity/` holds one array file for each.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Preprocessed input: max abs difference 0 for each image (pass gate; Parity step 4). Final boxes and scores: the check of step 3 of "The gate on the reference files", with `final_limit` = the export error in the final quantity (the upstream decode of the ONNX outputs on the upstream tensors against the upstream finals; box in model-input pixels, scaled to source pixels for each image) (pass gate). `raw_limit`: boxes 0.05 and scores 0.0001 (fp32), 1.0 and 0.002 (fp16) (parity.md defaults). A draft run used `final_limit` = the raw export error and failed fp16 on one image by an NMS winner change; ADR-537T records the replaced gate. |
| Test images, and the branch that each image runs | The 13 images of the standard parity set (`stop_gap: true`): upscale (612 and 320 px), portrait and landscape, odd pad gaps (427, 181), two images with no person, many persons. 4 made images (`cv2.resize`, `INTER_AREA`; `pixels_sha256` in `parity.yaml`): downscale with a fraction below 0.5 (`1001x751`, 480.1598), above 0.5 (`1001x669`, 427.7323), upscale with a fraction of exactly 0.5 (`256x101`, 252.5). At 416, no one of these reaches the fraction 0.5, so the set has one more: `256x100` (162.5). |
| Branches that no real image reaches | A score exactly equal to `nms.score_threshold`, an NMS tie and a NaN: the package tests of skellytracker `54c3891f`. |
| Upstream reference | mmdet 3.3.0, the config of each size (row Header), the test pipeline (with `mmdet.LoadImageFromNDArray`) and `model.predict` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/parity_upstream.py) `infer` |
| Chain reference | none: the upstream library gets the image and gives the output of this model |
| Chain run | not applicable |
| Negative controls of the chain run | not applicable |
| Export error | Raw outputs on the candidate rows: `nano` 0.000458 px and 1.29e-05 (fp32), 0.499 px and 0.00621 (fp16); `tiny` 0.000259 px and 9.15e-06 (fp32), 0.376 px and 0.012 (fp16); `s` 0.000732 px and 7e-06 (fp32), 0.78 px and 0.00986 (fp16); `m` 0.000671 px and 9.3e-06 (fp32), 0.623 px and 0.015 (fp16); `l` 0.000885 px and 2.28e-05 (fp32), 0.765 px and 0.00528 (fp16); `x` 0.000488 px and 7.75e-06 (fp32), 0.749 px and 0.00516 (fp16). Final quantity, box in model-input px: `nano` 0.000338 px and 2.98e-07 (fp32), 0.262 px and 0.000257 (fp16); `tiny` 0.000107 px and 5.36e-07 (fp32), 0.263 px and 0.000236 (fp16); `s` 0.000488 px and 4.17e-07 (fp32), 2.4 px and 0.000419 (fp16); `m` 0.000519 px and 4.77e-07 (fp32), 2.76 px and 0.000257 (fp16); `l` 0.000549 px and 2.98e-07 (fp32), 0.697 px and 0.000172 (fp16); `x` 0.000488 px and 4.77e-07 (fp32), 0.441 px and 0.000473 (fp16). |
| Preprocessed input | 0.0 for each of 17 images, each size, fp32 and fp16 |
| Row count for each image | equal on each image and in each size. Rows with a score above `min_score` 0.7: `nano` 24, `tiny` 33, `s` 41, `m` 51, `l` 46, `x` 47 |
| Boxes, scores and classes in source-image coordinates | Largest box difference divided by the tolerance of its image, over the sizes: 1 (fp32), 1 (fp16). Largest score difference: 5.36e-07 (fp32), 0.000473 (fp16). Unpaired rows: 0. Each class is `person`. |
| Keypoints and keypoint scores | not used (no keypoint role) |
| Final outputs of another role | not used |
| Result | `pass` (each size, fp32 and fp16). The fp32 box check passes with no margin: the largest box difference equals the export error of the same quantity. For `m`, the ratio is 1.0 because, on the worst image, the package decode and the upstream decode of the same ONNX outputs give bit-identical boxes: the package adds no error to the export error. |
| Script path in the exporter repo | [`decisions/scripts/parity_format_2.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/parity_format_2.py), which runs [`parity_yolox_sizes.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/parity_yolox_sizes.py) with [`parity_reference.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/parity_reference.py) for each size |
| Exporter commit of the script | `8e5ad17a0fb7d08522ccf041682b7b01d2dd06f3` (the scripts refuse to run when they differ from `HEAD`) |
| Command | `PYTHONPATH=. uv run python decisions/scripts/parity_format_2.py yolox-person exports ../_datasets/coco_data/coco_val2017/coco <work> handover` (one run, 2026-12-25, ONNX Runtime 1.30.0, CPU EP, seed 0) |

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
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project <skellytracker> --no-sync python -B <skellytracker>/skellytracker/tests/repo_tools/intake_gate.py batch --fields <fields file> --out handover/model-yolox-person@openmmlab-exporter/batch`; a clean clone of skellytracker at `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`; onnx 1.22.0, onnxruntime 1.30.0; 36 tuples |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 (each of the 48 files; the lineage records) |
| Newest opset that the export tool and the pinned ONNX Runtime both support | 18 (`torch.onnx.export` of torch 2.0.0 supports opset 18 at most; ONNX Runtime 1.30.0 supports it) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp16 file, GPU EP and batch form | 0 on `cuda` and 0 on `trt-rtx`, for b1, b2, b3 and b6 (OpenMMLab-Exporter ADR-1MZ7, ADR-XP23); `coreml`: `to run`. It runs only on macOS, and no Mac was available. |
| How you got the counts | [`final_files_check.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/54940cc8991d3e7b7f43f84accdd1a511e4a8870/decisions/scripts/final_files_check.py), ONNX Runtime 1.30.0 (OpenMMLab-Exporter ADR-1MZ7, ADR-XP23). The run of ADR-XWZ1 counts 0 again for each b3 file. The run of ADR-BF7B counts 0 again for each b3 file. |
| fp16 against fp32 for each fp16 file and deciding EP | 318 images (the 17 parity images and COCO val2017 images), b3. The kind of score is the row score. Each cell gives the count of the pairs, the mean of `\|fp16 - fp32\|` (limit 0.05), and the detections that fail of all detections (limit 10 %), with the count of the one-side detections. The model has no keypoint. `nano` `cuda`: 482 pairs, 0.00033, 1 of 483 (0.21%) with 1 one-side; `nano` `trt-rtx`: 482 pairs, 0.0005, 0 of 482 (0.00%) with 0 one-side; `tiny` `cuda`: 665 pairs, 0.00025, 1 of 666 (0.15%) with 1 one-side; `tiny` `trt-rtx`: 665 pairs, 0.00034, 2 of 667 (0.30%) with 2 one-side; `s` `cuda`: 925 pairs, 0.00022, 2 of 926 (0.22%) with 1 one-side; `s` `trt-rtx`: 925 pairs, 0.0003, 0 of 925 (0.00%) with 0 one-side; `m` `cuda`: 1042 pairs, 0.00024, 0 of 1042 (0.00%) with 0 one-side; `m` `trt-rtx`: 1041 pairs, 0.00035, 2 of 1043 (0.19%) with 2 one-side; `l` `cuda`: 1010 pairs, 0.00022, 0 of 1010 (0.00%) with 0 one-side; `l` `trt-rtx`: 1010 pairs, 0.00031, 0 of 1010 (0.00%) with 0 one-side; `x` `cuda`: 1039 pairs, 0.00023, 0 of 1039 (0.00%) with 0 one-side; `x` `trt-rtx`: 1039 pairs, 0.00032, 1 of 1040 (0.10%) with 1 one-side. Lost inputs (limit 0): 0 of 318 for each file on `cuda` and on `trt-rtx`; each fp16 output value is finite ([`fp16_lost_inputs.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/11dc1ab512400ae190c440ab955e18839119d20f/decisions/scripts/fp16_lost_inputs.py), OpenMMLab-Exporter ADR-7R5N). Result: each file passes on `cuda` and on `trt-rtx`. `coreml`: `to run`. It runs only on macOS, and no Mac was available. Script: [`fp16_gpu_limits.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/9e48a68fd1b6a3a451c195b837813f74e7c5d879/decisions/scripts/fp16_gpu_limits.py) (OpenMMLab-Exporter ADR-BF7B). Record on `directml`, which is not a deciding EP (NVIDIA GeForce RTX 3070, driver 610.88, ONNX Runtime 1.30.0, DirectML 1.15.4); it is valid for that GPU only; the mean, then the detections that fail: `nano` 0.00074, 1 of 482 (0.21%); `tiny` 0.00044, 1 of 666 (0.15%); `s` 0.00042, 4 of 928 (0.43%); `m` 0.00044, 2 of 1043 (0.19%); `l` 0.00041, 0 of 1010 (0.00%); `x` 0.00042, 1 of 1041 (0.10%). Each size is in the limits. The lost inputs were not counted there (OpenMMLab-Exporter ADR-G0WY). |
| Overflow test of each fp16 file | `nano` 797.6 (`/Mul_2_output_0`); `tiny` 615.5 (`/Add_2_output_0`); `s` 834.4 (`/Add_1_output_0`); `m` 864.6 (`/Add_1_output_0`); `l` 855.1 (`/Add_1_output_0`); `x` 859.7 (`/Add_2_output_0`). The limit is 32752: each file passes. Each float16 tensor has a twin. The inputs are the 17 parity images. The same script, `overflow` (OpenMMLab-Exporter ADR-A51A). |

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
| Missing evidence and runs | No `unverified` row. `to run`: each check on the deciding EP `coreml` (the comparison of fp16 with fp32, the lost inputs and the nodes on the CPU EP). It runs only on macOS, and no Mac was available. |
| Accepted near-misses | D11: upstream library mmdet; [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 1; 3 to 9 of 17 images in each size, at most 0.000071 source px. D4a: upstream library mmdet; [OpenMMLab-Exporter ADR-BHM2](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/daa04416b56f98653a404883d2117200bf157161/decisions/entries/BHM2-the-user-accepts-two-calculation-differences.md) item 2; 0 of 17 images in each size; one row more or fewer on a constructed input. |
| `out of scope` rows to tell the user | D8 (the `>=` score comparison; kept user ruling of 2026-11-06), X1, X2, X3 |
| Spec defects that you found and did not propose | none |
| Notes and questions to the maintainer | (1) The sidecar has six sizes: the five new sizes and `m`. The files of `m` do not change. (2) `source.version` is `1.2.0-alpha.1`, so the package sidecar and each pinned `sidecar_sha256` of `yolox-person` change at landing. (3) The fp16 files compute the box decode in float16. The row `fp16 against fp32` gives the differences. (4) The final box check passes with no margin, in fp32 and fp16 (largest difference / tolerance = 1): the tolerance is the measured export error of the same quantity. Thus another CPU or another ONNX Runtime build can fail this check with no change of the model, mainly for fp16. |
