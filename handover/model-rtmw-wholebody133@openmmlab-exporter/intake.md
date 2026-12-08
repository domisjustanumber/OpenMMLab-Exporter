# Model intake: rtmw-wholebody133

This intake follows the template `model-sidecars/templates/model-intake.md` of skellyspecs
`c0d858ec5e2503ec6a54488ee78d53131a47e496`. The instruction text of the template is not copied.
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
mmengine. Each of the three configs in the image (`.mim/configs`) has the SHA-256 of the upstream file
(checked on 2026-12-08): `rtmw-m_8xb1024-270e_cocktail14-256x192.py` `76080867…`,
`rtmw-l_8xb1024-270e_cocktail14-256x192.py` `a663d6f9…` and `rtmw-l_8xb320-270e_cocktail14-384x288.py`
`a0021a3d…`. Thus each permalink shows the code that ran.

**The three configs.** A row that cites the `m` config cites a value that is the same in each size, unless
the row says otherwise. The `l-256` config has the same text at the same lines, except
`weight_decay`, `deepen_factor`, `widen_factor`, the channel counts and the start checkpoint. The
`l-384` config is the `l-256` config with `input_size = (288, 384)`, `sigma=(6., 6.93)`,
`decode_visibility=True`, another batch size and one comment line, so its lines are 1 or 2 lines later
(a `diff` of the upstream files, 2026-12-08).

Each exporter citation is a permalink at the exporter commit
`7a58b54b7fd9ba529831f19b100ec2105eac3441` of `main` of OpenMMLab-Exporter. Later commits add only the decision text and the
hand-over payload. Each `ADR-<ID>` of OpenMMLab-Exporter is the file `decisions/entries/<ID>-*.md`
at that commit or later on `main`.

**This version.** Version 8 (size `m`) is the landed version. This version adds the sizes `l-256`
and `l-384`, the two RTMW defaults of the old freemocap (`rtmw-x-l_256x192` and `rtmw-x-l_384x288`),
on the request of the skellytracker session of 2026-12-08 (OpenMMLab-Exporter ADR-W1Z7). Both are
the distilled RTMW-l checkpoints (x teacher, l student). The `m` files are byte-equal to version 8,
and the `m` score map is the same. `source.version` is `1.1.0`, because the package ships version 8
with `1.0.0` (OpenMMLab-Exporter ADR-6RNS item 1). The skeleton and the overlay do not change.

## Inputs before you start

| Input | Path, URL or command | Status (`found` or `missing`) |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6 | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133-{m,l-256,l-384}_b{1,2,3,6}_{fp32,fp16}.onnx` (24 files). One run of the export chain made all of them (OpenMMLab-Exporter ADR-1MZ7, `lineage.json` of the folder). No `dynamic` export: the published form is b3. | `found` |
| Input B of the batch-conversion check | `batch/inputs/{m,l-256,l-384}.npy` of this bundle: shape `[6, 3, 256, 192]` (`m`, `l-256`) and `[6, 3, 384, 288]` (`l-384`), float32. The first person of the first 6 images with a person of the standard parity set, made by `preprocess_image` of the skellytracker package on the sidecar (https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/sidecar/inputs.py `input_b`; OpenMMLab-Exporter ADR-6RNS item 3). | `found` |
| The upstream inference config (the test pipeline, not the training pipeline) | mmpose `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py`: codec [L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53), model [L56-L117](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L56-L117), `val_pipeline` [L157-L162](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L157-L162). The `l` configs: [`l-256`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py) and [`l-384`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py) (codec [L48-L56](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L48-L56), `val_pipeline` [L159-L164](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L159-L164)). | `found` |
| The upstream preprocessing code | `LoadImage` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)), `GetBBoxCenterScale` ([L52](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L52), [L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/common_transforms.py#L77)), `bbox_xyxy2cs` ([L44-L73](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L44-L73)), `get_warp_matrix` ([L372-L434](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/structures/bbox/transforms.py#L372-L434)), `TopdownAffine` ([L56-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L56-L118)), `PackPoseInputs` ([L167](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/formatting.py#L167)) and mmengine `ImgDataPreprocessor` ([L205-L279](https://github.com/open-mmlab/mmengine/blob/02f80e8bdd38f6713e04a872304861b02157905a/mmengine/model/base_model/data_preprocessor.py#L205-L279)). | `found` |
| The upstream postprocessing code | `RTMWHead.predict` ([L197-L244](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L197-L244)), `SimCCLabel.decode` ([L170-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L170-L198)), `get_simcc_maximum` ([L41-L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L99)), `TopdownPoseEstimator.add_pred_to_datasample` ([L122-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L122-L159)). | `found` |
| One reference output of the upstream library on a known image | `parity/<size>.<precision>.npz` of this bundle for each size: the upstream final keypoints and scores of 53 persons, from [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/parity_upstream.py) in the export image (the mmpose top-down pipeline and `model.predict` with `flip_test=False`, CPU). | `found` |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | The mmpose `LICENSE` ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE)). The training config: `train_datasets` and `train_dataloader` ([L559-L574](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L559-L574)). The start checkpoint: the backbone `init_cfg` ([L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L72-L77); `l-256` [L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py#L72-L77), `l-384` [L74-L79](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L74-L79)). The license pages of the datasets: row LC5. | `found` |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `rtmw-wholebody133` |
| Sizes | `m` (input 256 x 192), `l-256` (input 256 x 192), `l-384` (input 384 x 288) |
| Exporter repo | OpenMMLab-Exporter (`https://github.com/domisjustanumber/OpenMMLab-Exporter`), branch `main` |
| Exporter commit (`git rev-parse HEAD` in the exporter repo, or `none (no git repo)`) | `7a58b54b7fd9ba529831f19b100ec2105eac3441` (the code, the sidecar values, the score-map fit and the parity scripts). A later commit of `main` adds the parity results (OpenMMLab-Exporter ADR-BRB1) and the hand-over payload; the manifest field `source_commit` names it. |
| Upstream library and version | mmpose 1.3.2, with mmcv 2.1.0 and mmengine 0.10.3, in the export image `df-626f75c0e9cd` (torch 2.0.0, OpenCV 4.5.4, Python 3.8) |
| Upstream config (file path, and upstream commit or release) | mmpose `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py` at `5408bc76f5b848cf925a0d1857899011d8c5b497` (`v1.3.2`). Checkpoint `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256 `6c481e4f…`. `l-256`: `rtmw-l_8xb1024-270e_cocktail14-256x192.py`, checkpoint `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256 `ae6459e5…`. `l-384`: `rtmw-l_8xb320-270e_cocktail14-384x288.py`, checkpoint `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth`, SHA-256 `afa589fa…` (OpenMMLab-Exporter ADR-W1Z7 items 8 to 10). |
| skellyspecs folder that you read (normally `../freemocap/skellyspecs`) | `../freemocap/skellyspecs` |
| skellyspecs commit of the spec text that you read | `c0d858ec5e2503ec6a54488ee78d53131a47e496` (`git status --porcelain` lists no file that this intake read) |
| skellytracker commit of the package that you ran | skellytracker `05c2e157f021f1d7f0367e2c9187ee2305d8cea7`. The package in the exporter environment equals the files of this commit, except 11 files of uncommitted work in the checkout (`core/eps/*`, `certification.py`, docs and tests). The fit ran one commit earlier, at `c52d91c8` with 2 uncommitted pipeline files (OpenMMLab-Exporter ADR-462N); the commit between changes only the skellyspecs pin and text. The detector, preprocessing and decode code is the same in each run. The batch check ran in the checkout at the same commit (section Batch conversion check). |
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
| `rtmw-wholebody133-l-256_b1_fp32.onnx` | `l-256` | 1 (verification batch) | fp32 | verification-only | `9ec90839d99e5640d4e9c38430bca71b1b962feb3d5992187d193201d997bbdd` |
| `rtmw-wholebody133-l-256_b2_fp32.onnx` | `l-256` | 2 (verification batch) | fp32 | verification-only | `749bb60d5be6449f33e24cfd82630314088e0e707e7548ef50d731dbf7c1197b` |
| `rtmw-wholebody133-l-256_b3_fp32.onnx` | `l-256` | 3 | fp32 | published | `0b3a9d293297ac1fb59ed80e7945de5db859567dafb52de7a2f18f90b360b65c` |
| `rtmw-wholebody133-l-256_b6_fp32.onnx` | `l-256` | 6 (verification batch) | fp32 | verification-only | `0d7631e80da8cded4827c4308ed8fa826094f22dc217f6353a78c828f129359f` |
| `rtmw-wholebody133-l-256_b1_fp16.onnx` | `l-256` | 1 (verification batch) | fp16 | verification-only | `70b376599a09c7a1e760ed2f8109442af143915819e95390c850b5166f209fb3` |
| `rtmw-wholebody133-l-256_b2_fp16.onnx` | `l-256` | 2 (verification batch) | fp16 | verification-only | `6155f6fda33727c54234af487439d07ea4a90df1c1ee0ad3c64b0573e6949ff0` |
| `rtmw-wholebody133-l-256_b3_fp16.onnx` | `l-256` | 3 | fp16 | published | `36d7136330222bbf0ca3704c070325d2b2dfccd766c25ea4968587bf7a914fbc` |
| `rtmw-wholebody133-l-256_b6_fp16.onnx` | `l-256` | 6 (verification batch) | fp16 | verification-only | `3d190bdcbb2f101668bd4b2c31ed6a28be78bfd54d20b9bf89e259ea19abd76e` |
| `rtmw-wholebody133-l-384_b1_fp32.onnx` | `l-384` | 1 (verification batch) | fp32 | verification-only | `7953827c44373fc4f5483701af695be2cb1f6d16d59b213fa1dd637131af4bc3` |
| `rtmw-wholebody133-l-384_b2_fp32.onnx` | `l-384` | 2 (verification batch) | fp32 | verification-only | `32e2f5ba7fed652d34fe5d29877080247cf7ef964da6c436d1bbb374b21e6750` |
| `rtmw-wholebody133-l-384_b3_fp32.onnx` | `l-384` | 3 | fp32 | published | `272373f417e159eb0982a42b989fd8c931cbe69aea5f8a66c8997e955391d6f5` |
| `rtmw-wholebody133-l-384_b6_fp32.onnx` | `l-384` | 6 (verification batch) | fp32 | verification-only | `e26d5302a1abf0483f71ee943ec58cd5572cfd0b3c1b33a6823ff3eb23e94957` |
| `rtmw-wholebody133-l-384_b1_fp16.onnx` | `l-384` | 1 (verification batch) | fp16 | verification-only | `85c435b8517937579d3e68a43384db9982acdf22ed1973104a0908734dedd111` |
| `rtmw-wholebody133-l-384_b2_fp16.onnx` | `l-384` | 2 (verification batch) | fp16 | verification-only | `1fce0ceedb5f545c442565ba5f96132227df61ef082ce4f6d8a839861623e4d0` |
| `rtmw-wholebody133-l-384_b3_fp16.onnx` | `l-384` | 3 | fp16 | published | `26e0b54cc8e85da790f3839a3318b1c3f05f55f3aa04039df629301b5ed575cc` |
| `rtmw-wholebody133-l-384_b6_fp16.onnx` | `l-384` | 6 (verification batch) | fp16 | verification-only | `be208a2ea10da6ba3481a9b878fd75d501ef73054163d11f5a1468aa0eca7c4c` |

## Property table

**Graph read.** The graph rows read the six b3 files with `onnx` 1.22.0 (the onnx of skellytracker
`05c2e157`) on 2026-12-08: the input, the outputs, the consumers of the input, the producers of the
outputs and the op counts. The batch-conversion check read the b1, b2 and b6 files.

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | Graph read: the one input of each file is `input`. | `common.input` | `input.name: input` | `exact` | none |
| G2 | Input dtype | Graph read: `input` is `FLOAT` in both files. In the fp16 file, the consumer of `input` is the `Cast` node `input_cast_to_/backbone/stem/stem.0/conv/Conv` (`keep_io_types`). | `common.input` | `input.dtype: {fp32: float32, fp16: float32}` | `exact` | none |
| G3 | Input layout | Graph read: `input` is `[3, 3, 256, 192]` (`m`, `l-256`) and `[3, 3, 384, 288]` (`l-384`), NCHW. No conversion: the `torch.onnx.export` of the mmpose model gives NCHW. | `common.input` | `not used` | `exact` | none |
| G4 | Input dims for each size | Graph read: `[B, 3, 256, 192]` (`m`, `l-256`) and `[B, 3, 384, 288]` (`l-384`), each dim a static `dim_value`. | `common.sizes_and_artifacts`, `common.input` | `sizes.m.input.shape` and `sizes.l-256.input.shape: [-1, 3, 256, 192]`; `sizes.l-384.input.shape: [-1, 3, 384, 288]` | `exact` | none |
| G5 | Output 0: name, dtype and shape | Graph read: `simcc_x`, `FLOAT`, `[B, 133, 384]` (`m`, `l-256`) and `[B, 133, 576]` (`l-384`); 384 = 192 x `simcc_split_ratio` 2.0 and 576 = 288 x 2.0 ([L51](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L51)). The producer is `/head/cls_x/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[0]: {name: simcc_x, dtype: {fp32: float32, fp16: float32}, semantic: simcc_x}`; `output_shapes[0]: [3, 133, 384]` (`m`, `l-256`) and `[3, 133, 576]` (`l-384`) | `exact` | none |
| G5b | Output 1: name, dtype and shape (added row) | Graph read: `simcc_y`, `FLOAT`, `[B, 133, 512]` (`m`, `l-256`) and `[B, 133, 768]` (`l-384`); 512 = 256 x 2.0 and 768 = 384 x 2.0. The producer is `/head/cls_y/MatMul` (fp32) or its output `Cast` (fp16). | `common.outputs` | `outputs[1]: {name: simcc_y, dtype: {fp32: float32, fp16: float32}, semantic: simcc_y}`; `output_shapes[1]: [3, 133, 512]` (`m`, `l-256`) and `[3, 133, 768]` (`l-384`) | `exact` | none |
| G6 | Batch of each file | Graph read: dim 0 of the input and of both outputs is the static batch of the file name (OpenMMLab-Exporter ADR-1MZ7). | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; the sidecar lists only the b3 files | `exact` | none |
| G6a | Batch axis | Graph read: dim 0 of `input`, `simcc_x` and `simcc_y`. `batch/report.json` V3 changed only dim 0, and V5 passed on each tuple. | `common.batching` | `not used` | `exact` | none |
| G6b | Batch conversion | `batch/report.json`: `batch_conversion: converts`, 6 tuples, V3 and V5 `pass` on each tuple. | `common.batch_conversion` | `batching.batch_conversion: {profile_id: static-batch-v1}` | `exact` | none |
| G7 | I/O dtype for each precision | Graph read: `input`, `simcc_x` and `simcc_y` are `FLOAT` in both files. | `common.input`, `common.outputs` | `float32` for `fp32` and for `fp16` | `exact` | none |
| G8 | Normalization inside the graph | Graph read: the input goes to the stem `Conv` (fp32) or to a `Cast` and then the stem `Conv` (fp16). The graph has 0 `Sub` nodes; no `Div` or `Mul` reads the input. The upstream normalizes in the data preprocessor, outside the model ([L58-L62](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L58-L62)); the export wraps `head(extract_feat(x))` (OpenMMLab-Exporter ADR-W1Z7 item 12). | `pre.normalize` | `input.normalization: imagenet` (the host normalizes; row T10) | `exact` | none |
| G9 | NMS or TopK inside the graph | Graph read: 0 `NonMaxSuppression` and 0 `TopK` nodes. | `post.object.decode` | `not used` (no object role) | `exact` | none |
| G9a | Parameters of the NMS inside the graph | No NMS. | `post.object.selection.none` | `not used` | `exact` | none |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | Exporter value: `MODEL_ID = "rtmw-wholebody133"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/__init__.py)). `{family}-{group}` with the group `wholebody133` (133 keypoints, [L4](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L4)). | `common.identity` | `model_id: rtmw-wholebody133` | `exact` | none |
| F2 | `role` | `type='TopdownPoseEstimator'` ([L57](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L57)). Exporter value: `ROLE` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.identity` | `role: [keypoint_detector]` | `exact` | none |
| F3 | Sizes, and what differs between them | `l-256` and `l-384`: the upstream configs `rtmw-l_…` with the distilled checkpoints `rtmw-dw-x-l_…`, input 256x192 and 384x288 (`input_size`, [L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py#L5), [L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L5)); the key is the student size and the input height, as in the earlier versions. `m`: the upstream size name is `m` (`rtmw-m_…`); mmpose 1.3.2 has one `m` checkpoint, with the input 256x192 (`input_size = (192, 256)`, [L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L5)). The `m` config differs from the `l` config only in `deepen_factor`, `widen_factor`, the channel counts, the start checkpoint and the weight decay ([L67-L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L67-L68), [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L76), [L80](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L80), [L92](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L92), [L20](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L20)). | `common.sizes_and_artifacts` | `m`, `l-256`, `l-384` | `exact` | none. The three sizes are the three RTMW choices of the old freemocap (OpenMMLab-Exporter ADR-W1Z7 item 2). The keys `l-256` and `l-384` are the keys of the earlier versions. |
| F4 | One contract for all sizes | The three configs have the same pipeline, normalization, codec type, split ratio and keypoint meta (section Notation, "The three configs"). Graph read: the same input name and dtype and the same output names and dtypes in each size. `decode_visibility` of `l-384` changes no final output (row X4). | `common.sizes_and_artifacts` (family invariant) | one top-level `input`, `outputs` and `keypoint` | `exact` | none |
| F5 | ONNX file names | Exporter code: [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/export/chain.py) `file_name`. | `format.file_layout` | `rtmw-wholebody133-{m,l-256,l-384}_b3_{fp32,fp16}.onnx` | `exact` | none |
| F6 | `display_name` (required) | Exporter value: `DISPLAY_NAME = "RTMW WholeBody"` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.identity` | `display_name: RTMW WholeBody` | `exact` | none |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image | `LoadImage` ([L158](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L158)) is a `LoadImageFromFile` ([L11](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/loading.py#L11)): `color_type='color'`, `imdecode_backend='cv2'` ([L54-L56](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L54-L56)), `mmcv.imfrombytes` ([L101-L102](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/transforms/loading.py#L101-L102)), default `channel_order='bgr'` ([L232-L276](https://github.com/open-mmlab/mmcv/blob/57c4e25e06e2d4f8a9357c84bcd24089a284dc88/mmcv/image/io.py#L232-L276)). BGR, uint8. | `common.input` | `not used` | `exact` | none |
| T2 | Resize method | `GetBBoxCenterScale` and `TopdownAffine(input_size=codec['input_size'])` ([L159-L160](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L159-L160)). `TopdownAffine` warps the box with `cv2.warpAffine` ([L104-L118](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L104-L118)). | `common.input`, `pre.resize.affine_crop` | `input.resize.method: affine_crop` | `exact` | none |
| T3 | Target size `[height, width]` | `input_size = (192, 256)` (w, h) ([L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L5)); `w, h = self.input_size` ([L85](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/datasets/transforms/topdown_transforms.py#L85)). | `common.input`, `common.sizes_and_artifacts` | `sizes.m.input.resize.target_size` and `sizes.l-256.input.resize.target_size: [256, 192]`; `sizes.l-384.input.resize.target_size: [384, 288]` (`input_size = (288, 384)`, [L5](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L5)) | `exact` | none |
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
| K2 | `point_names` in native output order | The meta `configs/_base_/datasets/coco_wholebody.py`: `keypoint_info` ids 0 to 132 ([L13-L890](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L13-L890)); `out_channels=num_keypoints` ([L93](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L93)). `POINT_NAMES` of the writer equal the 133 names of the metainfo in order (a read of the config in the export image, 2026-12-03; OpenMMLab-Exporter ADR-6RNS evidence). | `post.keypoint.schema` | the 133 names, `nose` … `right_pinky_finger4` | `exact` | none. The names equal the points of `COCO_WholeBody.yaml` of the package, in order. |
| K3 | Skeletons | `skeleton_info` of `coco_wholebody.py`: 65 links ([L891-L1135](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L891-L1135)). `LINKS` of the writer equal them in order. No link of `skeleton_info` has a face point. The 65 face edges are an exporter choice: the iBUG 300-W 68-point outlines of dlib v19.24 ([`render_face_detections.h:38-76`](https://github.com/davisking/dlib/blob/6097093ab329fcd19aed03a8fe67949f6971a65d/dlib/image_processing/render_face_detections.h#L38-L76), secondary) on `face-0` to `face-67`: jaw 16, brows 4 + 4, nose bridge 3, lower nose 6 (closed at 30-35), eyes 6 + 6 (closed), outer lips 12 (closed), inner lips 8 (closed) (`FACE_OUTLINES` of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py); OpenMMLab-Exporter ADR-6RNS item 5). | `post.keypoint.schema` | one skeleton `{name: wholebody, edges: [130 name pairs]}`: the 65 links in their order, then the 65 face edges | `exact` | none. The skeleton name `wholebody` and the 65 face edges are exporter choices; they equal the landed example (version 6). Each end is a name of `point_names` (`V-post.keypoint.schema-5`). |
| K4 | Output geometry, decode method and its parameters | Codec `SimCCLabel`, `simcc_split_ratio=2.0`, `normalize=False`, `use_dark=False` ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53)). `decode` calls `get_simcc_maximum` ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)), then `keypoints /= self.simcc_split_ratio` ([L191](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L191)). | `post.keypoint.schema`, `post.keypoint.decode.simcc` | `geometry: 2d`, `decode: {method: simcc}` | `exact` | none. The spec scale `input_width / X_bins` is 192 / 384 = 0.5 px, which is `1 / simcc_split_ratio`. |
| K5 | Keypoint axis and keypoint count | `out_channels=num_keypoints` ([L93](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L93)), `num_keypoints = 133` ([L4](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L4)); graph read: axis 1 is 133. | `post.keypoint.schema` | `keypoint_axis` and `keypoint_count` omitted: the defaults are `1` and `len(point_names)` = 133 | `exact` | none. The landed example writes the two values. |
| K6 | Bottom-up row alignment | A top-down model (row K1). | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K7 | Packed keypoints | No detection output. | `post.keypoint.bottom_up` | `not used` | `exact` | none |
| K8 | Keypoint score: its source, and its activation | `get_simcc_maximum(..., apply_softmax=False)` ([L41-L44](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L41-L44)), called with no softmax ([L174](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L174)): `np.argmax` of each axis ([L90-L91](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L90-L91)), the smaller raw peak ([L96](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L96)), location `-1` for a score `<= 0` ([L99](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/utils/post_processing.py#L99)). Graph read: the outputs come straight from a `MatMul`. | `post.keypoint.decode.simcc` | `decode: {method: simcc}`; the score rule of Behaviour | `exact` | none |
| K10 | Overlay (optional) | A value that the exporter chooses (`keypoint_block` of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py); OpenMMLab-Exporter ADR-6RNS item 5): skeleton `wholebody`, `keypoint_color` `[0, 183, 235]`, parts `body` (the first 25 links, `[0, 200, 83]`), `face` (the 65 face edges, `[255, 255, 255]`, the color of the face points in the mmpose metainfo, [L170-L176](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L170-L176)), `left_hand` (links 26 to 45, `[0, 130, 200]`) and `right_hand` (links 46 to 65, `[255, 82, 82]`), each with explicit `edges`. | `post.keypoint.overlay` | the block of the writer | `exact` | none. The block equals the overlay of the landed example (version 6). |
| K11 | Landmark schema | `dataset_name='coco_wholebody'` ([L2](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L2)). The registry has `COCO_WholeBody.yaml`, whose point names equal row K2. | `post.keypoint.schema`, `post.keypoint.landmark_schema` | `landmark_schema: COCO_WholeBody` | `exact` | none |
| K12 | Score map | The fit procedure `score-map-fit-v1` on COCO-WholeBody v1.0 val (6352 persons, GT boxes, no flip test; the weights did not train on val), on the b3 files (the method of OpenMMLab-Exporter ADR-SW09; the runs are ADR-CVN8 for `m` and ADR-462N for `l-256` and `l-384`). Check-split ECE of the final map, fp32 and fp16: `m` 0.0062 and 0.0061; `l-256` 0.0071 and 0.0069; `l-384` 0.0216 and 0.0216. fp16 check: `pass` for each size (p99 of `|p_fp16 - p_fp32|` 0.004, 0.0034 and 0.0036, limit 0.02). | `post.keypoint.score_map` | `sizes.m.score_map: {method: logistic, a: 8.1172, b: -4.1211, groups: {body: {a: 8.6143, b: -4.357}, feet: {a: 8.7898, b: -3.9829}}}`; `sizes.l-256.score_map: {method: logistic, a: 8.2951, b: -4.3771, groups: {body: {a: 8.6936, b: -4.56}, feet: {a: 9.1717, b: -4.3069}}}`; `sizes.l-384.score_map: {method: logistic, a: 1.1106, b: -3.1592, groups: {body: {a: 1.4181, b: -4.0782}, feet: {a: 1.3327, b: -3.8126}, left_hand: {a: 1.0719, b: -2.7589}}}`; each with `fit: {dataset: COCO-WholeBody v1.0, split: val, recipe: score-map-fit-v1}` | `exact` | none. The groups are the groups with a check-split ECE above 0.02 for the size pair. The `l-256` map equals the fit of the first pass (ADR-SW09). At `l-384` the raw score scale is larger and the group `body` fits less well; `score-map.md` states both as known limits. |

### License

The `license` block is the block of the package sidecar `rtmw-wholebody133` 0.4.0, from the
license research of this exporter of 2026-11-06 (OpenMMLab-Exporter ADR-6RNS item 8). The rebuild
checked the dataset list against the training config on 2026-12-03. It did not read the license
pages again. The user accepted this for the rebuild on 2026-12-08 (OpenMMLab-Exporter ADR-6RNS item 8).

| # | Property | Upstream evidence (file and line, or config key) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys | `LICENSE` has only `model` and `training_data` ([`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py)). | `common.license` | `license: {model, training_data: [16 entries]}` | `exact` | none |
| LC2 | License of the weights | The mmpose `LICENSE` is the Apache License 2.0 ([`LICENSE`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/LICENSE); read on 2026-11-06). | `common.license` | `model: {id: Apache-2.0, url: https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE}` | `exact` | none |
| LC3 | The datasets of the training run | `train_datasets = [dataset_wb, dataset_body, dataset_face, dataset_hand]` ([L559](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L559)): COCO-WholeBody, Halpe and UBody ([L478-L481](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L478-L481)); AI Challenger, CrowdPose, MPII, sub-JHMDB, PoseTrack18 and Human-Art ([L486-L500](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L486-L500)); WFLW, 300W, COFW and LaPa ([L501-L530](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L501-L530)); InterHand2.6M ([L551-L555](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L551-L555)). | `common.license` | 14 entries with `use: training` | `exact` | none |
| LC4 | The datasets of each start checkpoint | The backbone `init_cfg` loads `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` ([L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L72-L77)). The `l-256` and `l-384` backbones load `rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728.pth` ([L72-L77](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py#L72-L77), [L74-L79](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L74-L79)). The research of 2026-11-06 followed the start checkpoint of each size, `m`, `l-256` and `l-384` included (landed version 6, row LC4), to COCO 2017 person keypoints and ImageNet-1k. | `common.license` | `COCO 2017 (person keypoints)` and `ImageNet-1k (ILSVRC 2012)`, `use: pretraining` | `exact` | none. The rebuild did not follow the chain again. |
| LC5 | License of each dataset | The license pages read on 2026-11-06, as the `url` of each entry gives. SPDX License List 3.29.0. | `common.license` | the 16 `license` objects of the sidecar | `exact` | none |
| LC6 | Each `unknown` value and its reason | `id: unknown` with `unknown_reason` for AI Challenger, CrowdPose, sub-JHMDB, Halpe-FullBody and WFLW. Each reason names the sources and the date of the research. | `common.license` | 5 license objects `unknown` with `unknown_reason`; `training_data` is an array | `exact` | none |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` and the size artifacts | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/sidecar/writer.py) `build`. | `common.batching`, `common.sizes_and_artifacts` | `batching.batch: 3`; `sizes.m.onnx.precision_artifacts` and `output_shapes` | `exact` | none |
| Y2 | `schema_version` is a quoted string | `writer.py`: `SCHEMA_VERSION = "2.0.0"`, quoted by the dumper. | `format.versioning` | `schema_version: "2.0.0"` | `exact` | none |
| Y3 | Each size contains only the size fields | `writer.py` `build` with `score_maps`. | `common.sizes_and_artifacts` | `input.shape`, `input.resize.target_size`, `onnx`, `score_map` | `exact` | none |
| Y4 | No `null` values | `writer.py` writes no `null`. | `format.composition` | no `null` | `exact` | none |
| Y5 | `$ref` paths | The sidecar has no `$ref` and no `base`. | `format.composition` | no `$ref` | `exact` | none |
| Y6 | Each key is a spec key | `load_sidecar` of skellytracker `05c2e157` loads the sidecar with the three sizes, and `check_sidecar` gives no failure. | `format.composition` | spec keys only | `exact` | none |
| Y7 | `source`, `sha256`, UTF-8 without BOM, LF | `writer.py`: `SOURCE`, the SHA-256 of each file, UTF-8, LF; then `sidecar_refs.py --write` and `--check`. | `common.identity`, `format.composition`, `common.sizes_and_artifacts` | `source: {name: openmmlab-exporter, version: 1.0.0}`; `sha256` on each `filename` | `exact` | none |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path | `FOLDER = "detectors/keypoint_detectors/rtmw/wholebody133"` ([`__init__.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/__init__.py)); `writer.py` `write`. | `format.file_layout` | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml` | `exact` | none |
| L2 | The ONNX files are in the same folder | [`chain.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/export/chain.py) writes the files to `FOLDER`. | `format.file_layout` | same folder | `exact` | none |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Person boxes | `bbox_file='data/coco/person_detection_results/COCO_val2017_detections_AP_H_56_person.json'` ([L587-L588](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L587-L588)) | none | `not used` | `out of scope` | An upstream person detector gives the boxes. The box is the input of the contract (`estimator_type: top_down`). |
| X2 | Instance score and OKS NMS of the evaluator | `val_evaluator = dict(type='CocoWholeBodyMetric', ...)` ([L612-L614](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L612-L614)) | none | `not used` | `out of scope` | The evaluator rescores each pose and removes duplicate poses, after the contract. |
| X3 | Flip test | `test_cfg=dict(flip_test=True)` ([L117](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L117)). `TopdownPoseEstimator.predict` runs a second pass on `inputs.flip(-1)` ([L102-L104](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L102-L104)); `RTMWHead.predict` flips it back and averages ([L230-L242](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/coord_cls_heads/rtmw_head.py#L230-L242)). | none | `not used` | `out of scope` | A test-time augmentation that runs the contract two times and combines the results (skellytracker ADR-R6J9). Parity and the score-map fit run with `flip_test=False`. |
| X4 | `keypoints_visible` | `l-384`: `decode_visibility=True` ([L55](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py#L55)); `SimCCLabel.decode` then also returns a softmax visibility, and `BaseHead.decode` keeps the first value as `keypoint_scores` ([L193-L198](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L193-L198), [L81-L93](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/heads/base_head.py#L81-L93)); `decode-simcc.md` states this. `m` and `l-256`: `decode_visibility` is not set in the codec ([L47-L53](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py#L47-L53); default `False`, [L76](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/codecs/simcc_label.py#L76)). `add_pred_to_datasample` sets `keypoints_visible` to the keypoint score ([L157-L159](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/models/pose_estimators/topdown.py#L157-L159)). | none | `not used` | `out of scope` | A value that the upstream decode computes in addition to the final outputs. The sidecar does not declare it, and it changes no final output (skellytracker ADR-R6J9). |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file in the exporter repo | `exports/detectors/keypoint_detectors/rtmw/wholebody133/rtmw-wholebody133.yaml` |
| Exporter code that writes it | [`writer.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/sidecar/writer.py) `write` and `build`, with the family values of [`sidecar.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/openmmlab_exporter/families/rtmw_wholebody133/sidecar.py) |
| Is the file tracked in git? | `yes` |
| Export command | `uv run python -m openmmlab_exporter.sidecar.writer exports 3` (the rtmw sidecar; the yolox sidecar of version 6 does not change) |
| Differences from the spec reference example of the same family | The landed example (version 8) has the size `m` and `source.version: 1.0.0`. This sidecar adds the sizes `l-256` and `l-384`, each with its own score map, and has `source.version: 1.1.0`. The size `m` has the same values. The `input` block, the `keypoint` block (130 edges and the overlay) and the `license` block have the same values. |
| Rows that are `unverified` | none |

**Draft.** none (the writer code writes the sidecar).

## Validation checklist

`load_sidecar` of `skellytracker/core/model_spec/loader.py` loads the sidecar with
`schema_version: "2.0.0"`, and `check_sidecar` of `skellytracker/core/model_spec/rules.py` gives no
failure (skellytracker `05c2e157`, 2026-12-08; row Header). "Package" below means these two checks.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.composition-1` to `V-format.composition-6`, `V-common.identity-1`, `V-common.identity-7`, `V-common.identity-8` | pass | package; `sidecar_refs.py --check` of skellyspecs `c0d858e` |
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
| Sidecar writer tests | `uv run pytest tests/test_sidecar_writer.py` at `7a58b54` | pass |
| Reference hashes | `sidecar_refs.py --write` and `--check` (run by the writer) | pass |
| Package load and inference | `create_detector("rtmw-wholebody133@openmmlab-exporter==1.1.0", user_root="exports")` in the fit and the parity run, for each size | pass |

## Parity proof

The ONNX host is the skellytracker package (path source, commit `05c2e157`; row Header). The exporter has no host
implementation, and this bundle has no `vector-runs.yaml` (skellyspecs ADR-GNN5).

**Host implementation of each section.**

| Section ID | Host code (file and function) | Vectors | Reference implementation |
|---|---|---|---|
| each section of the manifest | none: the skellytracker package (`create_detector`, `preprocess_image`, `roi_from_box`) | no vectors (no exporter host code) | none exists in the exporter |

**Parity result.** The full results are OpenMMLab-Exporter ADR-BRB1. The run covers each size and each
precision, and `parity/` holds its six array files. The two `l-384` files are 265803 and 265846 bytes;
see note (3) to the session.

| Item | Value |
|---|---|
| Gates, set before the run, their source, and pass gate or control | Crop geometry: the crop of the package warp matrix, warped by the OpenCV of the export image, equals the upstream crop (difference 0) for each person (pass gate; Parity step 4, a cause outside both sides for the build difference, which the run records). Keypoints: `{bins: 1, outlier_fraction: 0.15}`, the median over the persons (pass gate; parity.md default). `raw_limit`: 0.01 for each SimCC output (parity.md default). |
| Test images, and the branch that each image runs | The persons of the standard parity set (`stop_gap: true`) by the list rule (Parity step 2): 53 persons, with boxes at each image edge (border pixels), tall boxes and 12 wide boxes (box `w * T_h > h * T_w`). |
| Branches that no real image reaches | A SimCC score `<= 0` (a missing keypoint), a tie and a NaN: the package tests of skellytracker `05c2e157`. |
| Upstream reference | mmpose 1.3.2, the config of each size (row Header), the `val_pipeline` and `model.predict` with `flip_test=False` on the CPU, [`parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/parity_upstream.py) `infer` |
| Export error | SimCC outputs on the upstream tensors, max abs difference, fp32 and fp16: `m` 1.40e-5 and 0.00699; `l-256` 1.57e-5 and 0.0137; `l-384` 1.39e-4 and 0.0674 (the raw scale of `l-384` is about five times larger, ADR-462N) |
| Preprocessed input | Not 0: up to 0.105 after the normalization (4 to 6 levels before it) for each person. Cause: OpenCV 4.5.4 (export image) and OpenCV 5.1.0 (host) give other pixels for `cv2.warpAffine` with the same matrix. With one OpenCV, the package matrix gives the upstream crop (difference 0 for each of 53 persons, in each size). |
| Row count for each image | one person for each box, 53 on both sides |
| Boxes, scores and classes in source-image coordinates | not used (no object role) |
| Keypoints and keypoint scores in source-image coordinates | Outlier fraction for each person (keypoints more than 1 bin from the upstream keypoint), median fp32 and fp16: `m` 0.120 and 0.135; `l-256` 0.105 and 0.098; `l-384` 0.143 and 0.135. Largest raw keypoint-score difference: 0.066, 0.114 and 0.547. For `m`: In fp32, 8 of the 10 largest fractions are persons of image `coco_000000077460`, and their crops differ by 4 or 5 levels between the two OpenCV builds. |
| Final outputs of another role | not used |
| Result | `pass` (each size, fp32 and fp16) |
| Script path in the exporter repo | [`decisions/scripts/parity_reference_rtmw_sizes.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/parity_reference_rtmw_sizes.py), which runs `rtmw` of [`decisions/scripts/parity_reference.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/parity_reference.py) for each size, with [`decisions/scripts/parity_upstream.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/parity_upstream.py) |
| Exporter commit of the script | `7a58b54b7fd9ba529831f19b100ec2105eac3441` (the scripts refuse to run when they differ from `HEAD`) |
| Command | `PYTHONPATH=. uv run python decisions/scripts/parity_reference_rtmw_sizes.py exports ../_datasets/coco_data/coco_val2017/coco temp/parity-work-l handover` with `UV_NO_SYNC=1` (one run, 2026-12-08, ONNX Runtime 1.30.0, CPU EP, seed 0) |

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
| Command, skellytracker commit, and the onnx and onnxruntime versions | `uv run --project ../freemocap/skellytracker --no-sync python -B ../freemocap/skellytracker/tools/intake_gate.py batch --fields <fields file> --out handover/model-rtmw-wholebody133@openmmlab-exporter/batch`; skellytracker `05c2e157f021f1d7f0367e2c9187ee2305d8cea7` (the batch tool runs in the checkout; it had uncommitted work in `core/eps/*`, `tools/ep_catalog.py`, `pyproject.toml` and `uv.lock`, which the batch check does not use); onnx 1.22.0, onnxruntime 1.30.0; 18 tuples |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 (each of the 24 files; the lineage records) |
| Newest opset that the export tool and the pinned ONNX Runtime both support | 18 (`torch.onnx.export` of torch 2.0.0 supports opset 18 at most; ONNX Runtime 1.30.0 supports it) |
| Reason for an older opset | none |
| Nodes on the CPU EP for each fp16 file, GPU EP and batch form | 0 on `cuda` and 0 on `trt-rtx`, for b1, b2, b3 and b6 (OpenMMLab-Exporter ADR-1MZ7) |
| How you got the counts | [`final_files_check.py`](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/7a58b54b7fd9ba529831f19b100ec2105eac3441/decisions/scripts/final_files_check.py), ONNX Runtime 1.30.0 of skellytracker `05c2e157` (OpenMMLab-Exporter ADR-1MZ7, ADR-BRB1) |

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
| Findings of earlier responses | none open: version 8 is `landed` with no open finding. |
| Notes and questions to the skellytracker session | (1) This version adds `l-256` and `l-384` for the default pipeline and a new "High Res" pipeline, as asked on 2026-12-08. The size `m` and its files do not change. (2) `source.version` is `1.1.0`, so the package sidecar and each pinned `sidecar_sha256` of `rtmw-wholebody133` change at landing; the yolox bundle does not change. (3) The parity array files of `l-384` are larger than 256 KiB, with the arrays, dtypes, writer and person set that `parity.md` fixes. The workflow change skellyspecs [ADR-5NVK](https://github.com/domisjustanumber/skellyspecs/blob/804c61a5662c68c519322dabdbd0600d7ef255ab/model-sidecars/decisions/entries/5NVK-parity-array-file-limit-512-kib.md) raised the limit of `parity.md` ("Reference files"), on the finding of 2026-12-08. (4) `l-384` has `decode_visibility=True`; row X4 is `out of scope` as `decode-simcc.md` says. (5) The `l-384` score map has a larger raw scale and a final ECE of 0.0216 (row K12), as `score-map.md` states for that size. |
