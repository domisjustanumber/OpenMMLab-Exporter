# yolox_person: the YOLOX-person adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `yolox-person` ([ADR-Y7JK](../decisions/entries/Y7JK-yolox-person-argmax-score.md)). It has six sizes: `n` and `t`
(input 416x416) and `s`, `m`, `l` and `x` (input 640x640). The size keys use the size codes `n`, `t`,
`s`, `m`, `l` and `x`. The upstream file names keep `nano` and `tiny`.

The models are the mmpose v1.3.2 RTMPose YOLOX detectors trained on COCO plus Human-Art
(`projects/rtmpose/yolox/humanart/`). rtmlib and skellytracker use these detectors. The export reads
the upstream configs unchanged (decision 0007). The six configs are byte copies with the upstream
names, because they inherit from each other with relative `_base_` paths: `t`, `m`, `l` and `x`
inherit from `s`, and `n` inherits from `t` and `s`. See `mmdeploy-convert/CONFIG_SOURCES.md`.

The family is a detector family with the role `detectors`. `--detectors` and a run with no role flag
select it ([ADR-Y7JK](../decisions/entries/Y7JK-yolox-person-argmax-score.md), item 3). Select it alone with `--models "yolox-person-*"`.

It is export only (D6, [ADR-Y7JK](../decisions/entries/Y7JK-yolox-person-argmax-score.md), item 4). It exports fp32 and fp16 artifacts at the verification batches
1, 2, 3 and 6 (`--batch 1,2,3,6`, [ADR-Z6J3](../decisions/entries/Z6J3-verification-batches-1-2-3-6.md)).
The default batch stays 3 (D15). It has no accuracy pass, no performance pass and no model report.

`sidecar.py` writes the sidecar in the form of the sidecar spec 2.0.0
([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)). The run still writes no
sidecar file: the sidecar intake of the family does not have the verdict `describes` yet (decision
0050, item 7). `capabilities` is
`{"accuracy": False, "performance": False, "sidecar": False, "sidecar_writer": True}`. `--handover`
makes the local hand-over folder and the draft sidecar (see [Sidecar](#sidecar)).
`reference_ap` is `None`: the published AP is on the Human-Art combined validation set, not on COCO
val2017 ([ADR-04Q8](../decisions/entries/04Q8-accuracy-gates-and-reuse.md)). `published_ap_humanart` keeps the upstream values for the docs only.

The family folder is `exports/detectors/object_detectors/yolox-person/`. The id follows the form of
`rtmdet-person`: the model name, then `person`, with no training set.

## Modules

| Module | Role |
|---|---|
| `identity.py` | The six identities: files, input size, `_base_` chain, channel order `bgr`, anchors, 80 head classes |
| `export.py` | Dynamic export in the container with mmdeploy, the NMS cut with `score_class=0`, the argmax score, then `specialize_batch` |
| `contract.py` | The artifact contract |
| `preprocess.py` | The declared `input` values: top-left letterbox with 114, no normalization, BGR. No resize code |
| `sidecar.py` | The spec 2.0.0 sidecar document without `schema_version`, `source` and `batching` (the pipeline adds them) |
| `license.py` | The `license` block of the sidecar (skellytracker ADR-SE3Y, [License and training data](#license-and-training-data)) |
| `model_report.py` | Plain data for subject and model blocks |

## Export chain

1. `mmdeploy_export` (container): `exporter/worker/export_fp32.py` with the model config, the deploy
   config (`detection_onnxruntime_dynamic-416x416.py` or `-640x640.py`) and the checkpoint. The graph
   has a dynamic batch and the mmdeploy `multiclass_nms` tail.
2. `nms_cut` (host): `onnx_convert.nms_cut.cut_nms(..., score_class=0, head_classes=80)`. The cut is
   the same cut as for `rtmdet-person`. The head has 80 classes, and only class 0 is trained, so the
   cut keeps the class-0 scores only. The cut stops when the head does not have 80 classes.
3. `argmax_score` (host): `onnx_convert.argmax_score.fix_argmax_score` sets `scores` to 0 for each
   anchor whose top class is not class 0. The top class is the `ArgMax` of the 80 sigmoid class
   scores, as `torch.max` in the upstream `YOLOXHead.predict_by_feat` (mmdet 3.3.0, `yolox_head.py`
   lines 307 to 313). A tie goes to class 0, the first index
   ([ADR-Y7JK](../decisions/entries/Y7JK-yolox-person-argmax-score.md)).
4. `specialize_batch` (host): the batch axis is fixed to the batch of the artifact (1, 2, 3 or 4).
5. fp16 (pipeline): the fp16 artifact is converted from the published fp32 artifact.

`GRAPH_VERSION` is `nmscut1-class1-argmax1`: `DETECTOR_GRAPH_VERSION` and `SCORE_CLASS_VERSION` of
`onnx_convert.nms_cut`, then `ARGMAX_SCORE_VERSION` of `onnx_convert.argmax_score`. `export_raw`
stops when the values do not match. The export key holds the
SHA-256 of each file of the local `_base_` chain, so that an edit of the `s` config changes the key of
every size that inherits from it (D10).

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity (416 or 640). `B` is
  the batch of the artifact: 1, 2, 3 or 4.
- Outputs, in this order: `boxes` float32 `[B, A, 4]` and `scores` float32 `[B, A]`, static. `A` is
  3549 at 416 and 8400 at 640 (strides 8, 16 and 32).
- `boxes` is xyxy in model-input pixels. `scores` is sigmoid(cls_0) x sigmoid(obj) when class 0 is
  the argmax of the 80 class scores, and 0 when another class is on top. This is the upstream score
  of the person class. It is in [0, 1], with no further activation.
- The graph has the `ArgMax` node `/argmax_score/ArgMax` of `onnx_convert.argmax_score`
  ([ADR-Y7JK](../decisions/entries/Y7JK-yolox-person-argmax-score.md)). fp16 conversion keeps the
  node name. An older class-0-only graph has no such node, so it fails the contract. The bump of
  `GRAPH_VERSION` makes each older artifact again when it has a creation record and its checkpoint is
  in the image weights label (D10). Else the run reuses it, and the contract check stops the run.
  Make it again with `--force`.
- The graph has no `TopK` node and no `NonMaxSuppression` node. The host does the NMS.
- `onnx.checker` with `full_check` accepts the model. fp16 keeps float32 input and output.

## Preprocessing

The values come from the mmdet test pipeline of the configs:

- Resize with one ratio and keep the aspect ratio (`cv2.INTER_LINEAR`). mmdet rounds the new size
  half up. rtmlib rounds it down.
- Paste the image at the top-left corner of a canvas filled with 114. The pad is at the bottom and
  the right.
- Keep BGR. Apply no mean and no standard deviation. The input is 0 to 255.

The upstream `test_cfg` is `score_thr=0.01` and `nms iou_threshold=0.65`, with no `nms_pre` and no
`max_per_img`. rtmlib uses other runtime values: `nms_thr=0.45` and `score_thr=0.7`, then it keeps
a score above 0.3. The sidecar uses the upstream `test_cfg` (see [Sidecar](#sidecar)).

## Sidecar

`sidecar.build_sidecar` returns the document of `yolox-person.yaml` without `schema_version`, `source`
and `batching`. The pipeline adds them
([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)). The sidecar lists only the b3
artifacts. The values:

- `model_id: yolox-person`, `display_name: YOLOX Person`, `role: [object_detector]`.
- `license`: the constant of `license.py`, directly after `role` ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). See
  [License and training data](#license-and-training-data).
- `input`: name `input`, dtype float32 for each precision, `color_format: bgr`, `normalization: none`,
  `resize` letterbox with `pad_position: top_left`, `rounding: half_up`, `pad_value: 114` and
  `interpolation: linear`.
- `outputs`: `boxes` (`[-1, -1, 4]`, semantic `boxes`) and `scores` (`[-1, -1]`, semantic `scores`).
- `object.classes`: `[person]`. The graph keeps only head class 0 (decision 0058), so the model has
  one class with the class index 0 and no class source.
- `object.decode`: `selection: nms`, xyxy boxes with `box_space: pixel`, `min_score: 0.7`,
  `clamp_boxes: false` and `nms: {iou_threshold: 0.65, score_threshold: 0.01, class_agnostic: false}`.
  There is no `keep_classes`, no `min_box_size` and no `post_nms_top_k`. The names follow
  skellytracker ADR-88WQ ([ADR-V0K7](../decisions/entries/V0K7-sidecar-vocabulary-in-writers-and-host.md)).
- `sizes`: `n`, `t`, `s`, `m`, `l` and `x`, in the size-rank order. Each size has `input.shape`,
  `input.resize.target_size`, `onnx.precision_artifacts` and `onnx.output_shapes`.

The decode values come from the upstream `YOLOXHead` of mmdet 3.3.0. `_bbox_post_process` does not
clip the boxes, and it has no minimum box size and no cap after the NMS. `min_score` is the spec
default and a host value. The upstream has no such value.

`SIDECAR_SECTIONS` of `adapter.py` names the spec sections of the sidecar. `--handover` uses them for
the vector runs ([ADR-Z6J3](../decisions/entries/Z6J3-verification-batches-1-2-3-6.md)).

## License and training data

The sidecar `license` block follows skellytracker ADR-SE3Y item 2 ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). The values come from the
license research of 2026-11-06 and the rulings of the user on that date. All six sizes share the block.

- **Model.** `Apache-2.0`, url `https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE`.
  OpenMMLab gives no separate license for the weights. The mmpose repository license covers the model
  zoo.
- **Training data.** The six configs train on `HumanArt/annotations/training_humanart_coco.json`
  (`yolox_s_8xb8-300e_humanart.py`, `train_dataset`). The Human-Art README says that this file joins
  COCO and Human-Art. The `t`, `m`, `l`, `x` and `n` configs do not change the training data.
- **Start checkpoints.** The configs have no `load_from` and no `init_cfg` checkpoint. mmdet 3.3.0
  `default_runtime.py` sets `load_from = None`, and `CSPDarknet` starts from a Kaiming init. Thus
  there is no pretraining dataset.

| Dataset | Use | License id | License url | Note |
|---|---|---|---|---|
| COCO 2017 (train2017, person annotations) | training | `CC-BY-4.0 AND LicenseRef-COCO-Images` | https://cocodataset.org/#termsofuse | The annotations are CC BY 4.0. The images keep their Flickr terms. Most images are NC (user ruling Q1). |
| Human-Art | training | `CC-BY-NC-SA-4.0` | the "Data license" document of the download form | The download form allows only non-commercial research. |

| LicenseRef | Meaning |
|---|---|
| `LicenseRef-COCO-Images` | COCO images keep their Flickr licenses: CC BY-NC-SA 2.0, CC BY-NC 2.0, CC BY-NC-ND 2.0, CC BY 2.0, CC BY-SA 2.0, CC BY-ND 2.0, "No known copyright restrictions" and "United States Government Work". |

No dataset is `unknown`. Human-Art is non-commercial, and most COCO images are NC. Thus the training
data does not clear the model for commercial use, although the weights are `Apache-2.0`.

## Use in rtmlib and skellytracker

Our artifacts do not replace the `onnx_sdk` files of rtmlib or skellytracker directly. The output
names differ, the batch is fixed, and the graph has no NMS. rtmlib reads output 0 (`dets`) only. The
sidecar declares the host decode (see [Sidecar](#sidecar)).

## Open items

- The sidecar file: the run writes it only when the sidecar intake has the verdict `describes`
  (decision 0050) and the batch-conversion check gives `converts`. `onnx_decode` and `category_map`
  still raise `NotImplementedError`.
- Intake fact: the upstream score filter is `>=` `score_thr`, and the spec `nms.score_threshold` is
  `>`. The intake row D8 has the verdict `out of scope`. The two differ only for a score that equals
  the threshold ([ADR-W2Y4](../decisions/entries/W2Y4-intake-rulings-yolox-rtmw.md)).
- Accuracy: no D5 gate applies until a later decision. The published AP is on Human-Art combined val.
  A COCO val2017 pass needs a YOLOX letterbox with no normalization and its copy in `onnx_runtime`.
- fp16 box precision: the fp16 spacing is 0.5 px for coordinates from 512 to 1024. The parity script
  measures fp16 against fp32.
- The parity check against the `onnx_sdk` graphs is the next step (decision 0059).
