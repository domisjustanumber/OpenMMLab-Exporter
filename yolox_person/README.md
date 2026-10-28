# yolox_person: the YOLOX-person adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `yolox-person` (decision 0058). It has six sizes: `n` and `t`
(input 416x416) and `s`, `m`, `l` and `x` (input 640x640). The size keys use the size codes `n`, `t`,
`s`, `m`, `l` and `x`. The upstream file names keep `nano` and `tiny`.

The models are the mmpose v1.3.2 RTMPose YOLOX detectors trained on COCO plus Human-Art
(`projects/rtmpose/yolox/humanart/`). rtmlib and skellytracker use these detectors. The export reads
the upstream configs unchanged (decision 0007). The six configs are byte copies with the upstream
names, because they inherit from each other with relative `_base_` paths: `t`, `m`, `l` and `x`
inherit from `s`, and `n` inherits from `t` and `s`. See `mmdeploy-convert/CONFIG_SOURCES.md`.

The family is a detector family with the role `detectors`. `--detectors` and a run with no role flag
select it (decision 0058 extends D17). Select it alone with `--models "yolox-person-*"`.

It is export only (D6, decision 0058). It exports fp32 and fp16 artifacts at the static batches 1, 2
and 3 (`--batch 1,2,3`). The default batch stays 3 (D15). It writes no sidecar: the sidecar spec of
the family is pending (decision 0050, item 7). It has no accuracy pass, no performance pass and no
model report. `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}`.
`reference_ap` is `None`: the published AP is on the Human-Art combined validation set, not on COCO
val2017 (decision 0002). `published_ap_humanart` keeps the upstream values for the docs only.

The family folder is `exports/detectors/object_detectors/yolox-person/`. The id follows the form of
`rtmdet-person`: the model name, then `person`, with no training set.

## Modules

| Module | Role |
|---|---|
| `identity.py` | The six identities: files, input size, `_base_` chain, channel order `bgr`, anchors, 80 head classes |
| `export.py` | Dynamic export in the container with mmdeploy, the NMS cut with `score_class=0`, then `specialize_batch` |
| `contract.py` | The artifact contract |
| `preprocess.py` | The declared `input` values: top-left letterbox with 114, no normalization, BGR. No resize code |
| `sidecar.py` | A stub. It raises `NotImplementedError` while the spec is pending (decision 0050) |
| `model_report.py` | Plain data for subject and model blocks |

## Export chain

1. `mmdeploy_export` (container): `exporter/worker/export_fp32.py` with the model config, the deploy
   config (`detection_onnxruntime_dynamic-416x416.py` or `-640x640.py`) and the checkpoint. The graph
   has a dynamic batch and the mmdeploy `multiclass_nms` tail.
2. `nms_cut` (host): `onnx_convert.nms_cut.cut_nms(..., score_class=0, head_classes=80)`. The cut is
   the same cut as for `rtmdet-person`. The head has 80 classes, and only class 0 is trained, so the
   cut keeps the class-0 scores only. The cut stops when the head does not have 80 classes.
3. `specialize_batch` (host): the batch axis is fixed to 1, 2 or 3.
4. fp16 (pipeline): the fp16 artifact is converted from the published fp32 artifact.

`GRAPH_VERSION` is `nmscut1-class1`: `DETECTOR_GRAPH_VERSION`, then `SCORE_CLASS_VERSION` of
`onnx_convert.nms_cut`. `export_raw` stops when the two values do not match. The export key holds the
SHA-256 of each file of the local `_base_` chain, so that an edit of the `s` config changes the key of
every size that inherits from it (D10).

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity (416 or 640). `B` is
  1, 2 or 3.
- Outputs, in this order: `boxes` float32 `[B, A, 4]` and `scores` float32 `[B, A]`, static. `A` is
  3549 at 416 and 8400 at 640 (strides 8, 16 and 32).
- `boxes` is xyxy in model-input pixels. `scores` is sigmoid(cls_0) x sigmoid(obj), in [0, 1], with no
  further activation.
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
a score above 0.3. The sidecar round must choose one set.

## Use in rtmlib and skellytracker

Our artifacts do not replace the `onnx_sdk` files of rtmlib or skellytracker directly. The output
names differ, the batch is fixed, and the graph has no NMS. rtmlib reads output 0 (`dets`) only. The
sidecar round declares the host decode later (decision 0050).

## Open items

- The sidecar: it needs a sidecar intake with the verdict `describes` and a spec revision (decision
  0050). Then `onnx_decode`, `category_map` and `sidecar()` return data.
- Accuracy: no D5 gate applies until a later decision. The published AP is on Human-Art combined val.
  A COCO val2017 pass needs a YOLOX letterbox with no normalization and its copy in `onnx_runtime`.
- The class-0 slice and the upstream argmax class can differ a little. The parity script measures it
  (decision 0058; the parity run of decision 0059).
- fp16 box precision: the fp16 spacing is 0.5 px for coordinates from 512 to 1024. The parity script
  measures fp16 against fp32.
- The parity check against the `onnx_sdk` graphs is the next step (decision 0059).
