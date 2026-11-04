# 0058 — `yolox-person`: the HumanArt YOLOX person detectors, export only, with a class-0 NMS cut

**Status:** accepted, 2026-10-28 (user, 2026-10-28); superseded by [Y7JK](Y7JK-yolox-person-argmax-score.md), 2026-11-04 (main). Code: `yolox_person/`, `onnx_convert/nms_cut.py`,
`export_all.py`, `mmdeploy-convert/download_files.py`. Extends D6 to a detector family. Supersedes in
part D9 ("host NMS cut (0008, RTMDet only)"): the cut also applies to `yolox-person`. Extends D17:
`--detectors` also selects `yolox-person`. Supersedes in part the scores wording and the graph-version
rule of [0008](0008-cut-nms-tail.md) and the detector list of [0017](0017-person-detectors-only.md).
Extends [0009](0009-detector-output-layout-and-decode.md) and the "What stays" part of 0017.
**Scripts:** `scripts/interim_yolox_export.py`, `scripts/interim_yolox_keycheck_worker.py`,
`scripts/yolox_onnx_sdk_parity.py` (`inspect`).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. **Family.** The family id is `yolox-person`. The folder is `detectors/object_detectors/yolox-person/`.
   The package is `yolox_person`. No decision gives an id grammar for object detectors (0039 is for
   keypoint detectors). This id has the form of `rtmdet-person`, which also leaves out its training set.
2. **Models.** The mmpose v1.3.2 HumanArt YOLOX detectors (`projects/rtmpose/yolox/humanart/`), trained
   on HumanArt and COCO. rtmlib and skellytracker use the `onnx_sdk` exports of the same checkpoints.
3. **Sizes.** All six, with the size codes of T17. tiny, m, l and x inherit from the s config. nano
   inherits from tiny.

   | Size key | Input (H x W) | Anchors | Checkpoint | Published AP (HumanArt + COCO val, docs only) |
   |---|---|---|---|---|
   | `n` | 416 x 416 | 3549 | `yolox_nano_8xb8-300e_humanart-40f6f0d0.pth` | 0.389 |
   | `t` | 416 x 416 | 3549 | `yolox_tiny_8xb8-300e_humanart-6f3252f9.pth` | 0.477 |
   | `s` | 640 x 640 | 8400 | `yolox_s_8xb8-300e_humanart-3ef259a7.pth` | 0.546 |
   | `m` | 640 x 640 | 8400 | `yolox_m_8xb8-300e_humanart-c2c7a14a.pth` | 0.591 |
   | `l` | 640 x 640 | 8400 | `yolox_l_8xb8-300e_humanart-ce1d7a62.pth` | 0.602 |
   | `x` | 640 x 640 | 8400 | `yolox_x_8xb8-300e_humanart-a39d44ed.pth` | 0.613 |

   T17 for `rtmdet-person` stays deferred (0057). Thus `--sizes n` selects only `yolox-person-n`, and
   `nano` and `tiny` select no YOLOX size.
4. **Role.** `FAMILY_PACKAGES["detectors"]` holds `rtmdet_person` and `yolox_person`. A run with
   `--detectors` or with no role flag also exports `yolox-person` (extends D17).
5. **Export only.** `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}`.
   This extends D6 to a detector. No D5 gate applies until a later decision. The sidecar spec is
   pending (0050, rule 7). `reference_ap` is `None`: the published AP is not a COCO val2017 figure, so
   the gate of 0002 does not apply.
6. **Batches.** The user exports b1, b2 and b3 (2026-10-28), as for the other families. D15 does not
   change: the default batch stays 3.
7. **Configs.** The six configs are byte copies of v1.3.2 under the upstream names (0007). The sibling
   `_base_` paths resolve only with these names. The export key holds the SHA-256 of the local
   `_base_` chain (`base_cfg_sha256`), so an edit of the s config changes the key of every size that
   inherits from it (D10). A new local deploy config `detection_onnxruntime_dynamic-416x416.py` serves
   n and t.
8. **Outputs: the class-0 cut.** The head has 80 classes, but only class 0 (person) is trained. The cut
   keeps `boxes [B, A, 4]` and `scores [B, A]`, the contract of `rtmdet-person`. `scores` is
   `sigmoid(cls_0) x sigmoid(obj)`. The input is BGR 0 to 255 with no normalization.
9. **`nms_cut` change.** `cut_nms(src, dst, *, score_class=None, head_classes=None)`:
   - With the default arguments the output is byte-equal to the earlier code (a test compares it with
     a frozen copy of the earlier function, and with recorded hashes).
   - `score_class` set and C > 1: a `Gather(axis=2)` with the INT64 scalar `score_class_index` gives
     `scores [B, A]`. The cut gives no `class_logits`.
   - `head_classes` set: the cut raises `NmsCutError` when the scores tensor has another class count.
   - The scores tensor can be the output of a `Mul` (YOLOX: cls x obj), not only of a `Sigmoid`. This
     supersedes in part the words "sigmoid class scores" of 0008.
   - The default path still gives `class_logits` for a multi-class graph (extends 0017 "What stays").
     `score_class` gives `boxes` and `scores` for a multi-class head (extends 0009).
   - The Squeeze look-through ("change A") is not added: our dynamic-batch export has no Squeeze
     between `ReduceMax` and `TopK` (phase 0, item 6).
10. **Graph-version rule.** This rule supersedes in part the rule "Bump it when the surgery changes" of
    0008: bump `DETECTOR_GRAPH_VERSION` (`"nmscut1"`, not changed) when the default output changes. A
    new keyword feature gets its own version constant. Each family that uses the feature puts that
    constant in its graph version. The `score_class` path has `SCORE_CLASS_VERSION = "class1"`, and
    `yolox-person` has `GRAPH_VERSION = "nmscut1-class1"`. `rtmdet-person` keeps its key and reuses its
    raw exports.

## Context: the `onnx_sdk` files of rtmlib and skellytracker

`scripts/yolox_onnx_sdk_parity.py inspect` (SHA-256 `712d4149`) read the six zips of
`download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/` on 2026-10-28.

- skellytracker (`yolox.yaml`, sizes `yolox-tiny` and `yolox-m`) and rtmlib (tiny, m and x in code;
  nano, s and l in its README) use the same URLs. The tiny and m zips match the skellytracker pins
  `36e09ca5` and `a000224f`. skellytracker uses the `end2end.onnx` member of each zip unchanged.
- Each graph: mmdeploy 1.2.0, mmdet 3.0.0, pytorch 1.9, IR 6, opset 11, fp32, a static input
  `[1, 3, H, W]`, the outputs `dets [1, K, 5]` and `labels [1, K]`, an in-graph NMS over 80 classes
  (200 for each class, IoU 0.65, score 0.01, keep 100). The score chain is
  `TopK <- Squeeze <- ReduceMax <- Mul(Sigmoid, Sigmoid)`: the Squeeze comes from the static batch-1
  path of mmdeploy `multiclass_nms`. The unchanged cut fails on these files for that reason.
- The level-0 class bias: class 0 is between -0.12 and -0.49. The mean of classes 1 to 79 is between
  -4.86 and -4.92. Class 0 is also well above the other classes at levels 1 and 2.
- Weight identity (`onnx_sdk` against our phase 0 exports of n, t and m, before the cut): the
  cls, reg and obj head convs are exactly equal. All other weight tensors are within 4.8e-7 (1 to 2
  ULP, the BN fold of torch 1.9 against torch 2.0). Thus both come from the same checkpoints. The
  check did not cover s, l and x or our published fp32 artifacts. The parity run (a later entry)
  repeats it on all six.
- We do not ship the `onnx_sdk` files. They have a fixed batch 1 and an in-graph NMS over 80 classes.

## Evidence: phase 0 (2026-10-28)

`scripts/interim_yolox_export.py` (SHA-256 `139123dc`) with the worker
`scripts/interim_yolox_keycheck_worker.py` (`fe4211c3`) ran in the local image
`domscott/openmmlab-exporter:df-dcab32049439` (id `fe297e9f`) with `--rm --pull never --network none`,
no GPU, the repository read-only and the weights from a read-only scratch mount. It did not read
`/data/pth`. Container packages: mmdeploy 1.3.1, mmdet 3.3.0, mmengine 0.10.3, mmcv 2.1.0, torch
2.0.0+cu118, onnx 1.13.1, Python 3.8.10.

| Item | Result |
|---|---|
| The six configs of the image clone against the v1.3.2 files | byte-equal (all six) |
| Config load (`mmdet::` scope and sibling `_base_` paths) | ok (n, t, s, m) |
| `init_cfg`, `Pretrained` or `checkpoint` in the resolved `model` value | none (n, t, s, m) |
| Strict state-dict load; export-path tensors against the checkpoint | pass, no missing or unexpected key; all equal (n, t, s, m) |
| Container network | none (`lo` only; DNS and HTTPS fail) |
| Two exports of each size (`export_fp32.py` unchanged, dynamic batch, CPU) | equal SHA-256 (n, t, m) |
| Opset of our export; op before the first `TopK` | 11; `ReduceMax` (no Squeeze) |
| Unchanged `cut_nms` | `boxes [batch_size, A, 4]`, `class_logits [batch_size, A, 80]` |
| Class-0 Gather, then `specialize_batch` at 1, 2 and 3 | `full_check` passes; returned shapes `[b, A, 4]` and `[b, A]`; no Reshape, Expand or Tile constant starts with 1 |
| Each batch row against the b1 output of its image (ORT CPU, 3 rtmlib demo images) | equal (difference 0) |
| Anchors with a top score of 0.3 or more where class 0 is not the top class | 0 (3 images x n, t, m) |

The weights `l` and `x` were not in the probe. `download_files.py` checks the hash prefix of each
checkpoint when it downloads it.

## Rejected

1. Ship the `onnx_sdk` files. They have a fixed batch 1 and an in-graph NMS, and 0007 asks for an export
   from the upstream configs.
2. Emit `class_logits [B, A, 80]`. Only class 0 is trained. The output is 80 times larger, and the spec
   does not allow `class_logits_output` with `selection: nms` (0017).
3. Add the Squeeze look-through to `onnx_convert`. Only the parity script needs it, for the `onnx_sdk`
   files. The script has its own locator.
4. Bump `DETECTOR_GRAPH_VERSION`. The default output does not change, so `rtmdet-person` would export
   again for no reason.
5. A published-AP gate. The published AP is on HumanArt val, which is not COCO val2017 and is
   form-gated.

## Not repeated

- The README of the upstream project gives "640x640" for nano and tiny. The test pipeline resizes them
  to 416 x 416. The identity test reads the config.
- Until the image holds the six checkpoints, a run that selects `yolox-person` (`--detectors`, no role
  flag, or `--models "yolox-person-*"`) rebuilds and publishes the image. The publish needs the
  approval of the user. Use `--dry-run` until then.
- rtmlib uses other runtime thresholds (`nms_thr=0.45`, `score_thr=0.7`, then score > 0.3). The upstream
  `test_cfg` is `score_thr=0.01`, `nms iou_threshold=0.65`. The sidecar round must choose one set.
