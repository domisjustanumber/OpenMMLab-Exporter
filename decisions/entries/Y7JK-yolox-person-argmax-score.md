# Y7JK — yolox-person: the upstream argmax person score after the class-0 cut

**Status:** accepted, 2026-11-04 (user: "Argmax class: FIX IN THE EXPORT", sidecar 2.0.0 plan).

## Decision

This entry supersedes [ADR-0058](0058-yolox-person-export-only.md) in full. Items 1 to 10 restate
its rules. Items 8 and 10 change a rule. Items 11 and 12 are new.

1. **Family.** Id `yolox-person`, folder `detectors/object_detectors/yolox-person/`, package
   `yolox_person`: the mmpose v1.3.2 HumanArt YOLOX detectors, the checkpoints of the `onnx_sdk`
   files of rtmlib and skellytracker.
2. **Sizes.** `n` and `t` at 416 x 416 (3549 anchors), `s`, `m`, `l` and `x` at 640 x 640 (8400
   anchors). `identity.py` holds the checkpoints and the Human-Art AP (docs only). `--sizes n`
   selects only `yolox-person-n`; `nano` and `tiny` select no YOLOX size.
3. **Role.** `FAMILY_PACKAGES["detectors"]` holds `yolox_person`. `--detectors` and a run with no
   role flag select it.
4. **Export only (D6).** `accuracy`, `performance` and `sidecar` are False
   ([ADR-0050](0050-no-sidecar-while-spec-pending.md); `sidecar_writer` is a rule of
   [ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md)). No D5 gate applies. `reference_ap` is `None`.
5. **Batches.** [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) gives them. The default
   is 3 (D15).
6. **Configs.** Byte copies of the six v1.3.2 configs under the upstream names (0007). The export
   key holds `base_cfg_sha256` of the local `_base_` chain (D10). The local deploy config
   `detection_onnxruntime_dynamic-416x416.py` serves n and t.
7. **Input.** BGR, 0 to 255, no normalization.
8. **Outputs.** `boxes [B, A, 4]` and `scores [B, A]`, float32, the layout of `rtmdet-person`.
   `scores` is `sigmoid(cls_0) x sigmoid(obj)` when class 0 is the argmax of the 80 sigmoid class
   scores, else 0. This is the upstream person score (changed).
9. **`cut_nms(src, dst, *, score_class=None, head_classes=None)`.** The defaults give the bytes of
   the code before 0058 (a frozen-copy test). `score_class` with C > 1 adds `Gather(axis=2)` with the
   INT64 scalar `score_class_index`: `scores [B, A]`, no `class_logits`. `head_classes` raises
   `NmsCutError` on another class count. The scores tensor can be a `Mul` output. No Squeeze
   look-through.
10. **Graph version.** Bump `DETECTOR_GRAPH_VERSION` (`nmscut1`) only when the default output
    changes. Each keyword feature or host step has its own version constant, and each family that
    uses it puts the constant in its graph version: `SCORE_CLASS_VERSION` `class1`,
    `ARGMAX_SCORE_VERSION` `argmax1`. `yolox_person.export.GRAPH_VERSION` is
    `nmscut1-class1-argmax1` (changed). `export_raw` stops when it does not match the modules.
    `rtmdet-person` keeps its key.
11. **The argmax step (new).** `onnx_convert.argmax_score` runs after the cut as the creation step
    `argmax_score`. It adds `ArgMax(cls, axis=2, keepdims=0)`, `Equal` with `score_class_index` and
    `Where(…, Gather output, 0)`. Opset 12 and later get `select_last_index=0` (the checker rejects
    it at opset 11). The mmdeploy graphs are opset 11, where onnxruntime also takes the first index.
    A tie goes to class 0. `torch.max` does not promise the first index, so the upstream label of a
    tie can differ; the score is the same. The key bump remakes each artifact that has a creation record (D10).
12. **Contract (new).** `contract.validate` needs the `ArgMax` node `/argmax_score/ArgMax` (as 0060).
    fp16 keeps the name. An old class-0-only graph fails. Make it again with `--force`.

[yolox_person/README.md, Export chain](../../yolox_person/README.md#export-chain) and
[Artifact contract](../../yolox_person/README.md#artifact-contract) state items 6, 8, 10, 11 and 12.

## Reason

- mmdet 3.3.0 `YOLOXHead.predict_by_feat` (`yolox_head.py` lines 307 to 313, read in the image
  `df-dcab32049439`) takes `max_scores, labels = torch.max(sigmoid(cls), 1)` and scores
  `max_scores x sigmoid(obj)`. The class-0 slice of 0058 also kept an anchor with another top class.
  The mask makes the sidecar intake row exact (user, 2026-11-04).
- The `ArgMax` reads `sigmoid(cls)`: in fp32 the product with `obj` can round to a false tie.
- The other rules keep their reasons in 0058.

## Evidence

`scripts/yolox_argmax_score_check.py` (2026-11-04, onnxruntime 1.31.0, onnx 1.23.2, CPU) applied the step to
`build/raw/yolox-person-<size>_b1_fp32.onnx`. Inputs: 3 random tensors (0 to 255) and the first 100
COCO val2017 images by name, letterboxed as `preprocess.RESIZE`. Reference: NumPy
`where(argmax(cls) == 0, cls_0 x obj, 0)` on the `sigmoid(cls)` and `sigmoid(obj)` of the old graph.

| Size | Anchors with top class ≠ 0 | Of those, upstream score ≥ 0.01 | Largest of those |
|---|---|---|---|
| n | 0 | 0 | – |
| t | 16 | 0 | 6.1e-9 |
| s | 0 | 0 | – |
| m | 2470 | 0 | 1.7e-6 |
| l | 24761 | 0 | 1.6e-6 |
| x | 30668 (12 on random input) | 0 | 6.9e-7 |

- New `scores` against the reference: difference 0. Where class 0 is on top, new and old are
  bitwise equal. `boxes` do not change. No tie of class 0 with another class.
- `contract.validate` accepts the new fp32 graphs and their fp16 copies. In fp16, no anchor at 0.01
  or more changes side of the mask.

Thus the mask changes no anchor above `score_thr` 0.01. It makes the graph exact.

The phase 0 probes and the `onnx_sdk` facts stay in [ADR-0058](0058-yolox-person-export-only.md).
[ADR-0059](0059-yolox-person-onnx-sdk-parity.md) found no anchor with a top class other than 0 and
a top score of 0.01 or more on 12 images.

## Alternatives rejected

1. The class-0 slice: not the upstream score.
2. `ArgMax` of `cls x obj`: see Reason.
3. Emit `class_logits [B, A, 80]` (0058: 80 times larger; not allowed with `selection: nms`).
4. A keyword of `cut_nms`. A module gives its own creation step and version, as for RTMO (0060).
5. No contract check: a reused class-0-only graph passes.

## Not repeated

- `build/raw/work/<stem>/mmdeploy.onnx` is deleted after an export. The raw graph keeps the
  `Gather` and the `Mul`.
