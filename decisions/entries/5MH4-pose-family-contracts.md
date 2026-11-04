# 5MH4 — Pose family contracts

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0003](0003-rtmw-height-width.md),
[ADR-0004](0004-channel-order-per-family.md), [ADR-0020](0020-rtmo-sidecar-contract.md) and
[ADR-0025](0025-pose-export-only-and-rtmo.md) in full. It changes no decision.

1. **Channel order is a family property.** A family shares one input contract. A model trained on the
   other channel order must have a family of its own. The `channel_order` property of each identity
   declares the order. `preprocess.COLOR_FORMAT` of each adapter states the same order for the model
   report and the sidecar input (yolox-person has no sidecar content yet). The orders are
   `rtmdet-person` BGR, `yolox-person` BGR, `rtmw-wholebody133` RGB, `rtmo-coco17-body7` BGR,
   `rtmpose-halpe26` RGB and `dwpose-wholebody133-ubody` RGB. `tests/test_identities.py` checks each
   order against the `bgr_to_rgb` of the local `_base_` chain of each config. No sidecar writer checks the order.
2. **Configs write sizes as (w, h).** "256x192" is H 256 and W 192. mmpose `codec.input_size` and
   mmdeploy `onnx_config.input_shape` write `(192, 256)`. Each identity holds the true
   `input_height` and `input_width`. `onnx_input_shape(h, w)` of `exporter/worker/export_fp32.py`
   gives `(w, h)` to mmdeploy. The RTMW 256x192 ONNX input is `[N, 3, 256, 192]`. The real RTMW
   export confirmed it ([ADR-0019](0019-rtmw-real-export-sidecar-contract.md)).
   `tests/test_identities.py` and `tests/test_rtmw.py` check the pairs against the configs.
3. **Pose families are export only (D6).** The rule is in
   [Export-only families](../../pipeline/REPORT_CONTRACT.md#export-only-families-d6-0058). The four
   pose families set `{"accuracy": False, "performance": False, "sidecar": False}` until skellybench
   supports pose scoring
   ([RTMW open items](../../rtmw/README.md#open-items)). The sidecar rule is in
   [ADR-0050](0050-no-sidecar-while-spec-pending.md). A reused pose fp16 artifact has no model report,
   so the run cannot check it against its fp32 parent. Use `--force` to export both again.
4. **RTMO is in the matrix (D26).** `rtmo-coco17-body7` has the sizes `t` (416x416) and `s`, `m`, `l`
   (640x640). `--pose` selects it ([Flags](../../Readme.md#flags)). The image bakes its four
   checkpoints from `mmdeploy-convert/download_files.py` ([ADR-F5VE](F5VE-docker-image.md)).
5. **RTMO keeps its in-graph NMS.** There is no NMS cut for RTMO. The masked-score step and the
   raw-export steps are the rules of [ADR-0060](0060-rtmo-masked-score.md).
6. **RTMO artifact contract.** `rtmo/contract.py` checks every new and reused artifact:
   - input `input`, float32, `[B, 3, H, W]`, all dimensions static, `H` and `W` of the identity;
   - outputs `dets` `[B, Q, 5]` and `keypoints` `[B, Q, 17, 3]` in this order, float32, static `B`;
   - `Q` is the in-graph NMS row count and can be dynamic. Only this family has a dynamic row axis;
   - the last axis of `dets` and the keypoint axis can be unknown. When known, they must be 5 and 17.
     The last axis of `keypoints` must be 3;
   - the node `/masked_score/Concat`, and `onnx.checker` with `full_check`.

   The SimCC families keep static batch and bin axes ([RTMW](../../rtmw/README.md#artifact-contract),
   [RTMPose](../../rtmpose/README.md#artifact-contract),
   [DWPose](../../dwpose/README.md#artifact-contract) artifact contracts).
7. **RTMO sidecar content.** `rtmo/sidecar.py` builds it for a later round. No run writes it now
   ([ADR-0050](0050-no-sidecar-while-spec-pending.md)). The full content is
   [`rtmo-coco17-body7.yaml`](../rtmo-coco17-body7.yaml). `tests/test_rtmo.py` compares it with the
   builder. The main rules are:
   - `role: [object_detector, pose_estimator]` and `pose.estimator_type: bottom_up`.
   - `decode.selection: none`. `confidence_threshold_default: 0.1` (upstream `score_thr`) removes
     the near-zero row and the masked rows. There is no `max_detections`.
   - `input`: `normalization: none`, `color_format: bgr`,
     `resize: {method: fit, pad_value: 114, interpolation: linear}` with no `pad_position`,
     `rounding`, `preserve_aspect_ratio` or `crop_policy`. `fit` is the full-frame `cv2.warpAffine`
     of mmpose `BottomupResize` to the fractional fit size.
8. **RTMW SimCC sidecar.** `rtmw/sidecar.py` omits the family-level SimCC `shape`, because the bin
   counts depend on the size. The crop policy omits `pad_value` (spec default zero).
9. **Open items** are in the
   [RTMO items](../../rtmo/README.md#items-for-the-full-rtmo-implementation).

## Reason

Later entries changed these rules: the ids ([ADR-0039](0039-keypoint-model-id-format.md)),
RTMO in the matrix ([ADR-0025](0025-pose-export-only-and-rtmo.md), against the sidecar-only rule of
[ADR-0020](0020-rtmo-sidecar-contract.md)), no pose sidecar
([ADR-0040](0040-rtmo-model-only-sidecar-switch.md), [ADR-0050](0050-no-sidecar-while-spec-pending.md))
and the masked score ([ADR-0060](0060-rtmo-masked-score.md)). The cutover
([ADR-0033](0033-partial-p8-cutover.md)) moved the config tests to `tests/test_identities.py`. It
removed the sidecar-writer refusal and the `pipeline.json` fallback. The superseded entries
keep the reasons.

## Evidence

The evidence stays in [ADR-0019](0019-rtmw-real-export-sidecar-contract.md) (the real RTMW export),
[ADR-0020](0020-rtmo-sidecar-contract.md) (the RTMO-M probe, `fit` against the letterbox) and [ADR-0025](0025-pose-export-only-and-rtmo.md).

## Not repeated

- Do not use `affine_person_crop` for RTMO. RTMO is bottom-up and has no person box.
- Do not use `selection: nms` for RTMO. The RTMO excerpt of the spec does not match this export.
- Do not fix RTMO with a different letterbox `rounding`. `cv2.resize` with pad differs from
  `cv2.warpAffine` also at an integer scale.
- RTMO normalization is not ImageNet. The input is raw 0 to 255 BGR.
- `Config.fromfile` on a config that imports `mmpretrain` needs `import_custom_modules=False` when
  you only read values.
