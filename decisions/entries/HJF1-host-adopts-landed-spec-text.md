# HJF1 — The host code follows the landed crop, SimCC and normalize text

**Status:** accepted, 2026-11-09 (user).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry supersedes [ADR-H1EF](H1EF-host-code-passes-all-section-vectors.md) in full. Items 1,
2 and 5 change. Items 7 to 9 are new. The section text is skellytracker `0631470`.

1. **Scope (changes H1EF item 1).** The host code of `onnx_runtime` must pass every numeric vector
   case of each spec section that the `yolox-person` and `rtmw-wholebody133` sidecars use. This
   includes the cases of modes that these families do not use. The sections are
   `pre.resize.letterbox`, `pre.resize.affine_person_crop`, `pre.normalize`,
   `post.det.selection.nms`, `post.pose.decode.simcc` and `post.unprojection`.
2. **Normalize (changes H1EF item 2).** `onnx_runtime/preprocess.py` `make_normalizer` has the
   modes `none`, `unit_float`, `imagenet` and the `custom` object, the channel order of
   `color_format`, `normalization_by_precision` (`resolve_normalization`) and the input dtype. An
   override value must be a spec mode string. The host names `imagenet_bgr` and `imagenet_rgb` stay
   valid only as the top-level normalization. The new `compute_dtype` gives the pixel dtype of the
   resize (skellytracker ADR-XH1J). It refuses a `uint8` input with a `compute_dtype` other than
   `uint8` (`V-pre.normalize-3`). Without `compute_dtype`, the function does not change.
3. **Unprojection.** `onnx_runtime/unprojection.py` has the inverse of each resize method
   (`letterbox`, `stretch`, `fit`, `none`, `affine_person_crop`) and the box scales. It adds no `0.5`
   offset (skellytracker ADR-G79P).
4. **NMS decode.** `onnx_runtime/decode_nms.py` `NmsDecoder` does the steps of
   `post.det.selection.nms` and the shared steps of `post.det.decode` for the `nms` mode. The
   [Sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes) section
   states the options.
5. **Vector runs (changes H1EF item 5).** `pipeline/handover.py` sends each case to the host
   function that runs it, also the `resize` parameter of a `pre.normalize` case and the
   `post.pose.decode.simcc` cases. `CannotExpress` stays only for an unknown function or an unknown
   parameter.
6. **No change for the existing callers.** The defaults do not change. With the rtmdet-person
   `decode_params()`, the decoder gives bit-identical boxes, scores and class ids, and the letterbox
   does not change. Thus the full COCO val2017 pass of
   [When you change a decoder](../../rtmdet_person/DECODE_RULES.md#when-you-change-a-decoder),
   step 2, is not run for this change.
7. **Affine crop.** `affine_crop_geometry` follows the float32 steps of `M` (skellytracker
   ADR-3S5G): `cv2.getAffineTransform` of three float32 point pairs. The inverse is the float64
   inverse of that `M`. `AffineCropMeta.scale_x` and `scale_y` are the diagonal of `M`, not
   `T_w / crop_w` and `T_h / crop_h`.
8. **SimCC decode.** The new module `onnx_runtime/simcc.py` `decode_simcc` does the 2D decode of
   skellytracker ADR-03PH: raw values, the lowest bin on a tie, the score rule, bins `-1` for a score
   `<= 0`, and the NaN rule. Only the hand-over vector runs use it. `build_decoder` still refuses
   `simcc`.
9. **Input dtype.** The rtmw writer refuses an `int8` graph input (`V-common.input-2`, skellytracker
   ADR-XH1J). An output can still be `int8` (`V-common.outputs-2`).

## Reason

- The skellytracker responses of 2026-11-09 ask for the float32 host crop and a new vector run of
  each section on the current text.
- Item 1 of H1EF and its reasons stay: the spec rule is per section, and a partial section stays an
  open question.
- The bit-identical decode keeps the accuracy evidence of the rtmdet-person passes valid.

## Consequences

- The rtmw crops change by up to 1 grey level ([ADR-6A8S](6A8S-affine-crop-matrix-evidence.md)
  G3). Thus the rtmw input B and the hand-over files must be made again.
- The evidence scripts that call the host crop (for example `affine_crop_matrix_check.py`, gate
  G2) give other numbers on a rerun. They do not change. Their entries stay valid at their commit.
- The consequences of H1EF about the `[B, Q, C]` tie order, the decode time and the
  `letterbox_geometry` copy stay.

## Evidence

- The host agrees with the landed modules:
  - crop: the float32 `M` equals the mmpose `M` bit for bit on 38220 persons
    ([ADR-6A8S](6A8S-affine-crop-matrix-evidence.md));
  - SimCC score rule: [ADR-VB67](VB67-simcc-score-rule-bundle-rerun.md) and
    [ADR-0053](0053-pose-sidecar-parity-runs.md);
  - normalize: [ADR-21VF](21VF-rtmw-normalize-reference-check.md) and
    [ADR-YR3X](YR3X-normalize-reference-swap.md);
  - letterbox, NMS and unprojection: [ADR-3NNK](3NNK-yolox-reference-swap.md).
- A read-only run of `pipeline.handover.run_vectors` against the vector files of skellytracker
  `0631470` (2026-11-09) passes every numeric case:
  - `yolox-person`: letterbox 26 of 26 and its inverse 26 of 26, `pre.normalize` 17 of 17,
    `post.det.selection.nms` 24 of 24, `post.unprojection` 30 of 30;
  - `rtmw-wholebody133`: `affine_crop_geometry` 14 of 14, `unproject_affine` 9 of 9,
    `affine_person_crop` 1 of 1, `pre.normalize` 17 of 17, `post.pose.decode.simcc` 15 of 15,
    `post.unprojection` 30 of 30.
  - Before the change: `affine_crop_geometry` 7 of 14, `pre.normalize` 16 of 17, and no SimCC run.
- The new crop equals the landed `reference/pre_resize_affine_person_crop.py` on 20000 random boxes:
  0 differences in `M`, the centre, the size and the inverse.
- Tests: `test_onnx_runtime.py`, `test_normalize_vectors.py`, `test_simcc.py`, `test_handover.py`
  and `test_rtmw.py`. The rtmdet bit-identity test of `test_decode_nms.py` still passes.

## Alternatives rejected

- Keep the exact-math crop. It fails 7 forward cases, and the landed text forbids it.
- Use the landed SimCC module only for parity, with no host decode. The vector run of the section
  then has no result.
