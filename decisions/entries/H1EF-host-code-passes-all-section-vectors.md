# H1EF — The host code passes every numeric vector case of each sidecar section

**Status:** accepted, 2026-11-06 (user: "implement the missing modes in our host code"); superseded by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main).

## Decision

1. **Scope.** The host code of `onnx_runtime` must pass every numeric vector case of each spec
   section that the `yolox-person` and `rtmw-wholebody133` sidecars use. This includes the cases of
   modes that these families do not use. The sections are `pre.resize.letterbox`,
   `pre.resize.affine_person_crop`, `pre.normalize`, `post.det.selection.nms` and
   `post.unprojection` (skellytracker `8351b7f`).
2. **Normalize.** `onnx_runtime/preprocess.py` `make_normalizer` has the modes `none`,
   `unit_float`, `imagenet` and the `custom` object, the channel order of `color_format`,
   `normalization_by_precision` (`resolve_normalization`) and the input dtype. An override value must
   be a spec mode string. The host names `imagenet_bgr` and `imagenet_rgb` stay valid only as the
   top-level normalization.
3. **Unprojection.** The new module `onnx_runtime/unprojection.py` has the inverse of each resize
   method (`letterbox`, `stretch`, `fit`, `none`, `affine_person_crop`) and the box scales. It adds
   no `0.5` offset (skellytracker ADR-G79P).
4. **NMS decode.** `onnx_runtime/decode_nms.py` `NmsDecoder` does the decode steps of
   `post.det.selection.nms` and the shared steps of `post.det.decode` for the `nms` mode: the three
   input layouts, `box_format`, `box_scale`, the class mapping, `class_agnostic`, the spec tie
   order, `post_nms_top_k`, the unprojection, the clamp and `min_box_size`. The
   [Sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes) section
   states the options.
5. **Vector runs.** `pipeline/handover.py` sends each case to the host function that runs it.
   `CannotExpress` stays only for an unknown function or an unknown parameter.
6. **No change for the existing callers.** The defaults do not change. With the rtmdet-person
   `decode_params()`, the decoder gives bit-identical boxes, scores and class ids. Thus the full COCO
   val2017 pass of
   [When you change a decoder](../../rtmdet_person/DECODE_RULES.md#when-you-change-a-decoder),
   step 2, is not run for this change. The AP cannot move when the detections are bit-identical.

## Reason

- The rule of the spec ("If a section has test vectors, your host implementation must pass them
  first") is per section. A host that passes all cases of a section removes the question of a
  partial section.
- The exporter guide asks for the reference implementations of the letterbox, the normalization and
  the NMS.
- The bit-identical decode keeps the accuracy evidence of the rtmdet-person passes valid.

## Consequences

- The vector runs of the hand-over give `pass` for all numeric cases of both families. The
  consequence of [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) about `fail` runs and their
  explanation in the intake no longer applies. The other rules of ADR-3Y2Y stay.
- For class scores `[B, Q, C]` (a host layout that no family uses), the spec tie order (row, then
  class) replaces the class-first order of the ONNX output. When equal scores meet at the
  `post_nms_top_k` limit, this changes which detections stay.
- The decode of rtmdet-person does more NumPy work: more array copies, and `np.lexsort` with
  `np.searchsorted` in place of one stable `argsort`. The postprocess stage time
  ([ADR-W9RE](W9RE-fps-and-stage-timings.md)) can increase by about 0.05 ms for each batch on CPU.
  This cost is accepted. No rule sets a time limit for the decode.
- `letterbox_geometry` in `onnx_runtime/unprojection.py` repeats the letterbox geometry of
  `onnx_runtime/preprocess.py`. A test keeps the two equal.

## Evidence

- Code: `onnx_runtime/preprocess.py`, `onnx_runtime/unprojection.py`, `onnx_runtime/decode_nms.py`,
  `pipeline/handover.py`. Tests with literal copies of the vector cases and their case ids:
  `tests/test_normalize_vectors.py`, `tests/test_unprojection.py`,
  `tests/test_decode_nms_vectors.py`, `tests/test_handover.py`.
- Bit identity on CPU: `tests/test_decode_nms.py`
  `test_rtmdet_decode_params_give_the_previous_result_bit_for_bit` compares the decoder with a copy
  of the decoder of commit `344fd8f`.
- Bit identity on CPU and CUDA (2026-11-06, ONNX Runtime 1.31.0, NumPy 2.5.4):
  [`host_decoder_regression_check.py`](../scripts/host_decoder_regression_check.py) compares the
  decoder and the normalizer of `344fd8f` with the new code. Inputs: rtmdet `decode_params()` at
  320 and 640, the yolox decode block, confidence 0.0, `None` and 0.3, four tie modes, letterbox and
  6-tuple metas, `pipeline.decoders.build_decoder` and `make_normalizer`. Result: 1808 checks, 0
  differences of boxes, scores, class ids, normalized tensors and dtypes. The same run shows the
  `[B, Q, C]` tie change on 2 of 2 images with ties, on CPU and on CUDA.
- A read-only run of `pipeline.handover.run_vectors` against the vector files of skellytracker
  `8351b7f` (2026-11-06): `yolox-person` letterbox 26 of 26, letterbox inverse 26 of 26,
  `pre.normalize` 12 of 12, `post.det.selection.nms` 24 of 24, `post.unprojection` 30 of 30;
  `rtmw-wholebody133` `pre.resize.affine_person_crop` 15 of 15, `pre.normalize` 12 of 12,
  `post.unprojection` 30 of 30. Before the change: `pre.normalize` 5 of 12,
  `post.det.selection.nms` 13 of 24, `post.unprojection` 21 of 30
  ([ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md)).

## Alternatives rejected

- Record the `fail` runs with an explanation in the intake. The question of a partial section stays
  open.
- Ask a skellytracker session to change the rule. It delays the hand-over, and the host code still
  has no reference implementation.
