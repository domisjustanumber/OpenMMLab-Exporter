# V0K7 — The writers and the host use the sidecar vocabulary of skellytracker 88WQ, GKD1 and G3FA

**Status:** accepted, 2026-11-12 (the landed spec at skellytracker `139d965`; the re-export request of the skellytracker spec session).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

The sidecar writers of `yolox-person` and `rtmw-wholebody133` and the host code use the names of the
landed sidecar spec: skellytracker ADR-88WQ (one name for each concept), ADR-GKD1 (no
`keypoint.requires_object_detector`) and ADR-G3FA (`affine_crop` takes an ROI). There is no alias.

1. **yolox-person writer.** The `object` block holds `classes: [person]` and `decode`. The decode
   keys are `box_space` and `min_score`. `class_id_base`, `person_class_id` and `is_person_only` go.
   The graph keeps only head class 0 ([ADR-Y7JK](Y7JK-yolox-person-argmax-score.md)), so the model has
   one class with the class index 0. The sidecar writes no `keep_classes`.
2. **rtmw-wholebody133 writer.** The role is `keypoint_detector`. The `keypoint` block holds
   `estimator_type`, `geometry`, `landmark_schema`, `point_names`, `skeletons`, `decode` and
   `overlay`. The overlay has `parts`, each with `edges` and `edge_color`. `requires_object_detector`
   goes. `input.resize.method` is `affine_crop`.
3. **NMS decoder.** `onnx_runtime.decode_nms.NmsDecoder` follows the class filter of
   `post.object.decode` (shared step 1). The class of a candidate is its model class index: the
   rounded `class_field` value, the class axis of `[B, Q, C]` scores, or 0 with no class source.
   The decoder takes `object.classes` as `classes`, and `None` gives one class. It drops an index
   outside `[0, C)`, a gap (`null`) and a class that `keep_classes` does not name. It returns
   `class_indices`. It refuses the removed or renamed keys (`box_scale`,
   `confidence_threshold_default`, `class_id_base`, `class_id_map`, `is_person_only`,
   `person_class_id`). `onnx_decode()` of an adapter can give `classes`; `pipeline.decoders` passes
   it on.
4. **rtmdet-person decode block.** The accuracy decoder reads this block, so it uses the new names:
   `box_space`, `min_score` and `classes: [person]`, with no class fields. The ONNX results do not
   change: the regression test of the decoder gives the previous boxes, scores and class indexes bit
   for bit. Its draft sidecar layout does not change ([ADR-8QD0](8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).
5. **Host crop.** `onnx_runtime.preprocess` accepts only `method: affine_crop`. The new
   `affine_crop_roi_geometry` makes the crop of an ROI `(c_x, c_y, w, h, rotation)` with the steps of
   the landed text. `affine_crop_geometry` turns a box into its ROI with rotation 0 and calls it. The
   box result is bit for bit the result before this entry. The functions `affine_person_crop`,
   `affine_crop_geometry` and `unproject_affine` keep their names, because the spec names them in
   `external_impl` and `verified_against` ([open work](../open-work.md), "skellytracker names").
6. **Hand-over.** `pipeline/handover.py` uses the new section IDs (`post.object.*`,
   `post.keypoint.*`, `pre.resize.affine_crop`) and the new mode paths under `object.decode`. A
   `roi` case of `pre.resize.affine_crop` runs through `affine_crop_roi_geometry`. `keep_classes` is
   a presence mode.
7. **Deferred families.** The draft writers of `rtmpose-halpe26`, `dwpose-wholebody133-ubody` and
   `rtmo-coco17-body7` do not change ([ADR-8QD0](8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).

## Reason

- The spec is normative. skellytracker ADR-88WQ removed the old names with no alias, before `2.0.0`
  is released. A writer with the old names writes an invalid sidecar.
- The landed examples carry these changes as forced edits. The new writer output equals each
  example, so each example can land again with no edit.
- The vector files of the host sections have new names and new cases. The host must run them
  under the new section IDs.

## Evidence

- `uv run pytest`: all tests pass. The NMS vector test holds a literal copy of the 23 numeric cases
  of `vectors/post.object.selection.nms.yaml` (skellytracker `139d965`), and each passes in float32
  and in float64.
- `export_all.py --handover` for both families (no export): the batch check gives `converts` for
  both. Each vector run passes. yolox-person: `pre.resize.letterbox` 8 pass, `pre.normalize` 1,
  `post.object.selection.nms` 14 (9 `not used`). rtmw-wholebody133: `pre.resize.affine_crop` 28 pass
  (12 box geometry, 5 ROI geometry, 10 inverse, 1 border; 6 `not used`), `pre.normalize` 1,
  `post.keypoint.decode.simcc` 15, `post.unprojection` 2.
- The draft sidecars of both families are byte-identical to the examples of skellytracker `139d965`
  (`specs/model-sidecar/examples/detectors/`), with the same ONNX SHA-256 values.

## Alternatives rejected

- Keep the old names in the host decoder as aliases: ADR-88WQ allows no alias, and an alias lets an
  old block pass with no error.
- Rename the host functions to the new section names: the spec cites the old function names. A
  rename needs a skellytracker change at the same time.

## Open work

[open-work.md](../open-work.md)
