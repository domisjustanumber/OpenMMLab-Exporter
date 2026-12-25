# 9KJ9 — Sidecar writer with source version 1.2.0-alpha.1 and the unannotated points of a fit

**Status:** superseded by [XT22](XT22-sidecar-writer-with-format-2-0-0-alpha-2.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-6HJD](6HJD-sidecar-writer-with-format-2-0-0-alpha-1.md) in full. Items 1 and 8
change. Item 9 is new. The other items are the kept rules of 6HJD.

## Decision

1. **Writer (changed).** `uv run python -m openmmlab_exporter.sidecar.writer exports <published batch>`
   writes `<model_id>.yaml` in the sidecar folder of each family under the export root
   ([ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md) item 1). Nobody writes a sidecar by hand.
   - The family fields are plain values in `openmmlab_exporter/families/<family>/sidecar.py`. The
     intake of the family gives the upstream evidence of each value.
   - The input and output names, dtypes and shapes come from the published ONNX files.
   - `schema_version` is the quoted string `"2.0.0-alpha.1"`, the current version of `model-sidecars`
     in `formats.toml` of skellyspecs. `source` is
     `{name: openmmlab-exporter, version: 1.2.0-alpha.1}`. `source.version` is the version of the package
     in `pyproject.toml` ([ADR-V01K](V01K-third-commits-of-the-more-models-pass.md) item 3).
   - The writer writes LF line ends, then runs `sidecar_refs.py --write` and `--check` of the
     skellyspecs checkout. A failed check stops the command.
2. **Published form.** When the batch-conversion check gives `converts`, the published form is b3.
   The writer first sets `published` in each `lineage.json`: `true` for b3, `false` for b1, b2 and
   b6. The writer refuses a lineage record with `published: null`.
3. **Input B.** `uv run python -m openmmlab_exporter.sidecar.inputs exports <coco folder> handover`
   writes `batch/inputs/<size>.npy` of each payload, from `preprocess_image` of the skellytracker
   package on the sidecar. The items are the first 6 images of the standard parity set; for a
   top-down keypoint detector, the first person of the first 6 images with a person.
4. **Payload folder.** The payload of each `model` bundle is
   `handover/model-<model_id>@openmmlab-exporter/`, with the fields file
   `handover/model-<model_id>@openmmlab-exporter.fields.json` beside it.
   `uv run python -m openmmlab_exporter.sidecar.fields exports handover <verdict> <batch_conversion>`
   writes the fields file from the lineage. Git tracks the payload and the fields file, except
   `batch/inputs/` and `parity/*.npz`.
5. **`rtmw-wholebody133` keypoint block.**
   - `point_names` come from `keypoint_info` of mmpose `configs/_base_/datasets/coco_wholebody.py`.
     The `landmark_schema` is the registered `COCO_WholeBody`.
   - The one skeleton `wholebody` has 130 edges: the 65 links of `skeleton_info` in their order,
     then 65 face edges, an exporter choice: the iBUG 300-W 68-point outlines of dlib v19.24
     `render_face_detections.h` (secondary) on `face-0` to `face-67`. Each closed outline has its
     closing edge after its other edges.
   - The `overlay` names `wholebody`, has `keypoint_color` `[0, 183, 235]` and four parts with
     explicit edges: `body` (the first 25 links, `[0, 200, 83]`), `face` (the 65 face edges,
     `[255, 255, 255]`), `left_hand` (links 26 to 45, `[0, 130, 200]`) and `right_hand` (links 46 to
     65, `[255, 82, 82]`).
6. **`yolox-person` decode.** `min_score: 0.7` is the host default of `post.object.decode`, not an
   upstream key. `clamp_boxes` is `false`. The sidecar has no `min_box_size`.
7. **Kept user rulings.** Row D8 of `yolox-person` (the upstream keeps a score `>=` `score_thr`;
   the spec keeps a score `>` the threshold) is `out of scope`, with no proposal. User ruling of
   2026-11-06, OpenMMLab-Exporter ADR-8QD0 item 3
   ([permalink](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/96da6e69eedfe5978f133f29d8b6a76c7bf25392/decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)),
   confirmed for the rebuild on 2026-12-08.
8. **License blocks (changed).** The `license` blocks are the result of the license research of 2026-11-06,
   as the package sidecars `yolox-person` 0.1.0 and `rtmw-wholebody133` 0.4.0 hold them. The
   rebuild checked the dataset lists against the training configs on 2026-12-03 and did not read
   the license pages again. The user accepted this on 2026-12-08.
   A family has one block for all its sizes: the union of the datasets of each size. This applies to
   the two RTMPose families. The user accepted it on 2026-12-25.
9. **Fit record (new).** `fit` of each score map has the key `unannotated_points`. It is empty for
   `rtmw-wholebody133` and `rtmpose-coco17-body7`. It is `[neck, hip]` for `rtmpose-halpe26`
   ([ADR-3BPD](3BPD-halpe-val-for-the-halpe26-score-map.md) item 2). A landmark schema with one group gets
   no `groups` in its score map. The writer writes no YAML alias.

## Reason

- Item 1: the new bytes need a new `source.version`. The pass adds families and sizes. The user chose the
  number.
- Item 9: skellyspecs ADR-741C requires the list and refuses `groups` for a schema with one group.
- The other items: the reasons of 6HJD.

## Consequences

- The tracked sidecars of `rtmw-wholebody133` and `yolox-person` have only the sizes that are exported
  (`m`, `l-256`, `l-384`, and `m`) until the export of the new sizes. The exporter hands over no sidecar
  before that.
- When `2.0.0` is released, export the sidecars again with that value.

## Evidence

- `tests/test_exports.py` loads the tracked sidecars in skellytracker. `tests/test_sidecar_writer.py`
  checks items 1, 2, 4, 5 and 9.
