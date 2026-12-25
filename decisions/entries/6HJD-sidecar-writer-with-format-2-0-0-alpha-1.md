# 6HJD — Sidecar writer with format version 2.0.0-alpha.1

**Status:** superseded by [9KJ9](9KJ9-sidecar-writer-source-version-1-2-0-alpha-1.md), 2026-12-25 (user; no PR).

This entry supersedes [ADR-6RNS](6RNS-sidecar-writer-source-version-1-1-0.md) in full. Item 1
changes: `schema_version` is `2.0.0-alpha.1` and `source.version` is `1.1.1-alpha.1`. The other items are the
kept rules of 6RNS.

## Decision

1. **Writer (changed).** `uv run python -m openmmlab_exporter.sidecar.writer exports <published batch>`
   writes `<model_id>.yaml` in the sidecar folder of each family under the export root
   ([ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md) item 1). Nobody writes a sidecar by hand.
   - The family fields are plain values in `openmmlab_exporter/families/<family>/sidecar.py`. The
     intake of the family gives the upstream evidence of each value.
   - The input and output names, dtypes and shapes come from the published ONNX files.
   - `schema_version` is the quoted string `"2.0.0-alpha.1"`, the current version of `model-sidecars`
     in `formats.toml` of skellyspecs. `source` is
     `{name: openmmlab-exporter, version: 1.1.1-alpha.1}`. `source.version` is the version of the package
     in `pyproject.toml` ([ADR-GE97](GE97-skellytracker-from-github-and-the-declared-format-version.md) item 3).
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
8. **License blocks.** The `license` blocks are the result of the license research of 2026-11-06,
   as the package sidecars `yolox-person` 0.1.0 and `rtmw-wholebody133` 0.4.0 hold them. The
   rebuild checked the dataset lists against the training configs on 2026-12-03 and did not read
   the license pages again. The user accepted this on 2026-12-08.

## Reason

- Item 1: skellyspecs gives the version of the sidecar format, and only the recorded pre-releases of
  `2.0.0` are valid until its release (skellyspecs ADR-YA05, rule `V-format.versioning-1`). No field
  of the two sidecars changes: the changelog rows after the last hand-over change no sidecar field.
- The new bytes need a new `source.version`. It is a pre-release, because the check of skellyspecs
  refuses a final release that writes a pre-release format.
- The other items: the reasons of 6RNS.

## Consequences

- The ONNX files do not change. The hand-over payloads of the landed bundles stay as they are.
- When `2.0.0` is released, export the sidecars again with that value.

## Evidence

- `tests/test_exports.py` loads the two sidecars in skellytracker. `tests/test_sidecar_writer.py`
  checks items 1, 2, 4 and 5.
