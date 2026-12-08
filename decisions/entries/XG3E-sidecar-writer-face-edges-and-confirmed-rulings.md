# XG3E — Sidecar writer, published form and hand-over payload, with the face edges and the overlay

**Status:** superseded by [6RNS](6RNS-sidecar-writer-source-version-1-1-0.md), 2026-12-08 (branch main). Was: accepted, 2026-12-08 (user).

This entry supersedes [ADR-7KRR](7KRR-sidecar-writer-and-hand-over-payload.md) in full. Item 5
changes. The other items are the kept rules of 7KRR.

## Decision

1. **Writer.** `uv run python -m openmmlab_exporter.sidecar.writer exports <published batch>`
   writes `<model_id>.yaml` in the sidecar folder of each family under the export root
   ([ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md) item 1). Nobody writes a sidecar by hand.
   - The family fields are plain values in `openmmlab_exporter/families/<family>/sidecar.py`. The
     intake of the family gives the upstream evidence of each value.
   - The input and output names, dtypes and shapes come from the published ONNX files.
   - `schema_version` is the quoted string `"2.0.0"`. `source` is
     `{name: openmmlab-exporter, version: 1.0.0}` ([ADR-2JE8](2JE8-skellytracker-path-source-and-folders.md)).
   - The writer writes the file with LF line ends. Then it runs `sidecar_refs.py --write` and
     `--check` of the skellyspecs checkout. A failed check stops the command.
2. **Published form.** When the batch-conversion check gives `converts`, the published form is b3.
   The writer first sets `published` in each `lineage.json`: `true` for the b3 files, `false` for the
   b1, b2 and b6 files. The writer refuses a lineage record with `published: null`.
3. **Input B.** `uv run python -m openmmlab_exporter.sidecar.inputs exports <coco folder> handover`
   writes `batch/inputs/<size>.npy` of each payload. The tensors come from `preprocess_image` of the
   skellytracker package on the sidecar. The items are the first 6 images of the standard parity
   set; for a top-down keypoint detector, the first person of the first 6 images with a person.
4. **Payload folder.** The payload of each `model` bundle is
   `handover/model-<model_id>@openmmlab-exporter/`. The fields file is
   `handover/model-<model_id>@openmmlab-exporter.fields.json`, beside the payload folder.
   `uv run python -m openmmlab_exporter.sidecar.fields exports handover <verdict> <batch_conversion>`
   writes it from the lineage. Git tracks the payload and the fields file, except
   `batch/inputs/` (preprocessed dataset pixels) and the array files `parity/*.npz`. The bundle holds
   these files.
5. **`rtmw-wholebody133` keypoint block (changed).**
   - `point_names` come from `keypoint_info` of mmpose `configs/_base_/datasets/coco_wholebody.py`.
     The `landmark_schema` is the registered `COCO_WholeBody`, whose point names equal the upstream
     names.
   - The one skeleton `wholebody` has 130 edges: the 65 links of `skeleton_info`, in their order,
     then 65 face edges. The face edges are an exporter choice: the iBUG 300-W 68-point outlines of
     dlib v19.24 `render_face_detections.h` (secondary) on `face-0` to `face-67`. Each closed outline
     has its closing edge after its other edges. The upstream defines no face link.
   - The `overlay` names the skeleton `wholebody` and has `keypoint_color` `[0, 183, 235]` and four
     parts with explicit edges: `body` (the first 25 links, `[0, 200, 83]`), `face` (the 65 face
     edges, `[255, 255, 255]`, the color of the face points in the mmpose metainfo), `left_hand`
     (links 26 to 45, `[0, 130, 200]`) and `right_hand` (links 46 to 65, `[255, 82, 82]`).
   - The block equals the package sidecar `rtmw-wholebody133` 0.4.0 (old ADR-DQ8A items 1-3).
6. **`yolox-person` decode.** `min_score: 0.7` is the host default of `post.object.decode`. It is
   not an upstream key. The writer writes it out. `clamp_boxes` is `false`. The sidecar has no
   `min_box_size`.
7. **Kept user rulings.** Row D8 of `yolox-person` (the upstream keeps a score `>=` `score_thr`;
   the spec keeps a score `>` the threshold) is `out of scope`, with no proposal. User ruling of
   2026-11-06, OpenMMLab-Exporter ADR-8QD0 item 3
   ([permalink](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/96da6e69eedfe5978f133f29d8b6a76c7bf25392/decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).
   The user confirmed it for the rebuild on 2026-12-08.
8. **License blocks.** The `license` blocks are the result of the license research of 2026-11-06 of
   this exporter, as the package sidecars `yolox-person` 0.1.0 and `rtmw-wholebody133` 0.4.0 hold
   them. The rebuild checked the dataset lists against the training configs on 2026-12-03. It did not
   read the license pages again. The user accepted this on 2026-12-08.

## Reason

- Items 1 and 3: the guide requires writer code. The package is the ONNX host, so its
  preprocessing makes input B.
- Item 2: Publishing in `validation-and-publishing.md` of skellyspecs requires it.
- Item 4: the guide asks the exporter to choose the folder. Input B holds image pixels.
- Item 5: with no face edge and no overlay, a viewer shows the 68 face points with no line and the
  parts with no color. The skellytracker session accepted the face edges and the overlay as exporter
  choices with a cited source in the landed version 6. The 7KRR form removed them with no gain.
- Item 6: `min_score` is host policy; the upstream has no such step.
- Item 7: the property and the spec text of row D8 did not change since the ruling.
- Item 8: some license pages are behind bot walls. The rebuild changes no training data.

## Consequences

- The skeleton has edges that no upstream file gives. The intake marks them as exporter choices.

## Evidence

- `tests/test_sidecar_writer.py` checks items 1, 2 and 4 on a small family, and the edge counts and
  the overlay parts of item 5.
- The block of item 5 equals the `keypoint` block of the package sidecar `rtmw-wholebody133.yaml` of
  the skellytracker checkout (a Python comparison, 2026-12-08).

## Alternatives rejected

- **The 65 upstream links and no overlay (7KRR item 5):** a viewer regression with no gain.
