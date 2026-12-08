# 7KRR — Sidecar writer, published form and hand-over payload

**Status:** superseded by [XG3E](XG3E-sidecar-writer-face-edges-and-confirmed-rulings.md), 2026-12-08 (branch v2). Was: accepted, 2026-12-03 (exporter guide, phase 2b; the user asked to pack new versions on
2026-12-03; unattended session).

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
2. **Published form.** The batch-conversion check gave `converts` for both families on 2026-12-03.
   Thus the published form is b3. The writer first sets `published` in each `lineage.json`: `true`
   for the b3 files, `false` for the b1, b2 and b6 files. The writer refuses a lineage record with
   `published: null`. This replaces `null` of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md)
   item 4 with the value of the check.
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
5. **`rtmw-wholebody133` keypoint block.** `point_names` and `skeletons` come from `keypoint_info`
   and `skeleton_info` of mmpose `configs/_base_/datasets/coco_wholebody.py`. The one skeleton
   `wholebody` has the 65 upstream links and no other edge. The sidecar has no `overlay`. The
   `landmark_schema` is the registered `COCO_WholeBody`, whose point names equal the upstream names.
6. **`yolox-person` decode.** `min_score: 0.7` is the host default of `post.object.decode`. It is
   not an upstream key. The writer writes it out. `clamp_boxes` is `false`. The sidecar has no
   `min_box_size`.
7. **Kept user rulings.** These user rulings of the old exporter apply to the rebuilt intakes. The
   old log records them, and the rebuild does not change the property:
   - Row D8 of `yolox-person` (the upstream keeps a score `>=` `score_thr`; the spec keeps a score
     `>` the threshold) is `out of scope`, with no proposal. User ruling of 2026-11-06, OpenMMLab-Exporter
     ADR-8QD0 item 3
     ([permalink](https://github.com/domisjustanumber/OpenMMLab-Exporter/blob/96da6e69eedfe5978f133f29d8b6a76c7bf25392/decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).
8. **License blocks.** The `license` blocks are the result of the license research of 2026-11-06 of
   this exporter, as the package sidecars `yolox-person` 0.1.0 and `rtmw-wholebody133` 0.4.0 hold
   them. The rebuild checked the dataset lists against the training configs on 2026-12-03. It did not
   read the license pages again.

## Reason

- Items 1 and 3: the guide requires writer code for each sidecar and for input B. The package is
  the ONNX host, so the package preprocessing makes input B and the parity tensors.
- Item 2: Publishing in `validation-and-publishing.md` of skellyspecs requires b3 when the verdict is
  `converts`, and `published: false` for each other file of the check.
- Item 4: the guide asks the exporter to choose the folder and to record it. Input B holds image
  pixels, and the array files are copies of the bundle.
- Item 5: the upstream defines no face link. An edge that no upstream source gives would be a value
  with no evidence. The overlay is optional.
- Item 6: the upstream has no final confidence step, and `min_score` is host policy.
- Item 7: the property and the spec text of row D8 did not change since the ruling.
- Item 8: some license pages are behind bot walls. The rebuild changes no training data.

## Consequences

- The scope of the rebuild has one size for each family ([ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md)).
  The package sidecars have 6 sizes (`yolox-person`) and 5 sizes (`rtmw-wholebody133`). A landing of
  these bundles as they are removes the other sizes from the package.
- The new ONNX bytes change each sidecar hash. The package sidecars and the pinned `sidecar_sha256`
  of each built-in pipeline that uses them must change at landing.
- The user must confirm item 7 and item 8 for the rebuild.

## Evidence

- Batch-conversion check, 2026-12-03, `intake_gate.py batch` of skellytracker
  `62c8b3fed9a87fdd3b6dbf6491a3aaf1a4ee7704`: `converts` for `yolox-person` and
  `rtmw-wholebody133`. The reports are `batch/report.json` of each payload.
- The upstream names and links: a read of the mmpose config in the image `df-626f75c0e9cd` on
  2026-12-03. The 133 names equal the points of `COCO_WholeBody.yaml` of the package, in order.
- `tests/test_sidecar_writer.py` checks items 1, 2 and 4 on a small family.
