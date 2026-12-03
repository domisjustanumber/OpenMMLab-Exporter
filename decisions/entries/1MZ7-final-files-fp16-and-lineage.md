# 1MZ7 — Final files: export root, fp16 conversion, lineage and determinism

**Status:** accepted, 2026-12-02 (exporter guide, phase 2a step 5; unattended session).

## Decision

1. **Export root.** The export root is `exports/`. The files of each family go to its sidecar folder
   under it, in the storage layout of the spec (`FOLDER` of the adapter):
   - `yolox-person`: `exports/detectors/object_detectors/yolox-person/`;
   - `rtmw-wholebody133`: `exports/detectors/keypoint_detectors/rtmw/wholebody133/`.

   Git ignores the ONNX files (`*.onnx`). Git tracks the lineage file and, later, the sidecar.
2. **fp16.** The fp16 file is
   `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` of the fp32
   file of the same size and batch, with onnxconverter-common 1.16.0. The inputs and the outputs
   stay float32. After the conversion, the exporter removes all `value_info` of the graph. It makes
   no other change after the conversion.
3. **Batches.** Each verification batch 1, 2, 3 and 6 is its own static export from the container.
   The command of the chain makes all of them with one commit and the same settings.
4. **Lineage.** `openmmlab_exporter.export.chain.write_lineage` writes `lineage.json` in the sidecar
   folder of each family. It has one record for each ONNX file, with the values of "Lineage" in the
   exporter guide. The export tool, the opset and the IR version come from the file. `published` is
   `null` until the batch-conversion check of phase 2b gives the published form.
5. **Determinism.** `uv run python -m openmmlab_exporter.export.chain exports <scratch>` exports all
   files into a scratch folder that must not exist, then into the export root. It stops when a
   SHA-256 differs. It writes the lineage only when all hashes are equal.

## Reason

- Items 1 and 4: the exporter guide puts each published file in the folder of its sidecar, and the
  lineage in a tracked file that the writer code reads, beside the sidecar.
- Item 2: the guide asks to record how the fp16 file is made. The converter keeps the float32 I/O of
  the fp32 graph. The graph changes of [ADR-NE8G](NE8G-yolox-constant-priors.md) make the YOLOX fp16
  file valid with no Cast repair, and the RTMW file needed none.
- Item 2, `value_info`: the converter runs shape inference and writes `value_info`. Some entries are
  1-D int64 shape vectors of length 3 (the batch). The skellytracker `static-batch-v1` conversion
  then fails its strict shape check at each batch other than 3 (user, 2026-12-03, after the
  comparison with the shipped files). The old exporter on `main` removed `value_info` for the same
  reason. A runtime infers the shapes again, so the removal does not change the computation.
- Item 4: the guide says not to choose the published form before the batch-conversion verdict, but
  the lineage table has `published`. `null` keeps the record true until phase 2b.

## Evidence

- The chain command of item 5, one run on 2026-12-03 with the image `df-626f75c0e9cd`: 16 files
  (2 families x 4 batches x 2 precisions), each SHA-256 equal in the scratch export and in the
  export root. The records of the two `lineage.json` files give the hashes.
- [`final_files_check.py`](../scripts/final_files_check.py), one run, skellytracker ONNX Runtime
  1.30.0:

  | Check | Result |
  |---|---|
  | SHA-256 and size of each file against its lineage record | 16 of 16 equal |
  | fp16 nodes on the CPU EP, `cuda` and `trt-rtx`, `yolox-person` `m` b1, b2, b3, b6 | 0 and 0 for each file |
  | fp16 nodes on the CPU EP, `cuda` and `trt-rtx`, `rtmw-wholebody133` `l-256` b1, b2, b3, b6 | 0 and 0 for each file |
  | `static-batch-v1`, b3 to b1, b2 and b6, `rtmw-wholebody133` fp32 and fp16 | converts; max abs diff against b3 0.0 |
  | `static-batch-v1`, b3 to b1, b2 and b6, `yolox-person` fp32 and fp16 | fails the strict shape check at `/Where` (the zero of [ADR-CD9M](CD9M-yolox-argmax-person-score.md), open) |
- Each file: producer `pytorch` 2.0.0, opset 18, IR version 8 (the lineage records).
- Before the `value_info` removal, `static-batch-v1` also failed on both fp16 files, and the
  `rtmw-wholebody133` fp16 file failed only for that reason. The removal does not change an output:
  b3 fp16 before and after, max abs diff 0.0 on the CPU EP and on `cuda` (one random input, scratch
  check).
