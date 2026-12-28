# CQ20 — Final files, and float32 nodes in the fp16 files of the RTMPose families

**Status:** superseded by [5D61](5D61-the-export-root-changes-only-after-two-equal-exports.md), 2026-12-28 (the coordinating session; no PR). Was: accepted, 2026-12-25 (user: "Yes, fix RTMPose in every size, leave YOLOX unchanged",
and "Yes, fix those three and leave the other 11 unchanged").

This entry supersedes [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md) in full. Items 2 and 4 change. The other items are the kept rules of 1MZ7.

## Decision

1. **Export root.** The export root is `exports/`. The files of each family go to its sidecar folder under it, in the
   storage layout of the spec (`FOLDER` of the adapter). Git ignores the ONNX files (`*.onnx`). Git tracks the lineage
   file and the sidecar.
2. **fp16 (changed).** The fp16 file is
   `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` of the fp32 file of the same size
   and batch, with onnxconverter-common 1.16.0. The inputs and the outputs stay float32.
   - `rtmpose-coco17-body7` and `rtmpose-halpe26`, each size: the call also has `node_block_list`, with the nodes `Pow`,
     `ReduceSum` and `Pow_1` of `/head/mlp/mlp.0` and of `/head/gau/ln` (`FP16_NODE_BLOCK_LIST` of the adapter). These
     6 nodes stay float32.
   - `rtmpose-coco17-body7` size `t`, and `rtmpose-halpe26` sizes `t` and `x`: one more node stays float32
     (`FP16_SIZE_BLOCK_LIST` of the adapter). It is
     `/backbone/stage<n>/stage<n>.1/blocks/blocks.0/conv1/activate/Sigmoid`, with n = 1 for `t` and n = 2 for `x`.
   - `rtmw-wholebody133` and `yolox-person` have no such lists. The box decode of `yolox-person` stays float16.
   - The export stops when a name of a list is not in the graph, because the converter ignores such a name.
   - After the conversion, the exporter removes all `value_info` of the graph. It makes no other change.
3. **Batches.** Each verification batch 1, 2, 3 and 6 is its own static export from the container. The command of the
   chain makes all of them with one commit and the same settings.
4. **Lineage (changed).** `openmmlab_exporter.export.chain.write_lineage` writes `lineage.json` in the sidecar folder of
   each family. It has one record for each ONNX file, with the values of "Lineage" in the exporter guide. The export tool,
   the opset and the IR version come from the file. `fp16_conversion.settings` has the `node_block_list` of the size.
   `published` is `null` until the batch-conversion check gives the published form.
5. **Determinism.** `uv run python -m openmmlab_exporter.export.chain exports <scratch> [<family> ...]` exports the files
   into a scratch folder that must not exist, then into the export root. It stops when a SHA-256 differs. It writes the
   lineage only when all hashes are equal.

## Reason

- Item 2, RTMPose: the two ScaleNorm layers of the head sum squares. The sum passes the largest fp16 value, 65504, in 8 of
  the 14 models, and half of that value in 4 more. The user accepted the overflow test with the limit 32752 (skellyspecs
  ADR-D5SZ). The output of the fp16 files changes, so the user decided it.
- Item 2, each size: 2 of the 14 models pass without the change. All sizes have one recipe.
- Item 2, the `Sigmoid` node: with only the ScaleNorm nodes in float32, the 99th percentile of the confidence difference
  between fp16 and fp32 on the `cuda` EP is over the limit 0.02 of `score-map-fit-v1` (step 9) in these 3 sizes. A size
  that fails must not have a score map, and a SimCC model must have one in each size. The other 11 sizes pass, so
  their files do not change. The spec names no EP for step 9. On `trt-rtx` the 3 sizes also pass without this node.
- Item 2, YOLOX: no value is near the limit ([ADR-A51A](A51A-yolox-overflow-test-and-fp16-comparison-on-17-parity-images.md)).
  The user kept the files.
- Item 2, `value_info`, and items 1 and 3 to 5: the reasons of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md).

## Evidence

- [The numbers of each size](../evidence/CQ20-fp16-checks-of-the-rtmpose-files.md), with the scripts, the tool versions and the runs:
  - [`fp16_scale_norm_check.py`](../scripts/fp16_scale_norm_check.py): the largest value is 16326 to 766761 with the default
    settings, and 209 to 876 with the settings of item 2. All 14 models pass.
  - [`fp16_node_check.py`](../scripts/fp16_node_check.py): in each of the 3 sizes, the node of item 2 is the only `Sigmoid` node
    of its stage that reduces the difference by more than 10%.
  - [`topdown_score_map_fit.py`](../scripts/topdown_score_map_fit.py), full fit set, `cuda`: the 99th percentile of the 3 sizes
    goes from 0.0287, 0.0414 and 0.0203 to 0.0078, 0.013 and 0.0095.
- Each float16 tensor has a twin in the fp32 file, with the default settings and with the settings of item 2.
- After the change for the 3 sizes, the SHA-256 of each other file of the two families is equal to the SHA-256 before it.
- The chain command of item 5, one run for each of the two RTMPose families, with the image `df-626f75c0e9cd`: 2 x 56 files,
  each SHA-256 equal in the two exports.
- `tests/test_export_chain.py` checks that only the RTMPose families have the lists, that only the 3 sizes have the
  `Sigmoid` node, and that an unknown name stops the conversion.
