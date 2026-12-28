# 5D61 — Final files, float32 nodes in the RTMPose fp16 files, and an export root that changes only after two equal exports

**Status:** accepted, 2026-12-28 (item 5: the coordinating session, under the request of the user to fix the findings of the
code review; items 1 to 4: kept from ADR-CQ20, where the user decided the float32 nodes of item 2; no PR).

This entry supersedes [ADR-CQ20](CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md) in full. Only item 5
changes. Items 1 to 4 are the kept rules of CQ20. No exported file changes.

## Decision

1. **Export root.** The export root is `exports/`. The files of each family go to its sidecar folder under it, in the
   storage layout of the spec (`FOLDER` of the adapter). Git ignores the ONNX files (`*.onnx`). Git tracks the lineage
   file and the sidecar.
2. **fp16.** The fp16 file is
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
4. **Lineage.** `openmmlab_exporter.export.chain.write_lineage` writes `lineage.json` in the sidecar folder of
   each family. It has one record for each ONNX file, with the values of "Lineage" in the exporter guide. The export tool,
   the opset and the IR version come from the file. `fp16_conversion.settings` has the `node_block_list` of the size.
   `published` is `null` until the batch-conversion check gives the published form.
5. **Determinism (changed).** `uv run python -m openmmlab_exporter.export.chain exports <scratch> [<family> ...]` exports the
   files two times into the scratch folder, which must not exist. It compares each SHA-256. When one differs, it stops, and the
   export root does not change. When all are equal, it moves the files of the second export into the export root. The lineage
   file of each family goes last.

## Reason

- Item 5: before, the second export went directly into the export root. A failure then left files there that did not agree with
  the lineage, and the last good files were gone. The SHA-256 check of the sidecar refused such files, but only a new export
  could replace them.
- Items 1 to 4: the reasons and the evidence of [ADR-CQ20](CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md).

## Consequences

- The scratch folder needs space for the two exports. All families are 19 GB for one export. It keeps the first export.
- The Consequences section of [ADR-SJ87](SJ87-the-repeated-checks-are-in-the-package.md) describes the old order.

## Evidence

`tests/test_export_chain.py` runs the command on made models, with no container. When one file of the second export differs,
each file of the export root keeps its bytes. When all are equal, the files and the lineage are the new ones. The two tests fail
with the old code. No full export ran with the new order. The SHA-256 of each of the 200 files in `exports/` is still that of its
lineage.
