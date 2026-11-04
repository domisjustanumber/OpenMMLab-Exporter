# 0025 — Pose families are export only; RTMO joins the matrix

**Status:** accepted, 2026-10-21 (plan D6, D26, sections 7 and 8); superseded by [5MH4](5MH4-pose-family-contracts.md), 2026-11-04 (main). Code: `rtmw/`, `rtmo/`
(`adapter.py`, `contract.py`, `export.py`, `identity.py`, `sidecar.py`), `pipeline/orchestrator.py`.
Extends [0020](0020-rtmo-sidecar-contract.md): RTMO is no longer a sidecar-only family.
See also [`rtmw/README.md`](../../rtmw/README.md) and [`rtmo/README.md`](../../rtmo/README.md).
The open items 1 (NMS caps) and 3 (fp16) are answered by [0060](0060-rtmo-masked-score.md), 2026-10-29.
The in-graph NMS stays, and a host step fixes the rows at batch > 1.

## Decision

### Export only (D6)

- The pose families `rtmw-wholebody` and `rtmo-body7` are export only. They make fp32 and fp16
  artifacts and the sidecar. They have no accuracy pass, no performance pass and no model report,
  until skellybench has pose support.
- An adapter declares this with `capabilities = {"accuracy": False, "performance": False}`. The run
  summary tells why the reports are missing.
- The old statement that RTMW ONNX AP is "not evaluated" ([0010](0010-validation-split.md)) is now a
  rule of the architecture, not a gap of one module.
- Pose scoring needs OKS AP on keypoints in skellybench, a keypoint predictions format, a choice of
  metric (COCO-17 body or COCO-WholeBody 133) and a source of person boxes (plan section 11).

### RTMO in the matrix (D26)

- RTMO is the family `rtmo-body7`, with four sizes: `t` (416x416) and `s`, `m`, `l` (640x640)
  (`rtmo/identity.py`). `--pose` selects it with RTMW ([0026](0026-cli-changes.md)).
- The contract of 0020 applies: in-graph NMS (`selection: none`), `fit` resize, `normalization: none`,
  BGR, outputs `dets` and `keypoints`. There is no NMS cut for RTMO.
- The four checkpoints are in `mmdeploy-convert/download_files.py`. The image workflow
  ([0030](0030-published-image-workflow.md)) bakes them, one layer for each file.

### The dynamic-row contract (plan section 7)

`rtmo/contract.py` checks every new and reused artifact:

- input `input`, float32, `[B, 3, H, W]`, all dimensions static, with the size of the identity;
- outputs `dets` `[B, Q, 5]` and `keypoints` `[B, Q, 17, 3]`, float32, static `B`;
- `Q` is the number of rows that the in-graph NMS keeps. It can be dynamic. This family is the only one
  that may have a dynamic row axis;
- the last axis of `dets` and the keypoint axis can be unknown in a graph from the exporter (0020
  measured `[1, -1, -1]`). When known, they must be 5 and 17. The last axis of `keypoints` must be 3;
- `onnx.checker` with `full_check` accepts the model.

This is an exception to the prompt rule "static shape on every input and output" (prompt section
6.16). RTMW keeps the static rule for the batch and the bin axes; its keypoint axis is symbolic in the
real export ([0019](0019-rtmw-real-export-sidecar-contract.md), plan P5).

## Reason

- The pose scoring tools do not exist in skellybench yet. Reports that cannot be scored would be
  empty, so the architecture writes none.
- RTMO has its NMS in the graph (0020), so its row count depends on the image. A static-shape rule
  would force a cap on the rows, and [0008](0008-cut-nms-tail.md) measured that such caps lose AP on
  RTMDet-person-medium (−0.0114).

## Evidence

- 0020: the real RTMO-M 640x640 graph has `dets` `[1, -1, -1]` and `keypoints` `[1, -1, 17, 3]`.
- Plan P5: real RTMW m exports at batch 1 and 3 pass the contract. Batch 1 is bit-identical to the
  0019 export.
- Plan P5a: the contract accepts the real RTMO-M probe graph of 0020.

## Open items (not solved here)

These are the items for a full RTMO implementation (`rtmo/README.md`, plan section 8):

1. **NMS caps.** The in-graph NMS uses the mmdeploy post-processing settings. 0007 found that
   `base_static.py` sets defaults (`pre_top_k=5000`, `max_output_boxes_per_class=200`). Check the caps
   on the RTMO graph before the first accuracy pass, and decide again between in-graph NMS and a cut
   ([0008](0008-cut-nms-tail.md)).
2. **Dynamic rows.** The skellybench predictions format and the throughput timing must handle a
   variable row count.
3. **fp16.** The fp16 conversion of a graph with an in-graph `NonMaxSuppression` node is not tested.
4. **The `fit` text of the spec.** The detailed `input.resize` section of the skellytracker spec does
   not describe `fit` yet (0020).
5. **Pose lineage.** Without model reports, a reused RTMW or RTMO fp16 cannot be checked against its
   fp32 parent. `--force` exports both again (plan section 11).
6. **RTMO t, s and l exports.** Only RTMO-M was exported before (0020). The four RTMO checkpoints are
   in the published image `df-dcab32049439` (11 weights, [0032](0032-rtmw-l-config-pairing-and-backbones.md)).
   The full pose re-export of P8 exports all four sizes ([0033](0033-partial-p8-cutover.md)).
