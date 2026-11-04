# rtmo: the RTMO body7 adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `rtmo-coco17-body7` (sizes t, s, m, l). It is export only (D6):
it exports fp32 and fp16 artifacts. It has no accuracy pass and no performance pass. For now it is also
model only: the pipeline writes no sidecar for it (decision 0050). `capabilities` is
`{"accuracy": False, "performance": False, "sidecar": False}`. `sidecar.py` still builds the sidecar
content for a later round. The model report uses its `decode_params`, and `tests/test_rtmo.py` checks
it against `decisions/rtmo-coco17-body7.yaml`.

The id has the form `{family}-{keypoints}-{training}` (decision 0039): family `rtmo`, keypoint output
`coco17`, training dataset `body7`. The COCO-only RTMO model is the default model of `coco17`, so the
body7 models need the training token. The sidecar folder is
`exports/detectors/keypoint_detectors/rtmo/coco17/`.

The contract is in [ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md) and in the docstring of `contract.py`. The in-graph NMS stays in the
graph ([ADR-0060](../decisions/entries/0060-rtmo-masked-score.md)).
There is no NMS cut.

## The masked score (decision 0060)

The mmdeploy graph gives wrong rows at batch > 1: each row of another batch item becomes a copy of
anchor 0 with its real score. It also gives the pad row a real score at every batch size. The raw export
has a host step for this: `onnx_convert.masked_score.fix_masked_score` puts the masked score of each row
in the score column of `dets`. Those rows then score 0, and the score threshold of the decode removes
them. On the CPU, the rows of one image are the same at batch 1, 2 and 3. On CUDA, small numeric
differences can change which of two overlapping boxes the NMS keeps, also at batch 1. The step does
not change the run time.
The contract needs the node `/masked_score/Concat`.

The steps of a raw export are `mmdeploy_export`, `masked_score` and `specialize_batch`.

## Items for the full RTMO implementation

These items are open. This package does not solve them.

1. **NMS caps.** The in-graph NMS keeps at most 50 rows for each image (`keep_top_k=50`) and 200
   boxes (`max_output_boxes_per_class=200`). The caps do not change the top 20 rows, so they do not
   change COCO keypoint AP. They drop rows only on crowded images: 4 (t) and 2 (m) images of 500 had
   more than 50 rows (decision 0060). A host change of the caps for crowded scenes is not made.
2. **Dynamic rows.** The row axis `Q` is dynamic. This conflicts with the rule of static shapes. The
   contract in `contract.py` allows it for this family only. The skellybench predictions format and
   the throughput timing must handle a variable row count.
3. **fp16.** The fp16 graph keeps the `NonMaxSuppression`, with float16 thresholds. Decision 0060
   checked the rows of fp16 batch 2 and 3 against fp16 batch 1.
4. **The `fit` text of the spec.** The detailed `input.resize` section of the skellytracker spec does
   not describe `fit` yet (open work, [ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)). The sidecar declares `fit` as 0020 measured it.
5. **Pose scoring.** OKS AP on COCO-17 keypoints in skellybench, and a source tool
   (`tools/test.py` with the bottom-up pipeline) are not available.

Other open points:

- The model configs keep the backbone `init_cfg` URL of upstream. RTMO has no separate backbone
  checkpoint in the manifest.
- Decision 0020 exported only RTMO-M at 640. The four RTMO checkpoints are now in the published image
  `df-dcab32049439` (decision 0025). The P8 re-export of 2026-10-21 exported all four sizes (t, s, m and
  l) at batch 1, 2 and 3, in fp32 and fp16 (decision 0035), without the masked-score step. The next run
  exports them again, because the export key changed (decisions 0039 and 0060).
