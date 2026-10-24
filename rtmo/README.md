# rtmo: the RTMO body7 adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `rtmo-coco17-body7` (sizes t, s, m, l). It is export only (D6):
it exports fp32 and fp16 artifacts. It has no accuracy pass and no performance pass. For now it is also
model only: the pipeline writes no sidecar for it (decision 0050). `capabilities` is
`{"accuracy": False, "performance": False, "sidecar": False}`. `sidecar.py` still builds the sidecar
content for a later round. The model report uses its `decode_params`, and `tests/test_rtmo.py` checks
it against `notes/decisions/rtmo-coco17-body7.yaml`.

The id has the form `{family}-{keypoints}-{training}` (decision 0039): family `rtmo`, keypoint output
`coco17`, training dataset `body7`. The COCO-only RTMO model is the default model of `coco17`, so the
body7 models need the training token. The sidecar folder is
`exports/detectors/keypoint_detectors/rtmo/coco17/`.

The contract is in decision 0020 and in plan sections 7 and 8. The in-graph NMS stays in the graph.
There is no NMS cut.

## Items for the full RTMO implementation

These items are open. This package does not solve them.

1. **NMS caps.** The in-graph NMS uses the settings of mmdeploy. Decision 0007 found that
   `base_static.py` sets defaults (`pre_top_k=5000`, `max_output_boxes_per_class=200`). The deploy
   config of mmdeploy for RTMO sets `pre_top_k=2000` and `keep_top_k=50`, and the deploy configs here
   inherit them. Decision 0008 measured -0.011 AP from such caps on RTMDet-person-medium. Check the
   caps on the RTMO graph before the first accuracy pass. Decide again between the in-graph NMS and a
   cut.
2. **Dynamic rows.** The row axis `Q` is dynamic. This conflicts with the rule of static shapes. The
   contract in `contract.py` allows it for this family only. The skellybench predictions format and
   the throughput timing must handle a variable row count.
3. **fp16.** fp16 conversion of a graph with an in-graph `NonMaxSuppression` node is not tested.
4. **The `fit` text of the spec.** The detailed `input.resize` section of the skellytracker spec does
   not describe `fit` yet (decision 0020, Open). The sidecar declares `fit` as 0020 measured it.
5. **Pose scoring.** OKS AP on COCO-17 keypoints in skellybench, and a source tool
   (`tools/test.py` with the bottom-up pipeline) are not available.

Other open points:

- The model configs keep the backbone `init_cfg` URL of upstream. RTMO has no separate backbone
  checkpoint in the manifest.
- Decision 0020 exported only RTMO-M at 640. The four RTMO checkpoints are now in the published image
  `df-dcab32049439` (decision 0025). The P8 re-export of 2026-10-21 exported all four sizes (t, s, m and
  l) at batch 1, 2 and 3, in fp32 and fp16 (decision 0035).
