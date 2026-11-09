# 0053 — Parity runs of five pose sidecar proposals (2026-10-25 and 2026-10-26)

**Status:** evidence, 2026-10-26; used by [HJF1](HJF1-host-adopts-landed-spec-text.md), 2026-11-09 (main) · **Scripts:** `scripts/pose_parity*.py`,
`scripts/affine_crop_arithmetic_parity.py`, `scripts/normalize_arithmetic_*.py`,
`scripts/simcc_score_rule_*.py`, `scripts/pose_decode_flip_test_parity*.py`,
`scripts/heatmap_decode_refinement_parity*.py` · **Data:** COCO val2017 person instances, COCO-WholeBody
v1.0 val, interim fp32 batch-1 ONNX files (made outside the pipeline, not in `exports/`).

This entry uses ASD-STE100 Simplified Technical English.

## Question

Five skellytracker spec change proposals of this exporter need a parity run (part 5 of each proposal,
skellytracker `specs/exporter-guide/sidecars/workflow/parity.md`). Does the sidecar path (the reference
file of each proposal) give the output of the upstream code, under gates that were set before each run?
The proposals are `affine-crop-arithmetic`, `normalize-arithmetic`, `simcc-score-rule`,
`pose-decode-flip-test` and `heatmap-decode-refinement`.

## Method

- The upstream side runs only in containers: mmpose v1.3.2 in `domscott/openmmlab-exporter:df-dcab32049439`
  (Halpe26, DWPose, RTMW) and ViTAE-Transformer/ViTPose `c050ed2` in the local scratch image
  `vitae-keycheck:scratch` (ViTPose 25 points, ViTPose++). That image has no committed recipe.
- The host side runs the interim ONNX files with ONNX Runtime 1.31.0 on the host GPU (CUDA provider,
  TF32 on) and the reference file of each proposal. The interim files come from
  `scripts/interim_vitpose_export.py` and from an mmpose export script that is committed with the new
  adapters.
- Each proposal folder has a `gates.json` that was written before its run. No gate changed after a run.
- The scripts load the reference files from the local, untracked `plans/` folder. They record the
  SHA-256 of each file. The run used these versions: affine `26ccb39f`, flip test `179e766a`, heatmap
  `84b1d337`, SimCC `14305a21`, normalize `534ba6fe` (most steps; `2d19f610` after a docstring-only
  change at 02:06Z on 2026-10-26).

## Result

| Proposal | Gates that decide the property | Other gates | Result under its `gates.json` |
|---|---|---|---|
| `simcc-score-rule` (Halpe26 m-256, m-384; DWPose m, l-384; RTMW m, x-384) | Decode-only check: 0 of 11160240 float32 values differ | AP within 7.9e-4 of upstream (gate 0.005); all gates pass on 6 runs | pass (2D decode; the 3D rule did not run) |
| `normalize-arithmetic` (ViTPose 25 points, ViTPose++) | G1, G2 pass | G4 to G6 pass | pass |
| `affine-crop-arithmetic` (6 gated runs) | Geometry, crop, tensor and Inverse gates pass on all runs | G5 fails on the two ViTPose runs only | fail |
| `pose-decode-flip-test` (5 families) | G7 to G10 bit-exact against both upstreams | G3 and G11 fail on the two ViTPose families only | fail |
| `heatmap-decode-refinement` (2 ViTPose families) | Gate 3: cells and scores equal at every point (max 1.32e-4 px) | Gate 4 score clause fails | fail |

- **Cause of the ViTPose failures.** ONNX Runtime 1.31.0 on CUDA does not give equal outputs for two
  calls with the same input on the two ViT graphs (0 of 318 repeats bit-equal, up to 1.75e-3). The SimCC
  graphs and the CPU provider repeat bit for bit. A fused kernel of the graph optimization causes it.
  `SessionOptions.use_deterministic_compute = True` with TF32 on gives bit-equal repeats on both ViT
  graphs. `use_tf32 = 0` does not. The failing gates take the export error from one call, so the noise
  of a second call is outside the bound.
- **Heatmap gate 4 has a second cause.** TF32 makes the input-tensor difference of 4.77e-7 (host form
  against the ViTAE order) about 500 times larger. With deterministic compute, the host form still
  fails on 3 of 11 worst crops. A sound gate for a new run is `E + I` (I: the input effect in the same
  session).
- **OpenCV.** OpenCV 4.5.4 (exporter image) and 5.0.0 (host) give different crops for a bit-equal warp
  matrix: 0 of 318 equal, up to 6 levels. An emulation of the OpenCV 4.x fixed-point warp (1/32 px)
  matches 4.5.4 on 64 of 64 crops.
- **TF32 and SimCC.** With TF32 on, the SimCC export error is large (RTMW x-384 up to 3.91). With
  `use_tf32 = 0` it falls below 3.6e-3. The decode-only check and the AP gate carry the SimCC evidence.

## Consequences

- The user parked the two ViTPose families on 2026-10-26. The ViTPose content of the shared proposals
  and the whole `heatmap-decode-refinement` and `normalize-arithmetic` proposals moved out of the
  skellytracker scan. A rerun of the ViTPose rows needs new gates set before the run.
- After that split, the reference files in `plans/` are not the files that the run used. To reproduce
  the run, the harness needs the pre-split copies. A rerun against the trimmed files needs a change of
  the harness. Both are later changes.
- A result for the reduced scope (the non-ViTPose families) needs a rerun with a new `gates.json` for
  that scope.
