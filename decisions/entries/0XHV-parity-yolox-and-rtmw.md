# 0XHV — Parity of yolox-person m and rtmw-wholebody133 l-256, and the reference files

**Status:** evidence, 2026-12-03 (exporter guide, phase 2b; unattended session).

## Decision

The parity run is [`parity_reference.py`](../scripts/parity_reference.py), with the upstream side
[`parity_upstream.py`](../scripts/parity_upstream.py) in the export container. The ONNX host is the
skellytracker package on the CPU EP (`create_detector`, the export root as the user root). The run
writes `parity/` of each payload of [ADR-7KRR](7KRR-sidecar-writer-and-hand-over-payload.md).

## Gates

These gates were set before the run of the Evidence section.

| Quantity | Gate | Kind and source |
|---|---|---|
| Preprocessed input, `yolox-person` (Parity, step 4) | max abs difference 0 for each image | pass gate; parity.md step 4 ("expect 0") |
| Preprocessed input, `rtmw-wholebody133` | the crop of the package warp matrix, warped with the OpenCV of the container, equals the upstream crop (difference 0) for each person. The difference of the two OpenCV builds is recorded with its maximum. | pass gate for the crop geometry; parity.md step 4 (a cause outside both) |
| Export error (step 3) | recorded: raw outputs on the candidate rows (score above `nms.score_threshold`), and the final boxes and scores | measurement |
| `yolox-person` final boxes and scores (step 5) | the check of step 3 of "The gate on the reference files" (parity.md), with `final_limit` = the export error in the final quantity: the upstream decode of the ONNX outputs on the upstream tensors against the upstream finals, `box` in model-input pixels | pass gate; the numeric floor of step 1 (the change that the export error causes in the same quantity) |
| `rtmw-wholebody133` keypoints (step 5) | `{bins: 1, outlier_fraction: 0.15}`: the median over the persons of the outlier fraction | pass gate; the default of parity.md |
| `raw_limit` | `yolox-person`: boxes 0.05 and scores 0.0001 (fp32), 1.0 and 0.002 (fp16); `rtmw-wholebody133`: 0.01 for each SimCC output | parity.md defaults; the session checks them |

**Replaced gate.** A draft run of the same scripts on 2026-12-03 used `final_limit` = the export
error of the raw outputs (fp16: box 0.623 model-input px, score 0.015). With that gate, `yolox-person`
fp16 failed on one image: `made_resize_1001x751_from_1000`, one box 4.31 source px from the upstream
box, with the tolerance 0.97 source px. The box has the same score (0.8818). The fp16 scores make a
near tie, and the NMS keeps a neighbour anchor. The raw export error cannot show a change of the NMS
winner. The upstream decode of the fp16 ONNX outputs gives the same change. Thus the gate is now the
export error in the final quantity, as step 5 of Parity compares each result with the change that the
export error causes in the same quantity.

## Images and branches

- The 13 images of the standard parity set (`parity-images.yaml`, `stop_gap: true`). For
  `rtmw-wholebody133`, the persons are the annotations of the list rule (Parity, step 2).
- At 640, no image of the set gives a downscale or a scaled size with a fraction. Three made images
  (`resize` with `INTER_AREA`, `MADE` of the script) give: downscale with a fraction below 0.5
  (`1001x751`, scaled height 480.1598), downscale with a fraction above 0.5 (`1001x669`, 427.7323),
  upscale with a fraction of exactly 0.5 (`256x101`, 252.5).
- The set gives an upscale (612 and 320 px), portrait and landscape images, odd pad gaps (427, 181),
  two images with no person, and images with many persons. For `affine_crop`: boxes at each image
  edge (border pixels) and tall and wide boxes.
- Branches that no real image reaches: a SimCC score `<= 0` (a missing keypoint), a tie and a NaN.
  The package tests of skellytracker cover them.
