# 0059 — `yolox-person` artifacts against the `onnx_sdk` graphs of rtmlib and skellytracker

**Status:** evidence, 2026-10-28 (limits confirmed by the user, 2026-10-28); used by [Y7JK](Y7JK-yolox-person-argmax-score.md), 2026-11-12 (main) · **Script:**
`scripts/yolox_onnx_sdk_parity.py parity` (SHA-256 `90fd9ec295b317fd34330e3bb82fe3087eee75cf532f0ed4d3ebd4c8c7dce4f9`,
the file of this commit) · **Data:** 12 COCO val2017 images, the 36 artifacts of
[0058](0058-yolox-person-export-only.md), the six `onnx_sdk` zips (hashes in 0058).

This entry uses ASD-STE100 Simplified Technical English.

## Question

Do the 36 `yolox-person` artifacts (sizes n to x, b1 to b3, fp32 and fp16) give the outputs of the
`onnx_sdk` graphs that rtmlib and skellytracker use? This is parity evidence. It is not a D5 accuracy
comparison and not a full evaluation.

## Method

- **Run:** 2026-10-28, 20:00Z to 20:03Z, on the host GPU (RTX 3070, driver 610.88). ONNX Runtime
  1.31.0 with `CUDAExecutionProvider` and `onnx_runtime.providers.provider_options("cuda")`, plus an
  explicit `use_tf32`. Each session calls `ort.preload_dlls()` first. onnx 1.23.2, numpy 2.5.4, OpenCV
  5.0.0, Python 3.14.2.
- **Command:** `uv run python notes/decisions/scripts/yolox_onnx_sdk_parity.py parity --zips-dir <the six
  zips> --out <scratch folder>`.
- **Images:** COCO val2017 `000000000885`, `000000000872`, `000000090891`, `000000114049`,
  `000000193926`, `000000215259`, `000000301563`, `000000318138`, `000000396863`, `000000404839`,
  `000000474344` and `000000491130`. Six are landscape and six are portrait, so the letterbox pads on
  both axes, and the batches 1, 2 and 3 are all full.
- **Preprocess:** one function for both graphs: a keep-ratio resize with one ratio `min(H/h, W/w)`, the
  mmcv rounding `int(x * ratio + 0.5)`, `cv2.INTER_LINEAR`, a top-left paste on a 114 canvas, BGR, no
  mean and no std. rtmlib truncates the size (`int(x * ratio)`), so rtmlib can differ by 1 px of resize.
- **Upstream side:** a local locator (`TopK <- Squeeze <- ReduceMax <- Mul`) adds the pre-NMS boxes
  `[1, A, 4]` and the 80-class scores `[1, A, 80]` as outputs of each `onnx_sdk` graph. The graph also
  keeps `dets` and `labels`. Batch 1.
- **Our side:** b1 against the upstream graph, anchor by anchor. b2 and b3 against b1, row by row.
- **Noise floor:** each graph runs in two sessions with TF32 on and one session with TF32 off.

## Result

All limits pass on all six sizes. The fp32 gates use TF32 off. The fp16 gates use both TF32 modes.

| Check | Limit (user, 2026-10-28) | Largest measured |
|---|---|---|
| fp32 b1 against `onnx_sdk`: \|Δscore\| | ≤ 2e-5 | 6.0e-6 (n) |
| fp32 b1 against `onnx_sdk`: \|Δbox\| | ≤ 0.01 px | 2.2e-3 px (n) |
| fp32 b1 against `onnx_sdk`: anchors with a score ≥ 0.3, per image | equal | equal on all 72 image-size pairs |
| fp32 b1 against `onnx_sdk`: NMS boxes above 0.3 (upstream rows with `labels == 0`; host NMS at IoU 0.65 on class 0) | count within ±1; IoU distance of matched boxes ≤ 1e-4 | count equal; 3.1e-6 |
| fp32 b2 and b3 against b1: \|Δscore\|, \|Δbox\| | ≤ 2e-5, ≤ 0.01 px | 4.3e-6, 1.02e-3 px |
| fp16 b2 and b3 against b1: anchors with a score ≥ 0.3 | differ by ≤ 1 per image | 1 (s and m, one image each) |
| fp16 b2 and b3 against b1: \|Δscore\| | ≤ 2e-2 | 9.2e-3 (TF32 off), 1.25e-2 (TF32 on) |
| fp16 against fp32 (b1, b2, b3): anchors with a score ≥ 0.3 | differ by ≤ 1 per image | 1 (s and m) |
| fp16 against fp32: NMS boxes above 0.3 | count within ±1; IoU distance of matched boxes ≤ 0.05 | count equal; 0.0194 |
| fp16: `inf` or `NaN` in `boxes` or `scores` | none | none (largest box value 875) |

Data, not gates:

- **fp16 against fp32, \|Δscore\|:** at most 0.022 (n).
- **fp16 boxes:** background anchors with a score near 0 differ by up to 16 px (n). Anchors with a score
  ≥ 0.3 differ by at most 3.7 px (x, TF32 on). Thus no fp16 box limit applies.
- **TF32:** TF32 on against TF32 off moves the boxes of one graph by 0.64 to 5.4 px and the scores by up
  to 1.5e-2. The `onnx_sdk` graphs move by the same amount. With TF32 on, the s fp32 count against
  `onnx_sdk` differs by 1 on one image. Thus the fp32 gates need TF32 off.
- **Run to run:** two TF32-on sessions gave bitwise-equal outputs on all 42 graphs.
- **Class 0:** on all six sizes and all images, no anchor has a top class other than 0 with a top score
  ≥ 0.01. No `onnx_sdk` detection has `labels != 0`. The largest score of classes 1 to 79 is 2.8e-6 to
  5.8e-6. Thus the class-0 cut of 0058 changes no detection above `score_thr`.
- **Weights:** the cls, reg and obj head convs of each published fp32 b1 artifact are bitwise equal to
  the `onnx_sdk` graph, on all six sizes. Each other float tensor is within 4.8e-7 of a tensor of the
  same shape (the BN fold of another torch version).
- **cuDNN:** fp16 sessions with TF32 off write cuDNN frontend messages "No execution plans support the
  graph" to stderr (1201 lines). ORT uses other kernels. The outputs are finite and pass the limits.

## Review

An independent script recomputed sizes t and x (3 images; fp32 b1, fp16 b1, fp32 b3; CUDA with TF32
off and on, and CPU). It found the same tensors and confirmed each value that it checked. It found an
exact match where the largest value falls on one of its images. On the CPU, fp32 b3 against b1 is
bitwise 0. A method review found no defect that changes a number.

## Limits of this evidence

- The numbers hold for this setup: ORT 1.31.0, RTX 3070, driver 610.88, `cudnn_conv_algo_search`
  HEURISTIC. Run-to-run noise with TF32 off is not measured.
- The weight check covered the fp32 b1 artifacts. A reviewer also found the b2 and b3 float
  initializers byte-equal to b1 for n, t and s. m, l and x were not checked. fp16 is covered only by
  its creation chain.
- The NMS match goes in one direction: it matches each box of one side with the other side. The count
  check covers the other direction (count difference 0).
- 12 images are not an accuracy measurement. No AP is measured.

## Not repeated

- Do not gate an fp32 parity with TF32 on: TF32 noise is about 0.4 px against `onnx_sdk`.
- Do not apply a batch limit of 1e-5 to fp16: fp16 rounding gives about 1e-2.
