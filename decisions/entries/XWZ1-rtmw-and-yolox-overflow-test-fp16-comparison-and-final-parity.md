# XWZ1 — RTMW and YOLOX: overflow test, fp16 against fp32 on a GPU, and parity at the final commits

**Status:** evidence, 2026-12-25 (exporter guide, phase 3; sizes of [ADR-00EC](00EC-scope-of-the-more-models-pass.md)).

## Decision

These runs give the hand-over evidence of each size of `rtmw-wholebody133` and `yolox-person`, at the commits of
[ADR-30H0](30H0-final-commits-of-the-more-models-pass.md):

1. The overflow test of an fp16 file (skellyspecs ADR-D5SZ) and the recorded comparison of fp16 with fp32
   (skellyspecs ADR-2GS8), with [`fp16_handover_check.py`](../scripts/fp16_handover_check.py).
2. Parity with `parity_format` 2, with [`parity_format_2.py`](../scripts/parity_format_2.py).
3. The batch-conversion check.

## Evidence

Tools: ONNX Runtime 1.30.0, one RTX 3070, exporter commit `54940cc8`, the published b3 files, one run of each command.

- **Overflow test:** each file passes. The limit is 32752. Each float16 tensor has a twin in the fp32 file. The
  inputs are the parity items: 53 persons (RTMW) or 16 images (YOLOX).

| Family | Size | Checked tensors | Largest value | Tensor |
|---|---|---|---|---|
| `rtmw-wholebody133` | `m` | 633 | 464.5 | `/head/mlp2/mlp2.0/ReduceSum_output_0` |
| `rtmw-wholebody133` | `l-256` | 728 | 570.1 | `/head/mlp2/mlp2.0/ReduceSum_output_0` |
| `rtmw-wholebody133` | `l-384` | 728 | 562.9 | `/head/mlp/mlp.0/ReduceSum_output_0` |
| `rtmw-wholebody133` | `x-256` | 823 | 646.8 | `/head/mlp2/mlp2.0/ReduceSum_output_0` |
| `rtmw-wholebody133` | `x-384` | 823 | 1301.5 | `/head/mlp/mlp.0/ReduceSum_output_0` |
| `yolox-person` | `nano` | 635 | 797.6 | `/Mul_2_output_0` |
| `yolox-person` | `tiny` | 485 | 615.5 | `/Add_2_output_0` |
| `yolox-person` | `s` | 485 | 834.4 | `/Add_1_output_0` |
| `yolox-person` | `m` | 612 | 864.6 | `/Add_1_output_0` |
| `yolox-person` | `l` | 739 | 855.1 | `/Add_1_output_0` |
| `yolox-person` | `x` | 866 | 859.7 | `/Add_2_output_0` |

- **RTMW, fp16 against fp32:** 654 persons: the parity persons and COCO val2017 persons. Each cell has the largest and
  the median difference. The positions are the keypoints with an fp32 confidence of 0.4 or more, in model-input pixels.
  The last column counts the positions that move more than 1% of the input diagonal.

| Size | EP | Raw SimCC value | Confidence | Position, px | Over 1% |
|---|---|---|---|---|---|
| `m` | `cuda` | 0.0306 / 0.00037 | 0.0245 / 0.00034 | 77.5 / 0 | 8 of 57663 |
| `m` | `trt-rtx` | 0.0623 / 0.00091 | 0.034 / 0.00064 | 95 / 0 | 15 of 57656 |
| `l-256` | `cuda` | 0.0196 / 0.00033 | 0.025 / 0.00033 | 147 / 0 | 6 of 57835 |
| `l-256` | `trt-rtx` | 0.0578 / 0.00098 | 0.0492 / 0.0006 | 144 / 0 | 20 of 57836 |
| `l-384` | `cuda` | 0.135 / 0.0019 | 0.0141 / 0.00028 | 70.5 / 0 | 4 of 61488 |
| `l-384` | `trt-rtx` | 0.408 / 0.006 | 0.0674 / 0.00081 | 70.5 / 0 | 22 of 61497 |
| `x-256` | `cuda` | 0.143 / 0.00043 | 0.0389 / 0.00037 | 27 / 0 | 1 of 59069 |
| `x-256` | `trt-rtx` | 0.0581 / 0.001 | 0.0381 / 0.00068 | 44.5 / 0 | 9 of 59071 |
| `x-384` | `cuda` | 3.42 / 0.005 | 0.0853 / 0.00039 | 93 / 0 | 13 of 57952 |
| `x-384` | `trt-rtx` | 3.22 / 0.0092 | 0.0754 / 0.00055 | 93 / 0 | 17 of 57950 |

- **YOLOX, fp16 against fp32:** 315 images: the parity images and COCO val2017 images. The raw boxes are the rows with an
  fp32 score of 0.3 or more. The final rows have a score above 0.7. A row of one side only has a score near 0.7.

| Size | EP | Raw box, px | Raw score | Final box, px | Final score | Smallest IoU | Rows, and rows of one side |
|---|---|---|---|---|---|---|---|
| `nano` | `cuda` | 1.25 / 0.05 | 0.0723 / 1.5e-08 | 4.17 / 0.13 | 0.00349 / 0.00023 | 0.942 | 477, 1 |
| `nano` | `trt-rtx` | 1.32 / 0.05 | 0.0613 / 2.2e-08 | 2.37 / 0.13 | 0.0042 / 0.00038 | 0.973 | 477, 0 |
| `tiny` | `cuda` | 3.09 / 0.043 | 0.0667 / 1e-08 | 5.45 / 0.11 | 0.00163 / 0.00021 | 0.919 | 656, 1 |
| `tiny` | `trt-rtx` | 2.91 / 0.045 | 0.049 / 1.6e-08 | 4.08 / 0.12 | 0.00328 / 0.00026 | 0.925 | 656, 2 |
| `s` | `cuda` | 0.85 / 0.059 | 0.0226 / 8e-09 | 45.3 / 0.16 | 0.00234 / 0.00019 | 0.697 | 910, 1 |
| `s` | `trt-rtx` | 2.18 / 0.061 | 0.0526 / 1.7e-08 | 21.2 / 0.16 | 0.00231 / 0.00024 | 0.922 | 910, 0 |
| `m` | `cuda` | 1.1 / 0.058 | 0.043 / 1.1e-08 | 4.9 / 0.16 | 0.00331 / 0.0002 | 0.905 | 1026, 0 |
| `m` | `trt-rtx` | 1.99 / 0.061 | 0.139 / 1.8e-08 | 4.86 / 0.16 | 0.00296 / 0.00026 | 0.902 | 1025, 2 |
| `l` | `cuda` | 1.15 / 0.063 | 0.084 / 8e-09 | 20.5 / 0.17 | 0.00119 / 0.00019 | 0.919 | 995, 0 |
| `l` | `trt-rtx` | 1.84 / 0.065 | 0.0856 / 1.5e-08 | 6.25 / 0.18 | 0.00355 / 0.00026 | 0.951 | 995, 0 |
| `x` | `cuda` | 1.09 / 0.059 | 0.0364 / 8.5e-09 | 4.51 / 0.16 | 0.00296 / 0.00019 | 0.957 | 1025, 0 |
| `x` | `trt-rtx` | 3.27 / 0.063 | 0.131 / 1.4e-08 | 4 / 0.16 | 0.00416 / 0.00024 | 0.958 | 1025, 1 |

- **Parity:** passes for each size and precision. Each number equals the number of
  [ADR-XP23](XP23-rtmw-x-and-yolox-sizes-final-files-fits-and-parity.md).
- **Batch conversion:** `converts`, 30 of 30 (RTMW) and 36 of 36 (YOLOX) tuples, skellytracker `e204e796`.
