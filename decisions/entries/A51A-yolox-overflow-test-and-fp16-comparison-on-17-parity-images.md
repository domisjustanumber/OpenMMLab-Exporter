# A51A — YOLOX: overflow test and fp16 comparison on each of the 17 parity images

**Status:** evidence, 2026-12-25 (hand-over review of the payloads of [ADR-XWZ1](XWZ1-rtmw-and-yolox-overflow-test-fp16-comparison-and-final-parity.md)).

## Decision

The runs of ADR-XWZ1 used 16 of the 17 parity images of `yolox-person`. The image `made_resize_256x100_from_292225` was
not in them. This entry repeats the two YOLOX runs with all 17 images. Its numbers replace the YOLOX rows of the two fp16
tables of ADR-XWZ1. The RTMW rows, the parity result and the batch result of ADR-XWZ1 stay.

## Evidence

Tools: [`fp16_handover_check_yolox.py`](../scripts/fp16_handover_check_yolox.py), which runs the unchanged
[`fp16_handover_check.py`](../scripts/fp16_handover_check.py). ONNX Runtime 1.30.0, one RTX 3070, the published b3 files,
one run of each command:

- `PYTHONPATH=. uv run python decisions/scripts/fp16_handover_check_yolox.py overflow yolox-person exports <coco folder>`
- `PYTHONPATH=. uv run python decisions/scripts/fp16_handover_check_yolox.py compare yolox-person exports <coco folder> cuda,trt-rtx 301`

**Overflow test:** each file passes, with the limit 32752. Each float16 tensor has a twin in the fp32 file. The largest
values equal the values of ADR-XWZ1.

| Size | Checked tensors | Largest value | Tensor |
|---|---|---|---|
| `nano` | 635 | 797.6 | `/Mul_2_output_0` |
| `tiny` | 485 | 615.5 | `/Add_2_output_0` |
| `s` | 485 | 834.4 | `/Add_1_output_0` |
| `m` | 612 | 864.6 | `/Add_1_output_0` |
| `l` | 739 | 855.1 | `/Add_1_output_0` |
| `x` | 866 | 859.7 | `/Add_2_output_0` |

**fp16 against fp32:** 318 images: the 17 parity images and COCO val2017 images. Each cell has the largest and the median
difference. The raw boxes are the rows with an fp32 score of 0.3 or more. The final rows have a score above 0.7.

| Size | EP | Raw box, px | Raw score | Final box, px | Final score | Smallest IoU | Rows, and rows of one side |
|---|---|---|---|---|---|---|---|
| `nano` | `cuda` | 1.25 / 0.05 | 0.0723 / 1.5e-08 | 4.17 / 0.13 | 0.00349 / 0.00023 | 0.942 | 482, 1 |
| `nano` | `trt-rtx` | 1.32 / 0.05 | 0.0613 / 2.2e-08 | 2.37 / 0.13 | 0.0042 / 0.00038 | 0.973 | 482, 0 |
| `tiny` | `cuda` | 3.09 / 0.043 | 0.0667 / 1e-08 | 5.45 / 0.11 | 0.00163 / 0.00021 | 0.919 | 665, 1 |
| `tiny` | `trt-rtx` | 2.91 / 0.045 | 0.049 / 1.6e-08 | 4.08 / 0.12 | 0.00328 / 0.00026 | 0.925 | 665, 2 |
| `s` | `cuda` | 0.85 / 0.059 | 0.0226 / 8e-09 | 45.3 / 0.16 | 0.00234 / 0.00019 | 0.697 | 925, 1 |
| `s` | `trt-rtx` | 2.18 / 0.061 | 0.0526 / 1.7e-08 | 21.2 / 0.16 | 0.00231 / 0.00024 | 0.922 | 925, 0 |
| `m` | `cuda` | 1.1 / 0.058 | 0.043 / 1.1e-08 | 4.9 / 0.16 | 0.00331 / 0.0002 | 0.905 | 1042, 0 |
| `m` | `trt-rtx` | 1.99 / 0.061 | 0.139 / 1.8e-08 | 4.86 / 0.16 | 0.00296 / 0.00026 | 0.902 | 1041, 2 |
| `l` | `cuda` | 1.15 / 0.063 | 0.084 / 8e-09 | 20.5 / 0.17 | 0.00119 / 0.00019 | 0.919 | 1010, 0 |
| `l` | `trt-rtx` | 1.84 / 0.066 | 0.0856 / 1.5e-08 | 6.25 / 0.18 | 0.00355 / 0.00026 | 0.951 | 1010, 0 |
| `x` | `cuda` | 1.09 / 0.059 | 0.0364 / 8.5e-09 | 4.51 / 0.16 | 0.00296 / 0.00019 | 0.957 | 1039, 0 |
| `x` | `trt-rtx` | 3.27 / 0.063 | 0.131 / 1.4e-08 | 4 / 0.16 | 0.00416 / 0.00024 | 0.958 | 1039, 1 |
