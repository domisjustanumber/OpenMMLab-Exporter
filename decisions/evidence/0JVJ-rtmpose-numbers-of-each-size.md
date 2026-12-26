# 0JVJ — RTMPose: the numbers of each size

This file holds the numbers of [ADR-0JVJ](../entries/0JVJ-rtmpose-fits-fp16-checks-batch-check-and-parity.md).

## Score-map fits

The ECE is on the check split. The last column is the 99th percentile of the fp16 confidence difference, limit 0.02.

| Family | Size | `a` | `b` | ECE fp32 | ECE fp16 | p99 |
|---|---|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 7.3339 | -3.4629 | 0.0276 | 0.0277 | 0.0078 |
| `rtmpose-coco17-body7` | `s` | 7.5947 | -3.6447 | 0.0314 | 0.0313 | 0.011 |
| `rtmpose-coco17-body7` | `m-256` | 7.9953 | -3.9471 | 0.031 | 0.0307 | 0.0092 |
| `rtmpose-coco17-body7` | `l-256` | 8.1163 | -4.1795 | 0.0306 | 0.0304 | 0.0105 |
| `rtmpose-coco17-body7` | `m-384` | 8.5246 | -4.2781 | 0.031 | 0.0308 | 0.0111 |
| `rtmpose-coco17-body7` | `l-384` | 8.9822 | -4.6977 | 0.0262 | 0.0263 | 0.0129 |
| `rtmpose-coco17-body7` | `x` | 9.0628 | -5.0563 | 0.024 | 0.0236 | 0.0126 |
| `rtmpose-halpe26` | `t` | 7.2304 | -3.2128 | 0.0257 | 0.0258 | 0.013 |
| `rtmpose-halpe26` | `s` | 7.1706 | -3.2933 | 0.0324 | 0.0325 | 0.0178 |
| `rtmpose-halpe26` | `m-256` | 7.7512 | -3.8616 | 0.0339 | 0.0338 | 0.0111 |
| `rtmpose-halpe26` | `l-256` | 8.1197 | -4.3826 | 0.0251 | 0.0248 | 0.013 |
| `rtmpose-halpe26` | `m-384` | 8.503 | -4.3363 | 0.033 | 0.0335 | 0.0175 |
| `rtmpose-halpe26` | `l-384` | 8.8985 | -4.8872 | 0.019 | 0.019 | 0.0158 |
| `rtmpose-halpe26` | `x` | 8.9662 | -5.1481 | 0.0195 | 0.0197 | 0.0095 |

## Overflow test

| Family | Size | Checked tensors | Largest value | Tensor |
|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 262 | 634.9 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-coco17-body7` | `s` | 294 | 875.6 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-coco17-body7` | `m-256` | 389 | 209.4 | `/backbone/stem/stem.2/conv/Conv_output_0` |
| `rtmpose-coco17-body7` | `l-256` | 484 | 236.0 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-coco17-body7` | `m-384` | 389 | 416.9 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-coco17-body7` | `l-384` | 484 | 453.6 | `onnx::Conv_1094` |
| `rtmpose-coco17-body7` | `x` | 579 | 461.4 | `onnx::Conv_1301` |
| `rtmpose-halpe26` | `t` | 262 | 335.2 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-halpe26` | `s` | 294 | 414.6 | `/backbone/stem/stem.2/conv/Conv_output_0` |
| `rtmpose-halpe26` | `m-256` | 389 | 304.4 | `onnx::Conv_745` |
| `rtmpose-halpe26` | `l-256` | 484 | 255.9 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-halpe26` | `m-384` | 389 | 248.7 | `/head/mlp/mlp.0/Pow_1_output_0` |
| `rtmpose-halpe26` | `l-384` | 484 | 543.8 | `onnx::Conv_1094` |
| `rtmpose-halpe26` | `x` | 579 | 427.1 | `/backbone/stage3/stage3.1/blocks/blocks.7/conv2/pointwise_conv/conv/Conv_output_0` |

## fp16 against fp32

654 persons: the 53 parity persons and COCO val2017 persons. Each cell has the largest and the median difference, and the
confidence also has the mean. The positions are the keypoints with an fp32 confidence of 0.4 or more, in model-input pixels.

| Family | Size | EP | Raw SimCC value | Confidence, and its mean | Position, px | Over 1% of the diagonal |
|---|---|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | `cuda` | 0.0192 / 0.00088 | 0.0204 / 0.00086, 0.0015 | 2.5 / 0 | 0 of 6819 |
| `rtmpose-coco17-body7` | `t` | `trt-rtx` | 0.0343 / 0.0016 | 0.0257 / 0.0014, 0.0022 | 3.5 / 0 | 1 of 6824 |
| `rtmpose-coco17-body7` | `s` | `cuda` | 0.0413 / 0.00098 | 0.0542 / 0.00091, 0.0017 | 4 / 0 | 1 of 6969 |
| `rtmpose-coco17-body7` | `s` | `trt-rtx` | 0.0536 / 0.0019 | 0.0413 / 0.0015, 0.0026 | 37 / 0 | 4 of 6966 |
| `rtmpose-coco17-body7` | `m-256` | `cuda` | 0.088 / 0.00074 | 0.0268 / 0.00068, 0.0014 | 9.5 / 0 | 2 of 7178 |
| `rtmpose-coco17-body7` | `m-256` | `trt-rtx` | 0.0431 / 0.0015 | 0.047 / 0.0011, 0.0019 | 10.5 / 0 | 1 of 7179 |
| `rtmpose-coco17-body7` | `l-256` | `cuda` | 0.0725 / 0.00077 | 0.1 / 0.00072, 0.0015 | 1.5 / 0 | 0 of 7217 |
| `rtmpose-coco17-body7` | `l-256` | `trt-rtx` | 0.0288 / 0.0015 | 0.0327 / 0.0012, 0.002 | 3 / 0 | 0 of 7219 |
| `rtmpose-coco17-body7` | `m-384` | `cuda` | 0.121 / 0.00071 | 0.0487 / 0.00073, 0.0016 | 14.5 / 0 | 3 of 7215 |
| `rtmpose-coco17-body7` | `m-384` | `trt-rtx` | 0.0621 / 0.0011 | 0.0375 / 0.0011, 0.002 | 31.5 / 0.5 | 2 of 7216 |
| `rtmpose-coco17-body7` | `l-384` | `cuda` | 0.0586 / 0.00081 | 0.0674 / 0.00076, 0.0018 | 84 / 0 | 3 of 7240 |
| `rtmpose-coco17-body7` | `l-384` | `trt-rtx` | 0.0465 / 0.0012 | 0.06 / 0.0012, 0.0023 | 13 / 0.5 | 1 of 7240 |
| `rtmpose-coco17-body7` | `x` | `cuda` | 0.0417 / 0.0013 | 0.0477 / 0.00098, 0.002 | 66.5 / 0 | 2 of 7220 |
| `rtmpose-coco17-body7` | `x` | `trt-rtx` | 0.0323 / 0.0011 | 0.0482 / 0.00098, 0.0018 | 66.5 / 0.5 | 2 of 7219 |
| `rtmpose-halpe26` | `t` | `cuda` | 0.17 / 0.0013 | 0.0457 / 0.0013, 0.0023 | 81 / 0 | 9 of 9775 |
| `rtmpose-halpe26` | `t` | `trt-rtx` | 0.664 / 0.002 | 0.0986 / 0.0018, 0.0029 | 120 / 0 | 9 of 9775 |
| `rtmpose-halpe26` | `s` | `cuda` | 0.109 / 0.0015 | 0.0715 / 0.0013, 0.0028 | 23 / 0 | 8 of 9821 |
| `rtmpose-halpe26` | `s` | `trt-rtx` | 0.0735 / 0.002 | 0.0829 / 0.0018, 0.0032 | 44 / 0 | 6 of 9817 |
| `rtmpose-halpe26` | `m-256` | `cuda` | 0.044 / 0.00091 | 0.0503 / 0.00077, 0.0016 | 18 / 0 | 2 of 10212 |
| `rtmpose-halpe26` | `m-256` | `trt-rtx` | 0.0448 / 0.0017 | 0.034 / 0.0012, 0.0022 | 15.5 / 0 | 1 of 10213 |
| `rtmpose-halpe26` | `l-256` | `cuda` | 0.0887 / 0.00098 | 0.0597 / 0.00077, 0.0018 | 17 / 0 | 2 of 10296 |
| `rtmpose-halpe26` | `l-256` | `trt-rtx` | 0.0547 / 0.0016 | 0.0299 / 0.0011, 0.002 | 17 / 0 | 1 of 10295 |
| `rtmpose-halpe26` | `m-384` | `cuda` | 0.508 / 0.0011 | 0.23 / 0.00094, 0.0024 | 41.5 / 0 | 7 of 10189 |
| `rtmpose-halpe26` | `m-384` | `trt-rtx` | 0.174 / 0.0015 | 0.0747 / 0.0012, 0.0025 | 28.5 / 0.5 | 3 of 10189 |
| `rtmpose-halpe26` | `l-384` | `cuda` | 0.0648 / 0.0011 | 0.0635 / 0.00088, 0.0021 | 34.5 / 0 | 3 of 10130 |
| `rtmpose-halpe26` | `l-384` | `trt-rtx` | 0.0824 / 0.0014 | 0.121 / 0.0012, 0.0025 | 19.5 / 0.5 | 2 of 10129 |
| `rtmpose-halpe26` | `x` | `cuda` | 0.102 / 0.001 | 0.0986 / 0.00071, 0.0015 | 4.03 / 0 | 0 of 10162 |
| `rtmpose-halpe26` | `x` | `trt-rtx` | 0.118 / 0.0014 | 0.122 / 0.001, 0.0019 | 33.5 / 0 | 1 of 10161 |

## Parity

The outlier fraction is the median over the persons of the keypoints more than 1 whole bin from the upstream keypoint. The gate is
0.15. The export error is the largest absolute difference of a SimCC value on the upstream tensors.

| Family | Size | Outlier fraction fp32 | Outlier fraction fp16 | Export error fp32 | Export error fp16 |
|---|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 0.0588 | 0.0588 | 1.59e-05 | 0.0159 |
| `rtmpose-coco17-body7` | `s` | 0 | 0 | 1.4e-05 | 0.0295 |
| `rtmpose-coco17-body7` | `m-256` | 0 | 0 | 9.57e-06 | 0.0262 |
| `rtmpose-coco17-body7` | `l-256` | 0 | 0 | 8.87e-06 | 0.0111 |
| `rtmpose-coco17-body7` | `m-384` | 0.0588 | 0.0588 | 1.11e-05 | 0.0283 |
| `rtmpose-coco17-body7` | `l-384` | 0 | 0 | 1e-05 | 0.0297 |
| `rtmpose-coco17-body7` | `x` | 0.0588 | 0 | 7.67e-06 | 0.00745 |
| `rtmpose-halpe26` | `t` | 0 | 0.0385 | 1.9e-05 | 0.0243 |
| `rtmpose-halpe26` | `s` | 0.0385 | 0.115 | 1.17e-05 | 0.0261 |
| `rtmpose-halpe26` | `m-256` | 0 | 0.0385 | 8.57e-06 | 0.0378 |
| `rtmpose-halpe26` | `l-256` | 0 | 0.0385 | 1.61e-05 | 0.0226 |
| `rtmpose-halpe26` | `m-384` | 0.0385 | 0.0385 | 8.88e-06 | 0.0316 |
| `rtmpose-halpe26` | `l-384` | 0.0385 | 0.0385 | 1.49e-05 | 0.0347 |
| `rtmpose-halpe26` | `x` | 0.0385 | 0.0385 | 1.04e-05 | 0.0108 |
