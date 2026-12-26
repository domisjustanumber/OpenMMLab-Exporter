# G0WY — The fp16 files on `directml` on an RTX 3070, and step 9 of `score-map-fit-v1` on three EPs

**Status:** evidence, 2026-12-26 (the user asked, through the coordinating skellytracker session, for step 9 on each GPU EP).

## Decision

Each `directml` result here is for DirectML on one GPU: NVIDIA GeForce RTX 3070, driver 610.88. It says nothing about other hardware.

- `cuda` and `trt-rtx`: each of the 19 sizes passes step 9.
- `directml`, step 9: 5 sizes of RTMPose are over the limit 0.02.
- `directml`, `rtmw-wholebody133` `x-384` and `x-256`: the fp16 file gives values that are not finite for some persons, so
  these persons get no keypoint. `x-384` fails the limits of skellyspecs ADR-V59Y. `x-256` passes them, and both sizes pass
  step 9. The fp32 files give a result for each person.
- `coreml`: to run. It runs only on macOS, and no Mac was available.

No exported file and no sidecar changed. This entry makes no decision about a file. It repeats the table of
[ADR-JK5A](JK5A-step-9-of-the-score-maps-on-each-gpu-ep.md) with the missing cells.

## Evidence

Tools: ONNX Runtime 1.30.0, DirectML 1.15.4, skellytracker `6b0d709c`, NVIDIA GeForce RTX 3070, driver 610.88; the published b3 files; one run. The `cuda` numbers are earlier runs
on the same GPU model; their driver version is not recorded.

- **p99:** step 9, the 99th percentile of the confidence difference (limit 0.02), [`score_map_step_9.py`](../scripts/score_map_step_9.py),
  6352 persons (`rtmpose-halpe26`: 5855). The `cuda` numbers are of the fits: [ADR-0JVJ](0JVJ-rtmpose-fits-fp16-checks-batch-check-and-parity.md),
  [ADR-CVN8](CVN8-rtmw-m-score-map-fit.md), [ADR-462N](462N-rtmw-l-256-and-l-384-score-map-fit.md) and
  [ADR-XP23](XP23-rtmw-x-and-yolox-sizes-final-files-fits-and-parity.md).
- **Mean, points:** ADR-V59Y on `directml`, [`fp16_gpu_limits.py`](../scripts/fp16_gpu_limits.py), 654 persons: the mean confidence
  difference (limit 0.05) and the share of the keypoints that fail (limit 10%).
- **No result:** [`fp16_missing_crops.py`](../scripts/fp16_missing_crops.py), `directml`, the same 654 persons: the persons with an
  fp16 output that is not finite. Two runs give the same bytes. The count is 0 for each fp32 file.

| Family | Size | p99 `cuda` | p99 `trt-rtx` | p99 `directml` | Mean | Points | No result |
|---|---|---|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 0.0078 | 0.0113 | 0.0118 | 0.0024 | 0.9% | 0 |
| `rtmpose-coco17-body7` | `s` | 0.011 | 0.0138 | 0.0154 | 0.0027 | 1.2% | 0 |
| `rtmpose-coco17-body7` | `m-256` | 0.0092 | 0.0111 | 0.0164 | 0.0025 | 1.1% | 0 |
| `rtmpose-coco17-body7` | `l-256` | 0.0105 | 0.011 | 0.0128 | 0.002 | 0.9% | 0 |
| `rtmpose-coco17-body7` | `m-384` | 0.0111 | 0.0127 | **0.0257** | 0.0037 | 1.9% | 0 |
| `rtmpose-coco17-body7` | `l-384` | 0.0129 | 0.0139 | 0.019 | 0.0028 | 1.5% | 0 |
| `rtmpose-coco17-body7` | `x` | 0.0126 | 0.0104 | 0.0148 | 0.0026 | 0.8% | 0 |
| `rtmpose-halpe26` | `t` | 0.013 | 0.0155 | 0.0164 | 0.0028 | 1.6% | 0 |
| `rtmpose-halpe26` | `s` | 0.0178 | 0.0193 | **0.0232** | 0.0041 | 2.3% | 0 |
| `rtmpose-halpe26` | `m-256` | 0.0111 | 0.0132 | **0.0228** | 0.0034 | 1.7% | 0 |
| `rtmpose-halpe26` | `l-256` | 0.013 | 0.0122 | 0.0162 | 0.0025 | 1.2% | 0 |
| `rtmpose-halpe26` | `m-384` | 0.0175 | 0.0167 | **0.0291** | 0.0043 | 2.7% | 0 |
| `rtmpose-halpe26` | `l-384` | 0.0158 | 0.0159 | **0.0203** | 0.0032 | 2.1% | 0 |
| `rtmpose-halpe26` | `x` | 0.0095 | 0.0109 | 0.0152 | 0.0026 | 1.6% | 0 |
| `rtmw-wholebody133` | `m` | 0.004 | 0.0075 | 0.0077 | 0.0014 | 0.5% | 0 |
| `rtmw-wholebody133` | `l-256` | 0.0034 | 0.007 | 0.0076 | 0.0014 | 0.6% | 0 |
| `rtmw-wholebody133` | `l-384` | 0.0036 | 0.0092 | 0.0095 | 0.0017 | 0.6% | 0 |
| `rtmw-wholebody133` | `x-256` | 0.0041 | 0.008 | 0.0086 | 0.003 | 1.6% | **6** |
| `rtmw-wholebody133` | `x-384` | 0.0084 | 0.0069 | 0.0097 | 0.023 | **12.8%** | **79** |

- **`yolox-person` on `directml`**, 318 images, mean score difference and detections that fail: `nano` 0.00074, 1 of 482; `tiny` 0.00044, 1 of 666; `s` 0.00042, 4 of 928; `m` 0.00044, 2 of 1043; `l` 0.00041, 0 of 1010; `x` 0.00042, 1 of 1041. Each size passes.
- **Step 9 does not see a missing result.** It uses only the points that have a score in the two files. For `x-384` that is 327941
  points on `directml` and 344036 on `trt-rtx`; for `x-256` 342470 and 344036.
- **The overflow test does not see it.** It runs the fp32 file on the CPU EP. The largest value of `x-384` is 1301.5, and
  the limit is 32752 ([ADR-XWZ1](XWZ1-rtmw-and-yolox-overflow-test-fp16-comparison-and-final-parity.md)). The cause is not known.
- **ECE:** the two check-split values of a cell differ by 0.0010 or less (limit 0.005).
- **CPU EP:** each fp16 b3 file has 0 nodes on the CPU EP on `directml`.
- **Note on `rtmpose-coco17-body7` `m-384`:** [`fp16_node_check.py`](../scripts/fp16_node_check.py), 900 persons, `directml`. With
  `/backbone/stage2/stage2.1/blocks/blocks.0/conv2/depthwise_conv/activate/Sigmoid` also in float32, p99 goes from 0.0253 to 0.0145.
  Each of the 56 other nodes gives 0.0248 or more. No file has this change. No other size was searched.
