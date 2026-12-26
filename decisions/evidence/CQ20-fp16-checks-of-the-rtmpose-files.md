# CQ20 — fp16 checks of the RTMPose files

This file holds the numbers of [ADR-CQ20](../entries/CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md). "Item 2" is item 2 of its Decision section.
The numbers of the full fit set with only the ScaleNorm nodes in float32 come from the files before the change of the 3 sizes.

- [`fp16_scale_norm_check.py`](../scripts/fp16_scale_norm_check.py), one run for each family, ONNX Runtime 1.30.0, CPU
  EP, the 53 parity persons. Each cell is the largest value of the fp32 run over the tensors that are float16 in the
  fp16 file:

| Family | Size | Default settings | Limit 32752 | Settings of item 2 | Limit 32752 |
|---|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 403156 | fail | 635 | pass |
| `rtmpose-coco17-body7` | `s` | 766761 | fail | 876 | pass |
| `rtmpose-coco17-body7` | `m-256` | 16326 | pass | 209 | pass |
| `rtmpose-coco17-body7` | `l-256` | 55683 | fail | 236 | pass |
| `rtmpose-coco17-body7` | `m-384` | 173809 | fail | 417 | pass |
| `rtmpose-coco17-body7` | `l-384` | 157594 | fail | 454 | pass |
| `rtmpose-coco17-body7` | `x` | 122514 | fail | 461 | pass |
| `rtmpose-halpe26` | `t` | 112333 | fail | 335 | pass |
| `rtmpose-halpe26` | `s` | 16665 | pass | 415 | pass |
| `rtmpose-halpe26` | `m-256` | 45103 | fail | 304 | pass |
| `rtmpose-halpe26` | `l-256` | 65494 | fail | 256 | pass |
| `rtmpose-halpe26` | `m-384` | 61848 | fail | 249 | pass |
| `rtmpose-halpe26` | `l-384` | 156758 | fail | 544 | pass |
| `rtmpose-halpe26` | `x` | 142053 | fail | 427 | pass |

- [`fp16_node_check.py`](../scripts/fp16_node_check.py), one run for each row, one RTX 3070, 900 ground-truth persons
  of the fit set of the family. Each cell is the 99th percentile of the confidence difference to the fp32 file on the
  same EP:

| Family | Size | EP | Only ScaleNorm in float32 | Settings of item 2 |
|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | `cuda` | 0.0287 | 0.008 |
| `rtmpose-coco17-body7` | `t` | `trt-rtx` | 0.012 | 0.0121 |
| `rtmpose-halpe26` | `t` | `cuda` | 0.0431 | 0.0138 |
| `rtmpose-halpe26` | `t` | `trt-rtx` | 0.0159 | 0.0166 |
| `rtmpose-halpe26` | `x` | `cuda` | 0.0202 | 0.0096 |
| `rtmpose-halpe26` | `x` | `trt-rtx` | 0.0113 | 0.011 |

- The same script with the name part of the stage, on `cuda`: it tests each `Sigmoid` node of the stage by itself.
  `rtmpose-coco17-body7` `t`: 0.008 for the node of item 2, and 0.0282 or more for each of the 6 other nodes;
  `rtmpose-halpe26` `t`: 0.0138 for the node of item 2, and 0.0425 or more for each of the 6 other nodes;
  `rtmpose-halpe26` `x`: 0.0087 for the node of item 2, and 0.0179 or more for each of the 27 other nodes.
- The full fit set, `cuda`, [`topdown_score_map_fit.py`](../scripts/topdown_score_map_fit.py), 99th percentile, limit
  0.02. With only the ScaleNorm nodes in float32: 0.0287 (`rtmpose-coco17-body7` `t`), 0.0414 (`rtmpose-halpe26` `t`),
  0.0203 (`rtmpose-halpe26` `x`). With the settings of item 2: 0.0078, 0.013, 0.0095 in the same order.
