# BF7B — The fp16 files against the GPU limits, and the batch check and parity at the commits of ADR-TA7S

**Status:** evidence, 2026-12-25 (exporter guide, phase 3; the commits of [ADR-TA7S](TA7S-commits-with-the-gpu-limits-of-an-fp16-file.md)).

## Decision

These runs give the hand-over evidence of the four families at the commits of ADR-TA7S. The numbers of the comparison of
fp16 with fp32 replace those of [ADR-XWZ1](XWZ1-rtmw-and-yolox-overflow-test-fp16-comparison-and-final-parity.md),
[ADR-A51A](A51A-yolox-overflow-test-and-fp16-comparison-on-17-parity-images.md) and
[ADR-0JVJ](0JVJ-rtmpose-fits-fp16-checks-batch-check-and-parity.md). The other numbers of these entries stay.

## Evidence

Tools: ONNX Runtime 1.30.0, one RTX 3070, exporter commit `9e48a68f`, skellytracker `6b0d709c`, one run of each command.

- **Batch conversion:** `converts` for each family. In the payload, only the commit in `report.json` and in `inputs.yaml`
  changed. Each input hash is the same, so the changed preprocessing code of skellytracker gives the same tensors.
- **Parity:** [`parity_format_2.py`](../scripts/parity_format_2.py): each size and precision passes. Each value equals the
  value of the earlier run, and each array file has the same bytes.
- **Not repeated:** the overflow test, the score-map fits and the node counts of each batch form. Their files, input
  tensors and rules did not change.
- **fp16 against fp32:** [`fp16_gpu_limits.py`](../scripts/fp16_gpu_limits.py), the published b3 files. Each file passes on
  each EP, with 0 nodes on the CPU EP. The inputs are the parity items with COCO val2017 items: 318 images for
  `yolox-person`, and 654 persons for each other family. Each cell has the mean score difference (limit 0.05) and the
  count that fails (limit 10%): the detections of `yolox-person`, and the keypoints of the other families.

| Family | Size | `cuda` | `trt-rtx` |
|---|---|---|---|
| `yolox-person` | `nano` | 0.00033, 1 of 483 | 0.0005, 0 of 482 |
| `yolox-person` | `tiny` | 0.00025, 1 of 666 | 0.00034, 2 of 667 |
| `yolox-person` | `s` | 0.00022, 2 of 926 | 0.0003, 0 of 925 |
| `yolox-person` | `m` | 0.00024, 0 of 1042 | 0.00035, 2 of 1043 |
| `yolox-person` | `l` | 0.00022, 0 of 1010 | 0.00031, 0 of 1010 |
| `yolox-person` | `x` | 0.00023, 0 of 1039 | 0.00032, 1 of 1040 |
| `rtmw-wholebody133` | `m` | 0.00076, 257 of 86982 | 0.0014, 479 of 86982 |
| `rtmw-wholebody133` | `l-256` | 0.00067, 212 of 86982 | 0.0013, 454 of 86982 |
| `rtmw-wholebody133` | `l-384` | 0.00062, 188 of 86982 | 0.0017, 522 of 86982 |
| `rtmw-wholebody133` | `x-256` | 0.00083, 316 of 86982 | 0.0015, 425 of 86982 |
| `rtmw-wholebody133` | `x-384` | 0.0017, 864 of 86982 | 0.0015, 766 of 86982 |
| `rtmpose-coco17-body7` | `t` | 0.0015, 65 of 11118 | 0.0022, 113 of 11118 |
| `rtmpose-coco17-body7` | `s` | 0.0017, 74 of 11117 | 0.0026, 116 of 11117 |
| `rtmpose-coco17-body7` | `m-256` | 0.0014, 87 of 11117 | 0.0019, 93 of 11117 |
| `rtmpose-coco17-body7` | `l-256` | 0.0015, 70 of 11118 | 0.002, 90 of 11118 |
| `rtmpose-coco17-body7` | `m-384` | 0.0016, 85 of 11118 | 0.002, 98 of 11118 |
| `rtmpose-coco17-body7` | `l-384` | 0.0018, 123 of 11118 | 0.0023, 96 of 11118 |
| `rtmpose-coco17-body7` | `x` | 0.002, 103 of 11118 | 0.0018, 74 of 11118 |
| `rtmpose-halpe26` | `t` | 0.0023, 240 of 17003 | 0.0029, 307 of 17003 |
| `rtmpose-halpe26` | `s` | 0.0028, 306 of 17002 | 0.0032, 325 of 17001 |
| `rtmpose-halpe26` | `m-256` | 0.0016, 131 of 17004 | 0.0022, 171 of 17004 |
| `rtmpose-halpe26` | `l-256` | 0.0018, 166 of 17004 | 0.002, 193 of 17004 |
| `rtmpose-halpe26` | `m-384` | 0.0024, 294 of 17004 | 0.0025, 264 of 17004 |
| `rtmpose-halpe26` | `l-384` | 0.0021, 235 of 17004 | 0.0025, 262 of 17004 |
| `rtmpose-halpe26` | `x` | 0.0015, 181 of 17004 | 0.0019, 191 of 17004 |
