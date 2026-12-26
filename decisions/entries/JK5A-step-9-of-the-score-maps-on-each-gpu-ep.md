# JK5A — Step 9 of `score-map-fit-v1` on each GPU EP: one file fails on `directml`

**Status:** evidence, 2026-12-26 (the user decided that step 9 applies to each GPU EP that skellytracker offers, and that
the worst result counts).

## Decision

Step 9 compares the confidence of the fp16 file with that of the fp32 file. The earlier runs used only `cuda`. These runs
add `trt-rtx` and `directml`.

- `cuda` and `trt-rtx`: each of the 19 sizes passes.
- `directml`: `rtmpose-coco17-body7` `m-384` fails with 0.0257 (limit 0.02). The other 6 sizes of the family pass. The run
  stopped at this failure, so the 12 sizes of `rtmpose-halpe26` and `rtmw-wholebody133` are not measured.
- `coreml`: to run. It runs only on macOS, and no Mac was available.

No ONNX file and no sidecar changed. This entry makes no decision about the file that fails.

## Evidence

The 99th percentile of the confidence difference, limit 0.02:

| Family | Size | `cuda` | `trt-rtx` | `directml` |
|---|---|---|---|---|
| `rtmpose-coco17-body7` | `t` | 0.0078 | 0.0113 | 0.0118 |
| `rtmpose-coco17-body7` | `s` | 0.011 | 0.0138 | 0.0154 |
| `rtmpose-coco17-body7` | `m-256` | 0.0092 | 0.0111 | 0.0164 |
| `rtmpose-coco17-body7` | `l-256` | 0.0105 | 0.011 | 0.0128 |
| `rtmpose-coco17-body7` | `m-384` | 0.0111 | 0.0127 | **0.0257, fails** |
| `rtmpose-coco17-body7` | `l-384` | 0.0129 | 0.0139 | 0.019 |
| `rtmpose-coco17-body7` | `x` | 0.0126 | 0.0104 | 0.0148 |
| `rtmpose-halpe26` | `t` | 0.013 | 0.0155 | not measured |
| `rtmpose-halpe26` | `s` | 0.0178 | 0.0193 | not measured |
| `rtmpose-halpe26` | `m-256` | 0.0111 | 0.0132 | not measured |
| `rtmpose-halpe26` | `l-256` | 0.013 | 0.0122 | not measured |
| `rtmpose-halpe26` | `m-384` | 0.0175 | 0.0167 | not measured |
| `rtmpose-halpe26` | `l-384` | 0.0158 | 0.0159 | not measured |
| `rtmpose-halpe26` | `x` | 0.0095 | 0.0109 | not measured |
| `rtmw-wholebody133` | `m` | 0.004 | 0.0075 | not measured |
| `rtmw-wholebody133` | `l-256` | 0.0034 | 0.007 | not measured |
| `rtmw-wholebody133` | `l-384` | 0.0036 | 0.0092 | not measured |
| `rtmw-wholebody133` | `x-256` | 0.0041 | 0.008 | not measured |
| `rtmw-wholebody133` | `x-384` | 0.0084 | 0.0069 | not measured |

- **Script:** [`score_map_step_9.py`](../scripts/score_map_step_9.py), one run of each cell of `trt-rtx` and `directml`. It
  applies the published pairs and makes no fit. The fp32 and the fp16 file run on the same EP.
- **Data:** COCO 2017 val and COCO-WholeBody v1.0 val with 6352 persons, and Halpe val with 5855. Ground-truth boxes, no
  flip test, the b3 files.
- **Tools:** ONNX Runtime 1.30.0, skellytracker `6b0d709c`, one RTX 3070 for each EP. No AMD or Intel GPU ran `directml`.
- **`cuda`:** the numbers of [ADR-0JVJ](0JVJ-rtmpose-fits-fp16-checks-batch-check-and-parity.md) (RTMPose),
  [ADR-CVN8](CVN8-rtmw-m-score-map-fit.md) (`m`), [ADR-462N](462N-rtmw-l-256-and-l-384-score-map-fit.md) (`l-256`, `l-384`) and
  [ADR-XP23](XP23-rtmw-x-and-yolox-sizes-final-files-fits-and-parity.md) (`x-256`, `x-384`), on the published files. As a
  control, the script ran `rtmpose-coco17-body7` `t` on `cuda` again. It gave the same numbers: 0.0078, and the ECE values
  0.0276 and 0.0277.
- **ECE:** in each measured cell of `trt-rtx` and `directml`, the two check-split values differ by 0.0008 or less (limit 0.005).
- **No fallback:** on `directml`, each of the 19 fp16 b3 files loads with 0 nodes on the CPU EP. The package raises an
  error when a session does not start on the named EP.
- **Smallest margin that passes:** 0.0193, `rtmpose-halpe26` `s` on `trt-rtx`.
- **Not run on `directml`:** the comparison with the limits of skellyspecs ADR-V59Y
  ([ADR-BF7B](BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md) has `cuda` and `trt-rtx`), also for `yolox-person`.
