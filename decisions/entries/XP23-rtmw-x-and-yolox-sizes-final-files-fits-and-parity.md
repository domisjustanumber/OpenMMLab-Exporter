# XP23 — RTMW x sizes and the YOLOX sizes: final files, score maps, parity and the fp16 comparison on a GPU

**Status:** evidence, 2026-12-25 (exporter guide, phase 2b; sizes of [ADR-00EC](00EC-scope-of-the-more-models-pass.md)).

## Decision

The new sizes are `x-256` and `x-384` of `rtmw-wholebody133`, and `nano`, `tiny`, `s`, `l` and `x` of
`yolox-person`. These runs give the evidence for each size of the two families:

1. The export chain of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md), and
   [`size_graph_compare.py`](../scripts/size_graph_compare.py) against `l-256` and `m`.
2. [`topdown_score_map_fit.py`](../scripts/topdown_score_map_fit.py) for `x-256` and `x-384`.
3. [`parity_topdown.py`](../scripts/parity_topdown.py) and
   [`parity_yolox_sizes.py`](../scripts/parity_yolox_sizes.py), with the gates of
   [ADR-0XHV](0XHV-parity-yolox-and-rtmw.md). The keypoint gate counts whole bins (skellyspecs ADR-DF79).
4. [`fp16_gpu_check.py`](../scripts/fp16_gpu_check.py): each fp16 file against its fp32 file on `cuda` and
   `trt-rtx`. The CPU EP computes fp16 nodes in fp32, so it hides an overflow.

## Evidence

Tools: ONNX Runtime 1.30.0, the image `df-626f75c0e9cd` (built again on 2026-12-25 from the same
Dockerfile), one RTX 3070, one run of each script.

- **Files.** Two equal exports of 40 and 48 files. The 24 and 8 files of the old sizes equal the earlier
  files byte for byte.
- **Graphs.** 32 and 40 pairs. Only the input and output shapes differ, and the counts of `Add`, `Conv`,
  `Mul` and `Sigmoid`. Each fp16 file has 0 CPU nodes on `cuda` and `trt-rtx`.
- **Score maps**, COCO-WholeBody v1.0 val, 6352 persons, ground-truth boxes, no flip test, EP `cuda`:

| Size | Size pair | Group pairs | Check ECE fp32 / fp16 | p99 of the fp16 difference |
|---|---|---|---|---|
| `x-256` | a 8.0622, b -4.2114 | `body` a 7.9494, b -4.0804; `feet` a 7.8525, b -3.8727; `right_hand` a 8.7301, b -4.9361 | 0.0083 / 0.0082 | 0.0041 |
| `x-384` | a 0.8945, b -4.654 | `body` a 0.863, b -4.4286; `feet` a 1.0681, b -5.284; `right_hand` a 0.9732, b -5.547 | 0.0115 / 0.0115 | 0.0084 |

- **Parity `rtmw-wholebody133`**, 53 persons, EP `cpu`, commit `93c20d0ec01b612c3e59ceb960c2e9d9d4b7d4a6`, crop
  difference 0 for each size, fp32 / fp16:

| Size | SimCC export error | Median outlier fraction, whole bins (gate 0.15) | The same in float | Gate |
|---|---|---|---|---|
| `m` | 1.4e-05 / 0.00699 | 0.0677 / 0.0602 | 0.12 / 0.135 | pass / pass |
| `l-256` | 1.57e-05 / 0.0137 | 0.0451 / 0.0526 | 0.105 / 0.0977 | pass / pass |
| `l-384` | 0.000139 / 0.0674 | 0.015 / 0.015 | 0.143 / 0.135 | pass / pass |
| `x-256` | 1.58e-05 / 0.00925 | 0.015 / 0.015 | 0.158 / 0.158 | pass / pass |
| `x-384` | 0.000116 / 0.275 | 0.0301 / 0.0226 | 0.248 / 0.218 | pass / pass |

  The float count maps each point to image pixels and back. Rounding then makes a difference of
  exactly 1 bin larger than 1. `x-256` and `x-384` fail the gate only with that count.
- **Parity `yolox-person`**, 17 images, same commit, preprocessing difference 0 for each size, fp32 / fp16.
  The set has one more made image, 256 x 100, which reaches the rounding fraction 0.5 at 416:

| Size | Export error, box (model px) | Export error, score | Gate |
|---|---|---|---|
| `nano` | 0.000338 / 0.262 | 2.98e-07 / 0.000257 | pass / pass |
| `tiny` | 0.000107 / 0.263 | 5.36e-07 / 0.000236 | pass / pass |
| `s` | 0.000488 / 2.4 | 4.17e-07 / 0.000419 | pass / pass |
| `m` | 0.000519 / 2.76 | 4.77e-07 / 0.000257 | pass / pass |
| `l` | 0.000549 / 0.697 | 2.98e-07 / 0.000172 | pass / pass |
| `x` | 0.000488 / 0.441 | 4.77e-07 / 0.000473 | pass / pass |

- **fp16 against fp32 on the GPU EPs.** No size overflows. Over the parity items, the largest value between
  the nodes of the fp32 run is 465 to 1301 (RTMW) and 615 to 865 (YOLOX). The fp16 limit is 65504.
  - RTMW, 600 COCO persons: the largest change of a mapped confidence is 0.085 (`x-384`, `cuda`).
  - YOLOX, 300 COCO images, raw rows with an fp32 score of 0.3 or more: the largest box difference is
    3.3 px (`x`, `trt-rtx`). The largest raw score difference is 0.139 (`m`, `trt-rtx`).

## Not repeated

- Do not put a time limit on a run that opens a GPU session. Two killed runs marked `cuda` and `trt-rtx`
  as failed for each program on the PC until `skellytracker-eps retry`.
