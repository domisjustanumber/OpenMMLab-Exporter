# BRB1 — rtmw-wholebody133 l-256 and l-384: graph comparison, final files and parity of the three sizes

**Status:** evidence, 2026-12-08 (exporter guide, phase 2b; the user added `l-256` and `l-384`).

## Decision

The `l-256` and `l-384` files of [ADR-W1Z7](W1Z7-rtmw-l-sizes-of-the-old-freemocap-defaults.md)
come from the export chain of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). Three runs give
their evidence:

1. [`rtmw_l_graph_compare.py`](../scripts/rtmw_l_graph_compare.py) compares the graph facts of each
   new file with the `m` file of the same batch and precision (W1Z7 item 13). It uses `facts` of the
   decided script of [ADR-537T](537T-rtmw-m-graph-final-files-and-parity.md).
2. [`final_files_check.py`](../scripts/final_files_check.py) of 1MZ7 checks each file under the
   export root.
3. [`parity_reference_rtmw_sizes.py`](../scripts/parity_reference_rtmw_sizes.py) runs the upstream
   side and `rtmw` of the decided parity script of [ADR-0XHV](0XHV-parity-yolox-and-rtmw.md) for
   each size, with the gates of 0XHV. It writes one `parity/` folder of the rtmw payload. The
   wrapper pins the detector key to the `source.version` of the writer.

## Gates

The gates of 537T, set before the runs, for each size: the graph facts (the user rules on each
difference); the checks of 1MZ7; the crop of the package matrix equals the upstream crop
(difference 0); the keypoint gate `{bins: 1, outlier_fraction: 0.15}` on the median over the
persons; `raw_limit` as 0XHV.

## Evidence

- Tools: ONNX Runtime 1.30.0, onnx 1.22.0, the image `df-626f75c0e9cd`. The export chain gave two
  equal exports of 32 files. The 8 `yolox-person` files and the 8 `rtmw-wholebody133` `m` files equal
  the earlier files byte for byte.
- Graph comparison: `uv run python rtmw_l_graph_compare.py
  ../../exports/detectors/keypoint_detectors/rtmw/wholebody133` from `decisions/scripts`, one run.
  `l-256`: no fact differs for any of the 8 pairs; 490 nodes against 431 (fp32), and `Add` 17,
  `Conv` 122, `Mul` 130, `Sigmoid` 116 against 12, 104, 112, 98. `l-384`: the same op counts as
  `l-256`; only the input `[B, 3, 384, 288]` (against `[B, 3, 256, 192]`) and the outputs
  `simcc_x` 576 and `simcc_y` 768 bins (against 384 and 512) differ. The user accepted the `l-384`
  graph with no change on 2026-12-08.
- Final files: `uv run python decisions/scripts/final_files_check.py exports`, one run. Each of the
  32 files equals its lineage record. Each fp16 file has 0 CPU nodes on `cuda` and `trt-rtx`. Each
  b3 file converts to b1, b2 and b6 with max abs difference 0.
- Parity: `PYTHONPATH=. uv run python decisions/scripts/parity_reference_rtmw_sizes.py exports
  ../_datasets/coco_data/coco_val2017/coco temp/parity-work-l handover`, with `UV_NO_SYNC=1`, one
  run on 2026-12-08 at commit `7a58b54b7fd9ba529831f19b100ec2105eac3441`, EP `cpu`, OpenCV 5.1.0 on
  the host, seed 0, the b3 files. The skellytracker package equals the files of skellytracker
  `05c2e157f021f1d7f0367e2c9187ee2305d8cea7`, except 11 files of uncommitted work in the checkout
  (`core/eps/*`, `certification.py`, docs and tests); the detector, preprocessing and decode code
  equal the fit run of [ADR-462N](462N-rtmw-l-256-and-l-384-score-map-fit.md).

| Quantity, fp32 / fp16 | `m` | `l-256` | `l-384` |
|---|---|---|---|
| Persons (12 with a wide box) | 53 | 53 | 53 |
| Crop of the package matrix against the upstream crop (levels) | 0 / 0 | 0 / 0 | 0 / 0 |
| OpenCV 4.5.4 against 5.1.0, same matrix: max levels; max normalized | 6; 0.105 | 6; 0.105 | 6; 0.105 |
| SimCC export error | 1.40e-5 / 0.00699 | 1.57e-5 / 0.0137 | 1.39e-4 / 0.0674 |
| Outlier fraction median (gate 0.15) | 0.120 / 0.135 | 0.105 / 0.098 | 0.143 / 0.135 |
| Largest raw keypoint-score difference | 0.066 / 0.066 | 0.114 / 0.114 | 0.543 / 0.547 |
| Gate | pass / pass | pass / pass | pass / pass |
| `<size>.<precision>.npz` bytes | 260611 / 260611 | 259851 / 259887 | 265803 / 265846 |

- The `m` numbers equal 537T, and the `l-256` medians equal 0XHV.
- The raw score scale of `l-384` is about five times that of the 256x192 sizes (462N), so its
  export error and its raw score difference are larger in absolute terms.
- The two `l-384` array files are larger than the 256 KiB limit of `parity.md`, "Reference files".
  The user chose a change of that rule first. It went to the skellytracker session as a workflow
  finding on 2026-12-08, with the drafted edit 512 KiB.
