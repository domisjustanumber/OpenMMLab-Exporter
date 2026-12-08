# 537T — rtmw-wholebody133 m: graph comparison, final files and parity, and the yolox-person m parity run again

**Status:** evidence, 2026-12-08 (exporter guide, phase 2b; the user replaced rtmw `l-256` with `m`).

## Decision

The `m` files of [ADR-M007](M007-second-pass-scope-and-rtmw-m-source.md) come from the export chain
of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). Three runs give their evidence:

1. [`rtmw_m_graph_compare.py`](../scripts/rtmw_m_graph_compare.py) compares the graph facts of each
   `m` file with the `l-256` file of the same batch and precision (M007 item 11).
2. [`final_files_check.py`](../scripts/final_files_check.py) of 1MZ7 checks the lineage, the fp16
   GPU placement and the batch conversion of each file under the export root.
3. [`parity_reference_m.py`](../scripts/parity_reference_m.py) runs the decided parity scripts of
   [ADR-0XHV](0XHV-parity-yolox-and-rtmw.md) with the rtmw size `m`. The decided scripts do not
   change. The run also repeats the `yolox-person` `m` parity on the same files, and writes
   `parity/` of both payloads.

## Gates

These gates were set before the parity run. They are the gates of 0XHV, with the rtmw size `m`.

| Quantity | Gate | Kind and source |
|---|---|---|
| Graph facts of `m` against `l-256` | no fact differs; op counts can differ | the user rules on each difference (M007 item 11) |
| Lineage, fp16 placement, batch conversion | each SHA-256 and size equals its record; 0 CPU nodes on `cuda` and `trt-rtx`; b3 to b1, b2 and b6 converts, max abs difference 0 | the checks of 1MZ7 |
| Preprocessed input, `yolox-person` | max abs difference 0 for each image | pass gate; parity.md step 4 |
| Preprocessed input, `rtmw-wholebody133` | the crop of the package warp matrix, warped with the OpenCV of the container, equals the upstream crop (difference 0) for each person; the difference of the two OpenCV builds is recorded | pass gate for the crop geometry; parity.md step 4 |
| `yolox-person` final boxes and scores | `final_limit` = the export error in the final quantity (0XHV) | pass gate |
| `rtmw-wholebody133` keypoints | `{bins: 1, outlier_fraction: 0.15}`: the median over the persons | pass gate; parity.md default |
| `raw_limit` | as 0XHV | parity.md defaults |

The images and branches are those of 0XHV.

## Evidence

- Tools: skellytracker `d6da1085` (the installed package equals the files of that commit), ONNX
  Runtime 1.30.0, onnx 1.22.0; the image `df-626f75c0e9cd` for the export and the upstream side.
- Graph comparison: `uv run python decisions/scripts/rtmw_m_graph_compare.py temp/l-256-v7
  exports/detectors/keypoint_detectors/rtmw/wholebody133`, one run on 2026-12-08. No fact differs
  for any of the 8 pairs: the same input, outputs, opset 18, IR version, producer, op types, first
  node, no normalization op at the input, no NMS or TopK, 0 CPU nodes. The `m` graph has fewer
  repeats of the same blocks (`deepen_factor=0.67`): 431 nodes against 490 (fp32), and `Add` 12,
  `Conv` 104, `Mul` 112, `Sigmoid` 98 against 17, 122, 130, 116. Thus the user had no difference
  to rule on.
- Final files: `uv run python decisions/scripts/final_files_check.py exports`, one run on
  2026-12-08. Each of the 16 files equals its lineage record. Each fp16 file has 0 CPU nodes on
  `cuda` and `trt-rtx` at b1, b2, b3 and b6. Each b3 file converts to b1, b2 and b6 with max abs
  difference 0.
- The export chain gave two equal exports, and the 8 `yolox-person` files equal the files of
  version 5 byte for byte.
- Parity: `PYTHONPATH=. uv run python decisions/scripts/parity_reference_m.py exports
  ../_datasets/coco_data/coco_val2017/coco temp/parity-work-m handover`, one run on 2026-12-08 at
  commit `c5508669ec400991556a856e875b4e1b2d57c9b7`, ONNX Runtime 1.30.0, EP `cpu`, OpenCV 5.1.0
  on the host, seed 0. The ONNX files are the b3 files of the lineage.

| Quantity | `rtmw-wholebody133` m fp32 | `rtmw-wholebody133` m fp16 |
|---|---|---|
| Persons (12 with a wide box) | 53 | 53 |
| Crop of the package matrix against the upstream crop, one OpenCV (levels) | 0 | 0 |
| OpenCV 4.5.4 against 5.1.0, same matrix: max levels; max normalized | 6; 0.105 | 6; 0.105 |
| SimCC export error | 1.40e-5 | 0.00699 |
| Outlier fraction: min, median, max | 0, 0.120, 0.850 | 0, 0.135, 0.865 |
| Largest raw keypoint-score difference | 0.066 | 0.066 |
| Gate (median at most 0.15) | pass | pass |
| `m.<precision>.npz` bytes | 260611 | 260611 |

- `yolox-person` m: each number equals the run of 0XHV (fp32 and fp16 pass, ratio 1.0 and
  0.99999953, 16 images, 51 rows), and both `m.<precision>.npz` files are byte-equal to the files of
  0XHV.
- The rtmw median has less margin than `l-256` (0.105 and 0.098 in 0XHV). In fp32, 8 of the 10
  largest outlier fractions are persons of image `coco_000000077460`, and 2 are of
  `coco_000000028993`, as in 0XHV. The crop geometry is the same on both sides (matrix effect 0).
