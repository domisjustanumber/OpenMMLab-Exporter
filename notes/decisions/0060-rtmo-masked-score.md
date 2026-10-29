# 0060 — RTMO: keep the in-graph NMS, give each row its masked score (`onnx_convert.masked_score`)

**Status:** accepted, 2026-10-29 (user: "let's go with B"; the host NMS cut is rejected, "Definitely
not C") · **Code:** `onnx_convert/masked_score.py` (`MASKED_SCORE_VERSION` `mscore1`), `rtmo/export.py`
(`GRAPH_VERSION` `rtmo2-mscore1`), `rtmo/contract.py` (`MASKED_SCORE_NODE`) · **Scripts:**
`scripts/rtmo_masked_score_check.py`, `scripts/rtmo_masked_score_bench.py` · Extends
[0020](0020-rtmo-sidecar-contract.md), [0025](0025-pose-export-only-and-rtmo.md) and D9. Answers the
open items 1 (NMS caps) and 3 (fp16) of 0025.

This entry uses ASD-STE100 Simplified Technical English.

## Question

The RTMO graph of mmdeploy keeps an ONNX `NonMaxSuppression` (mmdeploy `multiclass_nms` with
`output_index=True`). At batch > 1 it gives wrong rows. Which form of the graph is correct and also as
fast as the original graph?

## Decision

1. **The NMS stays in the graph.** The sidecar keeps `decode.selection: none` and the outputs `dets`
   `[B, Q, 5]` and `keypoints` `[B, Q, 17, 3]` with a dynamic row axis `Q` (0020, 0025). There is no
   NMS cut for RTMO.
2. **A host step gives each row its masked score.** `onnx_convert.masked_score.fix_masked_score`
   renames `dets` to `dets__rows` and makes a new `dets`: the box columns of `dets__rows` and the unused
   values of the row TopK (`/TopK_1`, the `keep_top_k` of mmdeploy). The keypoint decode still reads
   `dets__rows`. The step adds three nodes (`/masked_score/Slice`, `/masked_score/Unsqueeze`,
   `/masked_score/Concat`) and removes none. It finds the TopK by structure, not by name (module
   docstring).
3. **The RTMO raw export has three steps:** `mmdeploy_export`, `masked_score`, `specialize_batch`.
   `GRAPH_VERSION` is `rtmo2-mscore1`, so the next run makes every RTMO raw export again. `export_raw`
   stops when `GRAPH_VERSION` does not match `MASKED_SCORE_VERSION`.
4. **The contract** (`rtmo/contract.py`) also needs a `Concat` node with the name
   `/masked_score/Concat`. fp16 conversion keeps the name (it adds a `Cast` after the node). A graph
   made before this entry breaks the contract. Make it again with `--force`.
5. **The caps of mmdeploy stay:** `keep_top_k=50` rows for each image and
   `max_output_boxes_per_class=200`. They do not change the top 20 rows of an image, so they do not
   change COCO keypoint AP (`maxDets=20`). The user did not take the variant without caps (B′ below).

## The defects of the mmdeploy graph

mmdeploy `_select_nms_index` builds the masked rows `[N, K, 5]` after the NMS. A row that the NMS kept
for another batch item gets score 0 and index 0. One pad row with score 0 and index -1 follows. The
TopK `/TopK_1` on the masked score column gives the row order. The RTMO head rewrite discards the
masked rows and gathers the rows again from the unmasked candidates with the TopK indices. It does not
use the TopK values. So:

- **Batch > 1.** Each row of another batch item becomes a copy of anchor 0 of this image, with its
  real score. The study scan (300 images, batch 3, fp32) found 2 (t) and 0 (m) images with such rows
  above 0.1. On `000000010583.jpg` (t, batch position 1) the graph gave 27 rows instead of 16.
- **The pad row.** The pad row gets the real score of an anchor. The tail adds the batch offset to the
  index -1 before it gathers from the candidates of all batch items. At batch 1 the row is the last
  anchor of the image. At batch > 1 it is the last anchor of the previous batch item (item 0 takes the
  last item). On `000000010583.jpg` (m, batch 1) it gave one extra row with score 0.14. At batch 3,
  with that image at position 1, the same 0.14 row went to `000000010707.jpg` at position 2. That was
  the one m image of the scan with wrong rows.

The check of 5000 images below gives the full counts of both defects.

With the masked score, both kinds of rows score 0, and the threshold 0.1 of the decode removes them.

## The variants of the study (2026-10-28)

| Variant | Graph | Result |
|---|---|---|
| A | The mmdeploy graph | Wrong rows at batch > 1 and the pad row |
| **B** | **A with the masked score** | **Chosen.** Correct rows, the run time of A |
| B′ | B with larger `keep_top_k` and `max_output_boxes_per_class` | Not made. It adds rows only on crowded images |
| C | Host NMS cut with dense keypoints (`nms_cut` with row outputs) | Correct, no caps, 1.9 to 3.9 times slower |
| D | C with a TopK of K rows (by score) before the keypoint decode | Loses NMS survivors at every K tested |
| E | Batch 1 artifacts only | Rejected: the export matrix has batch 1 to 3 |
| F | Two graphs (network, then keypoint decode) | Not possible: the sidecar spec has one single-input graph for each artifact |

PyTorch on the host is not permitted (0027), and the NMS is not the cost (below).

### Run time (RTX 3070, CUDA, median of 2 rounds of 100 runs, 30 COCO images)

| Graph | A | B | C | D, K = 300 |
|---|---|---|---|---|
| t b1 fp32 | 4.30 ms | 4.27 ms | 11.58 ms | 6.26 ms |
| t b1 fp16 | 4.69 ms | 4.60 ms | 10.16 ms | 5.99 ms |
| t b3 fp32 | 7.39 ms | 7.35 ms | 28.71 ms | 14.15 ms |
| t b3 fp16 | 6.69 ms | 6.55 ms | 25.75 ms | 11.53 ms |
| m b1 fp32 | 11.06 ms | 11.02 ms | 28.50 ms | 13.06 ms |
| m b1 fp16 | 8.58 ms | 8.54 ms | 23.27 ms | 9.84 ms |
| m b3 fp32 | 29.83 ms | 29.79 ms | 81.53 ms | 36.60 ms |
| m b3 fp16 | 19.11 ms | 19.16 ms | 72.20 ms | 24.29 ms |
| l b1 fp32 | 19.10 ms | – | 36.30 ms | – |
| l b3 fp16 | 28.67 ms | – | 82.16 ms | – |

- The time is for one batch. The A fp16 graphs are the published files of 2026-10-21. The B fp16
  graphs are converted with `onnx_convert.fp16`.
- C is slow because the keypoint decode runs on every anchor (845 at 416x416, 2000 at 640x640), not
  on the kept rows. That is about 0.65 to 0.9 ms for each 100 rows and each image (C against A). D
  decodes K rows, so its time is between A and C.
- The host NMS of `onnx_runtime.decode_nms.NmsDecoder` on the C outputs takes 0.03 to 0.09 ms on the
  CPU and 0.29 to 0.63 ms on CUDA. The NMS is not the cost.
- The study timing script and the C and D graphs were scratch files. They are not kept.
  `scripts/rtmo_masked_score_bench.py` times A against B again (below).

### D loses rows (500 images, CPU, against the host NMS rows of C)

| K | t: missed rows / images | m: missed rows / images | Highest missed score (t / m) |
|---|---|---|---|
| 100 | 499 / 45 | 510 / 46 | 0.50 / 0.61 |
| 200 | 103 / 7 | 207 / 10 | 0.34 / 0.44 |
| 300 | 36 / 2 | 121 / 4 | 0.15 / 0.36 |

The candidates above 0.1 before the NMS are 20 to 26 for each image (median), and 595 at most. The
rows after the NMS are 2 to 3 (median), and 104 at most (m).

### The caps of B

| Cap | Effect |
|---|---|
| `pre_top_k=2000` (`/TopK`) | None: the anchor count is 845 (416x416) or 2000 (640x640), so the TopK keeps every row |
| `max_output_boxes_per_class=200` | None on 500 images: the most rows after the NMS was 66 (t) and 104 (m) |
| `keep_top_k=50` (`/TopK_1`) | Drops rows below rank 50: 4 (t) and 2 (m) images of 500 had more than 50 rows. In the check below, 23 (t) and 15 (m) images of 5000 had 50 rows or more |
| IoU 0.65 and score 0.1 as graph constants | fp16 stores them as float16 (0.64990234375, 0.0999755859375). The decode threshold is 0.1, so the score constant has no effect. The IoU constant can change a pair with an IoU in that gap |

The TopK and the NMS keep rows in score order, so the top 20 rows of an image are the same with and
without the caps. B′ would return more rows only on crowded images. The graph decodes the same row
count for each image of a batch: `min(keep_top_k, kept rows of the whole batch + 1)`. So B′ adds about
0.65 to 0.9 ms for each extra 100 rows and each image of the batch (the rate of C).

## Evidence for B

### Prototype (2026-10-28, CPU, scratch scripts)

- At batch 1, B gives A bit for bit (`dets`, `keypoints`), except the score of the pad row (now 0).
- B at batch 2 and 3 gives the rows of B at batch 1 (difference 0) on 36 images, for t and m, fp32 and
  fp16, with a static and a dynamic batch axis. A scan of 300 images (t and m, fp32, batch 3) found 0
  images with different rows.

### The ported step (`scripts/rtmo_masked_score_check.py`, 2026-10-29)

The script runs the export steps of `rtmo.export` on the host: it makes the batch axis of
`build/raw/rtmo-body7-<size>_b1_fp32.onnx` (2026-10-21) dynamic again, applies `fix_masked_score`,
specializes to batch 1, 2 and 3, and converts each to fp16 with `onnx_convert.fp16`. The same graphs
without the step are "orig". All sessions use `CPUExecutionProvider`. The input is the host `fit` of
COCO val2017 in file-name order. Rows are the rows above 0.1. Equal means the same row count and
`dets` and `keypoints` within 1e-3.

Run: 2026-10-29, onnxruntime 1.31.0, 5000 images in fp32 and 300 images in fp16, for t and m.

| Check | t fp32 | t fp16 | m fp32 | m fp16 |
|---|---|---|---|---|
| `rtmo.contract.validate`, new graphs (b1, b2, b3) | ok | ok | ok | ok |
| `rtmo.contract.validate`, orig graphs (b1, b2, b3) | rejected | rejected | rejected | rejected |
| New b1 equals orig b1, except the pad score | 5000/5000 | 300/300 | 5000/5000 | 300/300 |
| Orig b1 pad rows above 0.1 | 7 | 0 | 2 | 1 |
| Rows above 0.1 (new b1) | 30941 | 1933 | 24927 | 1497 |
| New b2 equals new b1 | 5000/5000 | 300/300 | 5000/5000 | 300/300 |
| New b3 equals new b1 | 4998/4998 | 300/300 | 4998/4998 | 300/300 |
| Orig b3 equals new b1 | 4981/4998 | 298/300 | 4992/4998 | 299/300 |

- The new graphs agree bit for bit (largest difference 0) at batch 1, 2 and 3. Batch 3 uses 4998
  images (the last full batch).
- The orig batch-3 graph has wrong rows on 17 (t) and 6 (m) images of 4998. These are the rows of
  both defects: the rows of another batch item and the pad row of the previous batch item. The first
  ones are `000000010583.jpg`, `000000028809.jpg` and `000000074733.jpg` (t), and
  `000000010707.jpg`, `000000115245.jpg` and `000000158660.jpg` (m).
- The pad row of the orig batch-1 graph scored above 0.1 on 7 (t) and 2 (m) images of 5000. The
  highest was 0.695 (`000000233771.jpg`, t). The masked score makes it 0.
- On 23 (t) and 15 (m) images of 5000, the graph gave 50 rows and no pad row. These images have 50
  or more rows after the NMS, so `keep_top_k` clips them. All the scores of these rows are the same
  in the orig and new graphs. The script finds the pad row by its new score 0, because a kept row
  scores 0.1 or more.

### The published artifacts (2026-10-29, run `20261029T185740Z`)

The export run made the 24 RTMO artifacts again (t, s, m, l; batch 1, 2, 3; fp32 and fp16).
`rtmo.contract.validate` accepts all 24. The raw records list the steps `mmdeploy_export`,
`masked_score` and `specialize_batch`. A scratch spot check used the six images of the batch defect
above:

- On `CPUExecutionProvider`, batch 2 and 3 give the rows of batch 1 bit for bit, for each size and
  precision.
- On `CUDAExecutionProvider`, the batch-1 rows also differ from the CPU rows on the same three crowded
  images (`000000028809.jpg`, `000000074733.jpg`, `000000158660.jpg`). Each changed row has a
  partner at IoU 0.72 to 0.96 in the other graph, near the IoU limit 0.65 of the NMS. Small numeric
  differences (TF32, fp16, other kernels for each batch size) change which of the two boxes the NMS
  keeps. So on CUDA the batch graphs are not bit for bit equal, but no row is a copy from another
  batch item. `000000010583.jpg` has no changed row in any graph.

### Run time of the ported step (`scripts/rtmo_masked_score_bench.py`)

Run: 2026-10-29, onnxruntime 1.31.0, RTX 3070 (driver 610.88), CUDA. The time is the median of 6
rounds of 100 runs for one batch, 30 COCO images. A is the orig graph and B is the new graph of the
check above. Both have the same fp16 conversion.

| Graph | A | B | B − A |
|---|---|---|---|
| t b1 fp32 | 4.36 ms | 4.37 ms | +0.01 ms |
| t b1 fp16 | 4.69 ms | 4.66 ms | −0.03 ms |
| t b3 fp32 | 7.42 ms | 7.37 ms | −0.05 ms |
| t b3 fp16 | 6.69 ms | 6.67 ms | −0.02 ms |
| m b1 fp32 | 11.07 ms | 11.14 ms | +0.07 ms |
| m b1 fp16 | 9.52 ms | 9.46 ms | −0.06 ms |
| m b3 fp32 | 29.71 ms | 29.72 ms | +0.01 ms |
| m b3 fp16 | 20.20 ms | 20.25 ms | +0.05 ms |
| l b1 fp32 | 19.21 ms | 19.27 ms | +0.06 ms |
| l b1 fp16 | 13.63 ms | 13.50 ms | −0.13 ms |
| l b3 fp32 | 47.19 ms | 46.78 ms | −0.41 ms |
| l b3 fp16 | 30.12 ms | 29.99 ms | −0.13 ms |

- B has the run time of A. Each difference is smaller than the spread of the rounds of one graph.
- The step adds three nodes. In fp16 it also adds one `Cast` (the converter keeps `/TopK_1` in fp32
  and casts its values to float16). A scratch ORT profile of t b1 fp16 found all the new nodes on
  `CUDAExecutionProvider`, 13 to 20 µs each in the profiler. A and B have the same 7 Memcpy nodes and
  the same 25 CPU nodes.
- A first run with 2 rounds gave +0.38 ms for t b1 fp16. Six alternating rounds did not repeat it
  (A 5.64 ms, B 5.54 ms in a scratch retime; the rounds went from 5 to 7 ms). The script now uses 6
  rounds.

## Not repeated

- Do not cut the RTMO NMS on the host. The keypoint decode then runs on every anchor (C above).
- Do not put a TopK of K rows before the keypoint decode. It loses rows at every K tested (D above).
- Do not use the TopK values of `/TopK` (the first TopK). They are also unused, but they are the
  candidate scores before the NMS. The masked score is in the values of the last TopK before `dets`.
- Do not check the batch defect with random input. Random input gives one row or none, so the batch
  graphs agree by chance. Use real images.

## Open

- **B′.** Raise `keep_top_k` and `max_output_boxes_per_class` by host surgery for crowded scenes. Not
  made, not timed.
- **Pose accuracy.** RTMO has no accuracy pass (D6). The AP of the ONNX graph against the source model
  is not measured. This entry changes no row in the top 20 at batch 1.
- **The upstream decode.** mmpose v1.3.2 `RTMOHead.predict` is not read. It can have other caps or a
  clamp.
- **`pad_value`.** The configs give `pad_val=(114, 114, 114)`. The sidecar declares the scalar 114. A
  scalar with `fit` depends on a known spec defect (OpenCV fills only channel 0 with a scalar border
  value). Not changed here.
