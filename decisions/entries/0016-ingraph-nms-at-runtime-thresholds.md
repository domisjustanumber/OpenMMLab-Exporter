# 0016 — In-graph NMS at runtime thresholds: what it costs

**Status:** evidence, 2026-10-20; used by [T05Z](T05Z-person-detectors-and-nms-cut.md), 2026-11-04 (main) · **Script:** `scripts/bench_ingraph_nms.py`

## Question

[0008](0008-cut-nms-tail.md) measured in-graph NMS as most of the runtime, but that was
mmdeploy's NMS at score threshold **0.0**. If NMS were put back in the graph with a runtime
threshold (0.3–0.7), as a YOLO26-style "final rows" artifact would need, would it still cost
much?

## Method

The 0015 artifacts were used. `rtmdet-tiny_b1_fp32` (80 classes) and
`rtmdet-person-medium_b1_fp32` (1 class) had ONNX `NonMaxSuppression` appended at a fixed
score threshold. That variant was compared against the dense graph plus the host decode
(torchvision NMS on CUDA for the CUDA run, on CPU for the CPU run). Each figure is the median
over 200 COCO images, batch 1, RTX 3070, in milliseconds per image. On 50 images, both paths
kept the same number of detections at 0.3 and 0.7.

## Results

| Model | Provider | Threshold | Dense inference only | Dense + host decode | In-graph NMS |
|---|---|---|---|---|---|
| tiny (80 classes) | CUDA | 0.3 | 6.0 | **7.3** | **15.1** |
| tiny | CUDA | 0.7 | 6.0 | **7.2** | **16.9** |
| tiny | CPU | 0.3 | 18.9 | 20.0 | 19.2 |
| tiny | CPU | 0.7 | 18.6 | 18.7 | 19.3 |
| person-medium (1 class) | CUDA | 0.3 | 14.0 | 15.0 | 14.4 |
| person-medium | CUDA | 0.7 | 14.0 | 14.9 | 14.3 |
| person-medium | CPU | 0.3 | 65.2 | 68.2 | 67.8 |
| person-medium | CPU | 0.7 | 68.6 | 68.1 | 68.6 |
| tiny | CUDA | 0.001 | 5.9 | 73.3 | 37.6 |
| person-medium | CUDA | 0.001 | 14.0 | 16.1 | 14.8 |

## Conclusions

- **80 classes on CUDA: in-graph NMS still costs about 9–11 ms per image even at 0.3–0.7.** That
  doubles tiny's frame time (7.3 → 15–17 ms). The cost does not come from the candidate count,
  which is small at these thresholds. It is onnxruntime's CUDA `NonMaxSuppression` kernel doing
  per-class work over all 80 classes. An earlier expectation in this session, that the cost would
  be negligible once thresholds were realistic, was **wrong** for multi-class models on CUDA.
- **Single class (person), or CPU: negligible.** In-graph and host decode are within about 1 ms.
- **At 0.001 (validation) the two paths do different work and can't be compared.** The in-graph
  variant caps 300 boxes per class (`max_output_boxes_per_class`), while the host decode is
  uncapped, so the counts differ on every image.
- This supports keeping NMS out of COCO-80 graphs ([0008](0008-cut-nms-tail.md)). For person-only
  models, an in-graph or "final rows" variant would cost nothing measurable, if a consumer ever
  needs `selection: none` for the person family.
- For a host-side NMS without torch, this is a caution. If the ONNX `NonMaxSuppression` decode
  graph is used on CUDA for 80-class models, measure it: on this evidence it is slower than
  torchvision's CUDA `batched_nms`.
