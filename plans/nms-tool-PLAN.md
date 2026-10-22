# Plan: `nms-tool/` — Append NMS to Detection ONNX Models (mmdeploy-independent)

## Purpose

A standalone tool that takes a no-NMS ONNX file (exported from mmdeploy or other
sources) and produces two NMS-appended variants — without any mmdeploy dependency.
Only supports detection models (RTMDet, YoloX initially).

## Location

`nms-tool/` subdirectory in repo root.

## Files

| File | Purpose |
|------|---------|
| `add_nms.py` | CLI entry point — args, orchestration, dispatch |
| `model_specific.py` | **Single file** — all model-type detection + output parsing (registry pattern) |
| `nms_builders.py` | Graph surgery: `build_standard_nms()` and `build_trt_efficient_nms()` |
| `PLAN.md` | This plan |

## CLI Design

```
python add_nms.py <input.onnx> \
    [--standard-nms] [--trt-nms]            # produce one or both (default: both)
    [--output-dir DIR]                       # default: same dir as input
    [--detect-model {auto,rtmdet,yolox}]     # override auto-detection
    [--nms-iou 0.6] [--nms-score 0.05] [--max-det 100]
```

Naming convention enforced internally:
- `foo.onnx` → `foo_op16.onnx` (standard NMS) and `foo_op16_trt.onnx` (TRT EfficientNMS)

## Auto-Detection (`model_specific.py`)

Registry-based dispatch:

```python
_model_registry = {
    'rtmdet': {'detect': detect_rtmdet, 'attach': attach_rtmdet},
    'yolox':  {'detect': detect_yolox,  'attach': attach_yolox},
}
```

Each `detect_*` inspects the ONNX graph and returns box/scores/labels tensor
names and how to extract them. Each `attach_*` wires the model's raw outputs
into the canonical (boxes, scores, labels) format expected by the NMS builders.

| Model | Detection signal | Extraction |
|-------|-----------------|------------|
| **RTMDet** | Output name `dets` (N, 5) + `labels` (N,) | `dets[:, :4]` → boxes, `dets[:, 4]` → scores, `labels` → class indices |
| **YoloX** | Single `output` (N, 5+C) or separate `boxes`/`scores` | `output[:, :4]` → boxes, `output[:, 4]` → obj score, `output[:, 5:]` → class scores |
| **Future** | Add entry — pair of callbacks in the dict | Arbitrary |

## Standard ONNX NMS (`nms_builders.py:build_standard_nms`)

1. Split boxes/scores from output tensor using ONNX `Slice` ops
2. Feed to `NonMaxSuppression` node (opset 11+)
3. `Gather` selected boxes, scores, class indices
4. Bump model opset import to 16
5. Outputs: `num_detections` (int64), `detection_boxes` (float32, N×4),
   `detection_scores` (float32, N), `detection_classes` (int64)
6. Save as `<stem>_op16.onnx`

## EfficientNMS_TRT (`nms_builders.py:build_trt_efficient_nms`)

1. Load via `onnx_graphsurgeon.import_onnx()`
2. Create `EfficientNMS_TRT` plugin node with NMS params
3. Disconnect original outputs; wire plugin outputs as graph outputs
4. Bump opset to 16
5. Outputs: `num_detections` (int32), `detection_boxes` (float32),
   `detection_scores` (float32), `detection_classes` (int32)
6. Save as `<stem>_op16_trt.onnx`

## Dependencies

```
onnx>=1.13
onnx-graphsurgeon>=0.3
numpy
```

## Extending for Future Detection Models

Add one entry to the `_model_registry` dict in `model_specific.py` with:
- `detect`: function that reads the ONNX graph, identifies output tensors,
  returns their names and extraction parameters
- `attach`: function that wires the model's raw outputs to the standard
  (boxes, scores, labels) format expected by the NMS builders

All model-specific work stays in a single file.

## Flow Diagram

```
input.onnx
    │
    ▼
add_nms.py
    │
    ├── onnx.load()
    ├── model_specific.detect_model(graph) → (model_type, box_t, score_t, label_t, num_classes)
    │
    ├── [if --standard-nms]
    │   └── build_standard_nms(graph, tensors, params) → <stem>_op16.onnx
    │
    └── [if --trt-nms]
        └── build_trt_efficient_nms(graph, tensors, params) → <stem>_op16_trt.onnx
```

## Decisions Made

| Question | Decision |
|----------|----------|
| Pose model handling | Skip with warning — only detection models supported |
| Tool location | New `nms-tool/` subdirectory |
| YoloX box format | Assume pre-decoded (all current sources go through mmdeploy) |
