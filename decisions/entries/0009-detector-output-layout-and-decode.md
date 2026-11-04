# 0009 — Detector output layout and sidecar decode contract

**Status:** accepted for this repo, 2026-10-20; superseded by [CT0V](CT0V-detector-output-and-decode.md), 2026-11-04 (main). The sidecar format depends on a pending
skellytracker spec revision (see "Spec dependency").

## Decision

### Outputs (written by `exporter/nms_cut.py`)

| Family | Outputs |
|---|---|
| `rtmdet` (COCO-80) | `boxes [N, A, 4]` + `class_logits [N, A, 80]` |
| `rtmdet-person` | `boxes [N, A, 4]` + `scores [N, A]` (the single class axis squeezed) |

- `boxes` are `xyxy` in model-input (letterboxed-canvas) pixels.
- `class_logits` and `scores` are already sigmoid-activated.
- `A` is 8400 at 640 and 2100 at 320. The sidecar's family-level `outputs[].shape` therefore
  uses `-1` for the row dim, and per-batch `output_shapes` carry the concrete values.

### Sidecar (written by `exporter/sidecar.py`)

- `schema_version: vNEXT`. This is the spec's own placeholder; replace it with the real
  skellytracker release once the spec revision ships.
- `input`:
  - `color_format: bgr`, `normalization: imagenet_bgr` (BGR-ordered stats from `vNEXT` on);
  - `resize: {method: letterbox, pad_position: top_left, rounding: half_up, pad_value: 114, interpolation: linear}`
    (`sidecar.DETECTOR_RESIZE`).
- `decode`:
  - `selection: nms`, `boxes_output: boxes`;
  - `class_logits_output: class_logits` with `score_activation: none` (COCO), or
    `scores_output: scores` (person);
  - `is_person_only`, `confidence_threshold_default: 0.7`, `clamp_boxes: true`;
  - `nms` from `models.FAMILY_NMS`.

| Family | `nms.iou_threshold` | `nms.score_threshold` | `nms.post_nms_top_k` |
|---|---|---|---|
| `rtmdet` | 0.65 | 0.001 | 300 |
| `rtmdet-person` | 0.6 | 0.05 | 100 |

These are the upstream `test_cfg` values, resolved from the configs in the exporter image.
`rtmdet_{tiny,s,m,l,x}` inherit rtmdet_l's; the person configs override them.

### Decode semantics (implemented by `exporter/onnx_eval.SidecarDecoder`)

1. Candidates: every (row, class) pair with `score > nms.score_threshold`. A row may yield
   several candidates, one per class.
2. Per-class hard NMS (suppress IoU > threshold) on **unclamped** boxes in model-input pixels.
3. Keep the top `post_nms_top_k` survivors by score.
4. Letterbox unprojection, using the rounded `n_w`/`n_h` and the pad offsets.
5. Clamp to the source image.

## Why the letterbox is hardcoded, not read from `pipeline.json`

mmdeploy's `pipeline.json` describes **its own SDK runtime**, which stretches. That is not the
mmdet test pipeline both PyTorch and the ONNX eval use: `Resize(keep_ratio=True)` rounding with
`int(x + 0.5)`, then `Pad` bottom/right with 114. A sidecar built from `pipeline.json`
described the wrong preprocessing. The values were confirmed by AP:

| rtmdet-tiny, 500 val images | AP |
|---|---|
| letterbox | 0.449 |
| stretch | 0.437 |

## Evidence: measured parity (full COCO val2017, fp32, CUDA)

| Model | Decode | AP | AR | ΔAP vs PyTorch |
|---|---|---|---|---|
| person-medium | spec decode (above) | **0.6255** | 0.7248 | 0.0000 |
| tiny | mmdet decode (per-level `nms_pre`, clamp before NMS) | 0.4113 | 0.6054 | +0.0001 |
| tiny | **spec decode, every (row, class) pair** | **0.4114** | 0.6056 | +0.0002 |
| tiny | spec decode, best class per row only | 0.4061 | 0.5743 | **−0.0051** |

- **Multi-label candidates are required.** Best-class-per-row (which the old spec could
  express as `scores` + `class_ids`) fails the 0.005 fp32 limit.
- **`nms_pre` is deliberately omitted.** mmdet keeps the top 30000 (COCO) or 1000 (person)
  candidates per feature level. Dropping it changed AP by +0.0001 on tiny and 0 on person.
  Its only cost is eval-time decode at the 0.001 threshold: about 400 ms per image with CPU
  torchvision NMS, against about 70 ms with the cap. That is why the host eval does NMS on the
  GPU ([0014](0014-dependencies-onnxruntime-gpu-torch.md)). At runtime thresholds it is about
  1.5 ms.
- **Clamping after NMS** (spec) instead of before (mmdet) is invisible in AP.

Measured with `scripts/onnx_coco_eval_dense.py` (modes `mmdet`, `spec_multilabel`,
`spec_single`).

## Spec alignment

The updated skellytracker `sidecar-spec.md`
now documents the RTMDet-person `boxes` + `scores` layout, host-side `selection: nms`, and
input-size-dependent row counts. The sidecar writer follows that vNEXT example and rejects
artifacts whose output names or tensor shapes cannot be described by it. The real skellytracker
release identifier is still pending; `vNEXT` remains the spec's placeholder.

The earlier COCO-80 `class_logits` + NMS design above is no longer part of this exporter's
published family set ([0017](0017-person-detectors-only.md)).

## Superseded

`notes/sidecar-spec-companion-outputs.md` was an earlier spec proposal for the capped `dets` +
int64 `labels` layout (`class_ids` companion, `max_detections` rules). The skellytracker spec
absorbed it, and this layout replaced it, so the note was deleted. It is still in git history.

## Not yet done (Phase 4 remainder)

`DETECTOR_RESIZE` and `FAMILY_NMS` are constants checked by hand against the configs. The plan
is for the export worker to resolve the upstream config in the container and write a
`<stem>.preprocess.json`, so these come from the config instead.

_Edited 2026-11-04 (main): link repair._
