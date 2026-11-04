# 0020 — RTMO fits the vNEXT bottom-up contract; sidecar writer emits `fit`

**Status:** evidence + implemented sidecar support, 2026-10-21; superseded by [5MH4](5MH4-pose-family-contracts.md), 2026-11-04 (main) · **Artifacts:**
`build/rtmo_probe/rtmo-body7-m_b1_fp32.onnx`
(sha256 `0dbaad50530f68b66b448f9f5be735fbe2cfd36b3a91bad7f8216b9ce2ab2250`),
[`rtmo-body7.yaml`](../rtmo-body7.yaml) (committed example)

## Decision

The vNEXT sidecar spec describes RTMO's graph and decode. A bottom-up one-stage model can be
declared as `role: [object_detector, pose_estimator]` with:

- a `dets` `detections` output, `[B, Q, 5]`, `fields: [x1, y1, x2, y2, score]`;
- a `keypoints` `poses` output, `[B, Q, 17, 3]`, `keypoint_axis: 2`;
- `decode.selection: none`, `score_field: score`, `box_format: xyxy`, `box_scale: pixel`,
  `is_person_only: true`, and no `max_detections` because `Q` is dynamic;
- `pose.estimator_type: bottom_up`, `requires_object_detector: false`,
  `decode: {method: coordinate, coordinate_scale: pixel}`;
- `input.normalization: none` with `color_format: bgr` (RTMO's `PoseDataPreprocessor` uses
  mean 0 / std 1 and `bgr_to_rgb: false`), and the full-frame `fit` resize with pad 114.

mmpose's `BottomupResize` warps the image with `cv2.warpAffine` to a **fractional** fit size.
The spec's `fit` method (scale `s = min(T_w/src_w, T_h/src_h)`, fractional `left`/`top`,
`warpAffine` with a constant border) describes it bit-exactly. A `letterbox` with integer
rounding is not equivalent: it is pixel-identical only when the scale is 1 (no resampling);
at any other scale, `cv2.resize` + pad already differs from `warpAffine`.

## Implementation

`exporter/sidecar.py` registers `rtmo-body7` as a **sidecar-only** family. `build_sidecar`
validates the real `dets` + `keypoints` graph and emits:

- `input.resize: {method: fit, pad_value: 114, interpolation: linear}` (no `pad_position`,
  `rounding`, `preserve_aspect_ratio`, or `crop_policy`);
- `color_format: bgr`, `normalization: none`;
- `dets` as `detections` with `fields: [x1, y1, x2, y2, score]` and `keypoints` as `poses`
  with `keypoint_axis: 2`;
- `decode.selection: none` and the bottom-up `pose` block.

`write_all_sidecars` includes the family, and `export_all` refreshes the RTMO sidecar when
its directory is present. `export_all` does **not** select RTMO: it is absent from
`ALL_MODELS` and the `--pose` matrix. The generated sidecar for the probe artifact lives at
`exports/detectors/keypoint_detectors/rtmo/body7/rtmo-body7.yaml` (gitignored).

## Evidence

Exported ad hoc from the upstream mmpose config (RTMO is not in the export matrix):

```text
python3 /repo/exporter/worker/export_fp32.py \
  --model-cfg /root/workspace/mmpose/configs/body_2d_keypoint/rtmo/body7/rtmo-m_16xb16-600e_body7-640x640.py \
  --deploy-cfg /root/workspace/mmdeploy/configs/mmpose/pose-detection_rtmo_onnxruntime_dynamic.py \
  --weights /rtmo_pth/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.pth \
  --out .../rtmo-m_b1_fp32_dynamic.onnx --img-h 640 --img-w 640
```

The graph passed `onnx.checker` and declares:

| Tensor | Shape |
|---|---|
| `input` | `[1, 3, 640, 640]` (batch specialized) |
| `dets` | `[1, -1, -1]` — 5 fields |
| `keypoints` | `[1, -1, 17, 3]` |

Runtime rows are dynamic: 4 rows on `000000000285.jpg` (3 with score > 0.1) and 11 on
`000000005503.jpg` (10 above 0.1). Keypoints are row-aligned with `dets`: every kept
detection's keypoints fall inside its own box, while the shifted-row control mostly does not.
One image with no above-threshold person still produced a single row with score ~6e-8, so
`confidence_threshold_default` must be declared (0.1, the upstream `score_thr`) to drop it.

`notes/decisions/scripts/rtmo_sidecar_probe.py --sidecar` checks 19 relevant vNEXT rules
against the real graph and the candidate sidecar; all pass. The candidate is
[`rtmo-body7.yaml`](../rtmo-body7.yaml).

### Preprocessing: `BottomupResize` vs spec letterbox

`center` padding is required — `top_left` is wrong for RTMO. The spec's integer rounding is
the remaining difference (probe script, mmpose `BottomupResize` as reference):

| Image (w×h) | Fit extent (w×h) | `center` letterbox pixel diff | Top-box IoU | Keypoint mean / max Δ |
|---|---|---|---|---|
| 586×640 | 586×640 (scale 1) | 0 | 1.000 | 0 / 0 px |
| 320×240 | 640×480 (integral, scale 2) | mean 2.07, max 81 | 0.746 (top detection changed) | 1.43 / 8.60 px |
| 333×500 | 426.24×640 | mean 0.46, max 35 | 0.988 | 2.26 / 7.90 px |
| 288×307 | 600.39×640 | mean 4.74, max 88 | 0.972 | 5.13 / 17.89 px |

For comparison, declaring `pad_position: top_left` changes 83–95% of input pixels and shifts
the top detection's keypoints by 29–156 px on average. The two fractional-extent images are
real COCO val2017 detections (top scores 0.63 and 0.18); their difference is a sub-pixel
resize difference amplified by the model, not a geometry error.

The full-frame `fit` method reproduces mmpose bit-exactly on all four images
(`input_max_abs_diff: 0`) and gives identical detections and keypoints.

## Not repeated

- **Do not use `affine_person_crop`.** RTMO is bottom-up and consumes the whole image; it has
  no upstream person box.
- **Do not use `selection: nms`.** RTMO's NMS is inside the graph (`pose-detection_rtmo_onnxruntime_dynamic.py`
  keeps it), so the host must use `selection: none`. The spec's illustrative RTMO excerpt
  (`selection: nms`, fixed 100 rows) does not match this export.
- **Do not declare `max_detections`.** NMS-selected rows vary; `max_detections` only describes
  a fixed graph-final row count.
- **Do not try to fix RTMO with a different letterbox `rounding`.** The mismatch is not only
  fractional extents: at 320×240 → 640×480 (integer extents, scale 2), `cv2.resize` + pad
  already differs from `cv2.warpAffine` (mean 2.07/255, max 81). The spec needs a distinct
  full-frame affine-fit method.
- **Normalization is not ImageNet.** RTMO uses raw 0–255 BGR (`mean 0`, `std 1`,
  `bgr_to_rgb: false`), so declare `normalization: none` and `color_format: bgr`.
- **skellytracker's `ResizeSpec` / `fit_preprocess` now support `fit`**, but the full
  `SidecarModel` still lacks the vNEXT decode fields (`selection`, `is_person_only`, ...).
  The RTMO sidecar's preprocessing block validates; the full sidecar cannot load until the
  remaining vNEXT decode implementation ships.
- **`schema_version: vNEXT` is the spec's placeholder**, used by the other exporter sidecars
  until skellytracker publishes a release version string. It does not satisfy the spec's
  released-version pattern; that is a spec-wide pending item, not RTMO-specific.

## Open

- RTMO is a sidecar-only family: it is not in `ALL_MODELS`, has no export config/weights in
  the checkout, and has no host-side ONNX AP evaluation. Only RTMO-M 640×640 fp32 was probed;
  T (416×416), S/L and the coco/crowdpose variants are untested.
- The spec's **summary table** lists `fit`, and skellytracker implements it, but the detailed
  `input.resize` table/algorithm/unprojection/validation text still omits it. Those sections
  need to be added for the spec to be internally consistent.

_Edited 2026-11-04 (main): link repair._
