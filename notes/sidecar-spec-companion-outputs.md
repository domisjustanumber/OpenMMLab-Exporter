# Sidecar spec proposal — detection companion outputs & `max_detections`

**Target:** `freemocap/skellytracker`, branch `philip/sidecar_implementation`, `specs/sidecar-spec.md`
**Status:** proposal / ready-to-PR draft
**Schema bump:** additive — bump `schema_version` to the release that ships this (placeholder `vYYYY.MM.BUILD`)

---

## Why

MMDeploy / OpenMMLab detectors emit their outputs **split across two row-aligned tensors**:

```text
dets    [B, N, 5]  float32   x1, y1, x2, y2, score
labels  [B, N]     int64     class id, row-aligned with dets
```

The spec currently assumes the opposite: **one** `detections` tensor whose `fields` list *every*
column, including `class_id`. That makes three existing rules unsatisfiable for such exporters:

1. `outputs[].semantic` is a closed enum (`detections`, `simcc_x`, `simcc_y`, `simcc_z`, `heatmap`,
   `keypoints`, `poses`) — the class-id tensor has no legal semantic.
2. "…declares **exactly one** output with `semantic: detections`, and that output declares `fields`."
3. "`decode.class_field` (when authored) **appears in the `detections` output's `fields`**."

So the class-id tensor is unrepresentable and `class_field` cannot be authored. Packed exporters
(e.g. YOLO26, which emits one `[N, 300, 6]` tensor) fit the current spec; split exporters do not.

A second, related gap is `decode.max_detections`, which today conflates an artefact bound with a
host default (see [Part 2](#part-2--max_detections)).

## Change summary

| # | File location | Change |
| --- | --- | --- |
| 1 | Common fields → `outputs` (common) | Add `class_ids`, `scores` to the `semantic` enum; extend the role-mapping sentence |
| 2 | Detection fields → `outputs` (detection) | `fields` declared authoritative for last-dim width; **new** "Detection companions" subsection |
| 3 | Detection fields → `decode` | `score_field`/`class_field` may be satisfied by a companion; `max_detections` redefined; **new** `max_detections_default` |
| 4 | Validation rules | Replace field-resolution + `max_detections` bullets; add companion rules |
| 5 | Changelog | New row |
| 6 | Reference examples | New "OpenMMLab split detection outputs (RTMDet)" example |

---

## Part 1 — Detection companion outputs

### 1.1 Common fields → `outputs` (common)

**REPLACE** the `semantic` row:

````markdown
| semantic | enum | yes | Closed set: `detections`, `class_ids`, `scores`, `simcc_x`, `simcc_y`, `simcc_z`, `heatmap`, `keypoints`, `poses`. Links the tensor to `decode` / `pose.decode`. `class_ids` and `scores` are detection *companions* (see Detection companions). |
````

**REPLACE** the role-mapping paragraph:

````markdown
A sidecar with both roles lists every tensor in one `outputs` array. Each tensor's
`semantic` routes it to its decoder: `detections` → `decode` (detection); pose
semantics → `pose.decode`. Semantics map to roles as follows: `detections`,
`class_ids`, and `scores` require `role` to include `object_detector` (a both-role
model such as RTMO emits `detections` as well); `simcc_x`/`simcc_y`/`simcc_z`/
`heatmap`/`keypoints`/`poses` require `role` to include `pose_estimator`.
````

### 1.2 Detection fields → `outputs` (detection)

**REPLACE** the `fields` row:

````markdown
| fields | array | conditional | Ordered field names per detection row (e.g. `[x1, y1, x2, y2, score, class_id]`). Required when `semantic: detections`. `fields` is **authoritative for the tensor's last-dim width** — the width is taken from `fields`, not from `shape` (which may be dynamic or omitted). |
````

**ADD** a new subsection immediately after `### outputs (detection)`:

````markdown
### Detection companions

Some exporters — notably OpenMMLab / MMDeploy — emit a detector's geometry and
scores in one tensor and its class ids in a **separate, row-aligned** tensor,
rather than one packed tensor. A `detections` output may therefore be accompanied
by companion outputs:

|  |  |  |
| --- | --- | --- |
| `class_ids` | Row-aligned class-id tensor. ONNX dtype `int32` or `int64`. | — |
| `scores` | Row-aligned score tensor. ONNX dtype `float32` or `float16`. | — |

Example — MMDeploy-style split detector outputs:

```yaml
outputs:
  - name: dets
    dtype: {fp32: float32, fp16: float32, int8: float32}
    shape: [-1, -1, -1]     # instance dim dynamic; width from `fields`
    rank: 3
    semantic: detections
    fields: [x1, y1, x2, y2, score]
  - name: labels
    dtype: {fp32: int64, fp16: int64, int8: int64}
    shape: [-1, -1]
    rank: 2
    semantic: class_ids
```

Rules:

- A sidecar declares **at most one** `class_ids` companion and **at most one**
  `scores` companion; each requires `role` to include `object_detector`.
- A companion is **row-aligned** with its `detections` output: its shape equals
  `detections.shape[:-1]` (so `[B, N]` for a `[B, N, 5]` detections tensor), and
  row `i` of the companion describes detection row `i`.
- A companion declares no `fields`; it carries exactly one implicit field —
  `class_id` for `class_ids`, `score` for `scores`.
- `companion_to` (string, optional) names the `detections` output the companion
  belongs to. It may be omitted when the sidecar declares exactly one `detections`
  output; it is **required** when more than one is declared.
- A companion's dtype may differ from the `detections` tensor's and may differ
  per precision (e.g. `int64` class ids beside `float32` boxes).
- `output_shapes` (under `sizes.<size>.onnx.batch_artifacts.<N>`) is parallel to
  `outputs` and therefore includes one entry per companion.
````

### 1.3 Detection fields → `decode` (detection)

**REPLACE** these rows in the `decode` table:

````markdown
| score_field | string | no | Field name for confidence (e.g. `score`); must appear in `fields` or be supplied by a `scores` companion. |
| class_field | string | no | Field name for class ID (e.g. `class_id`); must appear in `fields` or be supplied by a `class_ids` companion. |
| max_detections | int | no | **No default.** The maximum number of detection rows the model can emit — an *artifact* property. Omit when the model imposes no fixed cap (see Validation rules). For a bottom-up `poses` model this equals the tensor's instance count `N`. |
| max_detections_default | int | no | Host-facing post-NMS cap hint, default `300`. A *host* default only — it does not describe the artifact. |
````

`box_format`, `class_id_base`, `person_class_id`, `may_include_non_person_classes`, `requires_nms`,
and `confidence_threshold_default` are unchanged.

### 1.4 Validation rules

**REPLACE** the field-resolution bullet:

````markdown
An `object_detector`'s `decode.score_field` / `decode.class_field` (when authored)
appear in the `detections` output's `fields`, **or** are supplied by a declared
`scores` / `class_ids` companion; `decode.box_format` (when present) is `xyxy`,
`xywh`, or `cxcywh`.
````

**ADD** these bullets:

````markdown
At most one `class_ids` companion and at most one `scores` companion are declared;
each requires `role` to include `object_detector` and is row-aligned with its
`detections` target (leading dims equal `detections.shape[:-1]`).

A `companion_to` value (when authored) names a declared `detections` output.

`detections.fields` is authoritative for the tensor's last-dim width; a declared
`shape` (when present and dynamic) does not contradict it.
````

**REPLACE** the `max_detections` bullet — see [Part 2](#part-2--max_detections).

---

## Part 2 — `max_detections`

### The problem: one field, three meanings

Today's spec says:

> `max_detections | int | no | Default 300. Also the fixed instance count (N) of a bottom-up poses tensor.`

That sentence conflates three different things:

| Concept | Example | Where it lives |
| --- | --- | --- |
| **Artifact bound** — max rows the graph can emit | YOLO26 packed head `300`; bottom-up `poses` `N` | baked into the export |
| **Host cap** — post-NMS top-k the consumer applies | skellytracker's own limit (e.g. `100`) | host configuration |
| **Interpolated default** | the literal `300` when nothing is authored | spec text |

Failures this causes:

1. **A "default 300" silently mis-describes uncapped models.** RTMDet's MMDeploy `_no-nms` export
   (`max_per_img=100000`) imposes no meaningful cap, yet a reader applying the default would believe
   the artifact emits ≤ 300 rows.
2. **Dynamic-count graphs cannot be described.** `dets` is `[-1, -1, -1]`; the instance count is
   data-dependent. The spec (correctly) forbids `null`, so the honest move is to **omit** — but
   "Default 300" makes omission look like an error.
3. **`null` vs omission.** Omitting is correct; the spec should say so explicitly rather than imply
   that a value is always expected.

### Why the value can't simply be derived from the graph

- A real baked-in ONNX `NonMaxSuppression` has a **data-dependent output length**;
  `max_output_boxes_per_class` is an *input tensor*, not a shape attribute. Even a genuinely capped
  graph can therefore show a dynamic instance dim.
- RTMDet's current graph has an **inert** NMS (`iou_threshold=1.0`, `max_per_img=100000`) — it
  neither caps nor reveals a cap.

Any rule requiring `max_detections` to be present, or to match a dynamic dim, is unenforceable. The
rule must be **author-or-omit**, validated only when a static dim exists.

### Proposed semantics

1. **Redefine `max_detections` as an optional artifact bound with no default.** "Maximum detection
   rows the model can emit. Omit when the model imposes no fixed cap." No `null` (unchanged);
   omission is the documented way to say "uncapped / unknown".

2. **Make validation shape-aware, only when the shape is static:**

   ````markdown
   `decode.max_detections` (when present) is a positive integer. When the `detections`
   output declares a *static* instance dimension (`shape[1]` at rank 3), `max_detections`
   MUST equal it; when the instance dimension is dynamic or `shape` is omitted, omit
   `max_detections` unless the model imposes a fixed cap. For a bottom-up `poses`
   output, `decode.max_detections` MUST equal `poses.shape[1]`.

   `decode.max_detections_default` (when present) is a positive integer; it is a host
   default and is not validated against any artifact shape.
   ````

3. **Move the host cap into its own optional field.** Add `decode.max_detections_default`
   (int, default `300`) — explicitly a **host** hint, symmetric with `confidence_threshold_default`,
   and **not** validated against any shape. This is where the legacy `300` belongs.

   *Alternative (smaller surface):* keep the host cap out of the sidecar entirely (host config) and
   simply delete "Default 300" from `max_detections`.

4. **Add a terminology note** so the rules are unambiguous:

   *instance dimension* — `detections.shape[1]` (rank 3), `poses.shape[1]` (rank 4), or
   `class_ids.shape[-1]`.

### Backwards compatibility

- Packed sidecars such as YOLO26 (`max_detections: 300` on a static `[N, 300, 6]`) still validate —
  the equality rule holds — and behave identically.
- Sidecars that *relied* on the implicit `300` now get it from `max_detections_default`'s default,
  i.e. the same effective behaviour, but honest about which side owns the cap.

---

## Changelog row

````markdown
| vYYYY.MM.BUILD | Detection companion outputs: add `class_ids` / `scores` semantics and `companion_to` for row-aligned auxiliary detector tensors (OpenMMLab / MMDeploy split outputs); `decode.class_field` / `decode.score_field` may be satisfied by a companion; `fields` clarified as authoritative for the detections last-dim width; `decode.max_detections` redefined as an optional artifact bound (no default), with the host post-NMS cap moved to `max_detections_default`. |
````

---

## Reference example — OpenMMLab split detection outputs (RTMDet)

A detector whose class ids are a separate tensor. `dets` carries geometry and score; `labels` is
row-aligned; the graph is uncapped, so `max_detections` is omitted and the host applies its own
NMS / top-k.

```yaml
---
schema_version: "vYYYY.MM.BUILD"
model_id: rtmdet
display_name: RTMDet
role: [object_detector]

input:
  name: input
  dtype: {fp32: float32, fp16: float32, int8: float32}
  layout: NCHW
  normalization: imagenet_bgr
  resize: {method: letterbox, preserve_aspect_ratio: false, interpolation: linear}

batching:
  batch_axis: 0

outputs:
  - name: dets
    dtype: {fp32: float32, fp16: float32, int8: float32}
    shape: [-1, -1, -1]
    rank: 3
    semantic: detections
    fields: [x1, y1, x2, y2, score]
  - name: labels
    dtype: {fp32: int64, fp16: int64, int8: int64}
    shape: [-1, -1]
    rank: 2
    semantic: class_ids

decode:
  box_format: xyxy
  class_id_base: 0
  person_class_id: 0
  score_field: score
  class_field: class_id          # supplied by the class_ids companion
  may_include_non_person_classes: true
  requires_nms: true
  confidence_threshold_default: 0.7
  # max_detections omitted — the graph is uncapped (dynamic instance dim)
  # max_detections_default omitted — host default (300) applies

sizes:
  medium:
    input:
      shape: [-1, 3, 640, 640]
      resize:
        target_size: [640, 640]
    onnx:
      batch_artifacts:
        "1":
          precision_artifacts:
            fp32:
              filename: rtmdet-medium_b1_fp32.onnx
```

---

## Open questions

1. **`max_detections_default` vs host-only config** — do you want the host cap expressed in the
   sidecar (symmetry with `confidence_threshold_default`) or left to the consumer?
2. **Field-level binding (Option B)** — if genuinely disjoint detectors (separate box and score
   tensors) are expected, should `fields` become a binding (`{name, tensor, index}`) instead of a
   plain list? Option A + `companion_to` covers the MMDeploy case today.
3. **`scores` companion** — included for symmetry and future exporters; harmless to omit if you'd
   rather land only `class_ids` first.
4. **String vs integer `batch_artifacts` keys** — the spec text says positive integers; skellytracker
   currently requires strings. Worth reconciling in the same change set.
