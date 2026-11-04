# rtmw: the RTMW-wholebody adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `rtmw-wholebody133`. It has five sizes: `m`, `l-256`, `x-256`
(input 256x192) and `l-384`, `x-384` (input 384x288). A size name `HxW` is height then width. The
configs write the pair as (w, h) ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)).

It is export only (D6). It exports fp32 and fp16 artifacts at the verification batches 1, 2, 3 and 4
(`--batch 1,2,3,4`, [ADR-3Y2Y](../decisions/entries/3Y2Y-verification-batches-and-handover.md)). The
default batch stays 3. It has no accuracy pass, no performance pass and no model report.

`rtmw/sidecar.py` builds `rtmw-wholebody133.yaml` in the form of the sidecar spec 2.0.0
([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)). The run still writes no sidecar
file: the sidecar intake of the family does not have the verdict `describes` yet (decision 0050).
`capabilities` is `{"accuracy": False, "performance": False, "sidecar": False, "sidecar_writer": True}`.
`--handover` makes the local hand-over folder and the draft sidecar.

The id has the form `{family}-{keypoints}` (decision 0039): family `rtmw`, keypoint output
`wholebody133`. RTMW has one model line upstream, so the id has no training token. The sidecar folder
is `exports/detectors/keypoint_detectors/rtmw/wholebody133/`. The id and the folder stay (user,
ADR-9JQK). The spec form is `{family}-{part}`, so the intake records them as a gap.

## Modules

| Module | Role |
|---|---|
| `identity.py` | The five identities: files, input size, channel order `rgb` ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)), 133 keypoints |
| `export.py` | Dynamic export in the container with mmdeploy, then `specialize_batch` on the host |
| `contract.py` | The artifact contract |
| `preprocess.py` | The host `input` values: `imagenet_rgb`, `affine_person_crop`, expand ratio 1.25. The sidecar writes `imagenet` |
| `keypoints.py` | The 133 COCO-WholeBody names, the skeleton edges and the overlay groups |
| `sidecar.py` | The spec 2.0.0 sidecar document without `schema_version`, `source` and `batching` (the pipeline adds them) |
| `model_report.py` | Plain data for subject and model blocks |

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity. `B` is the batch
  of the artifact: 1, 2, 3 or 4.
- Outputs `simcc_x` and `simcc_y`: float32, rank 3, static batch.
- The keypoint axis of the real export is symbolic (decision 0019). A static keypoint axis must be 133.
- The bin axis is static: 2 x W bins for `simcc_x` and 2 x H bins for `simcc_y`.
- `onnx.checker` with `full_check` accepts the model.

## Sidecar

The sidecar has no top-level `decode`. The pose block declares `top_down_single_person`,
`requires_object_detector: true` and the SimCC decode. The decode of the keypoints is the work of the
consumer of the sidecar. This package does not decode them.

`sidecar.build_sidecar` gets the b3 entries and returns the document. The pipeline adds
`schema_version`, `source` and `batching` (ADR-9JQK). The values:

- `model_id: rtmw-wholebody133`, `role: [pose_estimator]`.
- `input`: name and dtype from the graph, `color_format: rgb`, `normalization: imagenet` and `resize`
  `{method: affine_person_crop, interpolation: linear, crop_policy: {expand_ratio: 1.25,
  maintain_aspect_ratio: true, pad_value: 0}}`. `spec_normalization()` maps the host `imagenet_rgb`
  to `imagenet` in the writer only. It stops when the host mean and standard deviation are not the
  spec values.
- `outputs`: `simcc_x` and `simcc_y`, with `keypoint_axis: 1` and `keypoint_count: 133`.
- `pose`: `geometry: 2d`, `landmark_schema: COCO_WholeBody`, the 133 inline `tracked_points`, one
  `wholebody` skeleton and `decode: {method: simcc}`. There is no visibility field (decision 0041).
- `overlay`: the `wholebody` skeleton and the groups `body`, `left_hand` and `right_hand`.
- `sizes`: `m`, `l-256`, `x-256`, `l-384` and `x-384`, in the size-rank order. A symbolic keypoint axis
  is -1 in `onnx.output_shapes`.

The crop values come from mmpose 1.3.2: `GetBBoxCenterScale(padding=1.25)` and `TopdownAffine` with
`cv2.INTER_LINEAR` and a constant 0 border. `SIDECAR_SECTIONS` of `adapter.py` names the spec sections
of the sidecar for the vector runs of `--handover`.

## Open items

- The upstream test configs set `flip_test=True`. Spec 2.0.0 has no flip-test field, so the sidecar
  has none. The intake records this as a gap.
- The 384x288 configs set `decode_visibility=True`. Spec 2.0.0 has no field for it (decision 0041).

- Accuracy and performance passes need pose support in skellybench (OKS AP, a keypoint predictions
  format, the person-box source).
- The backbone checkpoints that the configs name in `init_cfg` (`rtmpose-m_…`, `rtmpose-x_…`) are no
  longer needed. Decision 0032 shows that the export never reads them. They are not in the manifest.
  The published image still holds them until its next rebuild, which drops them.
