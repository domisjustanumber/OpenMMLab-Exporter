# rtmw: the RTMW-wholebody adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `rtmw-wholebody133`. It has five sizes: `m`, `l-256`, `x-256`
(input 256x192) and `l-384`, `x-384` (input 384x288). A size name `HxW` is height then width. The
configs write the pair as (w, h) (decision 0003).

It is export only (D6). It exports fp32 and fp16 artifacts. It writes no sidecar for now: the sidecar
spec of the family is pending (decision 0050). `rtmw/sidecar.py` still builds
`rtmw-wholebody133.yaml` for a later round. It has no accuracy pass, no performance pass and no model
report. `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}`.

The id has the form `{family}-{keypoints}` (decision 0039): family `rtmw`, keypoint output
`wholebody133`. RTMW has one model line upstream, so the id has no training token. The sidecar folder
is `exports/detectors/keypoint_detectors/rtmw/wholebody133/`.

## Modules

| Module | Role |
|---|---|
| `identity.py` | The five identities: files, input size, channel order `rgb` (decision 0004), 133 keypoints |
| `export.py` | Dynamic export in the container with mmdeploy, then `specialize_batch` on the host |
| `contract.py` | The artifact contract |
| `preprocess.py` | The sidecar `input` block: `imagenet_rgb`, `affine_person_crop`, expand ratio 1.25 |
| `keypoints.py` | The 133 COCO-WholeBody names, the skeleton edges and the overlay groups |
| `sidecar.py` | The family sidecar |
| `model_report.py` | Plain data for subject and model blocks |

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity.
- Outputs `simcc_x` and `simcc_y`: float32, rank 3, static batch.
- The keypoint axis of the real export is symbolic (decision 0019). A static keypoint axis must be 133.
- The bin axis is static: 2 x W bins for `simcc_x` and 2 x H bins for `simcc_y`.
- `onnx.checker` with `full_check` accepts the model.

## Sidecar

The sidecar has no top-level `decode`. The pose block declares `top_down_single_person`,
`requires_object_detector: true` and the SimCC decode. The decode of the keypoints is the work of the
consumer of the sidecar. This package does not decode them.

## Open items

- Accuracy and performance passes need pose support in skellybench (OKS AP, a keypoint predictions
  format, the person-box source).
- The backbone checkpoints that the configs name in `init_cfg` (`rtmpose-m_…`, `rtmpose-x_…`) are no
  longer needed. Decision 0032 shows that the export never reads them. They are not in the manifest.
  The published image still holds them until its next rebuild, which drops them.
