# dwpose: the DWPose adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `dwpose-wholebody133-ubody`. It has five sizes: `t`, `s`, `m`,
`l-256` (input 256x192) and `l-384` (input 384x288). A size name `HxW` is height then width. The
configs write the pair as (w, h) ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)). Upstream has two L checkpoints, so these size keys
have the input height, as in RTMW.

The models are the mmpose v1.3.2 DWPose students (COCO-WholeBody and UBody, 133 keypoints). Each model
is the RTMPose config of the student (`configs/wholebody_2d_keypoint/rtmpose/ubody/`) with the
distilled checkpoint of the "Config" column of `configs/wholebody_2d_keypoint/dwpose/README.md`. The
export reads the upstream configs. Only line 1 of each config differs: see
`mmdeploy-convert/CONFIG_SOURCES.md`.

It is export only (D6). It exports fp32 and fp16 artifacts. It writes no sidecar: the sidecar spec of
the family is pending (decision 0050, item 7). `dwpose/sidecar.py` builds
`dwpose-wholebody133-ubody.yaml` for a later round. It has no accuracy pass, no performance pass and
no model report. `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}`.

The id has the form `{family}-{keypoints}-{training}` (decision 0039): family `dwpose`, keypoint
output `wholebody133`, training dataset `ubody`. The mmpose `dwpose/coco-wholebody/` configs
(COCO-WholeBody only, no published weights) count as the default model `dwpose-wholebody133`, so the
UBody students need the training token. The sidecar folder is
`exports/detectors/keypoint_detectors/dwpose/wholebody133/`.

## Modules

| Module | Role |
|---|---|
| `identity.py` | The five identities: files, input size, channel order `rgb` ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)), 133 keypoints |
| `export.py` | Dynamic export in the container with mmdeploy, then `specialize_batch` on the host |
| `contract.py` | The artifact contract (the RTMW contract) |
| `preprocess.py` | The sidecar `input` block: `imagenet_rgb`, `affine_person_crop`, expand ratio 1.25 |
| `keypoints.py` | The 133 COCO-WholeBody names (the RTMW list), the skeleton edges and the overlay groups |
| `sidecar.py` | The family sidecar (not written while the spec is pending) |
| `model_report.py` | Plain data for subject and model blocks |

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity.
- Outputs `simcc_x` and `simcc_y`: float32, rank 3, static batch.
- The keypoint axis can be symbolic. A static keypoint axis must be 133.
- The bin axis is static: 2 x W bins for `simcc_x` and 2 x H bins for `simcc_y`.
- `onnx.checker` with `full_check` accepts the model.

## Open items

- The container checks of decision 0032 pass (decision 0056: interim, batch 1, fp32). The real export
  must check fp16 and the batches 2 and 3.
- The backbone checkpoints that the configs name in `init_cfg` are not in the manifest. The export
  does not read them (decision 0056).
- The upstream test config uses a flip test (`flip_test=True`). The sidecar has no field for it yet.
