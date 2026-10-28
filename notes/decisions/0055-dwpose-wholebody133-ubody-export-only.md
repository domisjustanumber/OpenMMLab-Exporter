# 0055 — `dwpose-wholebody133-ubody` is an export-only family

**Status:** accepted, 2026-10-28 (user, answers of 2026-10-23 T14 to T16 and of 2026-10-28). Code:
`dwpose/`, `export_all.py`, `mmdeploy-convert/download_files.py`. Extends D6 to this family. Uses
the id that [0039](0039-keypoint-model-id-format.md) reserved.

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The family id is `dwpose-wholebody133-ubody`. The folder is
   `detectors/keypoint_detectors/dwpose/wholebody133/` (0039). The mmpose `dwpose/coco-wholebody`
   config set has no published weights, but it counts as the default model `dwpose-wholebody133` (T15).
   Thus the exported UBody students take the training token `ubody`. The package name is `dwpose`.
2. The models are the mmpose v1.3.2 DWPose students (COCO-WholeBody and UBody, 133 keypoints). Each
   model is the RTMPose config of the student (`configs/wholebody_2d_keypoint/rtmpose/ubody/`) with the
   distilled checkpoint of the "Config" column of `configs/wholebody_2d_keypoint/dwpose/README.md`.
3. The family has five sizes:

   | Size key | Input (H x W) | Checkpoint |
   |---|---|---|
   | `t` | 256 x 192 | `rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728.pth` |
   | `s` | 256 x 192 | `rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728.pth` |
   | `m` | 256 x 192 | `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth` |
   | `l-256` | 256 x 192 | `rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728.pth` |
   | `l-384` | 384 x 288 | `rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728.pth` |

4. The family is in `FAMILY_PACKAGES["pose"]` (T16 (3)).
5. `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}` (D6; 0050, rule 7).
6. The export reads copies of the upstream configs. Only line 1 changes (`mmpose::`), as in 0054.
7. The display name is `DWPose WholeBody`. The sidecar writer `dwpose/sidecar.py` stays as written
   (user, 2026-10-28). No run calls it while rule 5 applies.
8. The manifest lists the five checkpoints. The image rule of 0054, item 8, applies.

## Rejected

1. The id `dwpose-wholebody133` for the students. T15 gives the bare id to the COCO-WholeBody config
   set.

## Not repeated

- The rule of 0054 "Not repeated" applies: until the image has the five checkpoints, a run that selects
  this family rebuilds and publishes the image.
