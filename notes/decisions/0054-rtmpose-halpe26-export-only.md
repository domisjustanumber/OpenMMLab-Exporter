# 0054 — `rtmpose-halpe26` is an export-only family

**Status:** accepted, 2026-10-28 (user, answers of 2026-10-23 T14 to T16 and of 2026-10-28). Code:
`rtmpose/`, `export_all.py`, `mmdeploy-convert/download_files.py`. Extends D6 to this family. Uses
the id that [0039](0039-keypoint-model-id-format.md) reserved.

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The family id is `rtmpose-halpe26`. The folder is `detectors/keypoint_detectors/rtmpose/halpe26/`
   (0039, table "Ids that this decision reserves"). The package name is `rtmpose`.
2. The models are the mmpose v1.3.2 RTMPose body8 models with the 26 Halpe keypoints
   (`configs/body_2d_keypoint/rtmpose/body8/`, metafile `rtmpose_body8-halpe26.yml`).
3. The family has seven sizes. Upstream has two M and two L checkpoints, so these size keys have the
   input height, as in RTMW:

   | Size key | Input (H x W) | Checkpoint |
   |---|---|---|
   | `t` | 256 x 192 | `rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth` |
   | `s` | 256 x 192 | `rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth` |
   | `m-256` | 256 x 192 | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth` |
   | `l-256` | 256 x 192 | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth` |
   | `m-384` | 384 x 288 | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth` |
   | `l-384` | 384 x 288 | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth` |
   | `x` | 384 x 288 | `rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` |

4. The family is in `FAMILY_PACKAGES["pose"]` (T16 (3)).
5. `capabilities` is `{"accuracy": False, "performance": False, "sidecar": False}`. The family is
   export only (D6). It writes no sidecar, because its sidecar intake is not `describes` (0050, rule 7).
6. The export reads copies of the upstream configs. Only line 1 changes: the `_base_` path becomes
   `mmpose::`. This is the same exception as RTMW and RTMO (0007, 0032). The `m-384` config keeps the
   upstream `petrel` backend in `backend_args` (user, 2026-10-28). The export does not read
   `backend_args` (decision 0056).
7. The sidecar writer `rtmpose/sidecar.py` stays as written, with the Halpe26 skeleton and the overlay
   group (user, 2026-10-28). No run calls it while rule 5 applies.
8. The manifest of `download_files.py` lists the seven checkpoints. The published image
   `df-dcab32049439` does not hold them. One image rebuild covers the rtmpose, dwpose and YOLOX
   checkpoints. A publish needs the explicit yes of the user at that moment.

## Context

- The user asked for the RTMPose models that rtmlib and skellytracker use (plan step 2.1).
- The backbone checkpoints that the configs name in `init_cfg` are not in the manifest. The export does
  not read them (decision 0056).

## Rejected

1. The package name `rtmpose_halpe26`. The user kept `rtmpose` (2026-10-28).
2. A change of the `m-384` config to the `local` backend. The export does not need it, and 0007 keeps
   the configs unchanged.

## Not repeated

- Until the image has the seven checkpoints, a run that selects this family (`--pose`, no role flag, or
  `--models "rtmpose-*"`) rebuilds and publishes the image. Use `--dry-run` until the user approves the
  publish.
