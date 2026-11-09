# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The commit that closes an item records the result.

- **Pose accuracy.** skellybench needs a keypoint predictions format and OKS AP. Then the pose
  families can get accuracy and performance passes: RTMW (COCO-WholeBody against COCO-17, the source
  of the person boxes, the affine crop and the SimCC decode on the host), RTMO (dynamic rows, the
  `fit` text of the spec, the caps for crowded scenes, the upstream `RTMOHead.predict`), and the
  timing of the pose decode in the FPS
  ([ADR-5MH4](entries/5MH4-pose-family-contracts.md), [ADR-0060](entries/0060-rtmo-masked-score.md),
  [ADR-W9RE](entries/W9RE-fps-and-stage-timings.md)).
- **Sidecars.** No family writes a sidecar while its sidecar intake in skellytracker is pending
  ([ADR-0050](entries/0050-no-sidecar-while-spec-pending.md)). The `schema_version` of the sidecar
  waits for a released skellytracker version string
  ([ADR-CT0V](entries/CT0V-detector-output-and-decode.md)).
- **Sidecar examples and skellytracker names.** The yolox and rtmw examples land only with or after
  the skellytracker content commit that adds `common.license` (skellytracker ADR-SE3Y item 6). That
  commit, and the model id commit of skellytracker ADR-52NQ, wait for the `rtmo-body7` rebuild
  bundle, which [ADR-8QD0](entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md) defers. A
  skellytracker ruling must let them land without it.
  The skellytracker spec names `onnx_runtime` functions in `external_impl` and `verified_against`.
  Rename such a function only together with a skellytracker change.
- **Sidecar license.** These items of the license research stay open for the user: the source of the
  weights license `Apache-2.0` (Q3), the LaPa README term against its `Apache-2.0` file (Q7), the
  other `LicenseRef-` names (Q8, to agree with skellytracker), the image terms of other datasets (Q9)
  and one `url` for an `AND` expression (Q10). Move the `license` placement and the checks to
  `common/license.md` when skellytracker writes it
  ([ADR-EC75](entries/EC75-sidecar-license-block.md)).
- **Preprocessing and NMS settings from the config.** The detector resize and NMS values are
  constants in the adapters that a test compares with the config text. The export worker can resolve
  the upstream config in the container and write `<stem>.preprocess.json`
  ([ADR-CT0V](entries/CT0V-detector-output-and-decode.md)).
- **TensorRT RTX device-mode upload.** Deferred by the user on 2026-11-04. In device mode at batch 1 and 2, the explicit upload makes a new
  device `OrtValue` for each batch, so device mode is slower than host mode. A preallocated input value
  that is updated in place can remove this cost
  ([ADR-W9RE](entries/W9RE-fps-and-stage-timings.md); evidence in
  [ADR-0035](entries/0035-published-artifact-reuse-and-p8-reexport.md)).

- **Keypoint model id format.** The format has no slot for a pipeline stage, for example the
  MediaPipe hand re-crop. skellytracker accepted the format (skellytracker ADR-52NQ), but its spec
  text has not landed ([ADR-0039](entries/0039-keypoint-model-id-format.md)). The T17 rename of `rtmdet-person` stays
  deferred ([ADR-M4HF](entries/M4HF-cli-and-model-selection.md)).
- **Before the repository becomes public.** Scan all of the history with
  `gitleaks git --log-opts="--all" --redact .`. Older commits hold a user-folder path in
  `notes/ultralytics-export-overview.md` and the author email of the user. Then turn on secret
  scanning and push protection, and a private commit email
  ([ADR-YA3F](entries/YA3F-decision-log-agents-md-and-private-data.md)).
