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
- **Preprocessing and NMS settings from the config.** The detector resize and NMS values are
  constants in the adapters that a test compares with the config text. The export worker can resolve
  the upstream config in the container and write `<stem>.preprocess.json`
  ([ADR-CT0V](entries/CT0V-detector-output-and-decode.md)).
- **Published fp32 hash check.** A published fp32 must equal the `raw_sha256` of its creation record.
  `reuse_artifact` in `pipeline/artifacts.py` does not check it: only the fp16 parent check
  (`check_fp16_parent`) stops a run, and only when an fp16 model report exists. When the checkpoint is
  not in the image weights label, the run cannot compute the export key and reuses the file with no key
  check and no warning ([ADR-04Q8](entries/04Q8-accuracy-gates-and-reuse.md)).
- **TensorRT RTX device-mode upload.** In device mode at batch 1 and 2, the explicit upload makes a new
  device `OrtValue` for each batch, so device mode is slower than host mode. A preallocated input value
  that is updated in place can remove this cost
  ([ADR-W9RE](entries/W9RE-fps-and-stage-timings.md); evidence in
  [ADR-0035](entries/0035-published-artifact-reuse-and-p8-reexport.md)).

- **Keypoint model id format.** The format has no slot for a pipeline stage, for example the
  MediaPipe hand re-crop. skellytracker has not accepted the format
  ([ADR-0039](entries/0039-keypoint-model-id-format.md)). The T17 rename of `rtmdet-person` stays
  deferred ([ADR-M4HF](entries/M4HF-cli-and-model-selection.md)).
- **Old decision-log branches.** The branches `decision-log-sync` (also on `origin`),
  `decision-log-consolidation` and `private-data` hold an older attempt at the kit rules. The kit
  migration replaces them ([ADR-29WB](entries/29WB-kit-migration.md)). Delete them only with the
  approval of the user.
- **Before the repository becomes public.** Scan all of the history with
  `gitleaks git --log-opts="--all" --redact .`. Older commits hold a user-folder path in
  `notes/ultralytics-export-overview.md` and the author email of the user. Then turn on secret
  scanning and push protection, and a private commit email
  ([ADR-YA3F](entries/YA3F-decision-log-agents-md-and-private-data.md)).
