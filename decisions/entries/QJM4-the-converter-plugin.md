# QJM4 — The FreeMoCap plugin converts the checkpoints that a user trained

**Status:** accepted, 2026-12-30 (user).

## Decision

1. `plugin/` holds a converter plugin for FreeMoCap. It converts RTMPose, RTMW and YOLOX checkpoints of
   MMPose 1 and MMDetection 3. It gives another model a refusal with one clear sentence.
2. The plugin has its own environment, with no Docker and no CUDA
   ([ADR-V5NJ](V5NJ-an-export-environment-with-no-container.md)). `plugin/uv.lock` holds the hash of each package.
   The exporter environment does not change.
3. The plugin runs no code of a checkpoint. `checkpoint.py` puts an inert object in the place of each class that
   the weights do not need. It reads the config as data. It accepts only the layer types on its list, and it
   removes `init_cfg` and the training settings.
4. The plugin and the published exports use the same network code, `plugin/openmmlab_plugin/networks.py`.
5. The plugin uses the names, the crop, the colors and the input size of the checkpoint. When the checkpoint does
   not name each point or class, the plugin asks the user. It asks for the config file only when the checkpoint
   holds no config of its model.
6. A model with the same points in the same order as COCO17, Halpe26 or COCO_WholeBody uses that landmark schema,
   and its points go to the human skeleton. Each other model gets its own schema and the output `keypoints`.
7. The score map is a copy of the map of the nearest published size. `fit.recipe` says that it is a copy, and the
   plugin tells the user that the confidence is approximate. `openmmlab_exporter/plugin_facts.py` writes the
   published maps into `vendor.json`.
8. The pipeline uses the detector that the user chooses, or a YOLOX checkpoint of the user. The detector runs on
   each frame, and only the best box goes to the point model.
9. The plugin compares the ONNX file with the original network before it hands over the model. A difference of more
   than 1e-4 of the largest value stops the import.

## Reason

The published models are for persons. A user who trained a model for another subject needs the same export, and
has only the `.pth` file. A box around the points of the previous frame, as in the published pipelines
([ADR-02KE](02KE-pipelines-of-the-rtmpose-families.md)), needs fitted scores. A copied map does not give them.

## Evidence

- `tests/test_plugin.py` checks the reader, the written files, the bundled facts and the lock file.
- `decisions/scripts/no_container_export.py` uses the moved network code. Its files for `yolox-person` `nano`,
  `rtmpose-halpe26` `t` and `rtmw-wholebody133` `x-256` are equal to the published files.
- The test host of `freemocap-plugin` accepted 6 imports, with the checks of skellytracker: 3 custom points with an
  own detector and with an installed detector, a detector with 1 class, a detector with 80 classes, 17 body points,
  and 133 whole-body points with an own detector. It ran on Windows only.
- The wheel in `plugin/` is `packages/freemocap-plugin` of freemocap at the local commit
  `c798080cfae6bc3eca062fe2bd763f5a615d9a5e`.

## Alternatives rejected

- `onnx.reference.ReferenceEvaluator` for item 9: one batch of the smallest pose model did not end in 70 s.
- The built-in config reader and `init_model`: both can run code of the file.

## Open work

[`open-work.md`](../open-work.md) has the items of the plugin.
