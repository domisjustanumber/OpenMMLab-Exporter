# 9JQK — Sidecar spec 2.0.0 writers for yolox-person and rtmw-wholebody133

**Status:** accepted, 2026-11-04 (user); superseded by [W2Y4](W2Y4-intake-rulings-yolox-rtmw.md), 2026-11-06 (main).

## Decision

This entry supersedes [ADR-0042](0042-sidecar-source-and-artifact-hashes.md) in full. The spec is
`specs/model-sidecar/` of the skellytracker checkout (branch `dom/sidecar-implementation`, commit
`b0dfe0bd2730fc36896c948ddd017f2ce5067ecb`). It is normative.

1. **Version.** The pipeline writes `schema_version: "2.0.0"` in double quotes
   (`pipeline.sidecar.SCHEMA_VERSION`, `V-format.versioning-1`).
2. **Source (kept from 0042).** The pipeline writes the top-level
   `source: {name: openmmlab-exporter, version: <version>}` for each family. The version comes from
   the package metadata. No adapter writes `source`.
3. **One batch.** A sidecar lists only batch 3 (`PUBLISHED_BATCH`). The pipeline writes
   `batching: {batch: 3, batch_conversion: {profile_id: static-batch-v1}}` directly after `input`.
   It writes it only when `batch_conversion_verdict` gives `converts`. Else it writes no sidecar and
   gives the reason (`V-common.sizes_and_artifacts-12`). An adapter that writes `schema_version`,
   `source` or `batching` gets `SidecarError` (a `ValueError`).
4. **Hashes (kept from 0042, new walk).** The adapter writes `{filename, sha256}` for each artifact
   at `sizes.<size>.onnx.precision_artifacts.<precision>`. The hash is the `sha256` that
   `discover_artifacts` computes from the file. `batch_artifacts` is removed.
5. **Check before the write (kept from 0042).** `check_sidecar_artifacts` replaces
   `check_artifact_hashes`. It checks each artifact against the files that the pipeline found. A
   file that the pipeline did not find fails. The `sha256` must be 64 lowercase hex
   (`V-common.sizes_and_artifacts-9`), equal to the hash of the file (`-10`) and not the placeholder
   (`-11`). It also checks the `_b3_` file name, `output_shapes` and the keys of each size. A failure
   raises `SidecarError` and stops the run, because only a writer defect can cause it.
6. **Tests (kept from 0042).** Tests use the real hash of each temporary file, never the placeholder.
7. **Capability.** `capabilities["sidecar_writer"]` is optional, with the default False. True means
   that `sidecar()` follows spec 2.0.0. False means a draft writer, and the pipeline never calls it.
   `check_adapter` reports an adapter with `sidecar` True and `sidecar_writer` False.
8. **Writers.** `yolox-person` and `rtmw-wholebody133` set `sidecar_writer` True and follow 2.0.0.
   `rtmdet-person`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody` keep
   draft writers (the pre-2.0.0 form). They get no further work until yolox and rtmw complete the
   export and `describes` process (user, 2026-11-04).
9. **No sidecar file yet.** All six families keep `capabilities["sidecar"]` False.
   [ADR-0050](0050-no-sidecar-while-spec-pending.md) stays. The hand-over draft of
   [ADR-3Y2Y](3Y2Y-verification-batches-and-handover.md) uses the same writer code.
10. **Ids.** The ids and folders of [ADR-0039](0039-keypoint-model-id-format.md) stay (user):
    `rtmw-wholebody133` in `rtmw/wholebody133/`. The intake records the id and the folder as a gap.

[Artifact contract, Sidecar](../../pipeline/ARTIFACT_CONTRACT.md#sidecar) states these rules.

## Reason

- Spec 2.0.0 replaces `vNEXT`. It has one batch field (skellytracker ADR-JAA4), a quoted version,
  `output_shapes` for each size and new numbers for the hash rules. The walk of 0042 no longer fits.
  The kit rules do not allow a partial supersession.
- The rules of 0042 stay, because 2.0.0 still requires `source` (`V-common.identity-4` to `-6`) and a
  real hash of each artifact.
- The user chose one detector and one pose model to complete the full process first. This limits the
  rework when an intake changes the spec.
- A separate capability keeps the generic code away from a draft writer, and it keeps the `sidecar`
  gate of 0050 unchanged.

## Consequences

- A draft writer fails the 2.0.0 checks. Before a later entry sets its `sidecar_writer` to True, the
  writer must move to 2.0.0, with the hashes.
- A sidecar needs the output of the hand-over batch check in `plans/handover/`. `plans/` is local, so
  another checkout writes no sidecar until the check runs there.
- The rtmw writer now writes `normalization: imagenet` (the host normalizer keeps `imagenet_rgb`),
  `pose.geometry: 2d` and `crop_policy.pad_value: 0`.

## Evidence

- Code: `pipeline/sidecar.py`, `pipeline/family.py` (`check_adapter`),
  `pipeline/orchestrator.py` (`sidecar_skip_reason`), `yolox_person/sidecar.py`, `rtmw/sidecar.py`.
  Tests: `tests/test_pipeline_units.py`, `tests/test_yolox_person.py`, `tests/test_rtmw.py`.
- Upstream, read in the image `domscott/openmmlab-exporter:df-dcab32049439`:
  - mmdet 3.3.0 `YOLOXHead._bbox_post_process` (`yolox_head.py` lines 351 to 397) divides by
    `scale_factor` and runs `batched_nms`. It does not clip and has no `min_bbox_size` and no
    `max_per_img`. Thus `clamp_boxes: false`, with no `min_box_size` and no `post_nms_top_k`.
  - mmpose 1.3.2 `GetBBoxCenterScale(padding=1.25)` (`common_transforms.py:52`) and
    `TopdownAffine` with `cv2.INTER_LINEAR` and a constant 0 border
    (`topdown_transforms.py:117-118`).

## Alternatives rejected

1. Move all six writers to 2.0.0 now. The user put four families in a draft status.
2. Write `batching: {batch: 3}` with no `batch_conversion`. It fails
   `V-common.sizes_and_artifacts-12`.
3. Set `sidecar` True for yolox and rtmw now. No intake has the verdict `describes` (0050).
4. Change the ids to the spec form `{family}-{part}`. The user keeps 0039.
5. Run `tools/sidecar_refs.py --write` of skellytracker after each export (0042). The pipeline
   already has the hashes.

## Not repeated

- Do not write the placeholder hash, also in a test.
- Do not write `schema_version` without quotes. An unquoted `2.0` loads as a float.
- Do not rename the host normalizer `imagenet_rgb`. Map it in the rtmw writer only.
