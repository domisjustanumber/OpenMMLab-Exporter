# Artifact Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `pipeline/artifacts.py`, `pipeline/reuse.py`, `pipeline/sidecar.py`, the
`export_raw` and `validate_artifact` methods of each family adapter, and every published ONNX
artifact. Each family states its own graph contract in its adapter (plan section 7). The pipeline
does not contain family rules.

## Raw exports (D9, D10)

- The adapter makes the raw export in `build/raw/<stem>.onnx`. `<stem>` is the fp32 artifact stem.
- The adapter returns the path and the creation steps. Each step has `step`, `tool`, `version`,
  `settings`, `input_sha256` and `output_sha256`.
- The pipeline writes `build/raw/<stem>.creation.json` beside the raw export:
  `{export_key, export_key_inputs, raw_sha256, run, host, environment, steps}`.
  `export_key` is the SHA-256 of the canonical JSON of `adapter.export_key(identity, batch)`.
- The pipeline adds the `run_id` of the run that made each step.
- A run reuses a raw export only when the export key is equal and the file still has `raw_sha256`.
- `--force` always makes a fresh raw export.
- `build/` is disposable. Without the files, the run exports again.

## fp32 artifacts

- A published fp32 artifact is a byte-identical copy of the raw export.
- `publish_fp32` compares the SHA-256 before and after the copy. A difference stops the run.
- Do not edit a published fp32 graph. Do not add preprocessing nodes or initializers.
- Do the preprocessing on the host, as the sidecar declares it.
- A reused raw export gives a new published fp32. Its export steps keep the `run_id` of the run that
  made them. The `publish_fp32` step has the `run_id` of this run.

## fp16 artifacts

- Convert an fp16 artifact from the **published** fp32 artifact of the same size and batch.
- Do not convert from `build/raw`.
- `--fp16` also exports fp32, because fp32 is the parent of fp16.
- Use `onnx_convert.fp16.export_fp16_with_record` with `adapter.output_names(identity)`.
- Read [`onnx_convert/FP16_CONTRACT.md`](../onnx_convert/FP16_CONTRACT.md) before you change the
  conversion. Do not skip the full check. Do not weaken the float32 I/O assertion.

## Contract check

- `adapter.validate_artifact(model, identity, batch)` checks every new artifact and every reused
  artifact, also for `--benchmark-only`. An empty list means valid.
- A problem stops the run (`ArtifactContractError`). Use `--force` to make the artifact again.

## Creation chain

- The steps of one artifact form one chain: each step takes the output of the step before it.
- The first step that has `input_sha256` takes the parent: the checkpoint for fp32, the published
  fp32 for fp16.
- `link_steps` checks the chain. It then removes `input_sha256` from each step whose input is not the
  parent, because the skellybench model report contract allows `input_sha256` only for the parent.
  The order of the steps keeps the link.
- The last step outputs the artifact SHA-256.

## Reuse and replacement

- Validate an existing artifact before you reuse it.
- A reused published fp32 must have the `raw_sha256` of its creation record
  (`build/raw/<stem>.creation.json`). A difference stops the run (`LineageError`). `--force` replaces
  the file ([ADR-04Q8](../decisions/entries/04Q8-accuracy-gates-and-reuse.md), item 6).
- When the export key differs, the run exports the fp32 again and converts its fp16 child again. It
  also converts the fp16 child on disk again when the run requests only fp32
  ([ADR-04Q8](../decisions/entries/04Q8-accuracy-gates-and-reuse.md), item 6).
- When there is no creation record, or the checkpoint is not in the image weights label, the run
  reuses the published fp32 with no export-key check and warns. Without a creation record, the run
  also cannot do the `raw_sha256` check. `--force` makes the file again
  ([ADR-04Q8](../decisions/entries/04Q8-accuracy-gates-and-reuse.md), item 6).
- `--force` makes a fresh raw export, publishes again, converts fp16 again and supersedes the old
  model reports (D27).
- `--force` on fp32 also makes again the fp16 child that is on disk.
- When the `metadata_props` of a published fp16 do not hold the current `FP16_CONVERSION_VERSION`,
  a run that requests the fp16 converts it again from the published fp32 and warns. The fp32
  stays. An fp32-only run does not convert it
  ([Conversion version](../onnx_convert/FP16_CONTRACT.md#conversion-version),
  [ADR-36VX](../decisions/entries/36VX-fp16-no-value-info.md)).
- When the model report of a reused fp16 artifact names another fp32 SHA-256, stop the run.
- When the checkpoint in the image differs from its source model report, stop the run.
  `--force` then supersedes the source report and every report of that model.

## Sidecar

The sidecar follows the skellytracker sidecar spec 2.0.0 (`specs/model-sidecar/` of the skellytracker
checkout). The spec is normative ([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)).

### When the run writes a sidecar

- Two capabilities control the sidecar. Both are optional.
  - `capabilities["sidecar"]`: the default is True. An adapter sets it to False while the sidecar
    intake of its family does not have the verdict `describes`
    ([ADR-0050](../decisions/entries/0050-no-sidecar-while-spec-pending.md)). Today every family
    sets it to False.
  - `capabilities["sidecar_writer"]`: the default is False. True means that `adapter.sidecar()`
    follows spec 2.0.0. False means a draft writer (the pre-2.0.0 form). The pipeline never calls a
    draft writer. `check_adapter` reports an adapter with `sidecar` True and `sidecar_writer` False
    ([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)).
- `yolox-person` and `rtmw-wholebody133` set `sidecar_writer` to True. `rtmdet-person`,
  `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody` have draft writers.
- The run writes the sidecar of a family after the model reports, also for an export-only family.
  `pipeline.orchestrator.sidecar_skip_reason` makes three checks, in this order:
  1. `sidecar` is True. Else the reason is `NO_SIDECAR_REASON`.
  2. `sidecar_writer` is True. Else the reason is `DRAFT_WRITER_REASON`.
  3. The batch-conversion verdict is `converts`. Else the reason is `NO_CONVERSION_REASON`, with the
     verdict and its detail.
- When a check fails, the run writes no sidecar and gives the reason in the run summary. `--dry-run`
  prints the same reason. When the sidecar file of an earlier run is in the family folder, the run
  also gives `EARLIER_SIDECAR_REASON`. The run does not remove a sidecar of an earlier run.
- An adapter keeps `sidecar_filename()` and `sidecar()` also when the run does not call them.

### The batch-conversion verdict

- `pipeline.sidecar.batch_conversion_verdict(model_id)` reads the output of the hand-over batch check
  in `plans/handover/model-<model_id>@openmmlab-exporter/payload/batch/`
  ([ADR-Z6J3](../decisions/entries/Z6J3-verification-batches-1-2-3-6.md)). `model_id` is the stem
  of `adapter.sidecar_filename()`.
- The verdict is `converts` only when `conversion.yaml` names the profile `static-batch-v1`. Else the
  verdict comes from `report.json`, or it is `missing` or `unreadable`.
- A batch 3 sidecar without `batching.batch_conversion` is invalid
  (`V-common.sizes_and_artifacts-12`). Thus the writer refuses to build a sidecar without the verdict
  `converts`, and it returns the reason.

### Artifacts

- The pipeline finds the artifacts by the adapter stems, for each identity, precision and batch.
- It checks each artifact with `adapter.validate_artifact` and lists only the valid ones. It skips an
  empty file and a graph that it cannot read, and it logs a warning for each skipped file.
- It leaves out an artifact whose accuracy comparison failed, and every artifact made from it.
- A sidecar lists only batch 3 (`pipeline.sidecar.PUBLISHED_BATCH`). The verification batches 1, 2
  and 6 stay in the family folder, but the sidecar does not list them
  ([ADR-Z6J3](../decisions/entries/Z6J3-verification-batches-1-2-3-6.md)).
- Each entry that `adapter.sidecar()` gets has `identity`, `batch`, `precision`, `path`, `sha256` and
  `output_shapes` (`pipeline.family.SidecarArtifact`). `output_shapes` has one list for each graph
  output, in graph order. A dim that is not a number is -1.

### Content

- `adapter.sidecar(entries)` returns the document without `schema_version`, `source` and `batching`.
  The document has `input`, no `null` value, and a `model_id` equal to the stem of
  `adapter.sidecar_filename()` (`V-common.identity-1`).
- Each size has only `input` (`shape`, `resize.target_size`) and `onnx`. `onnx` has only
  `precision_artifacts` and `output_shapes`. The adapter writes `filename` and `sha256` for each
  precision artifact at `sizes.<size>.onnx.precision_artifacts.<precision>`. The hash is the `sha256`
  of the entry.
- The pipeline adds three keys. An adapter that writes one of them gets `SidecarError`:
  - `schema_version: "2.0.0"`, in double quotes (`V-format.versioning-1`).
  - `source` (`name` and `version` of this package), after `schema_version`.
  - `batching: {batch: 3, batch_conversion: {profile_id: static-batch-v1}}`, directly after `input`.
- The order of the file is `schema_version`, `source`, then the adapter keys in their order, with
  `batching` after `input`.
- A writer with `sidecar_writer` True writes the `license` block of skellytracker ADR-SE3Y item 2
  directly after `role` and before `input` ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). The block has `model` (a license object) and
  `training_data` (an array of dataset entries, or `unknown` with `training_data_unknown_reason`). A
  license object has `id` (an SPDX license expression or `unknown`), `url` and, only for `unknown`,
  `unknown_reason`. A dataset entry has `name`, `url` (optional), `use` (`pretraining` or `training`)
  and `license`. The values are constants of the adapter (`yolox_person/license.py`,
  `rtmw/license.py`).

### Check before the write

`pipeline.sidecar.check_sidecar_license` checks the `license` block first ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). Each failure names
its rule of skellytracker ADR-SE3Y:

- `V-common.license-1`: `license` is a mapping with `model` and `training_data`.
  `training_data_unknown_reason` is there only when `training_data` is `unknown`. There is no other
  key.
- `V-common.license-2`: each license object has a non-empty string `id`, and only `id`, `url` and
  `unknown_reason`. A `url` is a non-empty string.
- `V-common.license-3`: `id` is `unknown` or a valid SPDX license expression
  (`pipeline.spdx.parse_expression`). The SPDX License List is the pinned copy of release `v3.29.0`
  in `pipeline/spdx/` (its `README.md`). An `id` with a `LicenseRef-` id has a non-empty `url`.
- `V-common.license-4`: an `unknown` id has a non-empty `unknown_reason`. A known id has no
  `unknown_reason`.
- `V-common.license-5`: `license.model.id` is not `unknown`.
- `V-common.license-6`: `training_data` is a non-empty array, or `unknown` with a non-empty
  `training_data_unknown_reason`.
- `V-common.license-7`: each dataset entry has a non-empty string `name`, `use` with the value
  `pretraining` or `training`, and `license`. Its only other key is `url`, a non-empty string.

Then `pipeline.sidecar.check_sidecar_artifacts` checks the document against the files that the pipeline
found ([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)).

For each `sizes.<size>`:

- The entry has only `input`, `onnx` and `score_map`. `input` has only `shape` and `resize`, and
  `resize` has only `target_size` (`V-common.sizes_and_artifacts-3`; `score_map` is the proposed
  section `post.keypoint.score_map`, [ADR-557Y](../decisions/entries/557Y-rtmw-score-map-writer.md)).
- `pipeline.sidecar.check_sidecar_score_map` checks `score_map`: each size of a `simcc` decode has
  one, and no other decode has one. It has `method: logistic`, a finite `a > 0` and a finite `b`, and
  only `groups` and `fit` as other keys (`V-post.keypoint.score_map-1`, `-2`, `-3`, `-5`, `-6`).
- `input.shape` has `-1` as its batch axis (`-2`). `input.shape[2:4]` is equal to
  `input.resize.target_size` (`-4`).
- `onnx` has only `precision_artifacts` and `output_shapes`. The removed key `batch_artifacts` fails.
- All files of the size belong to one model size. Two sizes do not use the files of one model size.

For each `sizes.<size>.onnx.precision_artifacts.<precision>`:

- `filename` names a valid file of batch 3 and of that precision, with `_b3_` in the name. A file that
  the pipeline did not find fails.
- `sha256` is 64 lowercase hex characters (`V-common.sizes_and_artifacts-9`), equal to the hash of
  the file (`-10`) and not the placeholder of 64 zeros (`-11`).
- `output_shapes` has one shape for each output, with dim 0 equal to 3. It is equal to the graph
  output shapes of each precision of the size.

The two checks do not examine the other keys of the document. The skellytracker intake validates the
full document.

A failed check raises `SidecarError` and stops the run, because only a writer defect can cause it.

### File

- The pipeline writes the YAML to `<family dir>/<adapter.sidecar_filename()>`, as UTF-8 with LF line
  endings and no byte order mark (`V-format.composition-3`). The file starts with `---`. It has no
  YAML anchor and no alias.
- `render_family_sidecar` returns the same text and writes nothing. The hand-over tool uses it for
  the draft sidecar in `plans/handover/`.
- Do not edit the sidecar by hand.
- A pre-schema-3 artifact that breaks the contract is not in the sidecar. Make it again with `--force`.
