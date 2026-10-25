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
- `--force` makes a fresh raw export, publishes again, converts fp16 again and supersedes the old
  model reports (D27).
- `--force` on fp32 also makes again the fp16 child that is on disk.
- When the model report of a reused fp16 artifact names another fp32 SHA-256, stop the run.
- When the checkpoint in the image differs from its source model report, stop the run.
  `--force` then supersedes the source report and every report of that model.

## Sidecar

- Each run writes the sidecar of each family after the model reports, also for an export-only
  family, unless the adapter sets `capabilities["sidecar"]` to False.
- `capabilities["sidecar"]` is optional. The default is True. An adapter sets it to False while the
  sidecar spec of its family is pending (decision 0050). Then the run writes no sidecar for that
  family and gives a warning in the run summary. Today all three families set it to False. The run does not remove a sidecar of an earlier run.
- An adapter with `sidecar` False keeps `sidecar_filename()` and `sidecar()`. The pipeline does not
  call them to write a file.
- The pipeline finds the artifacts by the adapter stems, for each identity, precision and batch.
- It checks each artifact with `adapter.validate_artifact` and lists only the valid ones. It skips an
  empty file and a graph that it cannot read, and it logs a warning for each skipped file.
- It leaves out an artifact whose accuracy comparison failed, and every artifact made from it.
- `adapter.sidecar(entries)` builds the content. The pipeline writes it as YAML to
  `<family dir>/<adapter.sidecar_filename()>`.
- The adapter writes `filename` and `sha256` for each precision artifact. The hash is the `sha256` of
  the entry. The adapter does not write `source`.
- The pipeline adds the top-level `source` (`name` and `version` of this package) after
  `schema_version`. Before it writes the file, it checks that each artifact has the `sha256` of a file
  that it found. A failed check stops the run (decision 0042).
- Do not edit the sidecar by hand.
- A pre-schema-3 artifact that breaks the contract is not in the sidecar. Make it again with `--force`.
