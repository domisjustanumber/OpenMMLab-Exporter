# 0028 — Raw export and source pass reuse

**Status:** accepted, 2026-10-21 (plan D10, D11, D27, D31); superseded by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main). Implemented in `pipeline/reuse.py`,
`pipeline/artifacts.py`, `pipeline/accuracy.py` and `pipeline/orchestrator.py` (P4).
Amends [0002](0002-published-ap-gate.md): the gate now also checks a reused source pass.
Replaces `eval_cache/`.
The rule "Do not reuse a published fp32 by its export key" is superseded by
[0035](0035-published-artifact-reuse-and-p8-reexport.md).

## Decision

- **Raw export (D10).** `build/raw/<stem>.onnx` has `build/raw/<stem>.creation.json`:
  `{export_key, export_key_inputs, raw_sha256, run, host, environment, steps}`. `export_key` is the
  SHA-256 of the canonical JSON of `adapter.export_key(identity, batch)`. A run reuses the raw file
  when the key is equal and the file still has `raw_sha256`. Each step keeps the `run_id` of the run
  that made it; the `publish_fp32` step has the `run_id` of the publishing run.
- **Source pass (D11).** The source accuracy report stores the SHA-256 of
  `adapter.source_key(identity, batch, {annotation_sha256, image_list_sha256, gpu_uuid})` in
  `protocol.params.source_key`. A run reuses the newest measured report of the same subject and
  batch with an equal key. The fp32 model report then has `accuracy.parent_run_id`.
- `--force` ignores both caches. `--limit` ignores the source-pass cache.
- **Keys need the checkpoint SHA-256, which is in the image weights label.** The pipeline reads the
  label read-only (local `docker image inspect`, else `docker buildx imagetools inspect`;
  `docker_runner.lookup_weights_index`). When a needed checkpoint is not in the label, the image
  workflow runs before the keys are computed, so an adapter never caches an index without it.
- **Published-AP gate on reused passes.** A full-dataset source pass is gated on reuse too. A
  report that failed the gate in an earlier run would otherwise pass silently on the next run.
- **`--limit N` takes a stride subset** of N images (not the first N), the same selection as the
  performance subset. The list then stops at the last complete batch.
- **Creation chain in model reports.** skellybench allows `input_sha256` only when it names the
  parent. The pipeline checks the chain of the adapter steps (each input is the previous output)
  and then removes `input_sha256` from the intermediate steps. The step order keeps the link.

## Not repeated

- The image digest is not in the source key: it changes when any checkpoint is added. The
  Dockerfile SHA-256 is in the key instead (plan section 5.3).
- Do not reuse a published fp32 by its export key. A published artifact that exists is reused after
  a contract check; only `--force` replaces it.
