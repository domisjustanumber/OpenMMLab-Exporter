# 04Q8 — Accuracy gates and reuse

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0002](0002-published-ap-gate.md), [ADR-0011](0011-ap-only-comparison.md),
[ADR-0024](0024-comparison-gate.md), [ADR-0028](0028-raw-export-and-source-pass-reuse.md) and
[ADR-0035](0035-published-artifact-reuse-and-p8-reexport.md) in full. It changes no decision.

1. **Published-AP gate.** The accuracy contract
   ([gate](../../rtmdet_person/ACCURACY_CONTRACT.md#published-ap-gate-decision-0002)) and the report
   contract ([gate](../../pipeline/REPORT_CONTRACT.md#published-ap-gate-decision-0002)) state the
   tolerance 0.01, the stop, the reused pass and the `--limit` exception. The reference AP of
   `rtmdet-person` is "Model AP (COCO)" in mmpose `projects/rtmpose/README.md` (person-category bbox
   AP). A family with `reference_ap` `None` has no gate
   ([ADR-0058](0058-yolox-person-export-only.md)). `BASELINE_SCORER_VERSION` is gone: the source key
   holds the worker file hashes (item 4).
2. **Comparison gate.** The lineage is checkpoint, then fp32, then fp16
   ([Accuracy comparison](../../Readme.md#accuracy-comparison)).
   [Comparison thresholds](../../rtmdet_person/ACCURACY_CONTRACT.md#comparison-thresholds-d5) states
   the limits 0.005 and 0.01, the sign of `ΔAP`, no warn band, the sidecar exclusion of the artifact
   and its descendants, exit code 1 after all reports, and whole-run AP with no per-image matching.
   A reused source pass is a valid parent
   ([Reports](../../rtmdet_person/ACCURACY_CONTRACT.md#reports)). Only `rtmdet-person` has a
   comparison ([Scope](../../rtmdet_person/ACCURACY_CONTRACT.md#scope)). TF32 stays on
   ([ONNX passes](../../rtmdet_person/ACCURACY_CONTRACT.md#onnx-passes-d22)), so the gate includes
   TF32 noise. No family writes a sidecar now ([ADR-0050](0050-no-sidecar-while-spec-pending.md)),
   so a failed comparison blocks no sidecar entry, but it still gives exit code 1. A
   score-calibration check stays an option. It is not a gate.
3. **Raw export reuse (D10).** The artifact contract states the creation record, the export key and
   the reuse condition ([Raw exports](../../pipeline/ARTIFACT_CONTRACT.md#raw-exports-d9-d10)), the
   `run_id` of each step ([fp32 artifacts](../../pipeline/ARTIFACT_CONTRACT.md#fp32-artifacts)) and the
   chain check ([Creation chain](../../pipeline/ARTIFACT_CONTRACT.md#creation-chain)).
4. **Source pass reuse (D11).** The report contract
   ([reuse](../../pipeline/REPORT_CONTRACT.md#source-pass-reuse-d11),
   [Accuracy reports](../../pipeline/REPORT_CONTRACT.md#accuracy-reports)) and the accuracy contract
   ([reuse](../../rtmdet_person/ACCURACY_CONTRACT.md#source-pass-reuse-d11)) state the key, its
   inputs, `protocol.params.source_key`, the newest-report rule, and that `--force` and `--limit`
   never reuse a pass. `--limit N` takes a stride sample
   ([Dataset and batches](../../rtmdet_person/ACCURACY_CONTRACT.md#dataset-and-batches)). There is
   no `eval_cache/` ([rules](../../AGENTS.md#export-and-accuracy-rules)).
5. **Keys and the image label.** [Docker](../../pipeline/REPORT_CONTRACT.md#docker-d31) states that
   the keys read the checkpoint SHA-256 from the image weights label, and that the image workflow
   runs first when a checkpoint is not in the label.
6. **Published fp32 reuse.** No contract states this rule (`_published_is_stale` in
   `pipeline/orchestrator.py`).
   - A run reuses a published fp32 when the creation record of its raw export has the current
     export key. The [contract check](../../pipeline/ARTIFACT_CONTRACT.md#contract-check) applies.
   - When the key differs, the run exports the fp32 again. It reuses a raw export with the current
     key. It converts the fp16 child on disk again, also when the run requests only fp32.
   - When no creation record exists, the run reuses the file and warns. `--force` makes it again.
   - A published fp32 that differs from the `raw_sha256` of its creation record must stop the run.
     `--force` replaces it. Today only the fp16 parent check
     ([Reuse and replacement](../../pipeline/ARTIFACT_CONTRACT.md#reuse-and-replacement)) stops a
     run. This gap, and no key check for a checkpoint that is not in the image label, are
     [open work](../open-work.md).
7. **P8 re-export.** The `--force` re-export of 2026-10-21 is complete
   ([Migration status](../../Readme.md#migration-status)).
   [ADR-0037](0037-openvino-gpu-device-only.md) corrected two P8 observations: OpenVINO iGPU fp16 is
   not slower than fp32, and the two OpenVINO warnings are gone. The TensorRT RTX device-mode upload
   is [open work](../open-work.md).

## Reason

Partial supersessions split this group. The kit process keeps none. The reasons of each rule stay
in the superseded entries.

## Evidence

The evidence stays in [ADR-0013](0013-fp16-and-batch-parity.md) (fp16 and batch parity),
[ADR-0002](0002-published-ap-gate.md) (source baselines), [ADR-0011](0011-ap-only-comparison.md)
(fp16 score drift), [ADR-0024](0024-comparison-gate.md) (smoke run) and
[ADR-0035](0035-published-artifact-reuse-and-p8-reexport.md) (P8 runs and tables).

## Not repeated

- Do not add a warn band. Two thresholds that mean the same thing give no information.
- Do not compare fp16 with the source. The parent is fp32.
- Do not put the image digest in the source key. It changes when any checkpoint is added. The key
  has the Dockerfile SHA-256.
- AP is rank based. A uniform score shift does not change it.
- The source pass writes its report before the gate checks it. A rerun reuses the failed pass and
  stops again. Use `--force` to measure it again.
- Select legacy files by their file type, not by "no schema-3 model report": the export-only
  families never have model reports.
- A stopped export run that wrote no reports can run again with the same command. The mmdeploy
  `torch2onnx` subprocess can stop with "Call id: 0 failed. exit." and no Python error.
