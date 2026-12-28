# SJ87 — The checks that each hand-over repeats are in the package, and only a passed result replaces the last one

**Status:** accepted, 2026-12-28 (user, relayed by the coordinating session: a full code review of each exporter, and "fix any
issues they find"; no PR).

## Decision

1. **Place.** The code of a check that each hand-over runs again is in `openmmlab_exporter/`, with a test in `tests/`. This is
   exporter code, so it is not in the root `tools/`. The scripts in `decisions/scripts/` stay as the evidence of their
   entries. No step runs them. The commands are in the [`README.md`](../../README.md) of the repository:

   | Module | It replaces these scripts for a new run |
   |---|---|
   | `openmmlab_exporter.parity` | `parity_format_2`, `parity_topdown`, `parity_yolox_sizes`, `parity_reference`, `parity_upstream` |
   | `openmmlab_exporter.checks.fp16` | `fp16_handover_check`, `fp16_handover_check_yolox`, `fp16_gpu_limits`, `fp16_lost_inputs` |
   | `openmmlab_exporter.checks.score_map` | `rtmw_score_map_fit`, `topdown_score_map_fit`, `score_map_step_9` |
   | `openmmlab_exporter.checks.graph` | `size_graph_compare`, `rtmw_m_graph_compare` |

2. **Gates of the parity run.** The gates of [ADR-0XHV](0XHV-parity-yolox-and-rtmw.md) stay. The
   top-down gate now compares the final keypoints in the source image, not only the peaks of the model outputs. Thus a wrong
   unprojection fails. The limit is 1 bin plus 0.01 bin, because the two libraries calculate the source pixel in other
   float types.
3. **A value that is not finite fails.** The parity run fails when a raw or a final value of one side is NaN or infinite. The
   overflow test fails when a tensor has a NaN.
4. **The last good result stays until the new one passes.** The sidecar writer replaces a sidecar and its lineage only after
   `sidecar_refs.py --check` passes. The parity run replaces the folder `parity/` of the payload only when each size passes.
   It replaces the full folder, so no file of an old run stays.
5. **One preprocessing at a time.** The package never preprocesses two images at the same time in one process.

## Reason

- The parity run was a stack of evidence scripts, and each one changed the functions of the one before it. CI did not run
  their tests. A decided script does not change, so a defect in it could not be corrected.
- `max(0.0, nan)` of Python is `0.0`, so the old scripts drop a NaN. The old overflow test can thus pass with a NaN. The old
  final gate of a detector can pass only when an upstream box has a NaN and its score is equal to the score of the first row,
  within the export error.
- The pixels of `cv2.warpAffine` (OpenCV 5.1.0) depend on the number of threads that the call gets. A call gets fewer threads
  when another call runs. With 1 thread instead of 28, 1 of 53 crops of `rtmpose-halpe26` `s` and 4 of 53 of `x` differ. The
  difference is 1 level in 1 to 6 values of all crops. With 8 threads or more, no crop differs. Thus a computer with
  fewer threads can give another hash of an input.

## Evidence

One run of each command on 2026-12-28, with ONNX Runtime 1.30.0, OpenCV 5.1.0, one RTX 3070 and skellytracker `54c3891f`.
The parity, input B, the overflow test, the fits and the graph facts ran at commit `4c78311a`. The exports and the lineage
records ran at `4976f7e6`, and the comparison on the GPU at `42ce4851`. The calculations of these parts did not
change after that.

| Output of the new code | Compared with | Result |
|---|---|---|
| fp32 and fp16 export, one size of each family | the hashes of the lineage | 8 of 8 files equal |
| Lineage records, made again from the files | `lineage.json` | 200 of 200 equal |
| 4 sidecars, 4 lineage files, 2 pipelines | the tracked files | the same bytes |
| Parity, 25 sizes, fp32 and fp16 | `parity.yaml` of [ADR-GSM8](GSM8-batch-check-and-parity-with-the-accepted-review-answers.md) | each size passes; 50 of 50 array files, inputs and limits equal |
| Input B of the batch check | `inputs.yaml` of ADR-GSM8 | 25 of 25 hashes equal |
| fp16 against fp32 and lost inputs, `cuda` and `trt-rtx` | [ADR-BF7B](BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md) and [ADR-7R5N](7R5N-lost-inputs-batch-check-and-parity-at-the-final-pair.md) | 50 of 50 results equal |
| Overflow test | the results of the old scripts | 25 of 25 largest values equal; no NaN |
| Score map fit: `rtmpose-coco17-body7` `t`, `rtmpose-halpe26` `x`, `rtmw-wholebody133` `m` | the published score maps | 3 of 3 equal |
| Graph facts of `yolox-person` | the result of `size_graph_compare` | 40 of 40 pairs equal |

- **No recorded result had a NaN.** Each array of the 50 tracked reference files is finite. The parity run above also examined
  each raw output of each side: all values are finite.
- The first parity run gave another input for one person of `rtmpose-halpe26` `s`. Item 5 is the correction.

## Consequences

- A new `parity.yaml` names `openmmlab_exporter/parity/run.py`. The tracked payloads do not change.
- The export chain still writes into the export root before it compares the two exports, as item 5 of
  [ADR-CQ20](CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md) says. A wrong file then fails the SHA-256 check
  of the sidecar.
