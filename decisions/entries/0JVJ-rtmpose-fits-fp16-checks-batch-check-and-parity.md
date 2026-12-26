# 0JVJ — RTMPose: score-map fits, fp16 checks, batch check and parity of both families

**Status:** evidence, 2026-12-25 (exporter guide, phases 2b and 3; families of [ADR-00EC](00EC-scope-of-the-more-models-pass.md)).

## Decision

These runs give the hand-over evidence of each size of `rtmpose-coco17-body7` and `rtmpose-halpe26`, with the files of
[ADR-CQ20](CQ20-final-files-and-float32-nodes-in-the-rtmpose-fp16-files.md) and the commits of
[ADR-30H0](30H0-final-commits-of-the-more-models-pass.md). The score maps are in the family code.

## Evidence

Tools: ONNX Runtime 1.30.0, one RTX 3070, exporter commit `7dab7f6d`, one run of each command.
[The numbers of each size](../evidence/0JVJ-rtmpose-numbers-of-each-size.md) are in one file.

- **Files:** [`final_files_check.py`](../scripts/final_files_check.py): each of the 112 files equals its lineage record. Each
  fp16 file has 0 nodes on the CPU EP, on `cuda` and on `trt-rtx`.
- **Score maps:** [`topdown_score_map_fit.py`](../scripts/topdown_score_map_fit.py), `cuda`. Each size passes the fp16 check
  (limits 0.005 and 0.02). COCO 2017 val has 6352 persons, and Halpe val has 5855.
- **Overflow test:** [`fp16_handover_check.py`](../scripts/fp16_handover_check.py) `overflow`: each file passes the limit 32752.
  The largest value is 875.6. Each float16 tensor has a twin in the fp32 file.
- **fp16 against fp32:** the same script, `compare`, 654 persons, b3. The largest mean confidence difference of a size and EP is
  0.00323. At most 0.1% of the positions move more than 1% of the input diagonal.
- **Parity:** [`parity_format_2.py`](../scripts/parity_format_2.py), 53 persons: each size and precision passes.
- **Batch conversion:** `converts`, 42 of 42 tuples for each family, skellytracker `e204e796`.
