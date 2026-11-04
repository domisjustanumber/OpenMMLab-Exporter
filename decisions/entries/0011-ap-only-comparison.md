# 0011 — Compare ONNX with PyTorch by whole-run AP only

**Status:** accepted, 2026-10-20 (Dom); superseded by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main). The comparison against PyTorch for fp16 and the "Not yet
done" note are superseded by [0024](0024-comparison-gate.md), 2026-10-21. The AP-only rule stays.

## Decision

ONNX-vs-PyTorch validation compares **full COCO val2017 AP**. The planned limits are
ΔAP ≤ **0.005** for fp32 and ≤ **0.01** for fp16. There is **no per-image detection matching**.

## Considered and rejected: per-image matching

Matching each ONNX detection to its PyTorch counterpart would catch things AP cannot: AP is
rank-based, so a uniform score shift leaves it unchanged, and it hides errors that cancel out
or that are confined to a small subset of images. It was rejected because:

- the dense graphs already match PyTorch's AP to 4 decimals ([0009](0009-detector-output-layout-and-decode.md));
- it would need per-image PyTorch dumps, matching rules, tolerances, and TF32-free runs
  ([0012](0012-tf32-left-on.md)).

A lighter **score-calibration check** remains an option if absolute-score drift ever matters.
fp16 scores drift up to 0.04 on confident detections, which can flip a detection across
skellytracker's 0.7 threshold without moving AP.

## Not yet done

`validate_onnx_artifact` reports ΔAP but does not yet **fail** a variant that exceeds the limits.
