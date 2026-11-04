# 0024 — The comparison gate: fp32 against the source, fp16 against fp32

**Status:** accepted, 2026-10-21 (plan D5); superseded by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main). Code: `rtmdet_person/adapter.py` (`thresholds`),
`pipeline/reports.py`, `pipeline/sidecar.py`. Contract:
[`rtmdet_person/ACCURACY_CONTRACT.md`](../../rtmdet_person/ACCURACY_CONTRACT.md).
Supersedes [0011](0011-ap-only-comparison.md) in two points: the parent of an fp16 artifact, and the
"Not yet done" note (the limits were reported, not enforced).

## Decision

The lineage is checkpoint, then fp32, then fp16. Each artifact is compared with its parent by
whole-run COCO AP:

| Pair | The run fails when |
|---|---|
| fp32 against the source checkpoint | `abs(ΔAP) > 0.005` |
| fp16 against its fp32 parent | `abs(ΔAP) > 0.01` |

- `ΔAP` is the AP of the artifact minus the AP of its parent.
- There is no warn band. The warn threshold is the fail threshold.
- A failed comparison blocks the sidecar entry of the artifact and of every artifact made from it.
  The run writes all reports and then exits with code 1.
- The comparison is whole-run AP only. There is no per-image matching, as in
  [0011](0011-ap-only-comparison.md).
- A reused source pass is a valid parent. The model report names its run in `accuracy.parent_run_id`
  ([0028](0028-raw-export-and-source-pass-reuse.md)).
- Families without accuracy passes (RTMW, RTMO) have no comparison ([0025](0025-pose-export-only-and-rtmo.md)).

## Reason

- The fp16 artifact is made from the published fp32 artifact (plan D9, `pipeline/artifacts.py`). The
  AP difference between them is the cost of the conversion alone. A comparison with the source would
  mix it with the export and the decode difference, which the fp32 comparison already covers.
- The limits of 0011 were only reported by `validate_onnx_artifact`. A report that nobody enforces
  cannot stop a bad artifact from reaching a sidecar.

## Evidence

- Smoke run of 2026-10-21 (nano, batch 3, full val2017, [0029](0029-scorer-parity.md)): the source
  gives 0.4033, fp32 gives 0.4036 (ΔAP +0.0004 against the source, limit 0.005), fp16 gives 0.4036
  (ΔAP −0.0001 against fp32, limit 0.01).
- Earlier measurements against PyTorch stay valid as legacy-report evidence: fp16 and batch 1, 2 and 4
  are within 0.0004 AP of PyTorch ([0013](0013-fp16-and-batch-parity.md)).

## Not repeated

- Do not add a warn band. Two thresholds that mean the same thing give no information.
- Do not compare fp16 with the source. The parent is fp32.
- Batch differences on CUDA are TF32 noise ([0012](0012-tf32-left-on.md)). TF32 stays on, so the gate
  includes that noise.
