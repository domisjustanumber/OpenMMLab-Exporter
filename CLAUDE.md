# OpenMMLab-Exporter

Exports person-only RTMDet detectors and RTMW pose models to ONNX (fp32/fp16, static batches), validates them
against PyTorch on COCO val2017, and writes skellytracker sidecars.

**Before changing export, evaluation, sidecar or Docker code, read
[`notes/decisions/README.md`](notes/decisions/README.md).** It records the decisions already
made and the measurements behind them (AP parity tables, timings, rejected alternatives,
pitfalls), so they aren't re-investigated. Add a new entry there for any new decision or
measurement.

Key constraints (details in the log):

- Export from the **upstream OpenMMLab configs unchanged**. Detector graphs have mmdeploy's NMS
  tail cut off host-side (`exporter/nms_cut.py`).
- The Docker container evaluates **only the PyTorch source model**. Every ONNX evaluation runs
  **host-side on the GPU** (`exporter/onnx_eval.py`), decoded as the sidecar declares. Never fall
  back to CPU for full evals.
- ONNX vs PyTorch is compared by **whole-run COCO AP** (fp32 ≤ 0.005, fp16 ≤ 0.01). There is no
  per-image matching, and TF32 stays on.
- PyTorch baselines must match the **published model-zoo AP** within 0.01.

Run tests with `uv run pytest`. The GPU tests in `tests/test_onnx_eval.py` skip without CUDA.
