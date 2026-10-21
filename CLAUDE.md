# OpenMMLab-Exporter

Exports person-only RTMDet detectors and RTMW/RTMO pose models to ONNX (fp32/fp16, static batches), validates them
against PyTorch on COCO val2017, and writes skellytracker sidecars.

## Migration in progress

The repo is moving to the skellybench schema-3 architecture on branch `schema3-migration`.
**Read [`plans/architecture-migration-PLAN.md`](plans/architecture-migration-PLAN.md) before any change.**
Its decisions (D1–D32) override the older rules below where they conflict. The last pre-migration
state is tag `pre-schema3`.

Rules the plan changes:

- fp16 is compared with its **fp32 parent**, not with PyTorch. fp32 vs source fails above 0.005,
  fp16 vs fp32 fails above 0.01. There is no warn band (D5).
- Source (PyTorch) passes and raw exports are **reused** when their keys match. There is no
  `eval_cache/` (D10, D11).
- The source model is always scored with the source library's benchmark tool (`tools/test.py`) in
  the container (D4).
- No torch, torchvision or pycocotools on the host. Every ONNX Runtime session calls
  `ort.preload_dlls()` first (D13).
- Docker: the published image `domscott/openmmlab-exporter:df-<sha>` is the only weights source at
  run time. `mmdeploy-convert/pth/` is only a build input, limited to the `download_files.py`
  manifest. Flags are `--rebuild-docker` and `--no-docker-build` (D7, D24, D29–D32).
- Default batch is 3 (D15).

## Before changing export, evaluation, sidecar or Docker code

Read [`notes/decisions/README.md`](notes/decisions/README.md). It records the decisions already
made and the measurements behind them (AP parity tables, timings, rejected alternatives,
pitfalls), so they aren't re-investigated. Add a new entry there for any new decision or
measurement. New entries start at 0021.

Key constraints that still hold (details in the log):

- Export from the **upstream OpenMMLab configs unchanged**. Detector graphs have mmdeploy's NMS
  tail cut off host-side (`exporter/nms_cut.py`). RTMO keeps its in-graph NMS (0020).
- Every ONNX evaluation runs **host-side on the GPU**, decoded as the sidecar declares. Never fall
  back to CPU for full evals.
- ONNX vs source is compared by **whole-run COCO AP**. There is no per-image matching, and TF32
  stays on.
- PyTorch baselines must match the **published model-zoo AP** within 0.01.

Run tests with `uv run pytest`. The GPU tests in `tests/test_onnx_eval.py` skip without CUDA.
