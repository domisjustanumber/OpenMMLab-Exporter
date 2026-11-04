# 0010 — PyTorch evaluation in the container, all ONNX evaluation on the host GPU

**Status:** accepted, 2026-10-20; absorbed into [`AGENTS.md#export-and-accuracy-rules`](../../AGENTS.md#export-and-accuracy-rules), 2026-11-04 (main) · **Code:** `exporter/onnx_eval.py`, `validation.validate_onnx_artifact`

## Decision

- The Docker container evaluates **only the PyTorch source model**
  (`exporter/worker/eval_pth.py`, mmdet/mmpose `tools/test.py` plus the pycocotools scorer).
- Every ONNX artifact is evaluated **host-side, on the GPU**:
  - onnxruntime runs on the CUDA provider, and decoding uses torchvision NMS on CUDA;
  - the artifact is decoded **exactly as its family sidecar declares**, so the AP is what a
    sidecar consumer gets. `export_all` rewrites the sidecar before validating.
- **GPU only:** `onnx_eval.cuda_session` raises if the CUDA provider is unavailable. Never
  fall back to CPU, because a full COCO eval on CPU is impractically slow.
- Removed: `exporter/worker/eval_onnx.py` (mmdeploy task processor),
  `_eval_common._consumer_nms` with its hardcoded 0.05 / 0.6 / 100, `apply_nms`, and
  `configure_onnx_eval_dataloader`.
- RTMW has no host-side eval yet: `validate_onnx_artifact` returns `ap: None` with
  `onnx_eval: not_implemented_for_pose`. It needs top-down person boxes, an affine crop and
  SimCC decoding, with the same person-box source as mmpose's test config.

## Context

The in-container ONNX path decoded with hardcoded settings that matched only the person models,
built its dataset through mmdeploy, and reported AP 0.005 for tiny. Evaluating from the sidecar
removes that whole class of mismatch between what is benchmarked and what is published.
