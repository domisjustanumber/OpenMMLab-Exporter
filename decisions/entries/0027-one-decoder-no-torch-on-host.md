# 0027 — One ONNX decoder; no torch, torchvision or pycocotools on the host

**Status:** accepted, 2026-10-21 (plan D12, D13, review 12); superseded by [TXP5](TXP5-dependencies-and-host-decoder.md), 2026-11-04 (main). Code: `onnx_runtime/decode_nms.py`,
`onnx_runtime/session.py`, `pipeline/devices.py`, `pipeline/decoders.py`, `pyproject.toml`,
`tests/test_import_boundaries.py`. Supersedes the torch, torchvision and pycocotools parts of
[0014](0014-dependencies-onnxruntime-gpu-torch.md). The `onnxruntime-gpu` and lock-environment parts
of 0014 stay.

## Decision

### One decoder (D12)

- RTMDet accuracy and throughput use **one** ONNX-side decoder: the ONNX Runtime
  `NonMaxSuppression` graph of `onnx_runtime/decode_nms.py`. It runs on the provider of the pass.
  Unprojection and clamping use numpy.
- The rules are the sidecar rules of [0009](0009-detector-output-layout-and-decode.md) and the
  threshold rule of [0018](0018-end-to-end-fps-with-onnx-nms.md): filter at the run-time threshold
  before the NMS, per-class hard NMS, IoU above the threshold suppresses.
- The torchvision CUDA NMS of 0014 is removed.
- The mmdet decode stays in the source pass only, in the container. The two decoders are different
  by design ([0023](0023-source-pass-and-notes.md)).

### No torch on the host (D13)

- `torch`, `torchvision` and `pycocotools` leave the default dependencies. They are in the optional
  `evidence` dependency group, for the scripts in `notes/decisions/scripts/` (`pyproject.toml`).
  The `benchmark` group holds the optional EP plugins.
- `pipeline/devices.py` maps the ONNX Runtime `device_id` to a physical GPU by UUID. The UUIDs come
  from the skellybench probe `cuda_devices()`, which uses the CUDA driver API through `ctypes`
  and the standard library only ([0022](0022-skellybench-exporter-split.md)). The pipeline does not
  use torch for it.
- **Every ONNX Runtime session is created after `ort.preload_dlls()`**
  (`onnx_runtime/session.py`). Without it, the CUDA provider cannot load `cublasLt64_13.dll` when
  torch is absent (plan D13, [0019](0019-rtmw-real-export-sidecar-contract.md)).
- `tests/test_import_boundaries.py` checks that the pipeline and the new host packages import no
  torch, torchvision or pycocotools, and that `faster_coco_eval` is imported only by skellybench and
  the decision scripts.

### What stays from 0014

- `onnxruntime-gpu[cuda,cudnn]` and `opencv-python-headless`.
- The `[tool.uv] environments` limit to Windows and Linux x86_64.
- The `pytorch-cu130` index, now only for the `evidence` group.

## Reason

- 0017 predicted this. The torch dependency was justified by the COCO-80 decode at the 0.001
  threshold. The person decode at 0.05 costs about 0.6 ms for each image, and the ONNX Runtime
  `NonMaxSuppression` costs nothing measurable for one class ([0016](0016-ingraph-nms-at-runtime-thresholds.md)).
  0017 estimated that dropping torch saves about 3 GB of install.
- The accuracy decode and the throughput decode were two code paths with two NMS implementations
  (torchvision and ONNX Runtime). A single decoder means that the AP and the FPS measure the same
  thing ([0018](0018-end-to-end-fps-with-onnx-nms.md)).
- With torch imported first, ONNX Runtime reuses the CUDA libraries of torch (0014: "Skip loading
  CUDA and cuDNN DLLs since torch is imported"). Without torch, `preload_dlls()` must load them. In
  0019 a smoke inference ran on CPU because `cublasLt64_13.dll` was unavailable.

## Evidence

- Verified 2026-10-21 (plan D13): with `preload_dlls()`, a CUDA session runs with torch not loaded.
- P2 parity with the legacy code (plan): letterbox and normalization are identical on 30 COCO
  images. The NMS decode is identical on CPU and CUDA without torch.
- Full-dataset smoke run ([0029](0029-scorer-parity.md)): fp32 on CUDA gives 0.4036 and fp16 gives
  0.4036 with this decoder, in agreement with the earlier results of
  [0017](0017-person-detectors-only.md).

## Not repeated

- Do not add torch, torchvision or pycocotools to the default dependencies.
- Do not create an ONNX Runtime session without `preload_dlls()`.
- Do not fall back to CPU for a full evaluation ([0010](0010-validation-split.md)).
