# 0014 — Host dependencies: onnxruntime-gpu, CUDA torch and torchvision

**Status:** accepted, 2026-10-20; superseded by [TXP5](TXP5-dependencies-and-host-decoder.md), 2026-11-04 (main) · **File:** `pyproject.toml`. The torch, torchvision and
pycocotools parts are superseded by [0027](0027-one-decoder-no-torch-on-host.md), 2026-10-21.
The `onnxruntime-gpu` and lock-environment parts stay.

## Decision

- **`onnxruntime-gpu[cuda,cudnn]` replaces `onnxruntime`.** Both packages install the same
  `onnxruntime` module, so they cannot coexist. The GPU build includes the CPU provider. The
  `[cuda,cudnn]` extras ship the CUDA 13 runtime as pip wheels; call `ort.preload_dlls()` before
  creating a session.
- **torch and torchvision come from PyTorch's cu130 index** (`[[tool.uv.index]]`
  `pytorch-cu130`, `explicit = true`, pinned with `[tool.uv.sources]`). CUDA 13.0 matches
  onnxruntime-gpu's runtime, so one CUDA runtime is loaded. When torch is imported first,
  onnxruntime prints "Skip loading CUDA and cuDNN DLLs since torch is imported" and reuses
  torch's.
- **torchvision is for `torchvision.ops.batched_nms` only.** It is the compiled class-wise NMS
  (suppress IoU > threshold) that mmcv's own `batched_nms` reduces to, and it runs on CUDA
  tensors. NMS speed per image at the 0.001 eval threshold, COCO-80:
  - plain-Python loop: about 3 s;
  - CPU torchvision: about 400 ms;
  - CUDA torchvision: fast enough for routine full evals.
- **`opencv-python-headless`** reproduces mmcv's resize (`cv2.INTER_LINEAR`, no antialiasing),
  and **`pycocotools`** is the scorer.
- **`[tool.uv] environments`** limits the lock to Windows and Linux x86_64. A project lock
  resolves for every platform, and `nvidia-cublas` 13 has no wheel for macOS, so locking failed
  otherwise. The project cannot be installed on macOS, which matches the GPU-only validation
  ([0010](0010-validation-split.md)).

## Verified

onnxruntime-gpu 1.31.0 (TensorRT and CUDA providers) with torch 2.14.1+cu130 and torchvision
0.29.1+cu130, Python 3.14, RTX 3070, driver 610.88. A CUDA session and CUDA `batched_nms` ran in
the same process.

## Cost

torch with CUDA is about a 3 GB install. The alternative is a hand-written GPU NMS, which would
no longer share mmcv's NMS rule.
