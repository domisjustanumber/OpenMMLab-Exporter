# TXP5 — Dependencies and the host decoder

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0014](0014-dependencies-onnxruntime-gpu-torch.md) and
[ADR-0027](0027-one-decoder-no-torch-on-host.md) in full. It changes no decision.

1. **ONNX Runtime package.** The host uses `onnxruntime-gpu[cuda,cudnn]`, not `onnxruntime`. Both
   packages install the same `onnxruntime` module, so they cannot be installed together. The GPU
   build includes the CPU provider. The `[cuda,cudnn]` extras ship the CUDA 13 runtime as pip wheels
   ([Setup](../../Readme.md#setup)).
2. **`preload_dlls()`.** Every ONNX Runtime session must call `ort.preload_dlls()` before it is
   created ([dependency rules](../../AGENTS.md#dependency-rules)). `onnx_runtime/session.py` does
   this for each session. Without this call and without torch, the CUDA provider cannot load
   `cublasLt64_13.dll`.
3. **No torch on the host.** No host package imports `torch`, `torchvision` or `pycocotools`
   ([dependency rules](../../AGENTS.md#dependency-rules)). They are not in the default dependencies.
   They are in the optional `evidence` dependency group of `pyproject.toml`, for the scripts in
   `decisions/scripts/` only. Do not add the `evidence` group to an export run
   ([Setup](../../Readme.md#setup)).
4. **The cu130 index.** torch and torchvision of the `evidence` group come from the PyTorch cu130
   index: `[[tool.uv.index]]` `pytorch-cu130` with `explicit = true`, selected in
   `[tool.uv.sources]`. CUDA 13.0 matches the CUDA runtime of `onnxruntime-gpu`, so one process loads
   one CUDA runtime. When torch is imported first, ONNX Runtime uses the CUDA libraries of torch.
5. **Benchmark group.** The optional `benchmark` group holds the ONNX Runtime EP plugins (OpenVINO,
   TensorRT RTX). CUDA is built into `onnxruntime-gpu` ([Setup](../../Readme.md#setup)).
6. **OpenCV.** The host uses `opencv-python-headless`. It reproduces the resize of mmcv
   (`cv2.INTER_LINEAR`, no antialiasing).
7. **Lock platforms.** `[tool.uv] environments` limits the lock to Windows and Linux x86_64. A
   project lock resolves for every platform, and `nvidia-cublas` 13 has no wheel for macOS. The
   project cannot be installed on macOS. This agrees with the GPU-only ONNX evaluation
   ([export and accuracy rules](../../AGENTS.md#export-and-accuracy-rules)).
8. **One ONNX decoder.** The ONNX accuracy passes and the performance passes of `rtmdet-person` use
   one decoder: the ONNX Runtime `NonMaxSuppression` graph of `onnx_runtime/decode_nms.py`
   (`pipeline/decoders.py`, key `nms_boxes_scores`). Unprojection and clamping use numpy. The decode
   steps are in
   [Sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes). The
   mmdet decode stays in the source pass, in the container. The two decoders differ by design
   ([Two decoders by design](../../rtmdet_person/DECODE_RULES.md#two-decoders-by-design)).
9. **Decode provider.** The decode graph runs on CPU or CUDA. An accuracy pass decodes on its own
   provider. A TensorRT RTX pass decodes on CUDA, and an OpenVINO pass decodes on CPU
   (`pipeline.decoders.decoder_provider`,
   [Performance reports](../../pipeline/REPORT_CONTRACT.md#performance-reports-d8)).
10. **CUDA device UUID.** `pipeline/devices.py` maps an ONNX Runtime CUDA `device_id` to a host GPU
    by UUID. The UUIDs come from the skellybench probe `probes.local.cuda_devices()`. It uses the
    CUDA driver API through `ctypes` and the standard library only. The pipeline does not use torch
    for it ([Environment and devices](../../pipeline/REPORT_CONTRACT.md#environment-and-devices)).
11. **Import test.** `tests/test_import_boundaries.py` checks that the pipeline, the CLI and the host
    packages import no `torch`, `torchvision` or `pycocotools`. It also checks that only skellybench
    and `decisions/scripts/` import `faster_coco_eval`.

These rules of [ADR-0014](0014-dependencies-onnxruntime-gpu-torch.md) are gone: the torchvision `batched_nms` CUDA decode, torch and
torchvision as host dependencies, and `pycocotools` as the host scorer. [ADR-0027](0027-one-decoder-no-torch-on-host.md) removed them.

## Reason

[ADR-0027](0027-one-decoder-no-torch-on-host.md) superseded only the torch, torchvision and pycocotools parts of [ADR-0014](0014-dependencies-onnxruntime-gpu-torch.md). It
then restated the other parts of [ADR-0014](0014-dependencies-onnxruntime-gpu-torch.md) in a section of its own. A later entry,
[ADR-0034](0034-stage-timings-and-dataset.md), changed the decode provider rule of [ADR-0027](0027-one-decoder-no-torch-on-host.md) and
did not name it. A reader had to merge three entries to get the current rules. This entry states them in one place. The reasons for each rule
stay in the superseded entries.

## Evidence

The measurements stay in [ADR-0014](0014-dependencies-onnxruntime-gpu-torch.md) (the versions that
were verified, the NMS speed and the size of the torch install) and in
[ADR-0027](0027-one-decoder-no-torch-on-host.md) (`preload_dlls()` without torch, the decoder parity
and the full-dataset smoke run).

## Not repeated

- Do not add `torch`, `torchvision` or `pycocotools` to the default dependencies.
- Do not create an ONNX Runtime session without `ort.preload_dlls()`.
- Do not use a second NMS implementation for the accuracy decode or the throughput decode. If you do,
  the AP and the FPS measure different code.
- Do not use the CPU for a full evaluation.
