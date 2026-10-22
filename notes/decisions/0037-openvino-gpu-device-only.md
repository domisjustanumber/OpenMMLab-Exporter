# 0037 — Pass only the OpenVINO GPU device; the iGPU speed has two states

**Status:** accepted, 2026-10-21. **Code:** `onnx_runtime/session.py` (`create_session`),
`onnx_runtime/providers.py` (`is_openvino_gpu`), `tests/test_onnx_runtime.py`.
Corrects the fp16 reading of [0034](0034-stage-timings-and-dataset.md) and
[0035](0035-published-artifact-reuse-and-p8-reexport.md) ("Observations for later work").

## Decision

- `create_session` gives `add_provider_for_devices` only one OpenVINO device: the first device whose
  `ov_device` is `GPU` or `GPU.<n>`. When there is none, it raises "no OpenVINOExecutionProvider GPU
  device available".
- Reason: the OpenVINO plugin also lists the CPU as an EP device. Before this change the session got
  all OpenVINO devices. With more than one device, the plugin uses the first one. On this machine the
  GPU is listed first, so the iGPU ran the passes. If the CPU were listed first, the "OpenVINO iGPU"
  pass would run on the CPU with no error.
- Passing two devices also gave two ONNX Runtime warnings for each session: "Config with key
  [ep.openvinoexecutionprovider.load_config] already exists … will be overwritten" (the same options,
  set once for each device) and "… is not a meta device but 2 OpenVINO devices were specified. Using
  first ov_device only: GPU.0". With one device, both warnings are gone.

## Evidence

The iGPU did run the earlier passes:

- The OpenVINO EP devices are `GPU.0` (Intel, PCI device 0xA780) and `CPU`. 0xA780 is the
  `Intel(R) UHD Graphics 770` (`PCI\VEN_8086&DEV_A780`).
- With two devices and with the GPU device only, ORT profiling puts every kernel on
  `OpenVINOExecutionProvider` (nano b3, fp32 and fp16). There is no CPU fallback.
- The Windows GPU engine counters of the process show one engine at about 85% on the adapter LUID
  `0x154be`. A CUDA session uses another LUID (`0x13d88`, the RTX 3070).
- The inference speed is the same with two devices and with one (about 3.05 ms per image, nano b3,
  fp32 and fp16, four alternating runs each).

The iGPU speed has two states. OpenVINO inference for nano b3 is either about 3.1 or about 5.8 ms per
image. The precision does not change it, and each run is stable (CV below 1%):

| Run | fp32 | fp16 |
|---|---|---|
| `20261021T224928Z-gerald` (0034) | 3.12 ms (196.2 images/s) | 5.85 ms (127.7 images/s) |
| `20261021T231118Z-gerald` (0035) | 5.82 ms (129.1 images/s) | 5.84 ms (128.0 images/s) |
| `20261022T003201Z-gerald` (scratch, after this fix, `--benchmark-only`) | — | 3.07 ms (202.3 images/s) |

So fp16 is not slower than fp32 on the iGPU. The reading in 0034 and 0035 is wrong.

Causes that were tested and rejected (one process, nano b3 fp32):

- An earlier CPU, CUDA or TensorRT RTX session in the same process: OpenVINO stays at 3.03 to
  3.28 ms per image before and after.
- A full CPU load of 30 s just before (package power is shared with the iGPU): 3.00 to 3.05 ms per
  image during the 25 s after the load.

Not known yet: the cause of the slow state. During the check, no other process used the iGPU. The
game-streaming hosts Parsec and Sunshine run on this machine. They can encode on the iGPU while a
client is connected. That would explain a slow state that lasts for a whole run, but it was not
measured.

## Not repeated

- Do not read a slow OpenVINO iGPU figure as a property of the model before you check for other iGPU
  work (Windows `\GPU Engine(*)\Utilization Percentage`, by adapter LUID).
- Run the OpenVINO benchmarks again, with nothing else on the iGPU, before you compare iGPU numbers.
