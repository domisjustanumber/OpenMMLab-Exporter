# 69KK — rtmw-wholebody133 exports at ONNX opset 17

**Status:** accepted, 2026-11-12 (the request of the skellytracker hardware and EP session, with the
approval of the user).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The family `rtmw-wholebody133` has its own deploy configs:
   `pose-detection_rtmw_onnxruntime_dynamic-256x192.py` and
   `pose-detection_rtmw_onnxruntime_dynamic-384x288.py`. Each is a copy of the shared pose config of
   the same size plus `opset_version=17` in `onnx_config`. The upstream model configs do not change
   ([ADR-0007](0007-upstream-configs-only.md)).
2. mmdeploy exports the five sizes at opset 17. The other export steps do not change: the batch
   specialization, the fp16 conversion and the verification batches 1, 2, 3 and 6
   ([ADR-Z6J3](Z6J3-verification-batches-1-2-3-6.md)).
3. `rtmpose-halpe26` and `dwpose-wholebody133-ubody` keep the shared configs at opset 11. This entry
   does not change them.
4. The deploy config is part of the raw export key (`rtmw.export.export_key`). Thus the next run
   exports the five sizes again. Use `--force` to supersede the old artifacts.
5. A new version of the bundle `model-rtmw-wholebody133@openmmlab-exporter` needs a new parity run
   on the opset 17 artifacts (skellytracker ADR-37CD item 8), and a check that no node of an artifact
   goes to the CPU EP.

## Reason

- At opset 11, the fp16 artifacts have three `Clip` nodes: the `ScaleNorm` clamps
  `/mlp/mlp.0/Clip`, `/mlp2/mlp2.0/Clip` and `/gau/ln/Clip`. The ONNX Runtime CUDA EP has only a
  float32 kernel for `Clip` 11. Its float16 kernels start at `Clip` 12 and 13. Thus the CUDA EP puts
  the three nodes on the CPU EP.
- CPU nodes add copies between the GPU and the host on each run, and they block CUDA graphs.
  skellytracker ADR-9NW0 (branch `dom/sidecar-implementation`) gives a warning
  `ep_partial_placement` for each session with CPU nodes. The skellytracker pipeline
  `yolox-rtmw-wholebody` runs RTMW in fp16 on a GPU EP by default. It would give the warning on each
  CUDA run.
- The image has torch 2.0.0. Its exporter supports opset 17. Opset 17 is the highest value that the
  hardware and EP session asked for, and the trial below works at it.

## Evidence

- skellytracker ADR-MWY9 (secondary): on 2026-11-12, `onnxruntime` 1.31.0 with
  `onnxruntime-ep-cuda13` 0.3.0 put 3 `Clip` nodes of `rtmw-wholebody133-x-384` b1 and b3 fp16 on the
  CPU EP, and no node of the fp32 files. `onnxruntime-ep-nv-tensorrt-rtx-cu13` 0.5.0 put no node on
  the CPU EP.
- A trial on 2026-11-12, before the change of `rtmw/identity.py` (a scratch script, not evidence for
  a bundle): mmdeploy in the image `df-dcab32049439` exported `rtmw-wholebody133-m` with the new
  256x192 config. The graph has opset 17, IR version 8 and the same op types and counts as the opset
  11 graph, except 2 more `Constant` nodes. `onnx_convert.batch.specialize_batch` (b1) and
  `onnx_convert.fp16.export_fp16` made the fp32 and fp16 files. `onnxruntime` 1.31.0 with the CUDA
  plugin EP `onnxruntime-ep-cuda13` 0.3.0 and the session option
  `session.record_ep_graph_assignment_info` put all nodes on the CUDA EP: fp32 394, fp16 401. The
  published opset 11 file `rtmw-wholebody133-m_b1_fp16.onnx` put 398 nodes on the CUDA EP and 3
  `Clip` nodes on the CPU EP.

## Alternatives rejected

- **Change the shared pose configs.** Then `rtmpose-halpe26` and `dwpose-wholebody133-ubody` also
  export again, but no task asks for it.
- **Keep the `Clip` nodes in float32 in the fp16 conversion.** It changes the generic fp16 converter
  and the fp16 contract for one family, and it adds `Cast` nodes. The opset change removes the cause
  with no change of the converter.
- **Upgrade the opset of the fp32 graph on the host** (`onnx.version_converter`). The graph is then
  not the mmdeploy export of the upstream model, and the converter has its own gaps.
- **Opset 13.** It also has the float16 `Clip` kernel. Opset 17 is the highest value that the image
  supports, and the trial passes at it.

## Not repeated

- The fp32 artifacts at opset 11 run fully on the CUDA EP. Only the fp16 `Clip` nodes go to the CPU
  EP. A check of the fp32 files only does not find the problem.
- `onnxruntime-ep-cuda13` 0.3.0 is not on PyPI or on `pypi.nvidia.com`. It needs the CUDA 13 runtime
  DLLs (`cublas64_13.dll` and others) on the DLL search path.
