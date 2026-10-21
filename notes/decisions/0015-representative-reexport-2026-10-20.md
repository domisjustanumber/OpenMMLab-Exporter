# 0015 — Representative re-export through `export_all` (verification)

**Status:** evidence, 2026-10-20

## What was run

The production pipeline end to end:

1. export from the upstream config in the Docker image;
2. cut the NMS tail on the host ([0008](0008-cut-nms-tail.md));
3. specialize the batch, then convert to fp16;
4. compute the PyTorch baseline in the container;
5. rewrite the family sidecar;
6. run the sidecar-driven ONNX eval on the host GPU ([0010](0010-validation-split.md)).

```text
uv run python -m exporter.export_all --detectors --sizes nano,tiny,medium,xlarge --fp32 --batch 1
uv run python -m exporter.export_all --detectors --sizes nano,tiny,medium,xlarge --fp16 --batch 2
```

`medium` selects both `rtmdet-medium` and `rtmdet-person-medium`. Together the runs cover both
families, both input sizes (320 → 2100 rows, 640 → 8400 rows), the smallest and largest COCO
models, and fp32 b1 / fp16 b2. All old capped artifacts of these models were deleted first. The
not-re-exported rtmdet-small and rtmdet-large artifacts were moved to `build/stale_exports/`,
because the sidecar builder rejects non-NMS-free artifacts in a family directory.

## Artifacts and results (full COCO val2017)

| Artifact | PyTorch AP | ONNX AP | ΔAP | ONNX AR |
|---|---|---|---|---|
| `rtmdet/rtmdet-tiny_b1_fp32.onnx` | 0.4112 | 0.4114 | +0.0002 | 0.6056 |
| `rtmdet/rtmdet-tiny_b2_fp16.onnx` | 0.4112 | 0.4109 | −0.0002 | 0.6056 |
| `rtmdet/rtmdet-medium_b1_fp32.onnx` | 0.4939 | 0.4939 | −0.0000 | 0.6767 |
| `rtmdet/rtmdet-medium_b2_fp16.onnx` | 0.4940 | 0.4938 | −0.0002 | 0.6767 |
| `rtmdet/rtmdet-xlarge_b1_fp32.onnx` | 0.5283 | 0.5284 | +0.0000 | 0.7032 |
| `rtmdet/rtmdet-xlarge_b2_fp16.onnx` | 0.5283 | 0.5279 | −0.0003 | 0.7028 |
| `rtmdet-person/rtmdet-person-nano_b1_fp32.onnx` | 0.4033 | 0.4036 | +0.0003 | 0.5211 |
| `rtmdet-person/rtmdet-person-nano_b2_fp16.onnx` | 0.4033 | 0.4036 | +0.0003 | 0.5204 |
| `rtmdet-person/rtmdet-person-medium_b1_fp32.onnx` | 0.6255 | 0.6255 | 0.0000 | 0.7248 |
| `rtmdet-person/rtmdet-person-medium_b2_fp16.onnx` | 0.6254 | 0.6253 | −0.0001 | 0.7243 |

Paths are relative to `exports/detectors/object_detectors/`. The PyTorch column is the cached
baseline at the artifact's batch size. Every artifact is within 0.0003 AP of PyTorch, against
limits of 0.005 (fp32) and 0.01 (fp16).

The sidecars written by this run, `rtmdet/rtmdet.yaml` and `rtmdet-person/rtmdet-person.yaml`,
have the layout in [0009](0009-detector-output-layout-and-decode.md): `boxes` + `class_logits`
or `scores`, letterbox `top_left`/`half_up`/114, `color_format: bgr`, and `selection: nms` with
the family's upstream `test_cfg`. The run overviews are
`exports/report-overview-20261020T224114Z.*` (fp32 b1) and `…T233802Z.*` (fp16 b2).

## Timing (host eval of 5000 images, RTX 3070)

About 2 minutes for a person model and about 7 minutes for a COCO-80 model. The COCO-80 time is
dominated by the 0.001-threshold decode ([0009](0009-detector-output-layout-and-decode.md)).
The reports' FPS figures come from the CPU benchmark (`exporter/benchmark.py`), not the GPU.
