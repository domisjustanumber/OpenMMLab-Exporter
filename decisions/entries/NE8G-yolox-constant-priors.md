# NE8G — `yolox-person`: the prior grid is a constant of the static input size

**Status:** accepted, 2026-12-02 (user, graph review finding F1).

## Decision

1. The wrapper of `yolox-person` does not compute the prior grid in the graph. `build()` calls the
   upstream `prior_generator.grid_priors(..., with_stride=True)` one time, for the feature map sizes
   of the static input size (input size divided by each stride), in float32 on the CPU.
2. The wrapper keeps the result as a buffer (`priors`). The export writes it as a constant, and
   `_bbox_decode` reads it.
3. The fp16 file is the plain output of `convert_float_to_float16(keep_io_types=True)`. The
   exporter adds no Cast repair after the conversion.

## Reason

- In the raw export of commit `d29fbc1`, the grid is a chain of nodes (`/Expand_4`, `/Expand_5`,
  `/Concat_2`, `/Cast_2`, `/Concat_3`). The fp16 conversion gives `/Cast_2` a float16 output with
  `to=FLOAT`. ONNX Runtime then refuses the session on `cuda` and on `trt-rtx`:
  `Type (tensor(float16)) of output arg (/Cast_2_output_0) of node (/Cast_2) does not match expected type (tensor(float))`.
- The export has a static input size, so the grid does not change. A constant removes the defect at
  its source, and it does not change the math.
- The prior values are multiples of the strides, at most 632 for input 640. float16 holds each of
  them exactly.

## Evidence

[`yolox_graph_decisions.py`](../scripts/yolox_graph_decisions.py), one run, size `m`, batch 3,
the 3-image input of [ADR-A6P2](A6P2-docker-trial-export-error.md). Host ONNX Runtime 1.30.0
(skellytracker), export image of [ADR-Z73T](Z73T-export-environment.md), onnxconverter-common
1.16.0.

| Measurement | Value |
|---|---|
| Nodes: raw fp32, new fp32, new fp16 | 502, 444, 454 |
| `boxes`, new fp32 against raw fp32, CPU EP, max abs diff | 0.0 |
| fp16 nodes on the CPU EP, `cuda` and `trt-rtx` | 0 and 0 |
| `boxes`, fp16 against new fp32 (CPU EP), max abs diff, `cuda` and `trt-rtx` | 1.67 px and 4.46 px |
| `scores`, fp16 against new fp32 (CPU EP), max abs diff, `cuda` and `trt-rtx` | 1.2e-3 and 2.0e-2 |

The parity proof decides if the fp16 differences are in the gate.

## Alternatives rejected

- **No fp16 file for the family.** The scope of [ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md)
  has fp16 for each family.
- **A Cast repair after the conversion.** The old exporter on `main` set `to` to float16 on each
  `Cast` whose declared output is float16. It keeps the grid nodes and adds a repair step that the
  constant makes unnecessary. Not measured on `v2`.
- **`node_block_list` for the grid nodes.** It keeps float32 islands and Cast pairs in the fp16
  graph. Not measured.
