# 7R5N — No fp16 file loses an input on `cuda` or `trt-rtx`, and the batch check and parity at the commits of ADR-WBY3

**Status:** evidence, 2026-12-26 (exporter guide, phase 3; the commits of [ADR-WBY3](WBY3-final-pair-with-the-deciding-eps-of-an-fp16-file.md)).

## Decision

These runs give the hand-over evidence of the four families at the commits of ADR-WBY3. No exported file, no sidecar and no
pipeline file changed. The comparison of fp16 with fp32 of [ADR-BF7B](BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md)
and step 9 of [ADR-G0WY](G0WY-the-fp16-files-on-directml-on-an-rtx-3070.md) stay: their files, inputs and limits did not change.

## Evidence

Tools: ONNX Runtime 1.30.0, one RTX 3070, exporter commit `11dc1ab5`, skellytracker `1334066d`, skellyspecs `4f87fabe`, one run of
each command.

- **Lost inputs** (skellyspecs ADR-A1C0, limit 0): [`fp16_lost_inputs.py`](../scripts/fp16_lost_inputs.py), the published b3
  files, the inputs of ADR-BF7B. Each output value of each fp16 file is finite. Thus no file loses an input, for each result of
  the reference on the CPU EP, and the script did not run the reference.

| Family | Sizes | Inputs | Lost on `cuda` | Lost on `trt-rtx` |
|---|---|---|---|---|
| `yolox-person` | 6 | 318 | 0 | 0 |
| `rtmw-wholebody133` | 5 | 654 | 0 | 0 |
| `rtmpose-coco17-body7` | 7 | 654 | 0 | 0 |
| `rtmpose-halpe26` | 7 | 654 | 0 | 0 |

- **Batch conversion:** `converts` for each family. In the payload, only the commits in `report.json` and in `inputs.yaml`
  changed.
- **Parity:** [`parity_format_2.py`](../scripts/parity_format_2.py): each size and precision passes. Each value equals the
  value of ADR-BF7B, and each array file has the same bytes.
- **`coreml`:** each check on this deciding EP is to run. It runs only on macOS, and no Mac was available.
