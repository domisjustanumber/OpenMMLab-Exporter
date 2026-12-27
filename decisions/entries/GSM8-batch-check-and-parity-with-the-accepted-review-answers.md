# GSM8 — The batch check and parity of the four families give the same results at the commits of ADR-G9SM

**Status:** evidence, 2026-12-27 (exporter guide, phase 3; the commits of [ADR-G9SM](G9SM-final-pair-with-the-accepted-review-answers.md)).

## Decision

These runs give the hand-over evidence of the four families at the commits of ADR-G9SM. No exported file, no sidecar and no
pipeline file changed. These results stay, because their files, inputs and limits did not change: the check of the lost
inputs of [ADR-7R5N](7R5N-lost-inputs-batch-check-and-parity-at-the-final-pair.md), the comparison of fp16 with fp32 of
[ADR-BF7B](BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md), and step 9 of
[ADR-G0WY](G0WY-the-fp16-files-on-directml-on-an-rtx-3070.md).

## Evidence

Tools: ONNX Runtime 1.30.0, one RTX 3070, exporter commit `8e5ad17a`, skellytracker `54c3891f`, skellyspecs `1afdfa1e`, one run of
each command.

- **Batch conversion:** `converts` for each family. In the payload, only the commits in `report.json` and in `inputs.yaml`
  changed.
- **Parity:** [`parity_format_2.py`](../scripts/parity_format_2.py): each of the 25 sizes passes in each precision. Each value
  equals the value of ADR-7R5N, and each array file has the same bytes. In `parity.yaml`, only the commit changed.
- **`coreml`:** each check on this deciding EP is to run. It runs only on macOS, and no Mac was available.
