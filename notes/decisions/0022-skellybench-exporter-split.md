# 0022 — skellybench and the exporter split the environment and the validation

**Status:** accepted, 2026-10-21 (plan D19 to D22, section 4). Code: `pipeline/devices.py`,
`pipeline/accuracy.py`, `pipeline/reports.py`, `rtmdet_person/source_validation.py`,
`rtmdet_person/model_report.py`. The skellybench side is version 0.3.0 (branch
`exporter-plain-data-api`, see `pyproject.toml`).

## Decision

- **D19.** skellybench probes only the ONNX Runtime side: the host, its Python environment, the ORT
  providers and the CUDA devices. It does not run in the container and does not probe it.
- **D20.** The exporter validates the source model and collects the environment of the **source
  library** (the container). It gives the results to skellybench as plain data.
- **D21.** The source pass gives metrics and a predictions file. skellybench stores the predictions
  file and does not score it again (`method.scored_by: "source_tool"`).
- **D22.** skellybench scores the ONNX passes with faster-coco-eval, on the person category, because
  that is what a deployment gets (`method.scored_by: "skellybench"`).
- Only skellybench imports `faster_coco_eval` (the decision scripts in `notes/decisions/scripts/` are
  the other exception, and `tests/test_import_boundaries.py` checks it). pycocotools runs only in the
  container.

## skellybench changes that this needed

The plan (section 4) lists the gaps of skellybench 0.2.0 and the change for each:

| Gap in 0.2.0 | Change |
|---|---|
| A container environment looks like a host environment | `blocks.build_external_environment` adds `collected_by` and a `container` block (image, tag, digest, Dockerfile SHA-256, `published`) |
| A pair of accuracy reports needed an equal `run.run_id` and an equal `evaluation` | `accuracy.evaluation` holds only what both passes share. The new `accuracy.method` holds the per-pass parts (decode, scorer, `scored_by`). A pair across runs is valid, and the model report records `accuracy.parent_run_id` |
| `score_columns` used every ground-truth category | `score_columns(..., category_ids=None)` sets `catIds` (person-only AP, [0001](0001-coco-scorer-category-mapping.md)) |
| No notes fields | Optional `accuracy_notes` and `performance_notes` ([0023](0023-source-pass-and-notes.md)) |
| No CUDA device probe | `probes/local.py: cuda_devices()` ([0027](0027-one-decoder-no-torch-on-host.md)) |
| No place to record the excluded letterbox | `params.excluded_stages` in the performance protocol |

## Reason

The source model runs in the container with the source library's tool, and the ONNX files run on
the host. Each side collects the facts about the place where it runs. If skellybench probed the
container, it would need Docker code. If the exporter scored the ONNX files, two projects would own
a scorer. The split gives each fact one owner.

## Evidence

- The plan records for P1: skellybench 0.3.0 on the branch `exporter-plain-data-api`, 93 tests pass,
  and the CUDA probe matches `nvidia-smi`.
- The two scorers give the same AP on the same detections ([0029](0029-scorer-parity.md)). The split
  adds no scorer error to the fp32-against-source comparison.

## Not repeated

- The `evaluation` block must not hold the decode or the scorer. They differ between the source pass
  and the ONNX pass by design, and a pair compares `evaluation`.
- The image digest is not an input of a reuse key
  ([0028](0028-raw-export-and-source-pass-reuse.md)).
