---
name: run-exports
description: Use when you run export_all.py for exports, accuracy validation, benchmarks, report rebuilds, --force re-exports, or when the Docker image workflow matters.
---

# Run Exports

This skill uses ASD-STE100 Simplified Technical English.
The Readme sections "Docker image", "Dataset", "Usage" and "Output layout" have more detail.

## Before you start

- A real export run can be active in the same checkout. Do not start a second run in the same
  `exports/` and `build/`.
- Run `uv run python export_all.py --help` to see the flags.
- Use `--dry-run` first. It prints the matrix and the image actions. It changes nothing.

## Commands

- Person detectors: `uv run python export_all.py --detectors`. `rtmdet-person` gets export and
  accuracy. `yolox-person` gets export only.
- Pose families, export only: `uv run python export_all.py --pose`
- Sizes: `--sizes m` selects `m` and each `m-<suffix>` size (`m-256`, `m-384`) in every selected
  family. It does not select `medium`. A full key such as `m-256` selects only that size.
- Models: `--models rtmpose-halpe26-m-256` selects one model by its size id (`<model_id>-<size>`).
  Patterns use `*` and `?`, for example `--models "rtmw-*-m,rtmo-*-m"`. The match is case-sensitive.
  A `*` also matches `-`. Quote the list. `--models` needs no role flag. It cannot combine with
  `--sizes`, `--detectors` or `--pose`. An id or a pattern with no match exits with code 2.
- Export only: add `--skip-validation`.
- Debug sample: add `--limit N`. It writes no model report.
- Fresh work: add `--force`. It supersedes the old model reports.
- Benchmarks: `uv run --group benchmark python export_all.py --models "rtmdet-person-*" --benchmark-providers cuda`
- Benchmarks on existing artifacts: add `--benchmark-only`.
- Pages from JSON: `uv run python export_all.py --render-reports`

## Sidecar hand-over

Only `yolox-person` and `rtmw-wholebody133` have a sidecar spec 2.0.0 writer. The other four families
have draft writers. `rtmdet-person` and `rtmo-coco17-body7` get 2.0.0 writers when the rtmw intake
gets the verdict `describes`. Do no sidecar work on the four families before then (decision N19R).

1. Export the verification batches 1, 2, 3 and 6 of each size and precision:
   `uv run python export_all.py --models "yolox-person-*,rtmw-wholebody133-*" --batch 1,2,3,6`.
   The files stay in the family folder. The sidecar lists only b3. Do not delete b1, b2 or b6 by
   hand (decision Z6J3).
2. Write the hand-over folders:
   `uv run python export_all.py --models "yolox-person-*,rtmw-wholebody133-*" --handover`.
   It exports nothing. It writes `plans/handover/model-<model_id>@openmmlab-exporter/`: `fields.json`,
   input B, the batch check output, `payload/vector-runs.yaml`, the draft sidecar and `summary.txt`.
   It needs the COCO val2017 data and the skellytracker checkout in `../freemocap/skellytracker`.
3. Read `summary.txt`. A draft sidecar exists only when the batch check gives `converts`.
4. The tool never runs `pack`. Pack is a manual stop point. Each pack needs the approval of the user.
   Pack into `../freemocap/skellytracker/intakes/` only the `model` bundles of `yolox-person` and
   `rtmw-wholebody133` and the proposal bundles of this exporter. Do not write anything else in that
   checkout (decision Z6J3).

`--handover` cannot combine with `--dry-run`, `--render-reports`, `--benchmark-only`,
`--rebuild-docker` or `--benchmark-providers`. It exits with code 2 when no selected family has a spec
2.0.0 writer.

## Docker

- The published image is the only source of weights. Do not read weights from `mmdeploy-convert/pth/`.
- The image workflow runs only when the container is needed. A run rebuilds the image when it needs a
  manifest checkpoint that the image lacks.
- Use `--no-docker-build` to stop where a build would start.
- Use `--rebuild-docker` only when you want a rebuild and a publish. Publish only with the approval of
  the user.

## Rules

- Do not delete or edit files in `exports/` by hand. Use `--force`.
- Never set `CUDA_DEVICE_ORDER`.
- Exit code 1 means a failed comparison or a stop condition. Exit code 2 means an invalid argument.
