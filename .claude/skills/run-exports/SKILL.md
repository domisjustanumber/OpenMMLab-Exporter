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

## Docker

- The published image is the only source of weights. Do not read weights from `mmdeploy-convert/pth/`.
- The image workflow runs only when the container is needed. A run rebuilds the image when it needs a
  manifest checkpoint that the image lacks.
- Use `--no-docker-build` to stop where a build would start.
- The published image does not hold the checkpoints of `rtmpose-halpe26`,
  `dwpose-wholebody133-ubody` and `yolox-person`. A run that exports one of them rebuilds and
  publishes the image: a plain `--pose` or `--detectors` run, or a run with no role flag. Get the
  approval of the user first, or add `--no-docker-build`.
- Use `--rebuild-docker` only when you want a rebuild and a publish. Publish only with the approval of
  the user.

## Rules

- Do not delete or edit files in `exports/` by hand. Use `--force`.
- Never set `CUDA_DEVICE_ORDER`.
- Exit code 1 means a failed comparison or a stop condition. Exit code 2 means an invalid argument.
