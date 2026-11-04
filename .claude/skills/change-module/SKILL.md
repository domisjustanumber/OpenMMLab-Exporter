---
name: change-module
description: Use when you change code, tests, contracts or dependency pins in this repository. It gives the layout, the workflow and the contract list.
---

# Change a Module

This skill uses ASD-STE100 Simplified Technical English.

## Layout

| Path | Role |
|---|---|
| `export_all.py` | Thin CLI |
| `pipeline/` | Orchestration, no family rules |
| `rtmdet_person/`, `yolox_person/`, `rtmw/`, `rtmo/`, `rtmpose/`, `dwpose/` | Family adapters |
| `onnx_runtime/`, `onnx_convert/`, `report_core/` | Generic packages |
| `exporter/` | Docker bridge: `docker_runner.py`, `models.py`, `worker/` |
| `mmdeploy-convert/` | Configs, `download_files.py`, `Dockerfile.exporter` |

## Workflow

1. Read `AGENTS.md`, the contracts that apply, `decisions/README.md` and `decisions/open-work.md`.
2. Make the change and its tests in one logical change.
3. Run `uv run pytest`. All tests must pass.
4. If you change a measured value, a decoder or a threshold, add a decision entry.

## Contracts

- `pipeline/ARTIFACT_CONTRACT.md`
- `pipeline/REPORT_CONTRACT.md`
- `onnx_convert/FP16_CONTRACT.md`
- `rtmdet_person/ACCURACY_CONTRACT.md`
- `rtmdet_person/DECODE_RULES.md`
- `yolox_person/README.md`
- `rtmw/README.md`, `rtmo/README.md`, `rtmpose/README.md`, `dwpose/README.md`

## Rules

- Keep the import boundaries of `tests/test_import_boundaries.py`.
- A change to `Dockerfile.exporter`, even a comment, changes every reuse key and the image tag.
- A change to `exporter/worker/export_fp32.py` changes the export key. A change to `eval_pth.py` or
  `_eval_common.py` changes the source key.
