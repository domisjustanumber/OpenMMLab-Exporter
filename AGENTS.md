# Repository Instructions

All documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `Readme.md`, `AGENTS.md`, `CLAUDE.md`, skills, contracts, and module docstrings.
Use short sentences. Use active voice. Use one instruction per sentence.

## 1. Purpose

This repository exports OpenMMLab models to ONNX in fp32 and fp16 with a static batch size.
The models are the person-only RTMDet detectors (`rtmdet-person`), RTMW whole-body pose models
(`rtmw-wholebody`) and RTMO pose models (`rtmo-body7`).
Only `rtmdet-person` has accuracy and performance passes. The pose families export only (D6).
The program writes skellybench schema-3 reports, run summaries, a family overview and one skellytracker
sidecar for each family.
The only entry point is `export_all.py`.

Read `Readme.md` first. Read `plans/architecture-migration-PLAN.md` for the decisions D1 to D32.

## 2. Skills

Load the skill that matches the task.
If your agent does not support skills, read the skill file.

| Skill | Use it to |
|---|---|
| `.claude/skills/run-exports/SKILL.md` | Run exports, accuracy checks, benchmarks, or report rebuilds. Handle the Docker image. |
| `.claude/skills/change-module/SKILL.md` | Change code, tests, or dependency pins. It has the layout and the contract list. |

## 3. Install and Test

Run `uv sync --extra dev`.
Run `uv run pytest`.
All tests must pass.
Use `uv run` for project commands.
Do not depend on an activated virtual environment.

Do not add tests that need network access, Docker, model weights, or COCO data.
Use fake objects, temporary paths, and monkeypatch.
Use `tests/_graphs.py` for synthetic ONNX graphs and `tests/_pipeline_fakes.py` for pipeline fakes.

## 4. Dependency Rules

`tests/test_import_boundaries.py` enforces these rules.

- `report_core`, `onnx_runtime` and `onnx_convert` must not import `skellybench`, `torch`,
  `torchvision`, `exporter`, or an adapter package (`rtmdet_person`, `rtmw`, `rtmo`).
- `report_core` uses only the standard library.
- `onnx_runtime/providers.py` must not import `onnxruntime` at module scope.
- An adapter package must not import `pipeline`, `onnx_runtime`, `onnxruntime`, `skellybench`,
  `torch`, `torchvision`, or `faster_coco_eval`. An adapter may import `exporter` (the Docker bridge)
  and `onnx_convert`.
- `pipeline` may connect all packages. It has no family branches. It must not import `torch`,
  `torchvision`, `pycocotools`, or `faster_coco_eval`.
- No host package imports `torch`, `torchvision`, or `pycocotools`. Only `notes/decisions/scripts/` and
  the container workers may use them.
- Only `skellybench` may import `faster_coco_eval`. The exporter parses annotations with `json`.
- `export_all.py` must stay a thin CLI.
- `skellybench` is an external dependency with a plain-data API. Do not vendor it.
- Every ONNX Runtime session calls `ort.preload_dlls()` first (D13).

## 5. Contracts

Before you change a package, read the contract files that apply:

| File | Applies to |
|---|---|
| `pipeline/ARTIFACT_CONTRACT.md` | Raw exports, published fp32 and fp16 artifacts, the creation chain, the sidecar |
| `pipeline/REPORT_CONTRACT.md` | Reports, run IDs, devices, accuracy and performance reports, Docker rules |
| `onnx_convert/FP16_CONTRACT.md` | fp16 conversion, graph repairs, batch specialization |
| `rtmdet_person/ACCURACY_CONTRACT.md` | Source pass, ONNX passes, thresholds, the published-AP gate, notes |
| `rtmdet_person/DECODE_RULES.md` | The two decoders and the letterbox |
| `rtmw/README.md`, `rtmo/README.md` | Pose families and their open items |

Do not skip a contract because a change looks small.

The two decoders of `rtmdet-person` differ by design: the mmdet decode scores the source and the
sidecar NMS decode scores the ONNX files. `rtmdet_person/preprocess.py` and `onnx_runtime/preprocess.py`
are independent copies of the letterbox. If you change one, change the other in the same change.

## 6. Project Rules

- Do not overwrite a JSON report. JSON reports are written once. Use `--force` to supersede.
- Do not add a report that exists only as JSON in the `exports/` root. Run summaries and the family
  overview are HTML only.
- Export from the upstream OpenMMLab configs unchanged (decision 0007).
- Never set `CUDA_DEVICE_ORDER`.
- Do not put torch, torchvision, or pycocotools on the host.
- The published Docker image is the only source of weights at run time. `mmdeploy-convert/pth/` is a
  build input only. Do not read weights from it for an export.
- Publish a Docker image only with the approval of the user. Do not push to a git remote without it.
- Do not restore the removed `exporter/*` modules (`export_all`, `export_onnx`, `nms_cut`, `onnx_eval`,
  `quantize`, `report`, `sidecar`, `validation` and others). Commit `38ed76f` holds them (the last legacy state).
- Do not add int8 export.
- Do not add an import that breaks section 4.
- Do not commit `exports/` or `build/`.
- Commit source changes and test changes in one logical change.

## 7. Decision Log

Read `notes/decisions/README.md` before you change export, accuracy, sidecar, or Docker code.
It records decisions and the measurements behind them.
Add a new entry for each new decision or measurement.
Start the number after the highest existing entry.
Do not rewrite an old entry. Mark it superseded and add a new one.

## 8. Tool Calls

Before a tool call that needs user permission, write a one-line summary of the call.
The summary must tell what the call does and what it changes.
Write the summary in the message text, not only in the tool description.
