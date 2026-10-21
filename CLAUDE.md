# OpenMMLab-Exporter

Exports person-only RTMDet detectors (accuracy and performance) and RTMW/RTMO pose models (export only)
to ONNX (fp32/fp16, static batches), validates the detectors on COCO val2017, and writes skellytracker
sidecars. Reports use the skellybench schema 3.

**Read [`AGENTS.md`](AGENTS.md) first.** It has the install and test commands, the import rules, the
contract list and the project rules. [`Readme.md`](Readme.md) has the CLI, the output layout and the
Docker image workflow.

## Layout

- `export_all.py` is the thin CLI. Run `uv run python export_all.py --help`.
- `pipeline/` is the orchestration. `rtmdet_person/`, `rtmw/` and `rtmo/` are the family adapters.
- `onnx_runtime/`, `onnx_convert/` and `report_core/` are generic packages.
- `exporter/` is the Docker bridge only (`docker_runner.py`, `models.py`, `worker/`).
- `mmdeploy-convert/` has the configs, `download_files.py` and `Dockerfile.exporter`.

## Rules in short

- fp16 is compared with its **fp32 parent**. fp32 against the source fails above 0.005, fp16 against
  fp32 fails above 0.01. There is no warn band (D5).
- Source passes and raw exports are **reused** when their keys match (D10, D11). There is no
  `eval_cache/`.
- The source model is always scored with `tools/test.py` in the container (D4).
- No torch, torchvision or pycocotools on the host. Every ONNX Runtime session calls
  `ort.preload_dlls()` first (D13).
- The published image `domscott/openmmlab-exporter:df-<sha>` is the only source of weights at run time.
  `mmdeploy-convert/pth/` is a build input, limited to the `download_files.py` manifest. Flags:
  `--rebuild-docker`, `--no-docker-build` (D7, D24, D29 to D32). Publish only with the user's approval.
- Default batch is 3. Default precision is fp16, which also exports fp32 (D15).
- Export from the **upstream OpenMMLab configs unchanged**. The NMS tail of detector graphs is cut
  host-side (`onnx_convert/nms_cut.py`). RTMO keeps its in-graph NMS (0020).
- Every ONNX evaluation runs **host-side on the GPU**, decoded as the sidecar declares. Never fall back
  to CPU for a full evaluation.
- ONNX against source is compared by **whole-run COCO AP**. TF32 stays on.
- The source AP must match the **published model-zoo AP** within 0.01.

## Before changing export, evaluation, sidecar or Docker code

Read [`notes/decisions/README.md`](notes/decisions/README.md). It records the decisions and the
measurements behind them, so they are not investigated again. Add a new entry for each new decision
or measurement. The plan is [`plans/architecture-migration-PLAN.md`](plans/architecture-migration-PLAN.md);
its decisions D1 to D32 apply.

Run tests with `uv run pytest`. In this checkout, `uv sync` needs the temporary path source
`../freemocap/skellybench` (see `pyproject.toml`).

## Migration status

**To resume the migration, read [`plans/RESUME-schema3-PLAN.md`](plans/RESUME-schema3-PLAN.md) first.**

The legacy `exporter/*` modules are removed (last state: tag `pre-schema3`). The P8 remainder is open:

- the full re-export with `--force` (person matrix: nano and medium, batch 1, 2, 3, fp32 and fp16;
  RTMW and RTMO, export only);
- the removal of the pre-schema-3 reports and overviews that `exports/` still holds.

Do not edit or delete anything under `exports/`, `eval_cache/`, `coco_cache/`, `build/` or
`mmdeploy-convert/pth/` for this migration step.
