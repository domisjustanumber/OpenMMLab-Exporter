# 0033 — Partial P8 cutover

**Status:** accepted, 2026-10-21 (plan P8, D3, D18); superseded by [8RJP](8RJP-architecture-and-legacy-cutover.md), 2026-11-04 (main). Completed by [0035](0035-published-artifact-reuse-and-p8-reexport.md): the full re-export and the removal of the legacy reports and `eval_cache/`.

## Decision

- The legacy modules `exporter/export_all.py`, `export_onnx.py`, `nms_cut.py`, `nms_decode.py`,
  `onnx_eval.py`, `preprocess.py`, `quantize.py`, `report.py`, `sidecar.py`, `validation.py`,
  `benchmark.py`, `wholebody_schema.py` and `coco17_schema.py` are removed. Tag `pre-schema3` holds them.
- `exporter/` keeps the Docker bridge (`docker_runner.py`, `worker/`) and a `models.py` with shared
  constants only (D3).
- The adapter identities (`rtmdet_person`, `rtmw`, `rtmo`) are the only model registry. They list the
  `init_cfg` backbone checkpoints in `backbone_weights`, and `download_files.py` builds its list of
  expected checkpoints from them.
- The config guards (input size per 0003, channel order per 0004) run against the identities. The
  sidecar schema tests moved to the adapter tests.
- Evidence scripts: `color_order.py` is ported to the adapters. `make_variants.py`, `run_baselines.py`
  and `bench_ingraph_nms.py` stay unchanged and run at tag `pre-schema3`.
- The documentation (`Readme.md`, `AGENTS.md`, the contracts) is rewritten in ASD-STE100.

## Not done on purpose

`exports/` still holds pre-schema-3 reports and artifacts. `eval_cache/`, `coco_cache/`, `build/` and
`mmdeploy-convert/pth/` are unchanged. The full re-export with `--force` and the removal of the legacy
reports are the remainder of P8.

## Evidence

Test count: 475 passed and 3 skipped before the removal (the skipped tests were the GPU tests of the
deleted `onnx_eval.py`). After the removal, the suite passes with fewer tests, because the tests of
deleted code are gone.
