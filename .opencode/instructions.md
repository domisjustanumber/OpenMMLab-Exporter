# opencode — jCodeMunch & Test Instructions

## jCodeMunch Code Navigation

Use jCodeMunch MCP tools for code exploration instead of native Read/Grep/Glob.

- **Start**: `resolve_repo` → confirm indexed; if not, `index_folder`
- **Find code**: `search_symbols` (by name/kind/language)
- **Read code**: `get_file_outline` first, then `get_symbol_source` for exact implementations
- **Relationships**: `find_importers`, `find_references`, `get_blast_radius`, `get_dependency_graph`
- **After editing**: `index_file` to refresh the index (or rely on the file watcher — `watch: true` in `.jcodemunch.jsonc`)

# opencode — Test Instructions

## Test run (production — best accuracy)

Runs full pipeline with 5000-image COCO val evaluation:

```sh
docker run --gpus all rtmdet-cloud all --model rtmdet_nano --quant fp32 fp16 --full-eval
```

## Test run (development — fast)

Runs full pipeline with 200-sample quick eval:

```sh
docker run --gpus all rtmdet-cloud all --model rtmdet_nano --quant int8
```

Or step-by-step with comparison samples for faster calibration:

```sh
docker run --gpus all rtmdet-cloud calib --model rtmdet_nano --use-comparison-samples
docker run --gpus all rtmdet-cloud convert --model rtmdet_nano --quant int8
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano --quant int8
```

## Accuracy trade-offs

The 200 comparison samples are **person-only** images. When used for both calibration and quick eval, INT8 scale factors overfit to those specific inputs, and non-person class accuracy for 80-class detection models may degrade. For **final accuracy sign-off, always use `--full` eval** (5000 COCO val2017 images). The default calibration (no `--use-comparison-samples`) uses the full 5000-image set and is production-safe.

| Phase | Production command | Dev command |
|-------|-------------------|-------------|
| Calibration | `docker run --gpus all rtmdet-cloud calib` | Add `--use-comparison-samples` |
| Eval | Add `--full` | Default (quick, 200 samples) |

## Prerequisites

```sh
docker build -t rtmdet-cloud mmdeploy-convert/
```

The Docker image bakes in all assets — no external mounts or downloads at runtime.

## Cross-cutting flags

- `--force` — overwrite existing outputs
- **Continue on error is the default** — failures are logged to `output/run_errors.jsonl` (append) and `output/failures_summary.json` (end of run); per-step `.error.json` under each model folder. Use `--stop-on-error` to abort on first failure.
- `--model <name> ...` — filter to specific model(s) from `models.json`
- `--quant fp32 fp16 int8` — select quantization (default: int8)

## Playwright Screenshots

Always save Playwright screenshots to `temp/playwright/` (e.g. `temp/playwright/page-snapshot.png`). Never save them to the repo root.
