# opencode — Test Instructions

## Test run (production — best accuracy)

Runs full pipeline with 5000-image COCO val evaluation:

```sh
docker run --gpus all rtmdet-cloud all --model rtmdet_nano_320 --quant fp32 int8 --full-eval
```

## Test run (development — fast)

Runs full pipeline with 200-sample quick eval:

```sh
docker run --gpus all rtmdet-cloud all --model rtmdet_nano_320 --quant int8
```

Or step-by-step with comparison samples for faster calibration:

```sh
docker run --gpus all rtmdet-cloud calib --model rtmdet_nano_320 --use-comparison-samples
docker run --gpus all rtmdet-cloud convert --model rtmdet_nano_320 --quant int8
docker run --gpus all rtmdet-cloud eval --model rtmdet_nano_320 --quant int8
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
- `--continue-on-error` — log per-model failures, print summary at end
- `--model <name> ...` — filter to specific model(s) from `models.json`
- `--quant fp32 fp16 int8` — select quantization (default: int8)
