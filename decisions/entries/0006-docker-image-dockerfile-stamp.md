# 0006 — The exporter image is stamped with its Dockerfile hash

**Status:** accepted, 2026-10-20; superseded by [F5VE](F5VE-docker-image.md), 2026-11-04 (main) · **Commit:** `185c13f`. The reconciliation table is superseded by
[0030](0030-published-image-workflow.md), and its flags by [0026](0026-cli-changes.md), 2026-10-21.
The Dockerfile hash label stays.

## Decision

`docker_runner.build_image` labels the image `openmmlab-exporter.dockerfile-sha256=<sha256 of
Dockerfile.exporter>`. `ensure_image` treats a missing or different label as stale:

| Situation | Behaviour |
|---|---|
| Weights in sync, or the checkout only adds weights | Rebuilds automatically |
| The image holds weights the checkout lacks | Refuses (`--rebuild-image --force` to override) |
| The checkout has no weights | Refuses: a rebuild would drop every baked weight |
| `--no-build` | Refuses and suggests `--rebuild-image` |
| `--use-image-weights` | Warns, then uses the image as-is |

## Context

The image built on 2026-10-16 predated the Dockerfile pin of `mmpretrain==1.2.0`, so
ConvNeXt configs could not load. Nothing noticed, because `ensure_image` only compared weights.

## Not repeated

- The image is the only copy of any weight the checkout lacks, so every rebuild path keeps the
  weights-safety rule.
- **CUDA in the container:** PyTorch sees the GPU only with `docker run --gpus all`, which
  `run_worker` always passes. A bare `docker run` prints "NVIDIA Driver was not detected", which
  is expected. The image's onnxruntime is CPU-only, but ONNX evaluation no longer runs in the
  container ([0010](0010-validation-split.md)).
- Workers can only write inside the repo (mounted at `/repo`). Pass output paths under
  `build/`, never a temp directory.
