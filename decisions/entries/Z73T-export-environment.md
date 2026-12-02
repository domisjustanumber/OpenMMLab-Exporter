# Z73T — The export environment and the weights folder

**Status:** accepted, 2026-12-02 (user).

## Decision

1. **Two environments.**
   - The host exporter environment is the `pyproject.toml` of the repo root
     ([ADR-2JE8](2JE8-skellytracker-path-source-and-folders.md)): Python 3.13.18, skellytracker
     with ONNX Runtime 1.30.0, the sidecar writer, the comparisons and the tests.
   - The export environment is the Docker image of [`docker/Dockerfile`](../../docker/Dockerfile)
     ([ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md)). It holds the upstream library,
     the export code of the adapters and the upstream inference of the parity run.
2. **Image.** The base image is
   `openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy@sha256:76033cd5b774153ae3f251f7a97f50f5b5bbbe6db130874fa836421ec4b5641a`.
   The Dockerfile pins `mmdet==3.3.0`, `mmpose==1.3.2`, `mmpretrain==1.2.0`, `onnx==1.13.1`,
   `onnxruntime==1.19.2` and `pyyaml==6.0.1`, and clones mmdet
   `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` (v3.3.0) and mmpose
   `5408bc76f5b848cf925a0d1857899011d8c5b497` (v1.3.2). The base image gives Python 3.8.10, torch
   2.0.0+cu118, mmcv 2.1.0, mmengine 0.10.3 and mmdeploy 1.3.1. The export does not use mmdeploy.
3. **Tag.** The image is local only: `openmmlab-exporter-v2:df-<sha12>`, where `<sha12>` is the
   start of the SHA-256 of `docker/Dockerfile`. The image is not published.
4. **Weights.** The image holds no weights. The checkpoints are in `weights/` of the repo, and git
   ignores them (`*.pth`). A run mounts the repo at `/repo` and `weights/` read-only at
   `/weights`. The source entry of each family gives the URL and the SHA-256 of each checkpoint.
5. **EP packs.** The fp16 GPU placement check uses the skellytracker EP packs `cuda` and
   `trt-rtx`. Both are installed and ready on the development system.

## Reason

- Item 4 (user, 2026-12-02): a mount is simpler than one image layer for each checkpoint. The
  SHA-256 of each checkpoint in the source entries pins the bytes.
- Item 3: a public image is an action outside the machine. The user did not ask for one.

## Evidence

- `docker build` of `docker/Dockerfile` on 2026-12-02 (Docker 29.9.3, containerd image store)
  passed, with the two clone asserts. The tag was `df-626f75c0e9cd`.
- The versions of item 2 are from the trial container, which has the same toolchain
  ([ADR-A6P2](A6P2-docker-trial-export-error.md)).
- `uv run skellytracker-eps status` on 2026-12-02: `cuda: ready`, `trt-rtx: ready`.

## Alternatives rejected

- **Weights baked into the image, one layer for each checkpoint, as in the earlier versions:** the
  user chose the mount.
