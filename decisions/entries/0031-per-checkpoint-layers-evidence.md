# 0031 — Per-checkpoint image layers: first real build and determinism evidence

**Status:** evidence, 2026-10-21 (plan D25, D32, P2a); used by [F5VE](F5VE-docker-image.md), 2026-11-04 (main) · **Code:** `exporter/docker_runner.py`

## Setup

- Docker Desktop 29.9.2, buildx 0.38.1, BuildKit 0.34.0, `docker` driver, **containerd image store**
  (`driver-type: io.containerd.snapshotter.v1`). The classic store was purged first (0030, D32).
- Image `domscott/openmmlab-exporter:df-dcab32049439`, 11 manifest checkpoints from `pth/`.
- Built locally with the code of [0030](0030-published-image-workflow.md). Not pushed at the time of
  this entry.

## Result

| Item | Value |
|---|---|
| Base image (`openmmlab-exporter-base:df-dcab32049439`) | 24 layers, 37.6 GB on disk |
| Final image | 35 layers = base + 11 weight layers (one per checkpoint), 41.5 GB on disk |
| Image ID (manifest digest) | `sha256:fbe2844725c7d8767180323df2559cfa371c3c0f4caaf72d619c2c031d49e03f` |

### Determinism

A second build of the weights stage with `--no-cache`, from a separate build context whose `pth/`
files were fresh copies (all modification times different), gave **the same image ID**
`sha256:fbe28447…`. The manifest digest covers the config and every compressed layer digest, so a
build from any machine with the same Dockerfile and weights produces the same blobs, and a push
deduplicates on the registry.

The 11 weight-layer diff IDs of the two builds are identical. `build/docker/layers.json` maps each
checkpoint sha256 to exactly the 11 layers above the base.

### Not a valid proxy

The same `COPY --link` lines built on `FROM scratch` and exported with `--output type=oci` were also
deterministic between the two contexts, but their diff IDs differ from the image-store build. The
OCI-archive export path writes different layer bytes. Check determinism with the real
`type=image` build, as above, not with an OCI export.

## Bugs found by the first real build (fixed)

1. **Streamed output crashed the build** (`25dea66`). pip and BuildKit progress bars contain Unicode
   box characters. A plain `print` to a cp1252 stdout (a Windows console, or stdout redirected to a
   file) raised `UnicodeEncodeError` during the base stage's `pip install`. Streamed lines are now
   written with unencodable characters replaced.
2. **"Published" was wrong** (`221dcb1`). Under the containerd store, a local build already has a
   `RepoDigests` entry: its own manifest digest. The image reported `published: True` although the
   registry had no `df-dcab32049439` tag, and the push retry would never run. "Published" now means
   that `docker buildx imagetools inspect <ref>` returns the same manifest digest as the local image.

Both passed the hermetic tests, because the fake Docker modelled the classic store. The fake now
models the containerd store.

## Not repeated

- Do not judge "published" by `RepoDigests` on the containerd store.
- Do not use an OCI export as a stand-in for the image-store build when checking layer digests.
- The first `rewrite-timestamp` build needs BuildKit ≥ 0.13; this machine has 0.34.
