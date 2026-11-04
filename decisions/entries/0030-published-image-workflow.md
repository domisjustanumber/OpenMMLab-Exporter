# 0030 — Published image workflow

**Status:** accepted, 2026-10-21 (plan D24, D25, D28–D32); superseded by [F5VE](F5VE-docker-image.md), 2026-11-04 (main). Implemented in `exporter/docker_runner.py`.
Supersedes the reconciliation table of [0006](0006-docker-image-dockerfile-stamp.md).
Determinism evidence and the first-build findings are in [0031](0031-per-checkpoint-layers-evidence.md).

## Decision

- Image reference: `domscott/openmmlab-exporter:df-<sha256(Dockerfile.exporter)[:12]>`, plus `latest`
  on every publish. `docker_runner.image_ref()` replaces `models.DOCKER_IMAGE`.
- Labels: `openmmlab-exporter.dockerfile-sha256` and `openmmlab-exporter.weights-sha256`
  (`{filename: sha256}`). Read locally with `docker image inspect` and in the registry with
  `docker buildx imagetools inspect`.
- Only `download_files.py` manifest files whose sha256 starts with the filename's hash are baked.
  Other `.pth` files are ignored with a warning.
- Rebuild when the tag is absent locally and in the registry, when `pth/` has a manifest weight the
  image lacks (after one re-pull), or with `--rebuild-docker`. Same name with different bytes stops.
- Before a rebuild, missing weights are copied out of the old image (`docker create`/`cp`/`rm`), then
  downloaded. A weight found nowhere stops the run before the build.
- Two-part build with `SOURCE_DATE_EPOCH=0` and `rewrite-timestamp=true`: a base image from
  `Dockerfile.exporter` (no weights), then a generated `build/docker/Dockerfile.weights` with one
  sorted `COPY --link --chmod=0644` per checkpoint. Building needs the containerd image store.
- Publish both tags. A failed push warns; later runs retry while the registry does not hold the
  local manifest digest. (`RepoDigests` is not proof of a push under the containerd store; see
  [0031](0031-per-checkpoint-layers-evidence.md).)
  `build/docker/layers.json` records `{file sha256: layer digest}`; a changed digest warns.
- `--dry-run` runs `plan_image()`: read-only inspects only.
