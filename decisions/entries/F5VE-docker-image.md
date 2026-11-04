# F5VE — Docker image

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0006](0006-docker-image-dockerfile-stamp.md) and
[ADR-0030](0030-published-image-workflow.md) in full. It changes no decision.
`exporter/docker_runner.py` implements the workflow (D24, D25, D28 to D32).

1. **Tag.** The image is `domscott/openmmlab-exporter:df-<sha>`. `<sha>` is the first 12 hex
   characters of the SHA-256 of `mmdeploy-convert/Dockerfile.exporter`. Each publish also sets
   `latest`. `docker_runner.image_ref()` gives the reference. `models.DOCKER_IMAGE` is gone (D28). A
   changed Dockerfile asks for a new tag. Because of this, the stale-label check and the
   reconciliation table of [ADR-0006](0006-docker-image-dockerfile-stamp.md) are gone (D24). See
   [Docker image](../../Readme.md#docker-image).
2. **Labels.** The image has the label `openmmlab-exporter.dockerfile-sha256` (the Dockerfile
   SHA-256) and the label `openmmlab-exporter.weights-sha256` (a JSON index `{filename: sha256}`). The
   generated weights Dockerfile sets both labels. Read them locally with `docker image inspect`. Read
   them in the registry with `docker buildx imagetools inspect`, without a pull.
3. **Weights.** The published image is the only source of weights at run time
   ([AGENTS.md](../../AGENTS.md#export-and-accuracy-rules)). Workers read them from `/data/pth`.
   `mmdeploy-convert/pth/` is a build input only. Only a file of the `download_files.py` manifest
   whose SHA-256 starts with the hash in its filename is baked. Each other `.pth` file in `pth/`,
   and each manifest file whose bytes do not match the hash in its name, gets a warning. Such a file
   never causes a rebuild and is never published (D30). A rebuild drops a weight of the old image
   that is not in the manifest, with a note.
4. **When the workflow runs.** The workflow runs only when the container is needed
   ([Docker (D31)](../../pipeline/REPORT_CONTRACT.md#docker-d31)). A rebuild occurs only in these
   cases:
   - The tag is absent locally and in the registry.
   - `pth/` has a manifest weight that the image lacks, after one more pull.
   - A model of the run needs a manifest checkpoint that the weights label lacks. This also applies
     when `pth/` lacks it.
   - `--rebuild-docker` is set.

   A build or a publish starts only after the argument checks and after the run claim. Thus a
   failed build writes a "run failed" summary. A file in `pth/` with the name of a baked weight and
   other bytes stops the run. See
   [When the image workflow runs](../../Readme.md#when-the-image-workflow-runs).
5. **Recovery.** Before a rebuild, the run copies each missing manifest weight out of the existing
   image (the local `df-<sha>`, else `latest`) with `docker create`, `docker cp` and `docker rm`.
   Then `download_files.py` downloads what is still missing. A weight that is found nowhere stops
   the run before the build (D29).
6. **Build.** The build has two parts, with `SOURCE_DATE_EPOCH=0` and `rewrite-timestamp=true`.
   Part 1 builds the base image `openmmlab-exporter-base:df-<sha>` from `Dockerfile.exporter`. The
   base has no weights and stays local. Part 2 builds the generated
   `build/docker/Dockerfile.weights`: one sorted `COPY --link --chmod=0644` layer for each
   checkpoint, then the two labels (D25). A build needs the containerd image store. On the classic
   store, a build stops with the setup steps. A machine that only pulls needs no change (D32).
7. **Publish.** Each rebuild pushes `df-<sha>` and `latest`. A failed push gives a warning, and the
   local image stays in use. "Published" means that `docker buildx imagetools inspect` returns the
   manifest digest of the local image. A `RepoDigests` entry is not proof of a push on the
   containerd store. While the registry does not hold that digest, each later run retries the push.
   A publish needs the approval of the user ([AGENTS.md](../../AGENTS.md#6-git-rules)).
8. **Layer log.** `build/docker/layers.json` records `{file sha256: layer digest}`. A changed layer
   digest for a known file gives a warning.
9. **Flags.** [ADR-M4HF](M4HF-cli-and-model-selection.md), item 9, holds the Docker flags (D7).
   `--dry-run` runs `plan_image()`. It does only read-only inspects. It pulls, copies, downloads,
   builds and pushes nothing.
10. **Container.** `run_worker` mounts the repo at `/repo`. By default it passes `--gpus all`
    (`gpus=True`). When a COCO cache is given, it mounts the cache read-only at `/repo/coco_cache`.
    The `onnxruntime` of the image is CPU-only. ONNX evaluation runs on the host GPU
    ([AGENTS.md](../../AGENTS.md#export-and-accuracy-rules)), not in the container.

## Reason

[ADR-0030](0030-published-image-workflow.md) superseded only the reconciliation table of
[ADR-0006](0006-docker-image-dockerfile-stamp.md), and [ADR-0026](0026-cli-changes.md) (now
[ADR-M4HF](M4HF-cli-and-model-selection.md)) replaced only its flags. The label and the container
pitfalls stayed in [ADR-0006](0006-docker-image-dockerfile-stamp.md). The required-checkpoint
rebuild trigger of item 4 was in the code and in `Readme.md`, but in no entry. This entry states
the current rules in one place. The reasons for each rule stay in
[ADR-0006](0006-docker-image-dockerfile-stamp.md) and [ADR-0030](0030-published-image-workflow.md).

## Evidence

The determinism measurements and the first-build findings stay in
[ADR-0031](0031-per-checkpoint-layers-evidence.md). The 2026-10-16 image that predated the
`mmpretrain==1.2.0` pin stays in [ADR-0006](0006-docker-image-dockerfile-stamp.md).

## Not repeated

- The existing image can hold the only copy of a weight that `pth/` lacks. Every rebuild path must
  do the recovery of item 5 first.
- PyTorch sees the GPU in the container only with `docker run --gpus all`. A bare `docker run`
  prints "NVIDIA Driver was not detected". This is expected.
- Workers can write only inside the repo. Pass output paths under `build/`. Never pass a temp
  directory.
