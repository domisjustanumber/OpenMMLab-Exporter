# DBC7 — Scope of the rebuild and the export environment

**Status:** superseded by [M007](M007-second-pass-scope-and-rtmw-m-source.md), 2026-12-08 (branch v2). Was: accepted, 2026-12-02 (user).

## Decision

1. **Rebuild.** This repo is built again on the branch `v2`, with no history, by the exporter guide
   `../freemocap/skellyspecs/exporter-guide/README.md` (skellyspecs commit
   `0901233bcf57c23a8c957056264ebf3a6115245b`). The package of skellytracker is at the checkout
   commit `053ed39cae3eaf746f111abc43abfc38dc1a026c`.
2. **Families and sizes of the first pass.** The first pass exports these sizes, each in `fp32`
   and `fp16`, and takes them to the end gate of the guide:
   - `yolox-person`: size `m`;
   - `rtmw-wholebody133`: size `l-256`.

   The other sizes that the skellytracker package ships (`yolox-person` `n`, `t`, `s`, `l`, `x`;
   `rtmw-wholebody133` `m`, `l-384`, `x-256`, `x-384`) are not in this pass. They come after the
   gaps of the guide that this pass finds are fixed.
3. **Upstream library.** The models come from the OpenMMLab libraries `mmdet` and `mmpose`. The
   source of each family (version, commit, config and checkpoint) is an entry of phase 2.
4. **Export environment.** The export runs in an isolated Docker container with the old OpenMMLab
   stack, as in the earlier versions of this repo. The container is not on Python 3.13.18. The host
   exporter environment stays on Python 3.13.18. Only the export environment has this exception.
5. **Old Docker files.** To make the container again, an agent can read these files on `main`,
   read-only: `mmdeploy-convert/Dockerfile.exporter`, `mmdeploy-convert/download_files.py` and
   `exporter/docker_runner.py`. No other file of an old branch is read or copied.
6. **GPU placement check.** The fp16 GPU placement check uses the EP keys `cuda` and `trt-rtx`.

## Reason

- The first pass is a test of the guide. One full pass tests each page of the guide. More sizes
  test the same pages again and do not find more gaps.
- The OpenMMLab libraries have had no release for a long time. Their pins conflict with current
  `torch`, `onnx` and `protobuf` releases. An isolated container keeps them apart from the host
  environment, and the earlier versions of this repo exported with it.

## Consequences

- Item 4 is against the Python rule of the guide and of skellytracker ADR-0GHT items 1 and 2. The
  user decided it. The skellyspecs session got it as a gap of the guide.
- The Python 3.13 trial of `exporter-guide/libraries/openmmlab-test-run.md` does not apply to the
  export environment as written.
- The ONNX files from the container must still load in the ONNX Runtime of skellytracker (V0b of
  the batch-conversion check).

## Alternatives rejected

- **Route 1 of the test run** (`mmcv` built from source on Python 3.13.18, no `mmdeploy`): the user
  rejected it for the reason above.
- **All eleven sizes in the first pass:** rejected for the reason above.
- **Reuse of the published image without a read of the old files:** the user chose a read of the
  old Docker files.
