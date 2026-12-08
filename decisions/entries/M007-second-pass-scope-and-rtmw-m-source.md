# M007 — Scope of the rebuild with `rtmw-wholebody133` `m`, the export environment, and the source of `rtmw-wholebody133`

**Status:** superseded by [W1Z7](W1Z7-rtmw-l-sizes-of-the-old-freemocap-defaults.md), 2026-12-08 (branch main). Was: accepted, 2026-12-08 (user).

This entry supersedes [ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md) and
[ADR-JS1A](JS1A-source-of-rtmw-wholebody133.md) in full. Item 2 and item 8 change. The other items
are the kept rules of the two entries.

## Decision

1. **Rebuild.** This repo is built again on the branch `v2`, with no history, by the exporter guide
   `../freemocap/skellyspecs/exporter-guide/README.md` (skellyspecs commit
   `0901233bcf57c23a8c957056264ebf3a6115245b`). The package of skellytracker is the checkout.
2. **Families and sizes.** The rebuild exports these sizes, each in `fp32` and `fp16`, and takes
   them to the end gate of the guide:
   - `yolox-person`: size `m`;
   - `rtmw-wholebody133`: size `m`. It replaces the size `l-256` of the first pass.

   The other sizes that the skellytracker package ships (`yolox-person` `n`, `t`, `s`, `l`, `x`;
   `rtmw-wholebody133` `l-256`, `l-384`, `x-256`, `x-384`) are not in the bundles. A landing of the
   bundles removes them from the package.
3. **Upstream library.** The models come from the OpenMMLab libraries `mmdet` and `mmpose`. The
   source of each family (version, commit, config and checkpoint) is an entry of phase 2.
4. **Export environment.** The export runs in an isolated Docker container with the old OpenMMLab
   stack, as in the earlier versions of this repo. The container is not on Python 3.13.18. The host
   exporter environment stays on Python 3.13.18. Only the export environment has this exception.
5. **Old Docker files.** To make the container again, an agent can read these files on `main`,
   read-only: `mmdeploy-convert/Dockerfile.exporter`, `mmdeploy-convert/download_files.py` and
   `exporter/docker_runner.py`. No other file of an old branch is read or copied.
6. **GPU placement check.** The fp16 GPU placement check uses the EP keys `cuda` and `trt-rtx`.
7. **Library of `rtmw-wholebody133`.** `mmpose==1.3.2`, upstream commit
   `5408bc76f5b848cf925a0d1857899011d8c5b497` (tag `v1.3.2`, on `main` of open-mmlab/mmpose).
8. **Size `m` of `rtmw-wholebody133`.** From the metafile
   `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml`
   ([L2-L24](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml#L2-L24)),
   model `rtmw-m_8xb1024-270e_cocktail14-256x192`:
   - config: `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py`;
   - checkpoint: `https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth`,
     SHA-256 `6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf`.
9. **Reference output.** `mmpose.apis.inference_topdown`
   ([mmpose/apis/inference.py#L134](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134)),
   on the CPU in the export environment ([ADR-Z73T](Z73T-export-environment.md)).
10. **Export route.** Build the model with `mmpose.apis.init_model`
    ([mmpose/apis/inference.py#L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L68))
    with no checkpoint, load the checkpoint with a strict load, and export `head(extract_feat(x))`
    with `torch.onnx.export`. The graph has the two SimCC outputs. It needs no decode wrapper.
11. **Graph review of `m`.** The export of `m` uses the graph decisions of `l-256` (none) and the
    final-file steps of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The user sees a
    comparison of the `m` graph with the `l-256` graph, and rules only on a difference.

## Reason

- Item 2: the built-in pipeline `yolox-rtmw-wholebody` of skellytracker pins `rtmw-wholebody133`
  size `m` and `yolox-person` size `m`. A bundle with only `l-256` removes the size that the
  pipeline uses. The user chose to replace `l-256` with `m`, and not to keep the other sizes.
- Items 4 and 5: the OpenMMLab pins conflict with current `torch`, `onnx` and `protobuf`. An
  isolated container keeps them apart, as in the earlier versions of this repo.
- Item 8: the metafile of the library gives the (config, checkpoint) pair
  (`exporter-guide/features/environment.md` of skellyspecs, "Source of a family").
- Item 9: `inference_topdown` runs the upstream test pipeline and the model, so its output is the
  output of the upstream library alone.
- Item 11: `m` and `l-256` have the same architecture with a different width and depth. The
  `l-256` review had no finding.

## Consequences

- Item 4 is against the Python rule of the guide and of skellytracker ADR-0GHT items 1 and 2. The
  user decided it. The skellyspecs session got it as a gap of the guide.
- The ONNX files from the container must still load in the ONNX Runtime of skellytracker (V0b of
  the batch-conversion check).
- The `l-256` parity ([ADR-0XHV](0XHV-parity-yolox-and-rtmw.md)) stays as the evidence of the
  first pass. The next bundle version replaces v7.
- At landing, the `sidecar_sha256` of both nodes of the built-in pipeline changes. The sizes stay.

## Evidence

- The SHA-256 of item 8 is of the file downloaded on 2026-12-08. It equals the SHA-256 of the copy
  that the old exporter used. The checkpoint name holds a date, not a hash prefix.
- The pipeline pins: `skellytracker/core/model_zoo/pipelines/yolox-rtmw-wholebody.pipeline.yaml`
  of the skellytracker checkout, nodes `person` (`size: m`) and `wholebody` (`size: m`), read on
  2026-12-08.

## Alternatives rejected

- **Land `l-256` as it is:** the built-in pipeline loses its `rtmw-wholebody133` size.
- **All eleven sizes:** the user chose the pipeline sizes only.
- **`m` beside `l-256`:** the user chose to replace `l-256`.
- **Route 1 of the test run** (`mmcv` from source on Python 3.13.18): rejected for items 4 and 5.
