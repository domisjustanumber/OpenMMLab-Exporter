# JS1A — Source of `rtmw-wholebody133`

**Status:** superseded by [M007](M007-second-pass-scope-and-rtmw-m-source.md), 2026-12-08 (branch v2). Was: accepted, 2026-12-02 (user).

## Decision

1. **Library.** `mmpose==1.3.2`, upstream commit `5408bc76f5b848cf925a0d1857899011d8c5b497`
   (tag `v1.3.2`, on `main` of open-mmlab/mmpose).
2. **Size `l-256`** (the scope of [ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md)). From
   the metafile `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml`, model
   `rtmw-l_8xb1024-270e_cocktail14-256x192`:
   - config: `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py`;
   - checkpoint: `https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth`,
     SHA-256 `ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792`.
3. **Reference output.** `mmpose.apis.inference_topdown`
   ([mmpose/apis/inference.py#L134](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134)),
   on the CPU in the export environment ([ADR-Z73T](Z73T-export-environment.md)).
4. **Export route.** Build the model with `mmpose.apis.init_model`
   ([mmpose/apis/inference.py#L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L68))
   with no checkpoint, load the checkpoint with a strict load, and export `head(extract_feat(x))`
   with `torch.onnx.export`. The graph has the two SimCC outputs. It needs no decode wrapper.

## Reason

- The metafile of the library gives the (config, checkpoint) pair
  (`exporter-guide/features/environment.md` of skellyspecs, "Source of a family").
- `inference_topdown` runs the upstream test pipeline and the model, so its output is the output of
  the upstream library alone.

## Evidence

- The strict load passed, and the export error is far within the trial gate
  ([ADR-A6P2](A6P2-docker-trial-export-error.md)).
- `git rev-list` of the tag through the GitHub API gives the commit above. The GitHub compare of
  that commit with `main` gives `ahead`, so the commit is on `main` (2026-12-02).
- The checkpoint name holds a date, not a hash prefix. The SHA-256 is of the file downloaded on
  2026-12-02.
