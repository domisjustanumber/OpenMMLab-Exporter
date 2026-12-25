# W1Z7 — Scope with the `rtmw-wholebody133` sizes `m`, `l-256` and `l-384`, the export environment, and the source of `rtmw-wholebody133`

**Status:** superseded by [00EC](00EC-scope-of-the-more-models-pass.md), 2026-12-25 (branch dom/more-models). Was: accepted, 2026-12-08 (user).

This entry supersedes [ADR-M007](M007-second-pass-scope-and-rtmw-m-source.md) in full. Items 2
and 5 change. Items 9, 10 and 13 are new. The other items are the kept rules of M007.

## Decision

1. **Rebuild.** This repo was built again by the exporter guide
   `../freemocap/skellyspecs/exporter-guide/README.md`, now on `main`. The package of skellytracker
   is the checkout.
2. **Families and sizes (changed).** Each size in `fp32` and `fp16`: `yolox-person` `m`;
   `rtmw-wholebody133` `m`, `l-256` and `l-384`, the three RTMW choices of the old freemocap
   (`rtmw-l-m_256x192`, `rtmw-x-l_256x192` the old default, `rtmw-x-l_384x288` the old "High
   Res"). The other sizes of the skellytracker package (`yolox-person` `n`, `t`, `s`, `l`, `x`;
   `rtmw-wholebody133` `x-256`, `x-384`) are not in the bundles.
3. **Upstream library.** `mmdet` and `mmpose`. The source of each family (version, commit, config
   and checkpoint) is an entry of phase 2.
4. **Export environment.** An isolated Docker container with the old OpenMMLab stack, not on
   Python 3.13.18. The host exporter environment stays on Python 3.13.18.
5. **Old Docker files (changed).** An agent can read these files on the branch `main-pre-v2` (the
   old `main`), read-only: `mmdeploy-convert/Dockerfile.exporter`,
   `mmdeploy-convert/download_files.py` and `exporter/docker_runner.py`. No other file of an old
   branch is read or copied.
6. **GPU placement check.** The fp16 GPU placement check uses the EP keys `cuda` and `trt-rtx`.
7. **Library of `rtmw-wholebody133`.** `mmpose==1.3.2`, upstream commit
   `5408bc76f5b848cf925a0d1857899011d8c5b497` (tag `v1.3.2`).
8. **Size `m`.** From the metafile
   `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml`
   ([L2-L24](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml#L2-L24)):
   config `rtmw-m_8xb1024-270e_cocktail14-256x192.py`, checkpoint
   `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256
   `6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf`.
9. **Size `l-256` (new).** From the same metafile: config
   `rtmw-l_8xb1024-270e_cocktail14-256x192.py`, checkpoint
   `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256
   `ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792`.
10. **Size `l-384` (new).** From the same metafile
    ([L67-L87](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.yml#L67-L87)):
    config `rtmw-l_8xb320-270e_cocktail14-384x288.py`, checkpoint
    `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth`, SHA-256
    `afa589fa16bf8b9bab0807c806538a43bead39ed0151b79f41adcf551e3bcfb0`.

    The configs are in `configs/wholebody_2d_keypoint/rtmpose/cocktail14/`. The checkpoints are in
    `https://download.openmmlab.com/mmpose/v1/projects/rtmw/`.
11. **Reference output.** `mmpose.apis.inference_topdown`
    ([mmpose/apis/inference.py#L134](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L134)),
    on the CPU in the export environment ([ADR-Z73T](Z73T-export-environment.md)).
12. **Export route.** `mmpose.apis.init_model`
    ([mmpose/apis/inference.py#L68](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/mmpose/apis/inference.py#L68))
    with no checkpoint, a strict load of the checkpoint, and `torch.onnx.export` of
    `head(extract_feat(x))`. The graph has the two SimCC outputs and no decode wrapper.
13. **Review, score maps and parity of the new sizes (new).** Each size uses the graph decisions
    of the first `l-256` review (none) and the final-file steps of
    [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The user sees a comparison of the graph of
    each new size with the graph of `m`, and rules only on a difference. Each new size gets its own
    fit by the procedure of [ADR-SW09](SW09-rtmw-score-map-fit.md) with the current skellytracker
    checkout. The parity run covers each size and each precision.

## Reason

- Item 2: on 2026-12-08 skellytracker asked for the two old freemocap defaults. Its default
  pipeline moves to `l-256`, and a new "High Res" pipeline uses `l-384`. The old skellytracker
  model list gives both as `rtmw-dw-x-l` (x teacher, l student), and the third old choice as
  `rtmw-dw-l-m`, the checkpoint of `m`. The user chose to keep `m` and to add both.
- Item 5: `v2` landed on `main` on 2026-12-08.
- Items 8 to 10: the metafile gives the (config, checkpoint) pair
  (`exporter-guide/features/environment.md` of skellyspecs, "Source of a family").
- Item 13: the sizes have the same architecture with another width, depth or input size. The first
  `l-256` review had no finding. A score map depends on the weights and the input size.
- The other items: the reasons of M007.

## Consequences

- The bundle `model-rtmw-wholebody133@openmmlab-exporter` v9 has three sizes. The yolox bundle v6
  does not change.
- The user approved the pack of v9 if each parity gate passes, both describes pass, the batch
  converts and the user ruled on each graph difference. Otherwise the agent stops and asks.

## Evidence

- The SHA-256 of item 10 is of the file downloaded on 2026-12-08. Item 9 equals
  [ADR-JS1A](JS1A-source-of-rtmw-wholebody133.md).
- The old freemocap choices: section `sizes` of
  `skellytracker/core/detectors/keypoint_detectors/rtmw/wholebody/rtmw-wholebody.yaml` of the
  skellytracker checkout, read by the freemocap session on 2026-12-08.

## Alternatives rejected

- **`l-256` and `l-384` only:** the current default pipeline loses its size.
- **The SW09 map of `l-256` again:** it came from an older skellytracker and from deleted files.
