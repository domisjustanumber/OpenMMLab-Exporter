# 00EC — Scope of the more-models pass: the RTMPose body families, and the other sizes of RTMW and YOLOX

**Status:** accepted, 2026-12-25 (user, through the coordinating skellytracker session).

This entry supersedes [ADR-W1Z7](W1Z7-rtmw-l-sizes-of-the-old-freemocap-defaults.md) in full. Items 1
to 6 are changed or new. Items 7 to 13 are the kept rules of W1Z7.

## Decision

1. **Families and sizes (changed).** Each size in `fp32` and `fp16`, in this order of work:

   | Family | Folder | New sizes | Sizes from before |
   |---|---|---|---|
   | `rtmpose-coco17-body7` (new) | `rtmpose/coco17` | `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x` | none |
   | `rtmpose-halpe26` (new) | `rtmpose/halpe26` | `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x` | none |
   | `rtmw-wholebody133` | `rtmw/wholebody133` | `x-256`, `x-384` | `m`, `l-256`, `l-384` |
   | `yolox-person` | `yolox` | `nano`, `tiny`, `s`, `l`, `x` | `m` |

2. **No rebuild (new).** The files of the sizes from before do not change. A new export of them must
   be byte-equal. Each family with a new size gets a new `source.version`.
3. **Sources (changed).** Each new size uses the config and the checkpoint of the mmpose metafile or of
   the RTMPose README, at mmpose `v1.3.2`. `SIZES` of each family adapter holds them. An entry
   records the SHA-256 of each checkpoint before the first export of the family.
4. **Size `x` of `rtmpose-coco17-body7` (new).** Upstream gives two answers for its training data. The
   config trains on COCO only
   ([L190-L197](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py#L190-L197)).
   The README marks the checkpoint as a model of the 7 public datasets
   ([L200-L218](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L200-L218)),
   and the file name says `body7`. The license block lists the 7 datasets.
5. **Input of `nano` and `tiny` (new).** The input is 416 x 416, from the test pipeline of the config
   ([L40](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py#L40)).
   The README gives 640 x 640
   ([L234-L235](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/projects/rtmpose/README.md#L234-L235)).
6. **Branch and end of the pass (new).** The work is on the branch `dom/more-models`. The user decides
   when it lands on `main`. This pass has no upload, no accuracy report and no benchmark. It ends
   for a family with the ONNX files, the sidecar, the parity proof and a clean `pack --dry-run`.
7. **Upstream library.** `mmdet` and `mmpose`. Both RTMPose families and `rtmw-wholebody133` use
   `mmpose==1.3.2`, upstream commit `5408bc76f5b848cf925a0d1857899011d8c5b497` (tag `v1.3.2`).
   [ADR-T1VK](T1VK-source-of-yolox-person.md) gives the libraries of `yolox-person`.
8. **Export environment.** An isolated Docker container with the old OpenMMLab stack, not on
   Python 3.13.18. The host exporter environment stays on Python 3.13.18.
9. **Old Docker files.** An agent can read these files on the branch `main-pre-v2`, read-only:
   `mmdeploy-convert/Dockerfile.exporter`, `mmdeploy-convert/download_files.py` and
   `exporter/docker_runner.py`. No other file of an old branch is read or copied.
10. **GPU placement check.** The fp16 GPU placement check uses the EP keys `cuda` and `trt-rtx`.
11. **Sizes of `rtmw-wholebody133` from before.** The configs are in
    `configs/wholebody_2d_keypoint/rtmpose/cocktail14/`. The checkpoints are in
    `https://download.openmmlab.com/mmpose/v1/projects/rtmw/`.
    - `m`: `rtmw-m_8xb1024-270e_cocktail14-256x192.py`,
      `rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256
      `6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf`.
    - `l-256`: `rtmw-l_8xb1024-270e_cocktail14-256x192.py`,
      `rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth`, SHA-256
      `ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792`.
    - `l-384`: `rtmw-l_8xb320-270e_cocktail14-384x288.py`,
      `rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth`, SHA-256
      `afa589fa16bf8b9bab0807c806538a43bead39ed0151b79f41adcf551e3bcfb0`.
12. **Reference output and export route of a top-down family.** `mmpose.apis.inference_topdown` on the
    CPU in the export environment ([ADR-Z73T](Z73T-export-environment.md)) gives the reference
    output. The export uses `mmpose.apis.init_model` with no checkpoint, a strict load of the
    checkpoint, and `torch.onnx.export` of `head(extract_feat(x))`. The graph has the two SimCC
    outputs and no decode wrapper.
13. **Graph review, score maps and parity.** Each new size uses the final-file steps of
    [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md). The user sees a comparison of the graph of each
    new size with the graph of an earlier size of the same architecture, and rules only on a
    difference. Each new top-down size gets its own fit by the procedure of
    [ADR-SW09](SW09-rtmw-score-map-fit.md). The parity run covers each size and each precision.

## Reason

- Item 1: the user asked for the other sizes of RTMW and YOLOX, and for the RTMPose body models with
  17 and with 26 points in all sizes (2026-12-25).
- Item 4: the README and the file name agree, and the config is the only other source. The list of the
  7 datasets contains COCO, so it is correct for each reading.
- Item 5: the config makes the reference output of the upstream library.
- The other items: the reasons of W1Z7.

## Consequences

- `rtmpose-halpe26` needs a labelled Halpe26 validation set for its score maps. The configs use
  `halpe_val_v1.json` only for the test. The exporter does not have this file.
