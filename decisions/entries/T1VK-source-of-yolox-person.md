# T1VK — Source of `yolox-person`

**Status:** accepted, 2026-12-02 (user).

## Decision

1. **Libraries.** The model code is `mmdet==3.3.0`, upstream commit
   `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` (tag `v3.3.0`, on `main` of
   open-mmlab/mmdetection). The config and the checkpoint come from `mmpose==1.3.2`, upstream commit
   `5408bc76f5b848cf925a0d1857899011d8c5b497` (tag `v1.3.2`, on `main` of open-mmlab/mmpose).
2. **Size `m`** (the scope of [ADR-DBC7](DBC7-rebuild-scope-and-export-environment.md)):
   - config: `projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py` of mmpose;
   - checkpoint: `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_m_8xb8-300e_humanart-c2c7a14a.pth`,
     SHA-256 `c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4`. The hash prefix
     in the name matches.
3. **Reference output.** `mmdet.apis.inference_detector`
   ([mmdet/apis/inference.py#L122](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/apis/inference.py#L122)),
   on the CPU in the export environment ([ADR-Z73T](Z73T-export-environment.md)).
4. **Export route.** Build the model with `mmdet.apis.init_detector`
   ([mmdet/apis/inference.py#L26](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/apis/inference.py#L26))
   with no checkpoint, and load the checkpoint with a strict load. A wrapper module in the adapter
   returns the box decode and the scores of `YOLOXHead.predict_by_feat`
   ([yolox_head.py#L231](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L231),
   `_bbox_decode` at
   [#L326](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L326))
   before the NMS. skellytracker runs the NMS on the host (skellytracker ADR-8F6E). Export with
   `torch.onnx.export`.

## Reason

- The metafiles of mmpose give the HumanArt YOLOX person detectors. The Megvii YOLOX repository
  has other checkpoints. The guide says to use a checkpoint of the metafile unless the user decides
  otherwise.
- `inference_detector` runs the upstream test pipeline, the model and the NMS, so its output is the
  output of the upstream library alone.

## Evidence

- The strict load passed, and the export error of the wrapper is far within the trial gates
  ([ADR-A6P2](A6P2-docker-trial-export-error.md)). The trial graph has no NMS node.
- The GitHub compare of each commit with `main` gives `ahead`, so each commit is on `main`
  (2026-12-02).
