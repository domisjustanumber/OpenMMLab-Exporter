"""Build the YOLOX model in the export container (Python 3.8, ADR-T1VK)."""

import torch
from mmengine.runner import load_checkpoint

from . import SIZES

MMPOSE = "/root/workspace/mmpose"


class _Net(torch.nn.Module):
    """The box decode and the scores of ``YOLOXHead.predict_by_feat``, before the NMS."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        head = self.model.bbox_head
        cls_scores, bbox_preds, objectnesses = head(self.model.extract_feat(x))
        n = x.shape[0]
        priors = torch.cat(head.prior_generator.grid_priors(
            [c.shape[2:] for c in cls_scores], dtype=x.dtype, device=x.device, with_stride=True))
        cls = torch.cat([c.permute(0, 2, 3, 1).reshape(n, -1, head.cls_out_channels) for c in cls_scores], 1)
        reg = torch.cat([r.permute(0, 2, 3, 1).reshape(n, -1, 4) for r in bbox_preds], 1)
        obj = torch.cat([o.permute(0, 2, 3, 1).reshape(n, -1) for o in objectnesses], 1)
        return head._bbox_decode(priors, reg), cls.sigmoid() * obj.sigmoid().unsqueeze(-1)


def build(size):
    """Return the network and its input (height, width)."""
    from mmdet.apis import init_detector

    values = SIZES[size]
    model = init_detector(MMPOSE + "/" + values["config"], None, device="cpu")
    # strict=True raises on a missing or an unexpected key.
    load_checkpoint(model, "/weights/" + values["checkpoint"], map_location="cpu", strict=True)
    model.eval()
    width, height = model.cfg.img_scale
    return _Net(model).eval(), (height, width)
