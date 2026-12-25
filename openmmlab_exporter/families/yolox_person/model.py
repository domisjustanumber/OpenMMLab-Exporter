"""Build the YOLOX model in the export container (Python 3.8, ADR-T1VK, ADR-NE8G, ADR-CD9M)."""

import torch
from mmengine.runner import load_checkpoint

from . import SIZES

MMPOSE = "/root/workspace/mmpose"
PERSON = 0  # the COCO class index of `person` in the 80-class head


class _Net(torch.nn.Module):
    """The box decode and the person score of ``YOLOXHead.predict_by_feat``, before the NMS."""

    def __init__(self, model, priors):
        super().__init__()
        self.model = model
        # ADR-NE8G: the prior grid is a constant of the static input size, not graph nodes.
        self.register_buffer("priors", priors)

    def forward(self, x):
        head = self.model.bbox_head
        cls_scores, bbox_preds, objectnesses = head(self.model.extract_feat(x))
        n = x.shape[0]
        cls = torch.cat([c.permute(0, 2, 3, 1).reshape(n, -1, head.cls_out_channels) for c in cls_scores], 1)
        reg = torch.cat([r.permute(0, 2, 3, 1).reshape(n, -1, 4) for r in bbox_preds], 1)
        obj = torch.cat([o.permute(0, 2, 3, 1).reshape(n, -1) for o in objectnesses], 1)
        cls = cls.sigmoid()
        # ADR-CD9M: the upstream score of the best class, kept only where `person` is the best class.
        person = cls[..., PERSON] * obj.sigmoid()
        best = cls.argmax(-1) == PERSON
        # A scalar zero: a batch-shaped zero tensor becomes a constant that static-batch-v1 cannot resize.
        return head._bbox_decode(self.priors, reg), torch.where(best, person, person.new_zeros(()))


def build(size):
    """Return the network and its input (height, width)."""
    from mmdet.apis import init_detector

    values = SIZES[size]
    model = init_detector(MMPOSE + "/" + values["config"], None, device="cpu")
    # strict=True raises on a missing or an unexpected key.
    load_checkpoint(model, "/weights/" + values["checkpoint"], map_location="cpu", strict=True)
    model.eval()
    # Not cfg.img_scale: it is the training scale, and the test pipeline of nano and tiny has 416.
    width, height = next(step.scale for step in model.cfg.test_pipeline if step.type == "Resize")
    generator = model.bbox_head.prior_generator
    sizes = [(height // stride_h, width // stride_w) for stride_w, stride_h in generator.strides]
    priors = torch.cat(generator.grid_priors(sizes, dtype=torch.float32, device="cpu", with_stride=True))
    return _Net(model, priors).eval(), (height, width)
