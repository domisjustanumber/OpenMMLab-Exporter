"""The networks that go into an ONNX file, and the export call. The plugin and the published exports both use them.

The export container of the published models also imports this module, so it must stay valid Python 3.8.
"""

import torch

# The newest opset of torch 2.0.0 and onnx 1.13.1. ONNX Runtime 1.30.0 reads it.
OPSET = 18
POSE_OUTPUTS = ["simcc_x", "simcc_y"]
DETECTOR_OUTPUTS = ["boxes", "scores"]


class PoseNet(torch.nn.Module):
    """A top-down SimCC model of mmpose, from the input tensor to the two SimCC outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.head(self.model.extract_feat(x))


class DetectorNet(torch.nn.Module):
    """The box decode of ``YOLOXHead.predict_by_feat`` before the NMS, and the score of the class ``subject`` (an index)."""

    def __init__(self, model, height, width, subject):
        super().__init__()
        self.model, self.subject = model, subject
        generator = model.bbox_head.prior_generator
        sizes = [(height // stride_h, width // stride_w) for stride_w, stride_h in generator.strides]
        # ADR-NE8G: the prior grid is a constant of the static input size, not graph nodes.
        self.register_buffer("priors", torch.cat(
            generator.grid_priors(sizes, dtype=torch.float32, device="cpu", with_stride=True)))

    def forward(self, x):
        head = self.model.bbox_head
        cls_scores, bbox_preds, objectnesses = head(self.model.extract_feat(x))
        n = x.shape[0]
        cls = torch.cat([c.permute(0, 2, 3, 1).reshape(n, -1, head.cls_out_channels) for c in cls_scores], 1)
        reg = torch.cat([r.permute(0, 2, 3, 1).reshape(n, -1, 4) for r in bbox_preds], 1)
        obj = torch.cat([o.permute(0, 2, 3, 1).reshape(n, -1) for o in objectnesses], 1)
        cls = cls.sigmoid()
        # ADR-CD9M: the upstream score of the best class, kept only where the subject is the best class.
        score = cls[..., self.subject] * obj.sigmoid()
        best = cls.argmax(-1) == self.subject
        # A scalar zero: a batch-shaped zero tensor becomes a constant that static-batch-v1 cannot resize.
        return head._bbox_decode(self.priors, reg), torch.where(best, score, score.new_zeros(()))


def write_onnx(net, height, width, batch, path, outputs):
    torch.onnx.export(
        net, torch.zeros(batch, 3, height, width), str(path), opset_version=OPSET, input_names=["input"],
        output_names=outputs, do_constant_folding=True,
    )
