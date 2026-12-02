"""Build the RTMW model in the export container (Python 3.8, ADR-JS1A)."""

import torch
from mmengine.runner import load_checkpoint

from . import SIZES

MMPOSE = "/root/workspace/mmpose"


class _Net(torch.nn.Module):
    """The model forward from the input tensor to the two SimCC outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.head(self.model.extract_feat(x))


def build(size):
    """Return the network and its input (height, width)."""
    from mmpose.apis import init_model

    values = SIZES[size]
    model = init_model(MMPOSE + "/" + values["config"], None, device="cpu")
    # strict=True raises on a missing or an unexpected key.
    load_checkpoint(model, "/weights/" + values["checkpoint"], map_location="cpu", strict=True)
    width, height = model.cfg.codec.input_size
    return _Net(model).eval(), (height, width)
