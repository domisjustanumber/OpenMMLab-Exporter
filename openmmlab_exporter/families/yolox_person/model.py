"""Build the YOLOX model in the export container (Python 3.8, ADR-T1VK, ADR-NE8G, ADR-CD9M)."""

from mmengine.runner import load_checkpoint

from plugin.openmmlab_plugin.networks import DetectorNet

from . import SIZES

MMPOSE = "/root/workspace/mmpose"
PERSON = 0  # the COCO class index of `person` in the 80-class head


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
    return DetectorNet(model, height, width, PERSON).eval(), (height, width)
