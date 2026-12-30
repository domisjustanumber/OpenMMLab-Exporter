"""Build a top-down SimCC model of mmpose in the export container (Python 3.8). RTMW and RTMPose use it."""

from mmengine.runner import load_checkpoint

from plugin.openmmlab_plugin.networks import PoseNet

MMPOSE = "/root/workspace/mmpose"


def build(values):
    """Return the network of one ``SIZES`` record and its input (height, width)."""
    from mmpose.apis import init_model

    model = init_model(MMPOSE + "/" + values["config"], None, device="cpu")
    # strict=True raises on a missing or an unexpected key.
    load_checkpoint(model, "/weights/" + values["checkpoint"], map_location="cpu", strict=True)
    width, height = model.cfg.codec.input_size
    return PoseNet(model).eval(), (height, width)
