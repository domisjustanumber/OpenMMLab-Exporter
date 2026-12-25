"""Build the RTMPose COCO-17 model in the export container (Python 3.8)."""

from .. import topdown_simcc
from . import SIZES


def build(size):
    """Return the network and its input (height, width)."""
    return topdown_simcc.build(SIZES[size])
