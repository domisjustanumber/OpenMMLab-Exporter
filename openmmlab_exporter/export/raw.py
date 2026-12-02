"""Raw fp32 export of one family, size and batch, in the export container (Python 3.8).

    python3 -m openmmlab_exporter.export.raw <family> <size> <batch> <output path>
"""

import importlib
import sys

import torch

from openmmlab_exporter.families import package_name

# The newest opset of torch 2.0.0 and onnx 1.13.1. ONNX Runtime 1.30.0 reads it.
OPSET = 18


def export(family, size, batch, path):
    adapter = importlib.import_module(package_name(family))
    net, (height, width) = importlib.import_module(package_name(family) + ".model").build(size)
    x = torch.zeros(batch, 3, height, width)
    torch.onnx.export(
        net, x, path, opset_version=OPSET, input_names=["input"], output_names=adapter.OUTPUTS,
        do_constant_folding=True,
    )


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
