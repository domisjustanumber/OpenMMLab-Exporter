"""Raw fp32 export of one family, size and batch, in the export container (Python 3.8).

    python3 -m openmmlab_exporter.export.raw <family> <size> <batch> <output path>
"""

import importlib
import sys

from openmmlab_exporter.families import adapter, package_name
from plugin.openmmlab_plugin.networks import write_onnx


def export(family, size, batch, path):
    net, (height, width) = importlib.import_module(package_name(family) + ".model").build(size)
    write_onnx(net, height, width, batch, path, adapter(family).OUTPUTS)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
