"""One adapter package for each family.

Each adapter package holds plain values in its ``__init__.py`` (each name of ``ADAPTER_VALUES``), the
upstream model code in ``model.py`` and the family fields of the sidecar in ``sidecar.py`` (each name of
``SIDECAR_VALUES``). Only the export container imports ``model.py``. The code that the container runs
must stay valid Python 3.8 (ADR-00EC).
"""

import importlib

FAMILIES = ("rtmw-wholebody133", "yolox-person", "rtmpose-coco17-body7", "rtmpose-halpe26")
ADAPTER_VALUES = ("MODEL_ID", "FOLDER", "GRAPH_CHANGES", "FP16_NODE_BLOCK_LIST", "FP16_SIZE_BLOCK_LIST", "OUTPUTS",
                  "LIBRARY", "CONFIG_LIBRARY", "WEIGHTS_URL", "SIZES")
SIDECAR_VALUES = ("DISPLAY_NAME", "ROLE", "INPUT", "OUTPUT_SEMANTICS", "SECTIONS", "LICENSE", "BLOCKS", "SCORE_MAPS")
MMPOSE = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}


def package_name(family: str) -> str:
    """The import name of the adapter package of a family."""
    return "openmmlab_exporter.families." + family.replace("-", "_")


def adapter(family: str):
    """The plain values of a family."""
    return importlib.import_module(package_name(family))


def sidecar_values(family: str):
    """The family fields of the sidecar of a family."""
    return importlib.import_module(package_name(family) + ".sidecar")


def sidecar_path(root, values):
    """The sidecar file of an adapter under the export root ``root``."""
    return root / values.FOLDER / (values.MODEL_ID + ".yaml")
