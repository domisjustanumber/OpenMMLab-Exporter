"""One adapter package for each family.

Each adapter package holds plain values in its ``__init__.py`` (``MODEL_ID``, ``FOLDER``,
``GRAPH_CHANGES``, ``OUTPUTS`` and ``SIZES``) and the upstream model code in ``model.py``. Only the
export container imports ``model.py``. The code that the container runs must stay valid Python 3.8 (ADR-00EC).
"""

FAMILIES = ("rtmw-wholebody133", "yolox-person", "rtmpose-coco17-body7", "rtmpose-halpe26")


def package_name(family: str) -> str:
    """The import name of the adapter package of a family."""
    return "openmmlab_exporter.families." + family.replace("-", "_")
