"""Score-map fit of the sizes of one top-down family with the decided script of ADR-SW09.

    PYTHONPATH=. uv run python decisions/scripts/topdown_score_map_fit.py <family> <export root> <image folder> <annotation file> <ep> [<size> ...]

It runs ``rtmw_score_map_fit.main`` with the point groups of the family and the named sizes, or each
size of the family. ``rtmpose-coco17-body7`` uses ``person_keypoints_val2017.json`` of COCO 2017;
``rtmw-wholebody133`` uses ``coco_wholebody_val_v1.0.json``. The decided script does not change.
"""

import importlib
import sys

import rtmw_score_map_fit as f

from openmmlab_exporter.families import package_name
from openmmlab_exporter.sidecar.writer import SOURCE


def configure(family: str, sizes=()) -> None:
    """Set the decided script to one family."""
    if family == "rtmpose-coco17-body7":
        # mmpose configs/_base_/datasets/coco.py has the sigmas of the first 17 points of coco_wholebody.py.
        f.SIGMAS, f.GROUPS, f.PARTS = f.SIGMAS[:17], {"body": (0, 17, None)}, ("keypoints",)
    elif family != "rtmw-wholebody133":
        raise SystemExit(f"no labelled fit set for {family}")
    f.SIZES = tuple(sizes) or tuple(importlib.import_module(package_name(family)).SIZES)
    create = f.create_detector
    f.create_detector = lambda key, **options: create(f"{family}@{SOURCE['name']}=={SOURCE['version']}", **options)


if __name__ == "__main__":
    configure(sys.argv[1], sys.argv[6:])
    f.main(*sys.argv[2:6])
