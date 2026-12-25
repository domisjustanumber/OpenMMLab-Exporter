"""Parity of each size of one family, with ``parity_format`` 2 (skellyspecs ADR-5F2Q).

    PYTHONPATH=. uv run python decisions/scripts/parity_format_2.py <family> <export root> <coco folder> <work> <handover>

It runs ``parity_yolox_sizes.py`` or ``parity_topdown.py`` and changes only the format number. For
these families the format 2 changes nothing else.
"""

import importlib
import sys
from pathlib import Path

import parity_reference as p
import yaml


def format_2(dump):
    return lambda manifest, **options: dump({**manifest, "parity_format": 2}, **options)


if __name__ == "__main__":
    family, paths = sys.argv[1], [Path(a) for a in sys.argv[2:6]]
    yolox = family == p.YOLOX
    script = importlib.import_module("parity_yolox_sizes" if yolox else "parity_topdown")
    p.SCRIPTS.insert(0, "decisions/scripts/parity_format_2.py")  # parity.yaml names this script
    yaml.safe_dump = format_2(yaml.safe_dump)
    sys.exit(not script.main(*([] if yolox else [family]), *paths))
