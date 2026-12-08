"""Score-map fit of rtmw-wholebody133 l-256 and l-384 with the decided script of ADR-SW09 (ADR-W1Z7 item 13).

    PYTHONPATH=. uv run python decisions/scripts/rtmw_score_map_fit_l.py <export root> <image folder> <annotation file> <ep>

It runs ``rtmw_score_map_fit.main`` with the sizes ``l-256`` and ``l-384``. The decided script does not change.
"""

import sys

import rtmw_score_map_fit as f

f.SIZES = ("l-256", "l-384")

from openmmlab_exporter.sidecar.writer import SOURCE

# skellytracker c52d91c8 takes a sidecar of the user root (channel `user`) only with a pin.
_create = f.create_detector
f.create_detector = lambda key, **options: _create(f"{key}=={SOURCE['version']}", **options)

if __name__ == "__main__":
    f.main(*sys.argv[1:5])
