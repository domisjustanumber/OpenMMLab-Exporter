"""Score-map fit of rtmw-wholebody133 m with the decided script of ADR-SW09 (the evidence entry of rtmw m).

    PYTHONPATH=. uv run python decisions/scripts/rtmw_score_map_fit_m.py <export root> <image folder> <annotation file> <ep>

It runs ``rtmw_score_map_fit.main`` with the size ``m`` (ADR-M007). The decided script does not change.
"""

import sys

import rtmw_score_map_fit as f

f.SIZES = ("m",)

if __name__ == "__main__":
    f.main(*sys.argv[1:5])
