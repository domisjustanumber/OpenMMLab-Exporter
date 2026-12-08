"""Parity of rtmw-wholebody133 m with the decided scripts of ADR-0XHV (the evidence entry of rtmw m).

    PYTHONPATH=. uv run python decisions/scripts/parity_reference_m.py <export root> <coco folder> <work> <handover>

It runs ``parity_reference.main`` with the rtmw size ``m`` (ADR-M007). The decided scripts do not change.
"""

import sys
from pathlib import Path

import parity_reference as p

p.SIZES[p.RTMW] = "m"
p.SCRIPTS.insert(0, "decisions/scripts/parity_reference_m.py")  # parity.yaml names this script

if __name__ == "__main__":
    p.main(*(Path(a) for a in sys.argv[1:5]))
