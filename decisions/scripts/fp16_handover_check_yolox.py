"""fp16_handover_check.py for yolox-person, on each of the 17 parity images of parity_yolox_sizes.py.

    PYTHONPATH=. uv run python decisions/scripts/fp16_handover_check_yolox.py overflow|compare yolox-person <the other arguments>

The decided script reads 16 images: only parity_yolox_sizes.py adds the image for the 416 sizes.
"""

import sys
from pathlib import Path

import parity_yolox_sizes  # noqa: F401 - the import adds the 17th image to parity_reference.MADE
from fp16_handover_check import main

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), *sys.argv[5:])
