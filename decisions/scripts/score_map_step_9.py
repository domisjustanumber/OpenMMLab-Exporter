"""Step 9 of score-map-fit-v1 for the published score maps, on each named EP.

    PYTHONPATH=. uv run python decisions/scripts/score_map_step_9.py <family> <export root> <image folder> <annotation file> <eps> [<size> ...]

It uses the data, the runs and the labels of the decided script ``rtmw_score_map_fit.py``, but it
makes no fit: the pairs are the pairs of the published sidecar. ``<eps>`` is a comma list of EP keys.
The fp32 and the fp16 file run on the same EP. The package raises an error when the EP is not the
one that runs. The script prints one JSON line for each size and EP. It exits with 1 when a file fails.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import rtmw_score_map_fit as f
from skellytracker.core.model_spec.loader import load_sidecar
from topdown_score_map_fit import configure

from openmmlab_exporter.families import package_name


def published_pairs(score_map) -> dict:
    """The pairs in the form of ``rtmw_score_map_fit.mapped``."""
    return {"size": (score_map.a, score_map.b), **{k: (v.a, v.b) for k, v in score_map.groups.items()}}


def step_9(full: tuple, half: tuple, pairs: dict) -> dict:
    """``full`` and ``half`` hold (raw scores, fit-set mask, target, fit split) of the fp32 and the fp16 file."""
    p32, p16 = f.mapped(full[0], pairs), f.mapped(half[0], pairs)
    ece = [f.ece(p[s & ~split], y[s & ~split]) for p, (_, s, y, split) in ((p32, full), (p16, half))]
    both = full[1] & half[1]
    p99 = float(np.percentile(np.abs(p16[both] - p32[both]), 99))
    return {"points": int(both.sum()), "ece_fp32": round(ece[0], 4), "ece_fp16": round(ece[1], 4), "p99": round(p99, 4),
            "passes": bool(abs(ece[1] - ece[0]) <= 0.005 and p99 <= 0.02)}


def main(family: str, root: str, folder: str, annotation_file: str, eps: str, *sizes: str) -> bool:
    configure(family, sizes)
    adapter = importlib.import_module(package_name(family))
    sidecar = load_sidecar(Path(root) / adapter.FOLDER / f"{family}.yaml", Path(root), Path(root))
    by_image = f.persons(json.loads(Path(annotation_file).read_text(encoding="utf-8")))
    passed = True
    for size in f.SIZES:
        pairs = published_pairs(sidecar.sizes[size].score_map)
        for ep in eps.split(","):
            runs = []
            for precision in ("fp32", "fp16"):
                detector = f.create_detector(family, execution_provider=ep, size=size, precision=precision, user_root=root)
                raw, points = f.run(detector, Path(folder), by_image)
                detector.close()
                runs.append((raw, *f.labels(by_image, raw, points)))
            found = step_9(*runs, pairs)
            passed &= found["passes"]
            print(json.dumps({"family": family, "size": size, "ep": ep, "persons": len(runs[0][0]), **found}), flush=True)
    return passed


if __name__ == "__main__":
    sys.exit(not main(*sys.argv[1:]))
