"""Score-map fit of the sizes of one top-down family with the decided script of ADR-SW09.

    PYTHONPATH=. uv run python decisions/scripts/topdown_score_map_fit.py <family> <export root> <image folder> <annotation file> <ep> [<size> ...]

It runs ``rtmw_score_map_fit.main`` with the point groups of the family and the named sizes, or each
size of the family. ``rtmpose-coco17-body7`` uses ``person_keypoints_val2017.json`` of COCO 2017;
``rtmw-wholebody133`` uses ``coco_wholebody_val_v1.0.json``; ``rtmpose-halpe26`` uses
``halpe_val_v1.json`` (ADR-3BPD). The decided script does not change.
"""

import contextlib
import importlib
import io
import json
import sys

import numpy as np
import rtmw_score_map_fit as f

from openmmlab_exporter.families import package_name
from openmmlab_exporter.sidecar.writer import SOURCE


# The first 26 sigmas of the 136 points in halpecocotools/cocoeval.py of the Halpe authors, L245 (ADR-3BPD).
HALPE26_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89,
                           .8, .8, .8, .89, .89, .89, .89, .89, .89]) / 10
# neck (18) and hip (19) have no label in halpe_val_v1.json, so no group of the fit holds them.
HALPE26_GROUPS = {"body": (0, 18, "body_labelled"), "feet": (20, 26, "feet_labelled")}


def halpe26_records(annotations: dict) -> dict:
    """The first 26 of the 136 points of each person, and a flag for each part: true when a point of it has v > 0."""
    records = []
    for a in annotations["annotations"]:
        v = a["keypoints"][2:78:3]
        flags = {flag: any(x > 0 for x in v[lo:hi]) for lo, hi, flag in HALPE26_GROUPS.values()}
        records.append({**a, "keypoints": a["keypoints"][:78], **flags})
    return {"annotations": records}


def configure(family: str, sizes=()) -> None:
    """Set the decided script to one family."""
    if family == "rtmpose-coco17-body7":
        # mmpose configs/_base_/datasets/coco.py has the sigmas of the first 17 points of coco_wholebody.py.
        f.SIGMAS, f.GROUPS, f.PARTS = f.SIGMAS[:17], {"body": (0, 17, None)}, ("keypoints",)
    elif family == "rtmpose-halpe26":
        persons = f.persons
        f.SIGMAS, f.GROUPS, f.PARTS = HALPE26_SIGMAS, HALPE26_GROUPS, ("keypoints",)
        f.persons = lambda annotations: persons(halpe26_records(annotations))
    elif family != "rtmw-wholebody133":
        raise SystemExit(f"no labelled fit set for {family}")
    f.SIZES = tuple(sizes) or tuple(importlib.import_module(package_name(family)).SIZES)
    create = f.create_detector
    f.create_detector = lambda key, **options: create(f"{family}@{SOURCE['name']}=={SOURCE['version']}", **options)


def drop_single_group(result: dict) -> dict:
    """Step 8 of "Fit procedure": a group that holds each point of the fit set uses the size pair, so it gets no pair."""
    if len(f.GROUPS) == 1:
        for size in result["sizes"].values():
            for pair in size["score_map"].pop("groups", {}).values():
                assert pair == {k: size["score_map"][k] for k in ("a", "b")}  # the same points give the same fit
    return result


if __name__ == "__main__":
    configure(sys.argv[1], sys.argv[6:])
    with contextlib.redirect_stdout(io.StringIO()) as out:
        f.main(*sys.argv[2:6])
    print(json.dumps(drop_single_group(json.loads(out.getvalue())), indent=1))
