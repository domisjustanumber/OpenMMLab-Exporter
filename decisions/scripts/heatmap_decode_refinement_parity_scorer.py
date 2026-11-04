"""Container worker: COCO keypoint AP (OKS) of the heatmap-decode-refinement parity results.

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/heatmap_decode_refinement_parity.py`` (subcommand ``ap``)
starts this worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` with
``docker run --rm --pull never --network none`` and no GPU. The host has no pycocotools
(``AGENTS.md``, section 4), so the AP scorer runs in the container. Keep this file compatible with
Python 3.8: no ``X | Y`` types and no import of a host package.

Mounts: the repository read-only at ``/repo``, the COCO annotation folder read-only at ``/ann`` and the
results folder at ``/job``.

The job file lists the result files (COCO keypoint results of the 17 COCO body points, one result for
each ground-truth person box) and the image ids of the set. For each result file, the worker runs
``pycocotools.cocoeval.COCOeval`` with ``iouType='keypoints'`` (the 17 COCO sigmas, maxDets 20, the
default area ranges) on the image ids of the set. It writes the ten statistics of each file to the
output file of the job.

usage (in the container)::

    python3 -I -u -B heatmap_decode_refinement_parity_scorer.py --job /job/<job>.json --out /job/<out>.json
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback

STAT_NAMES = ("AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75", "AR_medium", "AR_large")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        from importlib.metadata import version
    except ImportError:  # pragma: no cover - Python < 3.8
        return "unknown"
    try:
        return version(name)
    except Exception:
        return "not installed"


def score_file(coco_gt, path, image_ids):
    from pycocotools.cocoeval import COCOeval

    with open(path, encoding="utf-8") as handle:
        results = json.load(handle)
    records = []
    for item in results:
        records.append({"image_id": int(item["image_id"]), "category_id": int(item["category_id"]),
                        "keypoints": [float(value) for value in item["keypoints"]], "score": float(item["score"])})
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        coco_dt = coco_gt.loadRes(records)
        evaluator = COCOeval(coco_gt, coco_dt, "keypoints")
        evaluator.params.imgIds = sorted(int(value) for value in image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = [float(value) for value in evaluator.stats]
    return {"results": len(records), "images": len(evaluator.params.imgIds),
            "stats": dict(zip(STAT_NAMES, stats)), "summary_text": log.getvalue().splitlines()[-10:]}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    started = time.time()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    from pycocotools.coco import COCO

    annotation = job["annotation"]
    expected = job.get("annotation_sha256")
    actual = sha256_file(annotation)
    if expected and actual != expected:
        raise SystemExit("annotation SHA-256 {} is not the expected {}".format(actual, expected))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(annotation)
    record = {
        "format": "heatmap-decode-refinement-ap-1",
        "worker": "notes/decisions/scripts/heatmap_decode_refinement_parity_scorer.py",
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "environment": {"python": platform.python_version(), "pycocotools": package_version("pycocotools"),
                        "numpy": package_version("numpy")},
        "annotation": {"path": annotation, "sha256": actual},
        "iou_type": "keypoints",
        "params": "pycocotools COCOeval defaults for keypoints: the 17 COCO sigmas, maxDets [20], area ranges all, "
                  "medium, large; imgIds = the images of the set",
        "files": {},
    }
    image_ids = job["image_ids"]
    for name, path in sorted(job["files"].items()):
        result = score_file(coco_gt, path, image_ids)
        result["sha256"] = sha256_file(path)
        result["path"] = path
        record["files"][name] = result
        print("[scorer] {}: AP {:.6f} AR {:.6f} ({} results)".format(
            name, result["stats"]["AP"], result["stats"]["AR"], result["results"]), flush=True)
    record["seconds"] = round(time.time() - started, 1)
    temporary = args.out + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, args.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
