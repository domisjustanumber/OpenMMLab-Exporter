"""Container worker: COCO body OKS AP of keypoint result files (normalize-arithmetic part 5, gate 5).

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/normalize_arithmetic_parity.py`` (subcommand ``ap``) starts this
worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` with no network and no GPU.
The host has no pycocotools (``AGENTS.md``), and the skellybench scorer gives box AP only. Keep this
file compatible with Python 3.8.

Mounts: the COCO annotation folder read-only at ``/ann`` and the run folder at ``/job``.

The worker reads ``/job/ap_job.json``: the annotation file, its SHA-256, the image IDs to evaluate and
the result files (COCO keypoint results of the 17 body points, made by
``pose_parity_common.coco_results``). For each result file it runs ``pycocotools`` ``COCOeval`` with
``iouType='keypoints'`` and the default parameters (the 17 COCO sigmas, ``maxDets`` 20), with
``params.imgIds`` set to the job image IDs. It writes ``/job/ap.json`` with the ten statistics of each
file.

usage (in the container)::

    python3 -I -u -B normalize_arithmetic_ap_worker.py --job /job/ap_job.json --out /job/ap.json
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import sys
import traceback

STAT_NAMES = ("AP", "AP50", "AP75", "AP_M", "AP_L", "AR", "AR50", "AR75", "AR_M", "AR_L")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    annotation = job["annotation"]
    annotation_sha = sha256_file(annotation)
    if job.get("annotation_sha256") and annotation_sha != job["annotation_sha256"]:
        raise SystemExit("annotation SHA-256 {} is not the job value".format(annotation_sha))

    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(annotation)
    image_ids = sorted(int(value) for value in job["image_ids"])
    results = {}
    for item in job["results"]:
        path = item["file"]
        sha = sha256_file(path)
        if item.get("sha256") and sha != item["sha256"]:
            raise SystemExit("{}: SHA-256 {} is not the job value".format(item["label"], sha))
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            coco_dt = coco_gt.loadRes(records)
            evaluator = COCOeval(coco_gt, coco_dt, "keypoints")
            evaluator.params.imgIds = image_ids
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        stats = [float(value) for value in evaluator.stats]
        results[item["label"]] = {
            "file": os.path.basename(path), "sha256": sha, "records": len(records),
            "stats": dict(zip(STAT_NAMES, stats)), "summary_text": buffer.getvalue().strip().splitlines()[-10:],
            "params": {"iouType": "keypoints", "maxDets": list(evaluator.params.maxDets),
                       "kpt_oks_sigmas": [float(value) for value in evaluator.params.kpt_oks_sigmas],
                       "images": len(image_ids)},
        }
        print("{}: AP {:.6f}".format(item["label"], stats[0]), flush=True)
    payload = {
        "format": "normalize-arithmetic-ap-1",
        "worker": "notes/decisions/scripts/normalize_arithmetic_ap_worker.py",
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "annotation": {"file": os.path.basename(annotation), "sha256": annotation_sha},
        "environment": {"python": platform.python_version(), "pycocotools": package_version("pycocotools"),
                        "numpy": np.__version__},
        "results": results,
    }
    temporary = args.out + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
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
