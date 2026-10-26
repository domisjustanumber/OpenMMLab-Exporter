"""Container worker: the body OKS AP of COCO keypoint results for the simcc-score-rule parity (gate 7).

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/simcc_score_rule_parity.py`` (subcommand ``ap``) starts this
worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` on the CPU (no ``--gpus``,
no network). The host has no pycocotools (``AGENTS.md``, section 4), and the skellybench scorer gives
only box AP. Thus the AP runs in the container.

Mounts: the repository read-only at ``/repo``, the COCO annotation folder read-only at ``/coco_ann`` and
the results folder at ``/job``. The job file ``/job/ap_job.json`` gives the annotation file name and the
results files (paths relative to ``/job``).

For each results file, the worker runs ``pycocotools.cocoeval.COCOeval`` with ``iouType='keypoints'``
(the 17 COCO body points and the COCO sigmas) on the images of the results file. It gives the twelve
COCO statistics. As a check, it also runs ``xtcocotools.cocoeval.COCOeval`` (the scorer of mmpose
``CocoMetric``, with ``use_area=True``) and records both values. The worker applies no OKS NMS and no
rescoring: the instance score is the value in the results file.

Output: ``/job/ap.json``. It has no host path and no host name.

usage (in the container)::

    python3 -I -u -B simcc_score_rule_ap_worker.py --job /job/ap_job.json --out /job/ap.json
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

import numpy as np

WORKER = "notes/decisions/scripts/simcc_score_rule_ap_worker.py"
JOB_FORMAT = "simcc-score-rule-ap-job-1"
STAT_KEYS = ("ap", "ap50", "ap75", "ap_m", "ap_l", "ar", "ar50", "ar75", "ar_m", "ar_l")
"""The ten keypoint statistics of ``COCOeval.summarize`` (iouType ``keypoints``)."""


def log(message):
    print("[ap-worker] " + message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def evaluate(coco_module, eval_module, ground_truth, results, image_ids, use_area):
    """Run one keypoint evaluation. Return the statistics and the printed summary."""
    detections = ground_truth.loadRes(results)
    if use_area is None:
        evaluator = eval_module.COCOeval(ground_truth, detections, "keypoints")
    else:
        evaluator = eval_module.COCOeval(ground_truth, detections, "keypoints", None, use_area)
    evaluator.params.imgIds = list(image_ids)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = [float(value) for value in evaluator.stats]
    return dict(zip(STAT_KEYS, stats)), printed.getvalue().splitlines()


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    started = time.time()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    if job.get("format") != JOB_FORMAT:
        raise SystemExit("this worker reads {} jobs".format(JOB_FORMAT))
    job_dir = os.path.dirname(os.path.abspath(args.job))

    import pkg_resources
    import pycocotools.coco as pycoco
    import pycocotools.cocoeval as pyeval
    import xtcocotools.coco as xtcoco
    import xtcocotools.cocoeval as xteval

    annotation = os.path.join("/coco_ann", job["annotation"])
    record = {
        "format": "simcc-score-rule-ap-1",
        "worker": WORKER,
        "worker_sha256": sha256_file(os.path.abspath(__file__)),
        "job_sha256": sha256_file(args.job),
        "annotation": job["annotation"],
        "annotation_sha256": sha256_file(annotation),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pycocotools": pkg_resources.get_distribution("pycocotools").version,
            "xtcocotools": pkg_resources.get_distribution("xtcocotools").version,
        },
        "method": "COCOeval iouType keypoints (17 COCO body points, COCO sigmas); imgIds = the images of the "
                  "results file; no OKS NMS; the instance score of the results file. Primary: pycocotools. "
                  "Check: xtcocotools with use_area=True (the scorer of mmpose CocoMetric).",
        "results": {},
    }
    if job.get("expected_annotation_sha256") and record["annotation_sha256"] != job["expected_annotation_sha256"]:
        raise SystemExit("the annotation SHA-256 is not the expected value")
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        ground_py = pycoco.COCO(annotation)
        ground_xt = xtcoco.COCO(annotation)
    for name in job["results"]:
        path = os.path.join(job_dir, name)
        with open(path, encoding="utf-8") as handle:
            results = json.load(handle)
        image_ids = sorted({int(item["image_id"]) for item in results})
        for item in results:
            if len(item["keypoints"]) != 51:
                raise SystemExit("{}: a result does not have 17 keypoints".format(name))
        primary, printed = evaluate(pycoco, pyeval, ground_py, [dict(item) for item in results], image_ids, None)
        check, _ = evaluate(xtcoco, xteval, ground_xt, [dict(item) for item in results], image_ids, True)
        record["results"][name] = {
            "sha256": sha256_file(path),
            "instances": len(results),
            "images": len(image_ids),
            "pycocotools": primary,
            "xtcocotools": check,
            "pycocotools_summary": printed,
        }
        log("{}: AP {:.4f} (xtcocotools {:.4f}), {} instances in {} images".format(
            name, primary["ap"], check["ap"], len(results), len(image_ids)))
    record["seconds"] = round(time.time() - started, 1)
    write_json(args.out, record)
    log("wrote {}: {} results files".format(os.path.basename(args.out), len(record["results"])))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
