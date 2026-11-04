"""Container worker for the simcc-score-rule parity: the harness mmpose worker with a smaller array set.

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/simcc_score_rule_parity.py`` (subcommand ``dump``) starts this
file in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8). It loads the
harness worker ``pose_parity_mmpose_worker.py`` by path and runs its ``main`` without a change to the
upstream code path: the same ``inference_topdown`` call, the same wrappers and the same records. Two
things change, so that the run writes less data through the bind mount of the host:

1. The worker writes its output to a folder on a ``tmpfs`` of the container (``--fast``). When the
   worker ends, this file copies the output folder to the run folder of the host (``--out``) in one
   pass. A memory-mapped array on the bind mount reads each page before it writes it, so the copy at
   the end halves the traffic.
2. The arrays ``input`` (the ``data_preprocessor`` output) and ``crop`` (the ``TopdownAffine`` output)
   are not stored. For each person, the file stores the SHA-256 of each array in their place
   (``input_sha256`` and ``crop_sha256``, uint8, 32 bytes; the rule of ``sha256_array``: the dtype, the
   shape and the bytes). The host makes its own tensor from the container reference crop
   (``crop_reference``, still stored) and compares the SHA-256. Equal digests prove a bit-equal tensor.
   The worker itself also compares the upstream crop with the reference crop (``reference_crop.equal``
   in ``dump.json``).

usage (in the container)::

    python3 -I -u -B simcc_score_rule_worker.py --job /job/job.json --out /job/upstream --fast /fast/upstream
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np

HARNESS_WORKER = "/repo/notes/decisions/scripts/pose_parity_mmpose_worker.py"
WORKER = "notes/decisions/scripts/simcc_score_rule_worker.py"
DIGESTS = {
    "input": ("input_sha256", "N,32 uint8: SHA-256 of the data_preprocessor output (sha256_array rule)"),
    "crop": ("crop_sha256", "N,32 uint8: SHA-256 of the TopdownAffine crop, HWC BGR uint8 (sha256_array rule)"),
}


def load_harness():
    spec = importlib.util.spec_from_file_location("pose_parity_mmpose_worker", HARNESS_WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True, help="the output folder on the bind mount of the host")
    parser.add_argument("--fast", required=True, help="the output folder on the tmpfs of the container")
    args = parser.parse_args(argv)
    harness = load_harness()
    original_put = harness.ArrayStore.put

    def put(store, name, index, value, layout):
        if name in DIGESTS:
            digest_name, digest_layout = DIGESTS[name]
            digest = np.frombuffer(bytes.fromhex(harness.sha256_array(np.asarray(value))), dtype=np.uint8)
            return original_put(store, digest_name, index, digest, digest_layout)
        return original_put(store, name, index, value, layout)

    harness.ArrayStore.put = put
    code = harness.main(["--job", args.job, "--out", args.fast])
    if code:
        return code
    started = time.time()
    dump_path = os.path.join(args.fast, "dump.json")
    with open(dump_path, encoding="utf-8") as handle:
        record = json.load(handle)
    record["wrapper"] = {
        "worker": WORKER,
        "worker_sha256": harness.sha256_file(os.path.abspath(__file__)),
        "harness_worker_sha256": harness.sha256_file(HARNESS_WORKER),
        "digests_in_place_of": {name: value[0] for name, value in DIGESTS.items()},
        "output": "written to a tmpfs, then copied to the run folder in one pass",
    }
    harness.write_json(dump_path, record)
    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    for root, _, files in os.walk(args.fast, topdown=False):
        target_root = os.path.join(args.out, os.path.relpath(root, args.fast))
        if not os.path.isdir(target_root):
            os.makedirs(target_root)
        for name in sorted(files, key=lambda item: item == "dump.json"):
            shutil.copyfile(os.path.join(root, name), os.path.join(target_root, name))
    harness.log("copied the output to the run folder in {:.1f} s".format(time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
