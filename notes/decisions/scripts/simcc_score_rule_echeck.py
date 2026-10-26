"""Check of the largest export errors of the simcc-score-rule parity: TF32 noise or a graph difference.

This file uses ASD-STE100 Simplified Technical English.

The parity run (``simcc_score_rule_parity.py``) measures the export error ``E`` of each crop with ONNX
Runtime and the CUDA provider. TF32 stays on (OpenMMLab-Exporter D14). This script takes the crops with
the largest ``E`` of one run. For each crop it makes the host tensor again from the container reference
crop, checks it against the SHA-256 of the upstream tensor, and runs the ONNX file in a new session of
the given provider. It compares the outputs with the upstream raw outputs of the dump. The CPU provider
computes in FP32 without TF32, so a small CPU ``E`` on a crop with a large CUDA ``E`` shows that the
large value comes from the TF32 math of the CUDA provider, not from the graph. This is a diagnostic on a
few crops, not a full evaluation.

usage (from the repository root)::

    uv run python notes/decisions/scripts/simcc_score_rule_echeck.py --out <results> \
        --run <work>/runs/rtmpose-halpe26-m-384-full-noflip --top 5 --provider cpu
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pose_parity_common as c  # noqa: E402

MODE = "noflip"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the results folder of simcc_score_rule_parity.py")
    parser.add_argument("--run", required=True, help="the dump folder")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--interim", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--gpu-lock", default=None)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    c.check_outside_repo(out, "--out")
    run_dir = Path(args.run).resolve()
    dump = c.Dump(run_dir)
    family = c.FAMILIES[dump.job["family"]]
    size = dump.job["size_key"]
    folder = out / "runs" / f"{family.family}-{size}"
    recorded = np.load(folder / "E.npy")
    order = [int(index) for index in np.argsort(recorded)[::-1][: args.top]]
    interim = c.folder_from(args.interim, c.ENV_INTERIM, "--interim", required=False)
    weights = c.folder_from(args.weights, c.ENV_WEIGHTS, "--weights", required=False)
    lock = c.folder_from(args.gpu_lock, c.ENV_GPU_LOCK, "--gpu-lock", required=False)
    run = c.resolve_run(family.family, size, interim, weights)
    onnx_sha = c.sha256_file(run.onnx_path)
    if run.onnx_sha256 and onnx_sha != run.onnx_sha256:
        raise SystemExit(f"{run.onnx_label}: SHA-256 differs from the record")
    refs = c.load_references()
    rows = []
    context = c.gpu_lock(lock) if args.provider == "cuda" else contextlib.nullcontext()
    with context:
        runner = c.OnnxRunner(run.onnx_path, args.provider)
        for index in order:
            crop = dump.crop_bgr(index, "crop_reference")
            tensor = c.normalize_crop(crop, "host_f32", refs)
            if dump.has("input"):
                equal = bool(np.array_equal(tensor, np.asarray(dump.array("input")[index])))
            else:
                equal = bytes(np.asarray(dump.array("input_sha256")[index])).hex() == c.sha256_array(tensor)
            outputs = runner.run_outputs(tensor[None], "simcc")
            upstream = dump.outputs(MODE, index, "raw")
            errors = [float(np.max(np.abs(a[0].astype(np.float64) - b.astype(np.float64))))
                      for a, b in zip(outputs, upstream)]
            rows.append({"index": index, "person_id": dump.persons[index]["person_id"],
                         "image_id": dump.persons[index]["image_id"], "tensor_equals_upstream": equal,
                         "E_recorded_cuda": float(recorded[index]), f"E_{args.provider}_new_session": max(errors),
                         f"E_{args.provider}_x": errors[0], f"E_{args.provider}_y": errors[1]})
            c.log(f"{family.family} {size} crop {index}: recorded E {recorded[index]:.4g}, {args.provider} E "
                  f"{max(errors):.4g}")
        session = runner.record()
    payload = {"created_utc": c.utc_now(), "family": family.family, "size": size, "provider": args.provider,
               "session": session, "onnx": run.onnx_label, "onnx_sha256": onnx_sha, "host": c.host_record(),
               "script": c.repo_record([Path(__file__)]),
               "dump_json_sha256": c.sha256_file(dump.upstream / "dump.json"), "rows": rows}
    c.write_json(folder / f"echeck_{args.provider}.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
