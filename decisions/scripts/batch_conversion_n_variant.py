"""Repeat V3 and V5 of the skellytracker batch-conversion check for a set of target batches N.

This script uses ASD-STE100 Simplified Technical English.

It is the evidence of the skellytracker proposal bundle
``proposal-verification-batches@openmmlab-exporter``. The proposal changes the verification batches
of ``common.batch_conversion`` from 1, 2, 3 and 4 to 1, 2, 3 and 6. The script measures V3 and V5
of ``static-batch-v1`` (``S`` = 3) for each N of ``--targets``, at each size and precision of the
families of ``--models``.

Two modes. Run both from the repository root.

- ``inputs``: run it in this repository (``uv run python``). For each family, it finds the valid
  artifacts with ``pipeline.sidecar.discover_artifacts``. It writes input B with ``--items`` images:
  ``pipeline.handover.select_images`` with ``count=--items`` and ``pipeline.handover.write_input_b``,
  the functions of the hand-over tool. ``select_images`` takes the images with the lowest ids, so the
  first 4 items are the 4 items of the hand-over input B. The mode checks this against
  ``<handover>/model-<model_id>@openmmlab-exporter/payload/batch/inputs/<size>.npy`` when the file
  exists. It writes ``<out>/<model_id>/<size>.npy`` and ``<out>/manifest.json`` (the image ids, the
  check against the hand-over input B and each artifact with its size, precision, batch, path and
  SHA-256).
- ``check``: run it in the skellytracker environment
  (``uv run --project ../freemocap/skellytracker --no-sync python -B``). It writes nothing in the
  checkout. It loads ``tools/intake_bundle.py`` of the checkout and uses its ``_Runner`` (input A,
  input B, the run and the V5 comparison), ``TOLERANCE``, ``SOURCE_BATCH``, ``PROFILE`` and
  ``onnx_problems``. It converts the b3 file of each (size, precision) pair to each N with
  ``model_batch_convert`` (V3), as ``batch_check`` does. Then it runs the converted file and the
  native bN file on input A (seed 42) and on the first N items of input B (V5), with
  ``rtol=atol=1e-3`` for fp16 and ``1e-5`` for fp32. A missing native bN file gives ``no native``.
  With ``--handover``, it compares each result of N = 1, 2 and 4 with the tuple of the hand-over
  ``payload/batch/report.json``: the same source and native SHA-256, the same V3 and V5 results
  and the same ``max_abs`` of each output. It writes the JSON report to ``--out``.

  ``--repeats K`` runs V5 of each tuple K times. Repeat 1 is the run above. Each later repeat makes
  new onnxruntime sessions. It compares the converted file with a new native run, and it compares the
  new native run with the first native run (``native_self``, the noise floor of the runtime). A
  repeat changes no result of repeat 1. It gives the counts ``converted_fails`` and
  ``native_self_fails``. ``--only <model_id>:<size>:<precision>,...`` limits the run to these pairs.

Usage::

    uv run python decisions/scripts/batch_conversion_n_variant.py inputs --out <folder>/inputs
        [--items 6] [--models yolox-person,rtmw-wholebody133] [--exports exports]
        [--handover <hand-over root>] [--coco-root <COCO val2017 root>]
    uv run --project ../freemocap/skellytracker --no-sync python -B
        decisions/scripts/batch_conversion_n_variant.py check --inputs <folder>/inputs
        --targets 1,2,6 --out <folder>/check-1-2-6.json [--handover <hand-over root>]
        [--repeats K] [--only <model_id>:<size>:<precision>,...]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = ("yolox-person", "rtmw-wholebody133")
PACKAGES = {"yolox-person": "yolox_person", "rtmw-wholebody133": "rtmw"}
PRECISIONS = ("fp32", "fp16")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    """Return *path* relative to the repository root, with ``/``."""
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def _handover_inputs(handover: Path | None, model_id: str) -> Path | None:
    if handover is None:
        return None
    return Path(handover) / f"model-{model_id}@openmmlab-exporter" / "payload" / "batch" / "inputs"


# --- mode inputs (this repository) ---------------------------------------------------------------


def make_inputs(args: argparse.Namespace) -> int:
    import importlib

    from pipeline import handover as hand
    from pipeline import sidecar as sidecar_module
    from pipeline.coco_dataset import ensure_validation_dataset

    dataset = ensure_validation_dataset(args.coco_root, require_full_split=False)
    images = hand.select_images(dataset.annotation_file, dataset.images_dir, count=args.items)
    out = Path(args.out)
    manifest: dict = {"items": args.items, "image_ids": [image.image_id for image in images], "models": {}}
    status = 0
    for model_id in args.models:
        adapter = importlib.import_module(PACKAGES[model_id]).ADAPTER
        family_dir = Path(adapter.family_dir(Path(args.exports)))
        # The order of pipeline.handover.verification_artifacts: size rank, fp32 before fp16, batch.
        artifacts = sorted(sidecar_module.discover_artifacts(adapter, family_dir),
                           key=lambda e: (int(adapter.size_rank(e["identity"])), PRECISIONS.index(e["precision"]),
                                          int(e["batch"])))
        written = hand.write_input_b(adapter, artifacts, out / model_id, images)
        entry: dict = {"family_dir": _relative(family_dir), "inputs": {}, "artifacts": []}
        old_dir = _handover_inputs(args.handover, model_id)
        for path in written:
            items = np.load(path, allow_pickle=False)
            info: dict = {"shape": list(items.shape), "dtype": str(items.dtype), "sha256": _sha256(path)}
            old = old_dir / path.name if old_dir is not None else None
            if old is not None and old.is_file():
                previous = np.load(old, allow_pickle=False)
                count = previous.shape[0]
                same = previous.dtype == items.dtype and np.array_equal(previous, items[:count])
                info["handover_first_items_equal"] = {"count": int(count), "equal": bool(same)}
                if not same:
                    status = 1
            else:
                info["handover_first_items_equal"] = None
            entry["inputs"][path.stem] = info
            print(f"{model_id} {path.stem}: {info}", flush=True)
        for artifact in artifacts:
            entry["artifacts"].append({
                "size": str(artifact["identity"].size_key),
                "precision": str(artifact["precision"]),
                "batch": int(artifact["batch"]),
                "path": _relative(Path(artifact["path"])),
                "sha256": str(artifact["sha256"]),
            })
        manifest["models"][model_id] = entry
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return status


# --- mode check (skellytracker environment) ------------------------------------------------------


def _load_tool(spec_root: Path):  # noqa: ANN202
    """Load ``tools/intake_bundle.py`` of the checkout as a module. It writes no bytecode (``-B``)."""
    tools = spec_root / "tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("intake_bundle", tools / "intake_bundle.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["intake_bundle"] = module
    spec.loader.exec_module(module)
    return module


def _max_abs(result: dict) -> float | None:
    values = [o["max_abs"] for o in result.get("outputs", {}).values() if "max_abs" in o]
    return max(values) if values else None


def _tool_tuples(handover: Path | None, model_id: str) -> dict:
    if handover is None:
        return {}
    path = Path(handover) / f"model-{model_id}@openmmlab-exporter" / "payload" / "batch" / "report.json"
    if not path.is_file():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(t["size"], t["precision"], t["target"]): t for t in report.get("tuples", [])}


def _matches_tool(record: dict, tool: dict) -> dict:
    """Compare one record with the tuple of the hand-over report of the same size, precision and N."""
    problems = []
    for side in ("source", "native"):
        if record[side]["sha256"] != tool[side]["sha256"]:
            problems.append(f"{side} sha256 differs")
    if record["v3"]["result"] != tool["v3"]["result"]:
        problems.append("v3 result differs")
    mine, theirs = record.get("v5", {}), tool.get("v5", {})
    if mine.get("result") != theirs.get("result"):
        problems.append("v5 result differs")
    for run in ("A", "B"):
        a, b = mine.get(run, {}).get("outputs", {}), theirs.get(run, {}).get("outputs", {})
        if set(a) != set(b):
            problems.append(f"v5 {run} output names differ")
            continue
        for name in a:
            if a[name].get("max_abs") != b[name].get("max_abs"):
                problems.append(f"v5 {run} {name} max_abs {a[name].get('max_abs')} != {b[name].get('max_abs')}")
    return {"equal": not problems, "problems": problems}


def _repeat_v5(tool, native: Path, converted: Path, runs: dict, first: dict, tolerance: float,  # noqa: ANN001
               repeats: int) -> dict:
    """Repeat V5 with new sessions. Also run the native file again against its first run (the noise floor).

    Repeat 1 is the V5 run of the record. Each later repeat makes a new ``_Runner`` (new onnxruntime
    sessions) for the converted file and another one for the native file. ``native_self`` compares the
    new native run with the first native run of the record, with the same tolerance.
    """
    rows = []
    for index in range(2, repeats + 1):
        row: dict = {"repeat": index}
        for k, feeds in runs.items():
            fresh_native, fresh_converted = tool._Runner(), tool._Runner()  # noqa: SLF001
            want = fresh_native.run(native, feeds)
            got = fresh_converted.run(converted, feeds)
            converted_result = fresh_converted.compare(got, want, tolerance)
            self_result = fresh_native.compare(want, first[k], tolerance)
            row[k] = {"converted": [converted_result["pass"], _max_abs(converted_result)],
                      "native_self": [self_result["pass"], _max_abs(self_result)]}
        rows.append(row)
    return {
        "count": repeats,
        "converted_fails": sum(not row[k]["converted"][0] for row in rows for k in runs),
        "native_self_fails": sum(not row[k]["native_self"][0] for row in rows for k in runs),
        "converted_max_abs": max((row[k]["converted"][1] or 0.0 for row in rows for k in runs), default=0.0),
        "native_self_max_abs": max((row[k]["native_self"][1] or 0.0 for row in rows for k in runs), default=0.0),
        "rows": rows,
    }


def check(args: argparse.Namespace) -> int:
    import tempfile

    import onnx
    import onnxruntime

    import skellytracker
    from skellytracker.core.sessions.batch_conversion import model_batch_convert

    spec_root = Path(skellytracker.__file__).resolve().parents[1]
    tool = _load_tool(spec_root)
    if hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()
    inputs = Path(args.inputs)
    manifest = json.loads((inputs / "manifest.json").read_text(encoding="utf-8"))
    commit = subprocess.run(["git", "-C", str(spec_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=False).stdout.strip()
    report: dict = {
        "script": "decisions/scripts/batch_conversion_n_variant.py check",
        "targets": args.targets,
        "repeats": args.repeats,
        "only": args.only,
        "S": tool.SOURCE_BATCH,
        "profile_id": tool.PROFILE["profile_id"],
        "tolerance": tool.TOLERANCE,
        "skellytracker_commit": commit,
        "intake_bundle_sha256": _sha256(spec_root / "tools" / "intake_bundle.py"),
        "batch_conversion_sha256": _sha256(spec_root / "skellytracker" / "core" / "sessions" / "batch_conversion.py"),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "onnx": onnx.__version__,
                     "onnxruntime": onnxruntime.__version__},
        "input_b_image_ids": manifest["image_ids"],
        "models": {},
    }
    runner = tool._Runner()  # noqa: SLF001  # the V5 runner of the tool, so that the steps are the same
    status = 0
    with tempfile.TemporaryDirectory() as scratch:
        for model_id in args.models:
            entry = manifest["models"][model_id]
            files = {(a["size"], a["precision"], a["batch"]): a for a in entry["artifacts"]}
            pairs = list(dict.fromkeys((a["size"], a["precision"]) for a in entry["artifacts"]))
            tool_tuples = _tool_tuples(args.handover, model_id)
            records = []
            for size, precision in pairs:
                source_entry = files.get((size, precision, tool.SOURCE_BATCH))
                if source_entry is None or (args.only and f"{model_id}:{size}:{precision}" not in args.only):
                    continue
                items = np.load(inputs / model_id / f"{size}.npy", allow_pickle=False)
                for target in args.targets:
                    native_entry = files.get((size, precision, target))
                    record: dict = {"size": size, "precision": precision, "target": target,
                                    "source": {"file": source_entry["path"], "sha256": source_entry["sha256"]}}
                    if native_entry is None:
                        record["result"] = "no native"
                        records.append(record)
                        status = 1
                        continue
                    source, native = REPO_ROOT / source_entry["path"], REPO_ROOT / native_entry["path"]
                    for path, want in ((source, source_entry["sha256"]), (native, native_entry["sha256"])):
                        if _sha256(path) != want:
                            raise SystemExit(f"{path.name} does not match the SHA-256 of the manifest")
                        problems = tool.onnx_problems(path)
                        if problems:
                            raise SystemExit(f"{path.name}: " + "; ".join(problems))
                    record["native"] = {"file": native_entry["path"], "sha256": native_entry["sha256"]}
                    if items.shape[0] < target:
                        raise SystemExit(f"{model_id}/{size}.npy holds {items.shape[0]} items, N = {target}")
                    converted = Path(scratch) / f"{model_id}-{size}-{precision}-{target}.onnx"
                    try:  # V3, as batch_check of the tool
                        profile = {**tool.PROFILE, "source_batch_size": tool.SOURCE_BATCH}
                        summary = model_batch_convert(source, converted, target_batch=target,
                                                      batch_conversion=profile)
                        record["v3"] = {"result": "pass", "summary": dataclasses.asdict(summary)}
                    except Exception as exc:  # noqa: BLE001  # a refusal of the converter fails V3
                        record["v3"] = {"result": "fail", "error": str(exc).replace(str(REPO_ROOT), ".")}
                        record["result"] = "fail"
                        records.append(record)
                        status = 1
                        continue
                    tolerance = tool.TOLERANCE[precision]
                    runs = {"A": runner.input_a(native, target, items.shape[1:]),
                            "B": runner.input_b(native, items, target)}
                    want = {k: runner.run(native, f) for k, f in runs.items()}
                    record["v5"] = {}
                    for k, feeds in runs.items():
                        try:
                            got = runner.run(converted, feeds)
                        except Exception as exc:  # noqa: BLE001  # a converted file that does not run fails V5
                            record["v5"][k] = {"pass": False, "outputs": {}, "empty": False, "error": str(exc)}
                            continue
                        record["v5"][k] = runner.compare(got, want[k], tolerance)
                    record["v5"]["result"] = ("pass" if all(r["pass"] for r in record["v5"].values()) else "fail")
                    record["v5"]["max_abs"] = {k: _max_abs(record["v5"][k]) for k in runs}
                    record["result"] = record["v5"]["result"]
                    if args.repeats > 1:
                        record["repeats"] = _repeat_v5(tool, native, converted, runs, want, tolerance, args.repeats)
                        if record["repeats"]["converted_fails"] or record["repeats"]["native_self_fails"]:
                            status = 1
                    if record["result"] != "pass":
                        status = 1
                    key = (size, precision, target)
                    if key in tool_tuples:
                        record["matches_handover_report"] = _matches_tool(record, tool_tuples[key])
                        if not record["matches_handover_report"]["equal"]:
                            status = 1
                    records.append(record)
                    v5 = record["v5"]
                    repeat = record.get("repeats")
                    print(f"{model_id} {size} {precision} N={target}: V3 {record['v3']['result']} "
                          f"V5 {v5['result']} max_abs A={v5['max_abs']['A']} B={v5['max_abs']['B']}"
                          + (f" tool={record['matches_handover_report']['equal']}"
                             if "matches_handover_report" in record else "")
                          + (f" repeats={repeat['count']} converted_fails={repeat['converted_fails']} "
                             f"(max {repeat['converted_max_abs']}) native_self_fails={repeat['native_self_fails']} "
                             f"(max {repeat['native_self_max_abs']})" if repeat else ""), flush=True)
            report["models"][model_id] = records
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return status


def _targets(text: str) -> list[int]:
    values = [int(token) for token in text.replace(" ", "").split(",") if token]
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("targets must be integers of 1 or more")
    return list(dict.fromkeys(values))


def _models(text: str) -> list[str]:
    values = [token.strip() for token in text.split(",") if token.strip()]
    unknown = [value for value in values if value not in MODELS]
    if not values or unknown:
        raise argparse.ArgumentTypeError(f"models must be in {list(MODELS)}")
    return values


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    one = sub.add_parser("inputs", help="write input B with more items (this repository)")
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--items", type=int, default=6)
    one.add_argument("--models", type=_models, default=list(MODELS))
    one.add_argument("--exports", type=Path, default=REPO_ROOT / "exports")
    one.add_argument("--handover", type=Path, default=None)
    one.add_argument("--coco-root", default=None)
    two = sub.add_parser("check", help="V3 and V5 for each N (skellytracker environment)")
    two.add_argument("--inputs", type=Path, required=True)
    two.add_argument("--targets", type=_targets, default=[1, 2, 6])
    two.add_argument("--models", type=_models, default=list(MODELS))
    two.add_argument("--out", type=Path, required=True)
    two.add_argument("--handover", type=Path, default=None)
    two.add_argument("--repeats", type=int, default=1, help="V5 runs for each tuple, with new sessions")
    two.add_argument("--only", type=lambda text: [t for t in text.split(",") if t], default=None,
                     help="run only these <model_id>:<size>:<precision> pairs")
    args = parser.parse_args(argv)
    return make_inputs(args) if args.mode == "inputs" else check(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
