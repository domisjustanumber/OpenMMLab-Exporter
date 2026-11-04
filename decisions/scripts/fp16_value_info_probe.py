"""Evidence of ADR-36VX: fp16 artifacts carry no ``value_info``.

This script uses ASD-STE100 Simplified Technical English.

Four modes. Each mode reads the published files in ``<exports>/detectors/`` and writes only to the
current folder or to ``--out``.

- ``batch``: run it in the skellytracker environment (ORT 1.27.0, CPU). For each b3 artifact, it
  counts the ``value_info`` entries, converts the file with ``static-batch-v1`` to each native batch on
  disk, once as published and once without ``value_info``, and compares the outputs with the native
  file. It writes ``conv_all.json``.
- ``parity``: run it in this repository (``uv run python``, ORT GPU). For each b3 fp16 artifact, it
  removes ``value_info``, runs the full check and compares the outputs with the published file on CPU
  and CUDA (bitwise). It writes ``same_all.json``.
- ``rtmo-load``: run it in the skellytracker environment. It loads the RTMO b1 and b3 files on CPU
  with and without graph optimizations, and after a batch conversion to b1.
- ``new``: run it in this repository. It converts one published fp32 with ``onnx_convert.fp16`` into
  ``--out`` and compares the result with the published fp16 (graph, I/O, CPU and CUDA outputs).

Usage::

    python fp16_value_info_probe.py batch <exports>/detectors
    uv run python decisions/scripts/fp16_value_info_probe.py parity <exports>/detectors
    python fp16_value_info_probe.py rtmo-load <exports>/detectors/keypoint_detectors/rtmo/coco17
    uv run python decisions/scripts/fp16_value_info_probe.py new <family dir> <stem _bN> --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

DIRS = ["object_detectors/rtmdet-person", "object_detectors/yolox-person",
        "keypoint_detectors/rtmw/wholebody133", "keypoint_detectors/rtmo/coco17"]
PROFILE = {"profile_id": "static-batch-v1", "source_batch_size": 3}
TOL = {"fp16": 1e-3, "fp32": 1e-5}


def _dims(value_info: onnx.ValueInfoProto) -> list[int]:
    return [d.dim_value if d.HasField("dim_value") else -1 for d in value_info.type.tensor_type.shape.dim]


def _maxdiff(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    return max(float(np.abs(p.astype(np.float64) - q.astype(np.float64)).max()) if p.size else 0.0
               for p, q in zip(a, b))


def batch(root: str) -> None:
    from skellytracker.core.sessions.batch_conversion import model_batch_convert

    tmp, results = tempfile.mkdtemp(), []
    for d in DIRS:
        for src in sorted(glob.glob(os.path.join(root, d, "*_b3_*.onnx"))):
            stem, prec = os.path.basename(src)[:-len("_b3_fp16.onnx")], src[-9:-5]
            model = onnx.load(src)
            vis = list(model.graph.value_info)
            row = {"file": os.path.basename(src), "prec": prec, "value_info": len(vis),
                   "vi_dim0_eq_3": sum(_dims(v)[:1] == [3] for v in vis),
                   "vi_1d_len3": sum(_dims(v) == [3] for v in vis), "conv": {}}
            variants = {"orig": src}
            if vis:
                stripped = onnx.load(src)
                del stripped.graph.value_info[:]
                path = os.path.join(tmp, "strip.onnx")
                onnx.save(stripped, path)
                variants["strip"] = path
            for name, path in variants.items():
                for native in sorted(glob.glob(os.path.join(root, d, f"{stem}_b*_{prec}.onnx"))):
                    n = int(os.path.basename(native).rsplit("_b", 1)[1].split("_")[0])
                    if n == 3:
                        continue
                    out = os.path.join(tmp, f"c_{name}_{n}.onnx")
                    try:
                        model_batch_convert(path, out, target_batch=n, batch_conversion=PROFILE)
                    except Exception as error:  # noqa: BLE001 - the row records the failure
                        row["conv"][f"{name}->b{n}"] = "V3 fail: " + str(error).splitlines()[0][:120]
                        continue
                    c = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
                    m = ort.InferenceSession(native, providers=["CPUExecutionProvider"])
                    i = c.get_inputs()[0]
                    x = np.random.default_rng(42).random([n, *i.shape[1:]], dtype=np.float32)
                    a, b = c.run(None, {i.name: x}), m.run(None, {m.get_inputs()[0].name: x})
                    diff = _maxdiff(a, b)
                    ok = all(p.shape == q.shape for p, q in zip(a, b)) and diff <= TOL[prec]
                    row["conv"][f"{name}->b{n}"] = f"{'pass' if ok else 'FAIL'} maxdiff={diff:.3g}"
            results.append(row)
            print(json.dumps(row), flush=True)
    Path("conv_all.json").write_text(json.dumps(results, indent=1))


def parity(root: str) -> None:
    ort.preload_dlls()
    tmp, results = tempfile.mkdtemp(), []
    for d in DIRS:
        for src in sorted(glob.glob(os.path.join(root, d, "*_b3_fp16.onnx"))):
            stripped = onnx.load(src)
            row = {"file": os.path.basename(src), "value_info": len(stripped.graph.value_info)}
            del stripped.graph.value_info[:]
            path = os.path.join(tmp, "s.onnx")
            onnx.save(stripped, path)
            try:
                onnx.checker.check_model(stripped, full_check=True)
                row["full_check"] = "pass"
            except Exception as error:  # noqa: BLE001
                row["full_check"] = "FAIL " + str(error)[:100]
            for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
                a_s = ort.InferenceSession(src, providers=[provider])
                b_s = ort.InferenceSession(path, providers=[provider])
                i = a_s.get_inputs()[0]
                x = np.random.default_rng(7).random(list(i.shape), dtype=np.float32)
                a, b = a_s.run(None, {i.name: x}), b_s.run(None, {i.name: x})
                same = all(p.shape == q.shape and np.array_equal(p, q) for p, q in zip(a, b))
                row[provider[:4]] = "bitwise equal" if same else f"DIFFER max={_maxdiff(a, b):g}"
            results.append(row)
            print(json.dumps(row), flush=True)
    Path("same_all.json").write_text(json.dumps(results, indent=1))


def rtmo_load(family_dir: str) -> None:
    from skellytracker.core.sessions.batch_conversion import model_batch_convert

    def load(path: str, optimize: bool = True) -> str:
        options = ort.SessionOptions()
        if not optimize:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        try:
            ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            return "ok"
        except Exception as error:  # noqa: BLE001
            return "LOAD FAIL " + str(error).split("Attempting")[-1][:70]

    tmp = tempfile.mkdtemp()
    print("ort", ort.__version__)
    for prec in ("fp16", "fp32"):
        for src in sorted(glob.glob(os.path.join(family_dir, f"*_b3_{prec}.onnx"))):
            stem = os.path.basename(src)[:-len(f"_b3_{prec}.onnx")]
            out = [os.path.basename(src), "native b1 " + load(os.path.join(family_dir, f"{stem}_b1_{prec}.onnx")),
                   "native b3 " + load(src)]
            for name in ("orig", "strip"):
                model = onnx.load(src)
                if name == "strip":
                    del model.graph.value_info[:]
                source, converted = os.path.join(tmp, "s.onnx"), os.path.join(tmp, "c.onnx")
                onnx.save(model, source)
                try:
                    model_batch_convert(source, converted, target_batch=1, batch_conversion=PROFILE)
                    out.append(f"{name}->b1 conv ok, load {load(converted)}, load(no opt) {load(converted, False)}")
                except Exception:  # noqa: BLE001
                    out.append(f"{name}->b1 V3 fail")
            print(" | ".join(out), flush=True)


def new(family_dir: str, stem: str, out_dir: str) -> None:
    from onnx_convert import FP16_CONVERSION_VERSION, export_fp16_with_record, read_fp16_conversion_version

    family, out = Path(family_dir), Path(out_dir)
    fp32, published, converted = family / f"{stem}_fp32.onnx", family / f"{stem}_fp16.onnx", out / f"{stem}_fp16.onnx"
    out.mkdir(parents=True, exist_ok=True)
    names = [o.name for o in onnx.load(str(fp32)).graph.output]
    _, repairs = export_fp16_with_record(fp32, converted, output_names=names)
    old, model = onnx.load(str(published)), onnx.load(str(converted))
    onnx.checker.check_model(model, full_check=True)

    def io(m: onnx.ModelProto) -> list:
        return [(v.name, v.type.tensor_type.elem_type, _dims(v)) for v in (*m.graph.input, *m.graph.output)]

    ort.preload_dlls()
    row = {"stem": stem, "ort": ort.__version__, "repairs": repairs,
           "value_info_published": len(old.graph.value_info), "value_info_new": len(model.graph.value_info),
           "version_published": read_fp16_conversion_version(published),
           "version_new": read_fp16_conversion_version(converted), "expected_version": FP16_CONVERSION_VERSION,
           "io_equal": io(old) == io(model),
           "nodes_equal": [n.SerializeToString() for n in old.graph.node]
           == [n.SerializeToString() for n in model.graph.node],
           "initializers_equal": sorted(i.SerializeToString() for i in old.graph.initializer)
           == sorted(i.SerializeToString() for i in model.graph.initializer),
           "full_check": "pass"}
    for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        a = ort.InferenceSession(str(published), providers=[provider])
        b = ort.InferenceSession(str(converted), providers=[provider])
        i = a.get_inputs()[0]
        x = np.random.default_rng(42).random(i.shape, dtype=np.float32)
        ra, rb = a.run(None, {i.name: x}), b.run(None, {b.get_inputs()[0].name: x})
        row[provider] = {"used": b.get_providers()[0], "bitwise_equal": all(
            p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes() for p, q in zip(ra, rb))}
    print(json.dumps(row, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["batch", "parity", "rtmo-load", "new"])
    parser.add_argument("path")
    parser.add_argument("stem", nargs="?")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    if args.mode == "batch":
        batch(args.path)
    elif args.mode == "parity":
        parity(args.path)
    elif args.mode == "rtmo-load":
        rtmo_load(args.path)
    else:
        new(args.path, args.stem, args.out)


if __name__ == "__main__":
    main()
