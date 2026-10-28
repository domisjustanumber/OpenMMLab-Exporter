"""Inspect and parity check of the mmpose ``onnx_sdk`` YOLOX HumanArt graphs (``yolox-person``).

This file uses ASD-STE100 Simplified Technical English.

Purpose. ``plans/yolox-PLAN.md`` sections 2, 5.E and 6.2, decision 0058. The mmpose project publishes
one ``onnx_sdk`` zip for each of the six YOLOX HumanArt sizes. rtmlib uses them, and skellytracker pins
the tiny and m zips. This exporter does not ship these files: it exports again from the ``.pth`` files
(decision 0007). The ``onnx_sdk`` graphs are the parity reference only.

Subcommands. Run them from the repository root with ``uv run python``:

- ``inspect``: the comparison facts of plan section 2 and the weight-identity check of plan section
  6.2. It uses only the host: ``onnx``, ``numpy``, ``onnxruntime`` (CPU) and the standard library. It
  does not use torch (``AGENTS.md`` section 4). For each size it records:

  - the zip: the SHA-256 against the value of the comparison (the script stops on a difference), the
    skellytracker pin (tiny and m), and the members with their sizes;
  - ``end2end.onnx``: the SHA-256, the IR version, the opset, the producer, the inputs, the outputs,
    the op histogram and the convolution groups;
  - the NMS tail: the ``TopK`` k values, the ``NonMaxSuppression`` constants (max boxes for each
    class, IoU and score thresholds), the ``keep_top_k`` constant, the op chain from the first
    ``TopK`` back to the score ``Mul`` (whether a ``Squeeze`` sits between ``ReduceMax`` and ``TopK``),
    the static Reshape constants that start with 1, and the prior-grid constants;
  - the class bias of each class head convolution: class 0 against classes 1 to 79;
  - one ONNX Runtime CPU run on a gray (114) input: the returned output shapes.

  The script also writes the key difference of ``deploy.json``, ``pipeline.json`` and ``detail.json``
  across the six sizes, the tail op sequence of each size against tiny, and a list of plan claims with
  the measured value.

  Weight identity. The host has no torch, so the script cannot read the ``.pth`` state dict. It
  compares the ``onnx_sdk`` initializers with the initializers of our own mmdeploy export of the same
  size (``--our-onnx``). The tensor names differ, so the script matches the tensors by dtype, shape and
  exact bytes (a multiset match). For each ``onnx_sdk`` tensor with no exact match, it takes the
  unmatched tensor of our export with the same shape that is nearest on a fixed sample of elements, and
  records the full maximum absolute difference. It also does the head check of plan section 6.2: the
  1x1 head convolutions with 80, 4 and 1 output channels (no BN follows them), paired by shape and node
  order, compared for exact equality of the weights and the biases.

- ``parity``: not implemented yet. It comes with entry 0059, after the YOLOX artifacts exist. The stub
  prints a message and exits with code 2.

Inputs.

- ``--zips-dir``: a folder that holds the six zips (the script searches it recursively for the zip file
  names). If you do not give it, the script downloads each zip from ``URL_BASE`` into its own new empty
  folder ``<work-dir>/download-<UTC time>/<size>/``.
- ``--work-dir``: the work folder. The default is ``<out>/work``. It must be outside the repository.
- ``--our-onnx``: zero or more ``SIZE=PATH`` items. SIZE is ``n``, ``t``, ``s``, ``m``, ``l``, ``x`` or the
  upstream name (``nano``, ``tiny``). PATH is our ``mmdeploy.onnx`` export of that size (the phase 0
  probe writes ``<probe out>/<size>/run1/mmdeploy.onnx``).
- ``--skellytracker-yaml``: optional. The skellytracker ``yolox.yaml``. The script reads it as text and
  compares its ``url_sha256`` values with the pins below.
- ``--out``: the output folder, outside the repository.

Outputs. ``<out>/inspect.json``. The script does not overwrite it. Use ``--force`` to replace it. The
script reads the zip members in memory. It does not extract them. It writes nothing in the repository,
``exports/`` or ``build/``.

Usage::

    uv run python notes/decisions/scripts/yolox_onnx_sdk_parity.py inspect \\
        --zips-dir <folder with the six zips> \\
        --our-onnx n=<probe out>/n/run1/mmdeploy.onnx t=<probe out>/t/run1/mmdeploy.onnx \\
        --out <folder outside the repository>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

REPO = Path(__file__).resolve().parents[3]
URL_BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
NUM_HEAD_CLASSES = 80
GRAY = 114.0
STRIDES = (8, 16, 32)
SAMPLE = 1024

# Size code -> (upstream name, zip file name, input H and W, zip SHA-256 of the comparison).
SIZES: dict[str, tuple[str, str, int, str]] = {
    "n": ("nano", "yolox_nano_8xb8-300e_humanart-40f6f0d0.zip", 416,
          "cd4fbef13d5325fb550e06ac70c8dc06b082f206ea24abc5bc4b1e60652a2596"),
    "t": ("tiny", "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip", 416,
          "36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc"),
    "s": ("s", "yolox_s_8xb8-300e_humanart-3ef259a7.zip", 640,
          "e8e8f51cb9c70ed1c3781ed12f1debf918d78cf94638554f1a467f704f627349"),
    "m": ("m", "yolox_m_8xb8-300e_humanart-c2c7a14a.zip", 640,
          "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde"),
    "l": ("l", "yolox_l_8xb8-300e_humanart-ce1d7a62.zip", 640,
          "b29fe563793067636d9d0a31a5931e45fb39201e46a89f8e4c946b5ba6d05bb5"),
    "x": ("x", "yolox_x_8xb8-300e_humanart-a39d44ed.zip", 640,
          "1c6fccc5cd450eb563b1fe4eba13c9bdf9ea8263b6ae1cb3ada765aa4ebea2c7"),
}
# skellytracker ``core/detectors/object_detectors/yolox/yolox.yaml`` (ids ``yolox-tiny``, ``yolox-m``).
SKELLYTRACKER_PINS = {
    "t": "36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc",
    "m": "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde",
}
ALIASES = {**{code: code for code in SIZES}, **{name: code for code, (name, *_rest) in SIZES.items()}}
JSON_MEMBERS = ("deploy.json", "pipeline.json", "detail.json")


# --------------------------------------------------------------------------------------------- files

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _outside_repo(path: Path, label: str) -> Path:
    path = path.resolve()
    if path == REPO or REPO in path.parents:
        raise SystemExit(f"{label} {path} is in the repository. Use a folder outside it.")
    return path


def _new_empty_dir(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} is not empty. The script needs a new empty folder.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, dest: Path) -> None:
    print(f"download {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as handle:  # noqa: S310
        for chunk in iter(lambda: response.read(1 << 20), b""):
            handle.write(chunk)


def _locate_zips(zips_dir: Path | None, work_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if zips_dir is not None:
        for code, (_name, zip_name, _hw, _sha) in SIZES.items():
            hits = sorted(zips_dir.rglob(zip_name))
            if not hits:
                raise SystemExit(f"{zip_name} is not in {zips_dir}.")
            found[code] = hits[0]
        return found
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for code, (_name, zip_name, _hw, _sha) in SIZES.items():
        folder = _new_empty_dir(work_dir / f"download-{stamp}" / code)
        dest = folder / zip_name
        _download(URL_BASE + zip_name, dest)
        found[code] = dest
    return found


def _skellytracker_pins(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    pairs = re.findall(r"url:\s*(\S+)\s*\n\s*url_sha256:\s*\"?([0-9a-f]{64})\"?", text)
    by_zip = {url.rsplit("/", 1)[-1]: sha for url, sha in pairs}
    result: dict[str, Any] = {"file": str(path), "url_pins": by_zip, "sizes": {}}
    for code, (_name, zip_name, _hw, _sha) in SIZES.items():
        if zip_name in by_zip:
            result["sizes"][code] = {
                "yaml_sha256": by_zip[zip_name],
                "equals_hard_coded_pin": by_zip[zip_name] == SKELLYTRACKER_PINS.get(code),
            }
    return result


# --------------------------------------------------------------------------------------------- graph

def _dims(value_info: onnx.ValueInfoProto) -> list[Any]:
    out: list[Any] = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_param"):
            out.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            out.append(dim.dim_value)
        else:
            out.append("?")
    return out


def _io(values: Any, skip: set[str]) -> list[dict[str, Any]]:
    return [
        {"name": v.name, "shape": _dims(v),
         "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)}
        for v in values if v.name not in skip
    ]


def _attrs(node: onnx.NodeProto) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr in node.attribute:
        value = helper.get_attribute_value(attr)
        if isinstance(value, onnx.TensorProto):
            continue
        out[attr.name] = value.decode() if isinstance(value, bytes) else value
    return out


def _plain(value: np.ndarray) -> Any:
    return value.tolist() if value.size <= 16 else f"<{list(value.shape)} {value.dtype}>"


class Graph:
    """One loaded graph with the lookups of the inspect step."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.model = model
        self.g = model.graph
        self.nodes = list(self.g.node)
        self.inits = {i.name: numpy_helper.to_array(i) for i in self.g.initializer}
        self.consts = dict(self.inits)
        for node in self.nodes:
            if node.op_type == "Constant" and node.attribute and node.attribute[0].type == onnx.AttributeProto.TENSOR:
                self.consts[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
        self.producer = {out: node for node in self.nodes for out in node.output}
        self.index = {id(node): i for i, node in enumerate(self.nodes)}
        self.consumers: dict[str, list[str]] = collections.defaultdict(list)
        for node in self.nodes:
            for tensor in node.input:
                self.consumers[tensor].append(node.op_type)

    def const(self, name: str) -> np.ndarray | None:
        return self.consts.get(name)

    def summary(self) -> dict[str, Any]:
        hist = collections.Counter(n.op_type for n in self.nodes)
        groups: collections.Counter[str] = collections.Counter()
        for node in self.nodes:
            if node.op_type == "Conv":
                groups["grouped" if _attrs(node).get("group", 1) > 1 else "dense"] += 1
        init_names = set(self.inits)
        return {
            "ir_version": self.model.ir_version,
            "opset": {o.domain or "ai.onnx": o.version for o in self.model.opset_import},
            "producer": {"name": self.model.producer_name, "version": self.model.producer_version},
            "metadata": {p.key: p.value for p in self.model.metadata_props},
            "inputs": _io(self.g.input, init_names),
            "outputs": _io(self.g.output, set()),
            "nodes": len(self.nodes),
            "initializers": len(self.inits),
            "constant_nodes": hist.get("Constant", 0),
            "params": int(sum(a.size for a in self.inits.values())),
            "initializer_dtypes": dict(collections.Counter(str(a.dtype) for a in self.inits.values())),
            "conv_groups": dict(groups),
            "resize": [_attrs(n) for n in self.nodes if n.op_type == "Resize"],
            "op_histogram": dict(sorted(hist.items())),
        }

    def _traced_constants(self, name: str, depth: int = 4) -> list[Any]:
        """Collect the constants that feed ``name`` through up to ``depth`` producer nodes."""
        found: list[Any] = []
        frontier = [name]
        for _ in range(depth):
            nxt: list[str] = []
            for tensor in frontier:
                value = self.const(tensor)
                if value is not None:
                    found.append(_plain(value))
                    continue
                node = self.producer.get(tensor)
                if node is not None and node.op_type not in ("Shape",):
                    nxt.extend(node.input)
            frontier = nxt
        return found

    def nms_tail(self, anchors: int) -> dict[str, Any]:
        topks = []
        for node in self.nodes:
            if node.op_type != "TopK":
                continue
            k = self.const(node.input[1])
            topks.append({
                "node_index": self.index[id(node)],
                "name": node.name,
                "k": _plain(k) if k is not None else "dynamic",
                "k_traced_constants": [] if k is not None else self._traced_constants(node.input[1]),
                "attrs": _attrs(node),
                "input_producer": getattr(self.producer.get(node.input[0]), "op_type", "graph input"),
            })
        nms = []
        for node in self.nodes:
            if node.op_type != "NonMaxSuppression":
                continue
            labels = ("max_output_boxes_per_class", "iou_threshold", "score_threshold")
            values = {}
            for label, tensor in zip(labels, node.input[2:5]):
                value = self.const(tensor)
                values[label] = _plain(value) if value is not None else "dynamic"
            nms.append({"node_index": self.index[id(node)], "name": node.name, **values, "attrs": _attrs(node)})

        chain: list[dict[str, Any]] = []
        mul_inputs: list[str] = []
        first_topk = next((n for n in self.nodes if n.op_type == "TopK"), None)
        reduce_max_index = None
        if first_topk is not None:
            tensor = first_topk.input[0]
            for _ in range(4):
                node = self.producer.get(tensor)
                if node is None:
                    chain.append({"op": "graph input"})
                    break
                chain.append({"op": node.op_type, "attrs": _attrs(node)})
                if node.op_type == "ReduceMax":
                    reduce_max_index = self.index[id(node)]
                    feeder = self.producer.get(node.input[0])
                    if feeder is not None:
                        chain.append({"op": feeder.op_type, "attrs": _attrs(feeder)})
                        for inp in feeder.input:
                            prod = self.producer.get(inp)
                            label = prod.op_type if prod is not None else "graph input or initializer"
                            if prod is not None and prod.op_type == "Unsqueeze":
                                inner = self.producer.get(prod.input[0])
                                label += f"<-{inner.op_type if inner is not None else 'input'}"
                            mul_inputs.append(label)
                    break
                tensor = node.input[0]
        ops_between = [c["op"] for c in chain]
        squeeze = False
        if "ReduceMax" in ops_between:
            squeeze = "Squeeze" in ops_between[: ops_between.index("ReduceMax")]

        reshape_ones = []
        for node in self.nodes:
            if node.op_type in ("Reshape", "Expand", "Tile") and len(node.input) > 1:
                value = self.const(node.input[1])
                if value is not None and value.ndim == 1 and value.size and int(value[0]) == 1:
                    reshape_ones.append({"op": node.op_type, "value": value.tolist()})
        priors = sorted({
            (name, tuple(int(d) for d in v.shape)) for name, v in self.consts.items()
            if v.ndim >= 1 and anchors in v.shape
        }, key=lambda item: item[0])

        tail_start = reduce_max_index if reduce_max_index is not None else len(self.nodes)
        first_topk_index = self.index[id(first_topk)] if first_topk is not None else len(self.nodes)
        return {
            "topk": topks,
            "nms": nms,
            "score_chain_from_first_topk": chain,
            "score_mul_inputs": mul_inputs,
            "squeeze_between_reducemax_and_topk": squeeze,
            "reshape_expand_tile_constants_starting_with_1": reshape_ones,
            "constants_with_anchor_dim": [{"name": n, "shape": list(s)} for n, s in priors],
            "tail_from_reducemax_ops": [n.op_type for n in self.nodes[tail_start:]],
            "tail_from_first_topk_minus_48_ops": [n.op_type for n in self.nodes[max(0, first_topk_index - 48):]],
        }

    def head_convs(self) -> dict[int, list[dict[str, Any]]]:
        """Return the head Conv nodes with 80, 4 or 1 output channels, in node order.

        A head conv is a 1x1 Conv whose output goes to a Transpose or a Reshape (the flatten of the
        mmdeploy head). The backbone and neck convs go to the SiLU (Sigmoid and Mul). The x size has
        backbone 1x1 convs with 80 output channels, so the shape alone does not find the head.
        """
        heads: dict[int, list[dict[str, Any]]] = {NUM_HEAD_CLASSES: [], 4: [], 1: []}
        for node in self.nodes:
            if node.op_type != "Conv" or len(node.input) < 2:
                continue
            weight = self.inits.get(node.input[1])
            if weight is None or weight.ndim != 4 or tuple(weight.shape[2:]) != (1, 1):
                continue
            if weight.shape[0] in heads and set(self.consumers[node.output[0]]) & {"Transpose", "Reshape"}:
                bias = self.inits.get(node.input[2]) if len(node.input) > 2 else None
                heads[weight.shape[0]].append({
                    "weight_name": node.input[1], "bias_name": node.input[2] if bias is not None else None,
                    "weight": weight, "bias": bias,
                })
        return heads


def _class_bias(heads: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    levels = []
    for level, conv in enumerate(heads[NUM_HEAD_CLASSES]):
        bias = conv["bias"]
        if bias is None:
            levels.append({"level": level, "bias": None})
            continue
        bias = bias.astype(np.float64)
        others = bias[1:]
        levels.append({
            "level": level,
            "bias_name": conv["bias_name"],
            "class0": round(float(bias[0]), 4),
            "classes_1_79_mean": round(float(others.mean()), 4),
            "classes_1_79_min": round(float(others.min()), 4),
            "classes_1_79_max": round(float(others.max()), 4),
            "class0_minus_max_other": round(float(bias[0] - others.max()), 4),
        })
    return {"levels": levels}


def _ort_run(model_bytes: bytes, height: int, width: int) -> dict[str, Any]:
    import onnxruntime as ort

    ort.preload_dlls()  # D13
    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    feed = {inputs[0].name: np.full((1, 3, height, width), GRAY, np.float32)}
    outputs = session.run(None, feed)
    return {
        "onnxruntime": ort.__version__,
        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in inputs],
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in session.get_outputs()],
        "gray_input_returned": {o.name: list(v.shape) for o, v in zip(session.get_outputs(), outputs)},
    }


# ----------------------------------------------------------------------------------- weight identity

def _key(array: np.ndarray) -> tuple[str, tuple[int, ...], str]:
    return str(array.dtype), tuple(int(d) for d in array.shape), _sha256_bytes(np.ascontiguousarray(array).tobytes())


def _sample(array: np.ndarray) -> np.ndarray:
    flat = array.reshape(-1).astype(np.float64)
    idx = np.linspace(0, flat.size - 1, min(flat.size, SAMPLE)).astype(np.int64)
    return flat[idx]


def _weight_identity(sdk: Graph, ours: Graph) -> dict[str, Any]:
    def bucket(graph: Graph) -> dict[tuple, list[str]]:
        out: dict[tuple, list[str]] = collections.defaultdict(list)
        for name, array in graph.inits.items():
            out[_key(array)].append(name)
        return out

    sdk_keys, our_keys = bucket(sdk), bucket(ours)
    matched_sdk: set[str] = set()
    matched_ours: set[str] = set()
    for key, names in sdk_keys.items():
        partners = our_keys.get(key, [])
        count = min(len(names), len(partners))
        matched_sdk.update(names[:count])
        matched_ours.update(partners[:count])

    def is_weight(array: np.ndarray) -> bool:
        return array.dtype.kind == "f" and array.size > 1

    sdk_unmatched = [n for n in sdk.inits if n not in matched_sdk]
    our_unmatched = [n for n in ours.inits if n not in matched_ours]
    our_by_shape: dict[tuple, list[str]] = collections.defaultdict(list)
    for name in our_unmatched:
        array = ours.inits[name]
        if is_weight(array):
            our_by_shape[(str(array.dtype), array.shape)].append(name)

    nearest = []
    used: set[str] = set()
    for name in sdk_unmatched:
        array = sdk.inits[name]
        if not is_weight(array):
            continue
        candidates = [c for c in our_by_shape.get((str(array.dtype), array.shape), []) if c not in used]
        if not candidates:
            nearest.append({"sdk_name": name, "shape": list(array.shape), "our_name": None, "max_abs_diff": None})
            continue
        probe = _sample(array)
        best = min(candidates, key=lambda c: float(np.max(np.abs(_sample(ours.inits[c]) - probe))))
        used.add(best)
        diff = np.abs(array.astype(np.float64) - ours.inits[best].astype(np.float64))
        scale = float(np.max(np.abs(array))) or 1.0
        nearest.append({
            "sdk_name": name, "shape": list(array.shape), "our_name": best,
            "max_abs_diff": float(diff.max()), "max_abs_diff_over_max_abs": float(diff.max()) / scale,
        })

    sdk_weights = [n for n, a in sdk.inits.items() if is_weight(a)]
    our_weights = [n for n, a in ours.inits.items() if is_weight(a)]
    paired = [r for r in nearest if r["max_abs_diff"] is not None]
    worst = sorted(paired, key=lambda r: -r["max_abs_diff"])

    head: dict[str, Any] = {}
    sdk_heads, our_heads = sdk.head_convs(), ours.head_convs()
    for channels, label in ((NUM_HEAD_CLASSES, "cls"), (4, "reg"), (1, "obj")):
        rows = []
        for level, (a, b) in enumerate(zip(sdk_heads[channels], our_heads[channels])):
            row: dict[str, Any] = {"level": level, "shape": list(a["weight"].shape)}
            same_shape = a["weight"].shape == b["weight"].shape
            row["weight_equal"] = bool(same_shape and np.array_equal(a["weight"], b["weight"]))
            row["weight_max_abs_diff"] = (
                float(np.max(np.abs(a["weight"].astype(np.float64) - b["weight"].astype(np.float64))))
                if same_shape else None)
            if a["bias"] is not None and b["bias"] is not None and a["bias"].shape == b["bias"].shape:
                row["bias_equal"] = bool(np.array_equal(a["bias"], b["bias"]))
                row["bias_max_abs_diff"] = float(np.max(np.abs(
                    a["bias"].astype(np.float64) - b["bias"].astype(np.float64))))
            else:
                row["bias_equal"] = False
                row["bias_max_abs_diff"] = None
            rows.append(row)
        head[label] = {
            "sdk_count": len(sdk_heads[channels]), "our_count": len(our_heads[channels]), "pairs": rows,
            "all_equal": bool(rows) and len(sdk_heads[channels]) == len(our_heads[channels])
            and all(r["weight_equal"] and r["bias_equal"] for r in rows),
        }

    return {
        "method": "multiset match on (dtype, shape, exact bytes); nearest same-shape tensor for the rest",
        "sdk_initializers": len(sdk.inits),
        "our_initializers": len(ours.inits),
        "exact_matched": len(matched_sdk),
        "sdk_unmatched": len(sdk_unmatched),
        "our_unmatched": len(our_unmatched),
        "float_tensors": {
            "sdk": len(sdk_weights),
            "ours": len(our_weights),
            "exact_matched": sum(1 for n in sdk_weights if n in matched_sdk),
            "sdk_unmatched": sum(1 for n in sdk_weights if n not in matched_sdk),
            "sdk_params": int(sum(sdk.inits[n].size for n in sdk_weights)),
            "exact_matched_params": int(sum(sdk.inits[n].size for n in sdk_weights if n in matched_sdk)),
        },
        "unmatched_sdk_non_float_or_scalar": [
            {"name": n, "value": _plain(sdk.inits[n])} for n in sdk_unmatched if not is_weight(sdk.inits[n])],
        "unmatched_our_non_float_or_scalar": [
            {"name": n, "value": _plain(ours.inits[n])} for n in our_unmatched if not is_weight(ours.inits[n])],
        "nearest_unmatched": {
            "count": len(nearest),
            "without_partner": sum(1 for r in nearest if r["max_abs_diff"] is None),
            "without_partner_list": [
                {"sdk_name": r["sdk_name"], "shape": r["shape"]} for r in nearest if r["max_abs_diff"] is None],
            "within_1e-6": sum(1 for r in paired if r["max_abs_diff"] <= 1e-6),
            "max_abs_diff": max((r["max_abs_diff"] for r in paired), default=None),
            "max_abs_diff_over_max_abs": max((r["max_abs_diff_over_max_abs"] for r in paired), default=None),
            "worst_20": worst[:20],
        },
        "head_convs": head,
    }


# ------------------------------------------------------------------------------------------ inspect

def _flatten(obj: Any, prefix: str = ""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "meta_keys" and isinstance(value, list):
                yield f"{prefix}.{key}", sorted(value)
                continue
            yield from _flatten(value, f"{prefix}.{key}")
    elif isinstance(obj, list) and obj and isinstance(obj[0], (dict, list)):
        for i, value in enumerate(obj):
            yield from _flatten(value, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _json_diff(per_size: dict[str, dict[str, Any]]) -> dict[str, Any]:
    flat = {
        code: {key: json.dumps(value) for member, data in docs.items() for key, value in _flatten(data, member)}
        for code, docs in per_size.items()
    }
    codes = list(flat)
    keys = sorted(set().union(*flat.values()))
    differing = {}
    for key in keys:
        values = [flat[c].get(key) for c in codes]
        if len(set(values)) > 1:
            differing[key] = {c: (json.loads(v) if v is not None else None) for c, v in zip(codes, values)}
    return {"keys": len(keys), "identical": len(keys) - len(differing), "differing": differing}


def _safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and ":" not in name


def _anchors(size: int) -> int:
    return sum((size // s) * (size // s) for s in STRIDES)


def _inspect_size(code: str, zip_path: Path, our_onnx: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    name, zip_name, hw, expected = SIZES[code]
    print(f"== {code} ({name}): {zip_path}", flush=True)
    zip_sha = _sha256_file(zip_path)
    if zip_sha != expected:
        raise SystemExit(f"{zip_path}: SHA-256 {zip_sha} is not the expected {expected}. Stop.")
    record: dict[str, Any] = {
        "upstream_name": name,
        "url": URL_BASE + zip_name,
        "zip": {
            "path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": zip_sha,
            "sha256_expected": expected, "sha256_ok": True,
            "skellytracker_pin": SKELLYTRACKER_PINS.get(code),
            "skellytracker_pin_equal": (SKELLYTRACKER_PINS[code] == zip_sha) if code in SKELLYTRACKER_PINS else None,
        },
    }
    docs: dict[str, Any] = {}
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        record["zip"]["members"] = [
            {"name": i.filename, "bytes": i.file_size, "compressed": i.compress_size, "safe_path": _safe_member(i.filename)}
            for i in infos
        ]
        onnx_members = [i.filename for i in infos if i.filename.endswith(".onnx")]
        record["zip"]["onnx_members"] = onnx_members
        if len(onnx_members) != 1:
            raise SystemExit(f"{zip_path}: expected one .onnx member, found {onnx_members}.")
        for member in JSON_MEMBERS:
            hits = [i.filename for i in infos if PurePosixPath(i.filename).name == member]
            if hits:
                docs[member.removesuffix(".json")] = json.loads(archive.read(hits[0]).decode("utf-8"))
        model_bytes = archive.read(onnx_members[0])

    record["end2end"] = {"member": onnx_members[0], "bytes": len(model_bytes), "sha256": _sha256_bytes(model_bytes)}
    deploy_model = (docs.get("deploy", {}).get("models") or [{}])[0]
    detail = docs.get("detail", {})
    record["json_summary"] = {
        "deploy_version": docs.get("deploy", {}).get("version"),
        "deploy_batch_size": deploy_model.get("batch_size"),
        "deploy_dynamic_shape": deploy_model.get("dynamic_shape"),
        "deploy_precision": deploy_model.get("precision"),
        "detail_version": detail.get("version"),
        "detail_codebase": detail.get("codebase"),
        "detail_post_processing": detail.get("codebase_config", {}).get("post_processing"),
        "detail_onnx_config": detail.get("onnx_config"),
        "onnx_config_has_dynamic_axes": "dynamic_axes" in (detail.get("onnx_config") or {}),
    }

    sdk = Graph(onnx.load_from_string(model_bytes))
    record["graph"] = sdk.summary()
    anchors = _anchors(hw)
    record["input_hw"] = [hw, hw]
    record["anchors"] = anchors
    record["nms_tail"] = sdk.nms_tail(anchors)
    sdk_heads = sdk.head_convs()
    record["head_conv_counts"] = {str(k): len(v) for k, v in sdk_heads.items()}
    record["head_widths"] = sorted({int(c["weight"].shape[1]) for c in sdk_heads[NUM_HEAD_CLASSES]})
    record["class_bias"] = _class_bias(sdk_heads)
    record["ort_cpu"] = _ort_run(model_bytes, hw, hw)
    del model_bytes

    if our_onnx is not None:
        print(f"   weight identity against {our_onnx}", flush=True)
        ours = Graph(onnx.load(str(our_onnx)))
        our_tail = ours.nms_tail(anchors)
        record["our_export"] = {
            "path": str(our_onnx),
            "sha256": _sha256_file(our_onnx),
            "graph": ours.summary(),
            "nms_tail": {k: v for k, v in our_tail.items() if not k.startswith("tail_")},
            "class_bias": _class_bias(ours.head_convs()),
        }
        record["weight_identity"] = _weight_identity(sdk, ours)
        del ours
    return record, docs


def _claims(sizes: dict[str, dict[str, Any]], tails: dict[str, Any]) -> list[dict[str, Any]]:
    """Check the plan section 1.5 and 2 claims against the measured values."""
    claims: list[dict[str, Any]] = []

    def add(claim: str, measured: Any, holds: bool) -> None:
        claims.append({"claim": claim, "measured": measured, "holds": bool(holds)})

    add("ir_version 6 and opset 11 on all six",
        {c: [r["graph"]["ir_version"], r["graph"]["opset"]] for c, r in sizes.items()},
        all(r["graph"]["ir_version"] == 6 and r["graph"]["opset"] == {"ai.onnx": 11} for r in sizes.values()))
    add("producer is pytorch 1.9",
        {c: r["graph"]["producer"] for c, r in sizes.items()},
        all(r["graph"]["producer"]["name"] == "pytorch" and r["graph"]["producer"]["version"].startswith("1.9")
            for r in sizes.values()))
    add("mmdeploy 1.2.0 and mmdet 3.0.0 (detail.json)",
        {c: [r["json_summary"]["detail_version"], (r["json_summary"]["detail_codebase"] or {}).get("version")]
         for c, r in sizes.items()},
        all(r["json_summary"]["detail_version"] == "1.2.0"
            and (r["json_summary"]["detail_codebase"] or {}).get("version") == "3.0.0" for r in sizes.values()))
    add("all initializers are float32",
        {c: r["graph"]["initializer_dtypes"] for c, r in sizes.items()},
        all(set(r["graph"]["initializer_dtypes"]) <= {"float32", "int64"} and "float16" not in r["graph"]["initializer_dtypes"]
            for r in sizes.values()))
    add("deploy.json batch_size 1, dynamic_shape false, no dynamic_axes",
        {c: [r["json_summary"]["deploy_batch_size"], r["json_summary"]["deploy_dynamic_shape"],
             r["json_summary"]["onnx_config_has_dynamic_axes"]] for c, r in sizes.items()},
        all(r["json_summary"]["deploy_batch_size"] == 1 and r["json_summary"]["deploy_dynamic_shape"] is False
            and not r["json_summary"]["onnx_config_has_dynamic_axes"] for r in sizes.values()))
    add("input float32 [1,3,H,W] static",
        {c: r["graph"]["inputs"] for c, r in sizes.items()},
        all(len(r["graph"]["inputs"]) == 1 and r["graph"]["inputs"][0]["dtype"] == "FLOAT"
            and r["graph"]["inputs"][0]["shape"] == [1, 3, *r["input_hw"]] for r in sizes.values()))
    add("outputs dets [1,K,5] float32 and labels [1,K] int64",
        {c: r["graph"]["outputs"] for c, r in sizes.items()},
        all([o["name"] for o in r["graph"]["outputs"]] == ["dets", "labels"]
            and r["graph"]["outputs"][0]["dtype"] == "FLOAT" and r["graph"]["outputs"][0]["shape"][0] == 1
            and r["graph"]["outputs"][0]["shape"][2] == 5 and r["graph"]["outputs"][1]["dtype"] == "INT64"
            for r in sizes.values()))
    add("Squeeze between ReduceMax and the first TopK on all six",
        {c: [s["op"] for s in r["nms_tail"]["score_chain_from_first_topk"]] for c, r in sizes.items()},
        all(r["nms_tail"]["squeeze_between_reducemax_and_topk"] for r in sizes.values()))
    add("first TopK k = min(5000, A): 3549 at 416, 5000 at 640",
        {c: r["nms_tail"]["topk"][0]["k"] for c, r in sizes.items()},
        all(r["nms_tail"]["topk"][0]["k"] == [min(5000, r["anchors"])] for r in sizes.values()))
    add("NMS: 200 boxes for each class, iou 0.65, score 0.01",
        {c: [(n["max_output_boxes_per_class"], n["iou_threshold"], n["score_threshold"])
             for n in r["nms_tail"]["nms"]] for c, r in sizes.items()},
        all(len(r["nms_tail"]["nms"]) == 1 and r["nms_tail"]["nms"][0]["max_output_boxes_per_class"] == [200]
            and abs(r["nms_tail"]["nms"][0]["iou_threshold"][0] - 0.65) < 1e-6
            and abs(r["nms_tail"]["nms"][0]["score_threshold"][0] - 0.01) < 1e-6 for r in sizes.values()))
    add("keep_top_k 100 (second TopK)",
        {c: [t["k"], t["k_traced_constants"]] for c, r in sizes.items() for t in r["nms_tail"]["topk"][1:2]},
        all(len(r["nms_tail"]["topk"]) == 2 and 100 in r["nms_tail"]["topk"][1]["k_traced_constants"]
            for r in sizes.values()))
    add("tail op sequence identical to tiny on all six (77 nodes from first TopK - 48)",
        tails["first_topk_minus_48"], all(v["equal_to_tiny"] and v["length"] == 77
                                          for v in tails["first_topk_minus_48"].values()))
    add("only nano has grouped (depthwise) convs: 30",
        {c: r["graph"]["conv_groups"].get("grouped", 0) for c, r in sizes.items()},
        all((r["graph"]["conv_groups"].get("grouped", 0) == 30) == (c == "n") for c, r in sizes.items()))
    add("prior grid constant A x 2: 3549 at 416, 8400 at 640",
        {c: r["nms_tail"]["constants_with_anchor_dim"] for c, r in sizes.items()},
        all(any(x["shape"] == [r["anchors"], 2] for x in r["nms_tail"]["constants_with_anchor_dim"])
            for r in sizes.values()))
    add("three head convs each for cls (80), reg (4) and obj (1)",
        {c: r["head_conv_counts"] for c, r in sizes.items()},
        all(r["head_conv_counts"] == {str(NUM_HEAD_CLASSES): 3, "4": 3, "1": 3} for r in sizes.values()))
    level0 = {c: r["class_bias"]["levels"][0] for c, r in sizes.items()}
    add("level-0 class-0 bias between -0.49 and -0.12",
        {c: v["class0"] for c, v in level0.items()}, all(-0.495 <= v["class0"] <= -0.115 for v in level0.values()))
    add("level-0 mean bias of classes 1-79 between -4.92 and -4.87",
        {c: v["classes_1_79_mean"] for c, v in level0.items()},
        all(-4.925 <= v["classes_1_79_mean"] <= -4.865 for v in level0.values()))
    add("one .onnx member (end2end.onnx) in each zip",
        {c: r["zip"]["onnx_members"] for c, r in sizes.items()},
        all(len(r["zip"]["onnx_members"]) == 1 and r["zip"]["onnx_members"][0].endswith("/end2end.onnx")
            for r in sizes.values()))
    add("skellytracker pins equal the tiny and m zips",
        {c: r["zip"]["skellytracker_pin_equal"] for c, r in sizes.items() if c in SKELLYTRACKER_PINS},
        all(sizes[c]["zip"]["skellytracker_pin_equal"] for c in SKELLYTRACKER_PINS if c in sizes))
    return claims


def _parse_our_onnx(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--our-onnx {item!r}: use SIZE=PATH.")
        size, path = item.split("=", 1)
        code = ALIASES.get(size.strip().lower())
        if code is None:
            raise SystemExit(f"--our-onnx {item!r}: unknown size {size!r}.")
        file = Path(path)
        if not file.is_file():
            raise SystemExit(f"--our-onnx {item!r}: {file} is not a file.")
        out[code] = file
    return out


def cmd_inspect(args: argparse.Namespace) -> int:
    out_dir = _outside_repo(Path(args.out), "--out")
    work_dir = _outside_repo(Path(args.work_dir) if args.work_dir else out_dir / "work", "--work-dir")
    out_file = out_dir / "inspect.json"
    if out_file.exists() and not args.force:
        raise SystemExit(f"{out_file} exists. The script does not overwrite it. Use --force.")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    our = _parse_our_onnx(args.our_onnx or [])
    zips = _locate_zips(Path(args.zips_dir).resolve() if args.zips_dir else None, work_dir)

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sizes: dict[str, dict[str, Any]] = {}
    docs: dict[str, dict[str, Any]] = {}
    for code in SIZES:
        sizes[code], docs[code] = _inspect_size(code, zips[code], our.get(code))

    tails: dict[str, dict[str, Any]] = {}
    for label, key in (("from_reducemax", "tail_from_reducemax_ops"),
                       ("first_topk_minus_48", "tail_from_first_topk_minus_48_ops")):
        ref = sizes["t"]["nms_tail"][key]
        tails[label] = {c: {"length": len(r["nms_tail"][key]), "equal_to_tiny": r["nms_tail"][key] == ref}
                        for c, r in sizes.items()}
    tails["tiny_from_reducemax_ops"] = sizes["t"]["nms_tail"]["tail_from_reducemax_ops"]
    for record in sizes.values():
        for key in ("tail_from_reducemax_ops", "tail_from_first_topk_minus_48_ops"):
            record["nms_tail"].pop(key)

    import onnxruntime as ort

    result = {
        "script": "notes/decisions/scripts/yolox_onnx_sdk_parity.py",
        "script_sha256": _sha256_file(Path(__file__)),
        "subcommand": "inspect",
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv[1:],
        "versions": {"python": sys.version.split()[0], "onnx": onnx.__version__,
                     "onnxruntime": ort.__version__, "numpy": np.__version__},
        "skellytracker_yaml": _skellytracker_pins(Path(args.skellytracker_yaml) if args.skellytracker_yaml else None),
        "sizes": sizes,
        "json_key_diff": _json_diff(docs),
        "tails": tails,
    }
    result["claims"] = _claims(sizes, tails)
    out_file.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    for claim in result["claims"]:
        print(f"  {'holds' if claim['holds'] else 'DIFFERS':8s} {claim['claim']}")
    for code, record in sizes.items():
        wid = record.get("weight_identity")
        if wid:
            heads = {k: v["all_equal"] for k, v in wid["head_convs"].items()}
            print(f"  {code}: exact {wid['exact_matched']}/{wid['sdk_initializers']} initializers, "
                  f"nearest max |d| {wid['nearest_unmatched']['max_abs_diff']}, head equal {heads}")
    return 0


def cmd_parity(_args: argparse.Namespace) -> int:
    print("parity: not implemented yet. It comes with entry 0059, after the yolox-person artifacts exist "
          "(plans/yolox-PLAN.md section 6.2).", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_inspect = sub.add_parser("inspect", help="the comparison facts and the weight-identity check")
    p_inspect.add_argument("--zips-dir", help="folder with the six onnx_sdk zips (searched recursively)")
    p_inspect.add_argument("--work-dir", help="work folder outside the repository (default <out>/work)")
    p_inspect.add_argument("--our-onnx", nargs="*", metavar="SIZE=PATH", help="our mmdeploy.onnx for a size")
    p_inspect.add_argument("--skellytracker-yaml", help="optional skellytracker yolox.yaml (read as text)")
    p_inspect.add_argument("--out", required=True, help="output folder outside the repository")
    p_inspect.add_argument("--force", action="store_true", help="replace an existing inspect.json")
    p_inspect.set_defaults(func=cmd_inspect)
    p_parity = sub.add_parser("parity", help="not implemented yet (entry 0059)")
    p_parity.set_defaults(func=cmd_parity)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
