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

- ``parity``: the parity check of plan section 6.2 (entry 0059). It needs the host GPU
  (``CUDAExecutionProvider``) and our published ``yolox-person`` artifacts. It is parity evidence. It is
  not a D5 accuracy comparison and it has no AP. For each size it does these steps:

  - It reads the ``onnx_sdk`` graph and finds the pre-NMS boxes [1, A, 4] and the 80-class scores
    [1, A, 80] with a local locator (TopK <- Squeeze <- ReduceMax <- Mul). It adds them as graph
    outputs and keeps ``dets`` and ``labels``. It runs batch 1, one image at a time.
  - It runs our fp32 and fp16 artifacts at b1, b2 and b3 on the same 12 COCO val2017 images
    (``PARITY_IMAGES``), with one preprocess function for both graphs (``preprocess``).
  - It runs each graph in two CUDA sessions with ``use_tf32`` 1 and in one session with ``use_tf32`` 0.
    The comparisons for a gate use TF32 off. The TF32-on values are the noise floor and info.
  - It records: our b1 against ``onnx_sdk`` (max and p99 of the box and score differences, the
    anchors with score >= 0.3, the NMS comparison on ``labels == 0``); b2 and b3 against b1; fp16
    against fp32 with an ``inf`` and ``NaN`` check; the class-0 evidence of the 80-class tensor; the
    weight identity of ``inspect`` against our fp32 b1 artifact.

  It writes ``<out>/parity.json`` (it does not overwrite it without ``--force``) and prints a summary
  table. It reads the zips in memory and writes nothing in the repository, ``exports/`` or ``build/``.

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
- ``parity`` only: ``--artifacts-dir`` (default ``exports/detectors/object_detectors/yolox-person``, read
  only), ``--coco-root`` (default ``../_datasets/coco_data/coco_val2017`` beside the checkout) and
  ``--sizes`` (a comma list of size codes, default all six).

Outputs. ``<out>/inspect.json``. The script does not overwrite it. Use ``--force`` to replace it. The
script reads the zip members in memory. It does not extract them. It writes nothing in the repository,
``exports/`` or ``build/``.

Usage (parity)::

    uv run python notes/decisions/scripts/yolox_onnx_sdk_parity.py parity \\
        --zips-dir <folder with the six zips> --out <folder outside the repository>

Usage (inspect)::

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


# ------------------------------------------------------------------------------------------- parity

ARTIFACTS_DIR = REPO / "exports" / "detectors" / "object_detectors" / "yolox-person"
DEFAULT_COCO_ROOT = REPO.parent / "_datasets" / "coco_data" / "coco_val2017"
IMAGES_RELATIVE = Path("coco") / "images" / "val2017"
# The 12 parity images. Selection rule (applied once to instances_val2017.json, then hard-coded): the
# images with 2 to 8 person annotations, no crowd annotation and at least one person of 2 % or more of
# the image area, sorted by file name and split by orientation. The script takes the items k*n/6 for
# k = 0 to 5 of each list, then interleaves them: landscape, portrait, landscape, ... Thus each b2 batch
# holds one landscape and one portrait image, and the letterbox pads on both axes.
PARITY_IMAGES: tuple[str, ...] = (
    "000000000885.jpg",  # 640x427, landscape
    "000000000872.jpg",  # 621x640, portrait
    "000000090891.jpg",  # 640x431, landscape
    "000000114049.jpg",  # 425x640, portrait
    "000000193926.jpg",  # 640x477, landscape
    "000000215259.jpg",  # 336x500, portrait
    "000000301563.jpg",  # 640x428, landscape
    "000000318138.jpg",  # 480x640, portrait
    "000000396863.jpg",  # 640x426, landscape
    "000000404839.jpg",  # 427x640, portrait
    "000000474344.jpg",  # 640x427, landscape
    "000000491130.jpg",  # 443x640, portrait
)
BATCHES = (1, 2, 3)
PRECISIONS = ("fp32", "fp16")
RTMLIB_THR = 0.3  # rtmlib keeps score > 0.3 (yolox.py:125-133)
NEAR_THR = 1e-3   # the +-1 band of plan section 6.2
SCORE_THR = 0.01  # test_cfg score_thr and the onnx_sdk NMS score threshold
NMS_IOU = 0.65    # test_cfg nms iou_threshold and the onnx_sdk NMS IoU threshold
MATCH_IOU = 0.5   # the least IoU of a matched pair in the NMS comparison
COORD_BINS = ((0.0, 256.0), (256.0, 512.0), (512.0, float("inf")))  # fp16 spacing 0.125, 0.25, 0.5 px
RESIZE_ROUNDING = "mmcv rescale_size: int(x * ratio + 0.5) (rtmlib truncates with int(x * ratio))"


def _load_bgr(path: Path) -> np.ndarray:
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise SystemExit(f"{path}: not a 3-channel image")
    return image


def preprocess(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, dict[str, Any]]:
    """The one preprocess of both graphs (plan section 6.2).

    Keep-ratio resize with one ratio ``min(H/h, W/w)``, the mmcv rounding ``int(x * ratio + 0.5)`` of the
    new size, ``cv2.INTER_LINEAR``, a paste at the top-left corner of a canvas filled with 114, BGR, no
    mean and no std, CHW float32.
    """
    import cv2

    h, w = image_bgr.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = min(size, int(w * ratio + 0.5)), min(size, int(h * ratio + 0.5))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:new_h, :new_w] = resized
    return (np.ascontiguousarray(canvas.transpose(2, 0, 1)).astype(np.float32),
            {"hw": [h, w], "ratio": ratio, "resized_hw": [new_h, new_w],
             "pad_bottom": size - new_h, "pad_right": size - new_w})


def _sdk_locate(model: onnx.ModelProto, hw: int) -> dict[str, Any]:
    """Find the pre-NMS boxes and the 80-class scores of an ``onnx_sdk`` graph.

    The chain is TopK <- Squeeze <- ReduceMax <- Mul. The Mul output (the ReduceMax input) is the scores
    tensor [1, A, 80]. The boxes tensor is the one float32 [1, A, 4] tensor that a node makes before the
    first TopK and a node uses after it. One CPU run on a gray input reads the shapes.
    """
    import onnxruntime as ort

    nodes = list(model.graph.node)
    producer = {out: node for node in nodes for out in node.output}
    topk_index = next(i for i, n in enumerate(nodes) if n.op_type == "TopK")
    squeeze = producer.get(nodes[topk_index].input[0])
    if squeeze is None or squeeze.op_type != "Squeeze":
        raise SystemExit("onnx_sdk locator: the first TopK is not fed by Squeeze")
    reduce_max = producer.get(squeeze.input[0])
    if reduce_max is None or reduce_max.op_type != "ReduceMax":
        raise SystemExit("onnx_sdk locator: the Squeeze is not fed by ReduceMax")
    scores_name = reduce_max.input[0]
    mul = producer.get(scores_name)
    if mul is None or mul.op_type != "Mul":
        raise SystemExit("onnx_sdk locator: the ReduceMax input is not a Mul output")
    before = {out for node in nodes[:topk_index] for out in node.output}
    crossing = sorted({name for node in nodes[topk_index + 1:] for name in node.input if name in before})
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    declared = {o.name for o in probe.graph.output}
    wanted = sorted(set(crossing) | {scores_name})
    probe.graph.output.extend(onnx.ValueInfoProto(name=n) for n in wanted if n not in declared)
    ort.preload_dlls()  # D13
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {model.graph.input[0].name: np.full((1, 3, hw, hw), GRAY, np.float32)}
    values = dict(zip(wanted, session.run(wanted, feed)))
    if values[scores_name].shape[:1] != (1,) or values[scores_name].ndim != 3 \
            or values[scores_name].shape[2] != NUM_HEAD_CLASSES:
        raise SystemExit(f"onnx_sdk locator: scores {scores_name!r} has shape {values[scores_name].shape}")
    anchors = int(values[scores_name].shape[1])
    boxes = [n for n in crossing if n != scores_name and values[n].dtype == np.float32
             and values[n].shape == (1, anchors, 4)]
    if len(boxes) != 1:
        raise SystemExit(f"onnx_sdk locator: expected one [1, A, 4] crossing tensor, found {boxes}")
    return {"boxes": boxes[0], "scores80": scores_name, "anchors": anchors,
            "chain": ["TopK", "Squeeze", "ReduceMax", "Mul"], "topk_node": nodes[topk_index].name,
            "reducemax_node": reduce_max.name, "mul_node": mul.name,
            "crossing_tensors": len(crossing)}


def _sdk_extended(model: onnx.ModelProto, located: dict[str, Any]) -> bytes:
    """The ``onnx_sdk`` graph with the boxes and the scores as extra outputs (``dets`` and ``labels`` stay)."""
    extended = onnx.ModelProto()
    extended.CopyFrom(model)
    anchors = located["anchors"]
    extended.graph.output.extend([
        helper.make_tensor_value_info(located["boxes"], onnx.TensorProto.FLOAT, [1, anchors, 4]),
        helper.make_tensor_value_info(located["scores80"], onnx.TensorProto.FLOAT, [1, anchors, NUM_HEAD_CLASSES]),
    ])
    return extended.SerializeToString()


def _cuda_session(model: str | bytes, tf32: bool) -> tuple[Any, dict[str, Any]]:
    """A CUDA session as ``onnx_runtime.session.create_session`` makes it, with an explicit ``use_tf32``.

    ``preload_dlls`` first (D13), graph optimization ``ORT_ENABLE_ALL``, the options of
    ``onnx_runtime.providers.provider_options("cuda")``, the CPU provider second. ``use_tf32`` is "1" or
    "0" (the ``batch_tf32_check.py`` and ``rtmdet_nms_clamp_parity.py`` method). The script stops when
    the session does not run on CUDA or the effective ``use_tf32`` is not the requested value.
    """
    import onnxruntime as ort

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from onnx_runtime.providers import provider_options

    ort.preload_dlls()  # D13
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options = {**provider_options("cuda"), "use_tf32": "1" if tf32 else "0"}
    session = ort.InferenceSession(model, sess_options=session_options,
                                   providers=[("CUDAExecutionProvider", options), "CPUExecutionProvider"])
    providers = list(session.get_providers())
    effective = dict(session.get_provider_options().get("CUDAExecutionProvider", {}))
    if providers[0] != "CUDAExecutionProvider" or effective.get("use_tf32") != options["use_tf32"]:
        raise SystemExit(f"session: providers {providers}, use_tf32 {effective.get('use_tf32')!r}")
    return session, {"providers": providers, "cuda_provider_options": effective}


def _run_sdk(session: Any, located: dict[str, Any], inputs: np.ndarray) -> dict[str, Any]:
    names = ["dets", "labels", located["boxes"], located["scores80"]]
    input_name = session.get_inputs()[0].name
    dets, labels, boxes, scores80 = [], [], [], []
    for i in range(inputs.shape[0]):
        d, lab, b, s = session.run(names, {input_name: inputs[i:i + 1]})
        dets.append(d[0])
        labels.append(lab[0])
        boxes.append(b[0])
        scores80.append(s[0])
    s80 = np.stack(scores80)
    return {"dets": dets, "labels": labels, "boxes": np.stack(boxes), "scores": s80[..., 0].copy(), "scores80": s80}


def _run_ours(session: Any, inputs: np.ndarray, batch: int) -> dict[str, Any]:
    input_name = session.get_inputs()[0].name
    out_names = [o.name for o in session.get_outputs()]
    if out_names != ["boxes", "scores"]:
        raise SystemExit(f"our artifact outputs {out_names}, expected ['boxes', 'scores']")
    boxes, scores = [], []
    for start in range(0, inputs.shape[0], batch):
        b, s = session.run(out_names, {input_name: inputs[start:start + batch]})
        boxes.append(b)
        scores.append(s)
    return {"boxes": np.concatenate(boxes), "scores": np.concatenate(scores)}


def _f(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, np.integer)):
        return _f(value)
    return str(value)


def _nonfinite(array: np.ndarray) -> int:
    return int(np.size(array) - np.count_nonzero(np.isfinite(array)))


def compare_dense(a_boxes: np.ndarray, a_scores: np.ndarray, b_boxes: np.ndarray, b_scores: np.ndarray) -> dict[str, Any]:
    """Per-anchor differences of two dense outputs of the same images.

    ``|dbox|`` of an anchor is the max over its 4 coordinates of the absolute difference, in model-input
    pixels. The max and the p99 go over all images and all anchors. The ``scored`` values use only the
    anchors with a score >= 0.01 (or >= 0.3) on either side.
    """
    ab, bb = a_boxes.astype(np.float64), b_boxes.astype(np.float64)
    as_, bs = a_scores.astype(np.float64), b_scores.astype(np.float64)
    coord = np.abs(ab - bb)
    dbox = coord.max(-1)
    dscore = np.abs(as_ - bs)
    smax = np.maximum(as_, bs)
    i_box = np.unravel_index(int(np.nanargmax(dbox)), dbox.shape)
    i_score = np.unravel_index(int(np.nanargmax(dscore)), dscore.shape)
    out: dict[str, Any] = {
        "box_max": _f(np.nanmax(dbox)), "box_p99": _f(np.nanpercentile(dbox, 99)),
        "score_max": _f(np.nanmax(dscore)), "score_p99": _f(np.nanpercentile(dscore, 99)),
        "box_max_at": {"image": int(i_box[0]), "anchor": int(i_box[1]), "a": ab[i_box].tolist(),
                       "b": bb[i_box].tolist(), "a_score": _f(as_[i_box]), "b_score": _f(bs[i_box])},
        "score_max_at": {"image": int(i_score[0]), "anchor": int(i_score[1]),
                         "a": _f(as_[i_score]), "b": _f(bs[i_score])},
        "box_rel_max": _f(np.nanmax(coord / np.maximum(np.abs(ab), 1.0))),
        "bitwise_equal_fraction": {"boxes": _f(np.mean(a_boxes == b_boxes)), "scores": _f(np.mean(a_scores == b_scores))},
        "nonfinite": {"a_boxes": _nonfinite(a_boxes), "b_boxes": _nonfinite(b_boxes),
                      "a_scores": _nonfinite(a_scores), "b_scores": _nonfinite(b_scores)},
    }
    for label, thr in (("scored_001", SCORE_THR), ("scored_03", RTMLIB_THR)):
        mask = smax >= thr
        out[label] = {"anchors": int(mask.sum()),
                      "box_max": _f(dbox[mask].max()) if mask.any() else None,
                      "score_max": _f(dscore[mask].max()) if mask.any() else None}
    mag = np.abs(ab)
    out["box_max_by_coordinate"] = {}
    for low, high in COORD_BINS:
        mask = (mag >= low) & (mag < high)
        out["box_max_by_coordinate"][f"[{low:g},{high:g})"] = _f(coord[mask].max()) if mask.any() else None
    a_counts = (a_scores >= RTMLIB_THR).sum(1)
    b_counts = (b_scores >= RTMLIB_THR).sum(1)
    near = ((np.abs(as_ - RTMLIB_THR) <= NEAR_THR) | (np.abs(bs - RTMLIB_THR) <= NEAR_THR)).sum(1)
    out["count_ge_03"] = {"a": a_counts.tolist(), "b": b_counts.tolist(),
                          "equal_all": bool(np.array_equal(a_counts, b_counts)),
                          "max_abs_diff": int(np.abs(a_counts - b_counts).max()),
                          "near_threshold_anchors": near.tolist()}
    return out


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = NMS_IOU,
              score_thr: float = SCORE_THR) -> np.ndarray:
    """Greedy one-class NMS as ONNX NonMaxSuppression does it: score > score_thr, suppress IoU > iou_thr."""
    keep_mask = scores > score_thr
    idx = np.flatnonzero(keep_mask)
    if idx.size == 0:
        return idx
    order = idx[np.argsort(-scores[idx], kind="stable")]
    b = boxes[order].astype(np.float64)
    x1, y1 = np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3])
    x2, y2 = np.maximum(b[:, 0], b[:, 2]), np.maximum(b[:, 1], b[:, 3])
    area = (x2 - x1) * (y2 - y1)
    alive = np.ones(order.size, bool)
    keep = []
    for i in range(order.size):
        if not alive[i]:
            continue
        keep.append(order[i])
        rest = np.flatnonzero(alive[i + 1:]) + i + 1
        if rest.size == 0:
            break
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        union = area[i] + area[rest] - inter
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
        alive[rest[iou > iou_thr]] = False
    return np.asarray(keep, np.int64)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def compare_dets(a_dets: list[tuple[np.ndarray, np.ndarray]], b_dets: list[tuple[np.ndarray, np.ndarray]],
                 full_count: bool) -> dict[str, Any]:
    """Compare two lists (one item for each image) of (boxes [K, 4], scores [K]) after NMS.

    The count goes above 0.3 (score > 0.3). An image passes when the counts are equal, or when they
    differ by 1 and one box on either side has a score within 1e-3 of 0.3. The match is greedy in the
    score order of side a against the side-b boxes with score > 0.3 - 1e-3, at IoU >= 0.5.
    """
    per_image = []
    worst_iou_dist = 0.0
    worst_score = 0.0
    for (ab, as_), (bb, bs) in zip(a_dets, b_dets):
        na, nb = int((as_ > RTMLIB_THR).sum()), int((bs > RTMLIB_THR).sum())
        near = int((np.abs(as_ - RTMLIB_THR) <= NEAR_THR).sum() + (np.abs(bs - RTMLIB_THR) <= NEAR_THR).sum())
        ok = na == nb or (abs(na - nb) <= 1 and near > 0)
        a_sel = np.flatnonzero(as_ > RTMLIB_THR)
        a_sel = a_sel[np.argsort(-as_[a_sel], kind="stable")]
        b_sel = np.flatnonzero(bs > RTMLIB_THR - NEAR_THR)
        matched, unmatched_a = 0, 0
        iou_dist_max, score_diff_max = 0.0, 0.0
        if a_sel.size and b_sel.size:
            iou = _iou_matrix(ab[a_sel], bb[b_sel])
            used = np.zeros(b_sel.size, bool)
            for r in range(a_sel.size):
                cand = np.where(used, -1.0, iou[r])
                j = int(np.argmax(cand))
                if cand[j] >= MATCH_IOU:
                    used[j] = True
                    matched += 1
                    iou_dist_max = max(iou_dist_max, 1.0 - float(cand[j]))
                    score_diff_max = max(score_diff_max, abs(float(as_[a_sel[r]]) - float(bs[b_sel[j]])))
                else:
                    unmatched_a += 1
        else:
            unmatched_a = int(a_sel.size)
        worst_iou_dist = max(worst_iou_dist, iou_dist_max)
        worst_score = max(worst_score, score_diff_max)
        row = {"a_above_03": na, "b_above_03": nb, "near_threshold": near, "ok": ok, "matched": matched,
               "unmatched_a": unmatched_a, "max_iou_distance": iou_dist_max, "max_score_diff": score_diff_max}
        if full_count:
            row["a_above_001"] = int((as_ > SCORE_THR).sum())
            row["b_above_001"] = int((bs > SCORE_THR).sum())
        per_image.append(row)
    result = {"all_ok": all(r["ok"] for r in per_image),
              "count_max_abs_diff": max(abs(r["a_above_03"] - r["b_above_03"]) for r in per_image),
              "max_iou_distance": worst_iou_dist, "max_matched_score_diff": worst_score,
              "unmatched_a_total": sum(r["unmatched_a"] for r in per_image), "per_image": per_image}
    if full_count:
        result["full_count_equal_all"] = all(r["a_above_001"] == r["b_above_001"] for r in per_image)
        result["full_count_note"] = ("at 416 the pre-top-k k equals A; upstream keep_top_k 100 applies across all "
                                     "80 classes, ours has no cap")
    return result


def _host_dets(run: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for boxes, scores in zip(run["boxes"], run["scores"]):
        keep = nms_numpy(boxes, scores)
        out.append((boxes[keep], scores[keep]))
    return out


def _sdk_dets(run: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for dets, labels in zip(run["dets"], run["labels"]):
        rows = dets[labels == 0]
        out.append((rows[:, :4], rows[:, 4]))
    return out


def _class0_evidence(run: dict[str, Any]) -> dict[str, Any]:
    s80 = run["scores80"]
    top = s80.max(-1)
    arg = s80.argmax(-1)
    cls0 = s80[..., 0]
    per_image = []
    for i in range(s80.shape[0]):
        not0 = arg[i] != 0
        per_image.append({
            "argmax_not0_score_ge_001": int((not0 & (top[i] >= SCORE_THR)).sum()),
            "argmax_not0_score_ge_03": int((not0 & (top[i] >= RTMLIB_THR)).sum()),
            "argmax_not0_and_class0_ge_001": int((not0 & (cls0[i] >= SCORE_THR)).sum()),
            "max_score_where_argmax_not0": _f(top[i][not0].max()) if not0.any() else None,
            "class0_lt_001_but_max_ge_001": int(((cls0[i] < SCORE_THR) & (top[i] >= SCORE_THR)).sum()),
            "sdk_dets_labels_not0": int((run["labels"][i] != 0).sum()),
            "sdk_dets_labels_not0_max_score": _f(run["dets"][i][run["labels"][i] != 0, 4].max())
            if (run["labels"][i] != 0).any() else None,
            "sdk_dets_total": int(run["labels"][i].size),
        })
    return {
        "source": "onnx_sdk pre-NMS Mul tensor [1, A, 80], TF32 off",
        "max_score_classes_1_79": _f(s80[..., 1:].max()),
        "totals": {k: sum(r[k] for r in per_image) for k in (
            "argmax_not0_score_ge_001", "argmax_not0_score_ge_03", "argmax_not0_and_class0_ge_001",
            "class0_lt_001_but_max_ge_001", "sdk_dets_labels_not0")},
        "per_image": per_image,
    }


def _short(cmp: dict[str, Any]) -> dict[str, Any]:
    keys = ("box_max", "box_p99", "score_max", "score_p99", "bitwise_equal_fraction", "nonfinite")
    out = {k: cmp[k] for k in keys}
    out["count_ge_03_equal_all"] = cmp["count_ge_03"]["equal_all"]
    return out


def _parity_size(code: str, zip_path: Path, artifacts_dir: Path, inputs: np.ndarray) -> dict[str, Any]:
    name, _zip_name, hw, expected = SIZES[code]
    print(f"== {code} ({name}) {hw}x{hw}", flush=True)
    zip_sha = _sha256_file(zip_path)
    if zip_sha != expected:
        raise SystemExit(f"{zip_path}: SHA-256 {zip_sha} is not the expected {expected}. Stop.")
    with zipfile.ZipFile(zip_path) as archive:
        member = next(i.filename for i in archive.infolist() if i.filename.endswith(".onnx"))
        model_bytes = archive.read(member)
    sdk_model = onnx.load_from_string(model_bytes)
    located = _sdk_locate(sdk_model, hw)
    if located["anchors"] != _anchors(hw):
        raise SystemExit(f"{code}: anchors {located['anchors']} != {_anchors(hw)}")
    extended = _sdk_extended(sdk_model, located)
    record: dict[str, Any] = {
        "upstream_name": name, "input_hw": [hw, hw], "anchors": located["anchors"],
        "onnx_sdk": {"zip": str(zip_path), "zip_sha256": zip_sha, "end2end_sha256": _sha256_bytes(model_bytes),
                     "locator": located},
    }

    runs: dict[str, dict[str, Any]] = {}
    sessions_info: dict[str, Any] = {}

    def run_graph(label: str, model: str | bytes, fn) -> None:
        result = {}
        for run_name, tf32 in (("on1", True), ("on2", True), ("off", False)):
            session, info = _cuda_session(model, tf32)
            sessions_info.setdefault(label, {})[run_name] = info["cuda_provider_options"].get("use_tf32")
            fn(session)  # warm-up run on the first image block
            result[run_name] = fn(session)
            del session
        runs[label] = result

    t0 = time.time()
    run_graph("sdk", extended, lambda s: _run_sdk(s, located, inputs))
    artifacts: dict[str, Any] = {}
    for precision in PRECISIONS:
        for batch in BATCHES:
            path = artifacts_dir / f"yolox-person-{code}_b{batch}_{precision}.onnx"
            if not path.is_file():
                raise SystemExit(f"{path} is missing")
            artifacts[f"{precision}_b{batch}"] = {"path": str(path), "sha256": _sha256_file(path)}
            run_graph(f"{precision}_b{batch}", str(path), lambda s, b=batch: _run_ours(s, inputs, b))
    record["artifacts"] = artifacts
    record["sessions_use_tf32"] = sessions_info
    record["run_seconds"] = round(time.time() - t0, 1)

    # Noise floor: run to run with TF32 on (two sessions), and TF32 on against TF32 off.
    noise: dict[str, Any] = {}
    for label, result in runs.items():
        noise[label] = {
            "tf32_on_run1_vs_run2": _short(compare_dense(result["on1"]["boxes"], result["on1"]["scores"],
                                                         result["on2"]["boxes"], result["on2"]["scores"])),
            "tf32_on_vs_off": _short(compare_dense(result["on1"]["boxes"], result["on1"]["scores"],
                                                   result["off"]["boxes"], result["off"]["scores"])),
        }
    record["noise_floor"] = noise

    # Parity against onnx_sdk: b1, one image at a time. Gate TF32 off; info TF32 on.
    parity: dict[str, Any] = {}
    sdk = runs["sdk"]
    for precision in PRECISIONS:
        ours = runs[f"{precision}_b1"]
        entry: dict[str, Any] = {}
        for mode, ours_key, sdk_key in (("tf32_off", "off", "off"), ("tf32_on", "on1", "on1")):
            dense = compare_dense(sdk[sdk_key]["boxes"], sdk[sdk_key]["scores"],
                                  ours[ours_key]["boxes"], ours[ours_key]["scores"])
            dense["nms_vs_sdk_labels0"] = compare_dets(_sdk_dets(sdk[sdk_key]), _host_dets(ours[ours_key]),
                                                      full_count=hw == 416)
            entry[mode] = dense
        parity[f"{precision}_b1_vs_sdk"] = entry
    record["parity_vs_sdk"] = parity

    # Batch independence: b2 and b3 rows against b1 of the same images.
    batch_ind: dict[str, Any] = {}
    for precision in PRECISIONS:
        ref = runs[f"{precision}_b1"]
        for batch in BATCHES[1:]:
            cur = runs[f"{precision}_b{batch}"]
            batch_ind[f"{precision}_b{batch}_vs_b1"] = {
                mode: _short(compare_dense(ref[k]["boxes"], ref[k]["scores"], cur[k]["boxes"], cur[k]["scores"]))
                for mode, k in (("tf32_off", "off"), ("tf32_on", "on1"))
            }
    record["batch_independence"] = batch_ind

    # fp16 against fp32 at each batch.
    fp16: dict[str, Any] = {}
    for batch in BATCHES:
        a, b = runs[f"fp32_b{batch}"], runs[f"fp16_b{batch}"]
        entry = {}
        for mode, k in (("tf32_off", "off"), ("tf32_on", "on1")):
            dense = compare_dense(a[k]["boxes"], a[k]["scores"], b[k]["boxes"], b[k]["scores"])
            dense["nms_fp16_vs_fp32"] = compare_dets(_host_dets(a[k]), _host_dets(b[k]), full_count=False)
            entry[mode] = dense
        entry["fp16_nonfinite_all_runs"] = {
            r: {"boxes": _nonfinite(b[r]["boxes"]), "scores": _nonfinite(b[r]["scores"]),
                "max_abs_box": _f(np.nanmax(np.abs(b[r]["boxes"])))} for r in ("on1", "on2", "off")}
        fp16[f"b{batch}"] = entry
    record["fp16_vs_fp32"] = fp16

    record["class0_evidence"] = _class0_evidence(sdk["off"])

    # Weight identity of plan section 6.2 on our published fp32 b1 artifact (the inspect code).
    print("   weight identity", flush=True)
    wid = _weight_identity(Graph(sdk_model), Graph(onnx.load(artifacts["fp32_b1"]["path"])))
    record["weight_identity"] = {k: v for k, v in wid.items() if k != "nearest_unmatched"}
    record["weight_identity"]["nearest_unmatched"] = {
        k: v for k, v in wid["nearest_unmatched"].items() if k != "worst_20"}
    record["weight_identity"]["nearest_unmatched"]["worst_5"] = wid["nearest_unmatched"]["worst_20"][:5]
    for pairs in record["weight_identity"]["head_convs"].values():
        pairs["pairs"] = [{k: v for k, v in p.items()} for p in pairs["pairs"]]

    record["plan_proposal_check"] = _proposal_check(record)
    return record


def _proposal_check(record: dict[str, Any]) -> dict[str, Any]:
    """The measured values against the proposed limits of plan section 6.3 items 6, 6a and 7 (not a gate)."""
    p = record["parity_vs_sdk"]["fp32_b1_vs_sdk"]["tf32_off"]
    item6 = {
        "score_max_le_1e-4": p["score_max"] <= 1e-4 if isinstance(p["score_max"], float) else False,
        "box_max_le_0.05px": p["box_max"] <= 0.05 if isinstance(p["box_max"], float) else False,
        "count_ge_03_equal_each_image": p["count_ge_03"]["equal_all"],
        "nms_labels0_band": p["nms_vs_sdk_labels0"]["all_ok"],
    }
    item6a = {k: (v["tf32_off"]["score_max"] <= 1e-5) for k, v in record["batch_independence"].items()}
    item7 = {}
    for batch, entry in record["fp16_vs_fp32"].items():
        off = entry["tf32_off"]
        item7[batch] = {
            "count_ge_03_diff_le_1": off["count_ge_03"]["max_abs_diff"] <= 1,
            "no_inf_nan": all(v["boxes"] == 0 and v["scores"] == 0 for v in entry["fp16_nonfinite_all_runs"].values()),
        }
    return {"item6": item6, "item6a_score_le_1e-5": item6a, "item7": item7}


def _gpu_name() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if value == 0:
        return "0"
    return f"{value:.{digits}e}"


def _print_summary(result: dict[str, Any]) -> None:
    head = (f"{'size':4s} {'cmp':26s} {'mode':8s} {'max|db|':>9s} {'p99|db|':>9s} {'max|ds|':>9s} "
            f"{'p99|ds|':>9s} {'n>=0.3 eq':>9s} {'NMS ok':>6s} {'maxIoUd':>9s} {'nonfin':>6s}")
    print(head)
    print("-" * len(head))
    for code, rec in result["sizes"].items():
        rows = []
        for prec in PRECISIONS:
            for mode in ("tf32_off", "tf32_on"):
                rows.append((f"{prec} b1 vs onnx_sdk", mode, rec["parity_vs_sdk"][f"{prec}_b1_vs_sdk"][mode],
                             rec["parity_vs_sdk"][f"{prec}_b1_vs_sdk"][mode]["nms_vs_sdk_labels0"]))
        for key, entry in rec["batch_independence"].items():
            rows.append((key.replace("_", " "), "tf32_off", entry["tf32_off"], None))
        for batch, entry in rec["fp16_vs_fp32"].items():
            rows.append((f"fp16 vs fp32 {batch}", "tf32_off", entry["tf32_off"], entry["tf32_off"]["nms_fp16_vs_fp32"]))
        for label, mode, d, nms in rows:
            eq = d["count_ge_03"]["equal_all"] if "count_ge_03" in d else d["count_ge_03_equal_all"]
            nonfin = sum(d["nonfinite"].values())
            print(f"{code:4s} {label:26s} {mode:8s} {_fmt(d['box_max']):>9s} {_fmt(d['box_p99']):>9s} "
                  f"{_fmt(d['score_max']):>9s} {_fmt(d['score_p99']):>9s} {str(eq):>9s} "
                  f"{(str(nms['all_ok']) if nms else '-'):>6s} {(_fmt(nms['max_iou_distance']) if nms else '-'):>9s} "
                  f"{nonfin:>6d}")
    print()
    print("noise floor (max|dbox| px / max|dscore|): TF32-on run1 vs run2 | TF32 on vs off")
    for code, rec in result["sizes"].items():
        for label, n in rec["noise_floor"].items():
            a, b = n["tf32_on_run1_vs_run2"], n["tf32_on_vs_off"]
            print(f"  {code} {label:8s} {_fmt(a['box_max'])} / {_fmt(a['score_max'])} | "
                  f"{_fmt(b['box_max'])} / {_fmt(b['score_max'])}")
    print()
    print("class-0 evidence (TF32 off, onnx_sdk 80-class tensor) and weight identity:")
    for code, rec in result["sizes"].items():
        t = rec["class0_evidence"]["totals"]
        w = rec["weight_identity"]
        heads = {k: v["all_equal"] for k, v in w["head_convs"].items()}
        print(f"  {code}: argmax!=0 at >=0.01 {t['argmax_not0_score_ge_001']}, at >=0.3 "
              f"{t['argmax_not0_score_ge_03']}, sdk dets label!=0 {t['sdk_dets_labels_not0']}, "
              f"max cls1-79 {_fmt(rec['class0_evidence']['max_score_classes_1_79'])} | weights exact "
              f"{w['exact_matched']}/{w['sdk_initializers']}, nearest max|d| "
              f"{w['nearest_unmatched']['max_abs_diff']}, head equal {heads}")


def cmd_parity(args: argparse.Namespace) -> int:
    import cv2
    import onnxruntime as ort

    out_dir = _outside_repo(Path(args.out), "--out")
    work_dir = _outside_repo(Path(args.work_dir) if args.work_dir else out_dir / "work", "--work-dir")
    out_file = out_dir / "parity.json"
    if out_file.exists() and not args.force:
        raise SystemExit(f"{out_file} exists. The script does not overwrite it. Use --force.")
    codes = [ALIASES[s.strip().lower()] for s in (args.sizes.split(",") if args.sizes else SIZES)]
    artifacts_dir = Path(args.artifacts_dir).resolve() if args.artifacts_dir else ARTIFACTS_DIR
    coco_root = Path(args.coco_root).resolve() if args.coco_root else DEFAULT_COCO_ROOT.resolve()
    images_dir = coco_root / IMAGES_RELATIVE
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = _locate_zips(Path(args.zips_dir).resolve() if args.zips_dir else None, work_dir.resolve())

    images = []
    for name in PARITY_IMAGES:
        path = images_dir / name
        images.append({"file_name": name, "sha256": _sha256_file(path), "bgr": _load_bgr(path)})

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sizes: dict[str, Any] = {}
    preprocess_records: dict[str, Any] = {}
    for code in codes:
        hw = SIZES[code][2]
        if hw not in preprocess_records:
            pre = [preprocess(img["bgr"], hw) for img in images]
            preprocess_records[hw] = {"inputs": np.stack([p[0] for p in pre]), "meta": [p[1] for p in pre]}
        sizes[code] = _parity_size(code, zips[code], artifacts_dir, preprocess_records[hw]["inputs"])

    result = {
        "script": "notes/decisions/scripts/yolox_onnx_sdk_parity.py",
        "script_sha256": _sha256_file(Path(__file__)),
        "subcommand": "parity",
        "command": " ".join(["uv run python", "notes/decisions/scripts/yolox_onnx_sdk_parity.py", *sys.argv[1:]]),
        "argv": sys.argv,
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"python": sys.version.split()[0], "onnxruntime": ort.__version__, "onnx": onnx.__version__,
                     "numpy": np.__version__, "opencv": cv2.__version__},
        "gpu": _gpu_name(),
        "provider": "CUDAExecutionProvider, onnx_runtime.providers.provider_options('cuda') + use_tf32, "
                    "ORT_ENABLE_ALL, ort.preload_dlls() first",
        "runs": "each graph: TF32 on in two sessions (on1, on2), TF32 off in one session (off); one warm-up "
                "pass before each measured pass. Gate comparisons use off; on1 is recorded as info.",
        "preprocess": {"rule": "keep-ratio resize with one ratio min(H/h, W/w), cv2.INTER_LINEAR, top-left paste "
                               "on a 114 canvas, BGR, no mean or std, CHW float32",
                       "rounding": RESIZE_ROUNDING,
                       "per_input_size": {str(hw): r["meta"] for hw, r in preprocess_records.items()}},
        "images": {"coco_split": "val2017", "images_dir": str(images_dir),
                   "list": [{"file_name": i["file_name"], "sha256": i["sha256"], "hw": list(i["bgr"].shape[:2])}
                            for i in images],
                   "batches": {f"b{b}": [list(PARITY_IMAGES[s:s + b]) for s in range(0, len(PARITY_IMAGES), b)]
                               for b in BATCHES}},
        "definitions": {
            "dbox": "per anchor: max over the 4 coordinates of |a - b|, model-input pixels",
            "dscore": "per anchor: |a - b| of the class-0 score",
            "count_ge_03": "anchors with score >= 0.3, per image",
            "nms": "upstream: dets rows with labels == 0; ours: numpy greedy NMS, class 0, score > 0.01, "
                   "suppress IoU > 0.65, no cap; count: score > 0.3; band: +-1 when a box scores within 1e-3 "
                   "of 0.3; match: greedy, IoU >= 0.5",
        },
        "sizes": sizes,
    }
    out_file.write_text(json.dumps(result, indent=1, default=_f) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(f"script sha256 {result['script_sha256']}")
    _print_summary(result)
    return 0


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
    p_parity = sub.add_parser("parity", help="the parity check of plan section 6.2 (entry 0059)")
    p_parity.add_argument("--zips-dir", help="folder with the six onnx_sdk zips (searched recursively)")
    p_parity.add_argument("--work-dir", help="work folder outside the repository (default <out>/work)")
    p_parity.add_argument("--artifacts-dir", help=f"our published artifacts (default {ARTIFACTS_DIR})")
    p_parity.add_argument("--coco-root", help=f"the COCO val2017 root (default {DEFAULT_COCO_ROOT})")
    p_parity.add_argument("--sizes", help="comma list of size codes (default all six)")
    p_parity.add_argument("--out", required=True, help="output folder outside the repository")
    p_parity.add_argument("--force", action="store_true", help="replace an existing parity.json")
    p_parity.set_defaults(func=cmd_parity)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
