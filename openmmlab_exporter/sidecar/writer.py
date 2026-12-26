"""Write the sidecar of each family in its folder of the export root (ADR-EJF8).

    uv run python -m openmmlab_exporter.sidecar.writer <export root> <published batch>

The command first sets ``published`` in each ``lineage.json``: true for the files of the published
batch, false for the other verification batches. The batch-conversion verdict decides the batch:
``converts`` gives 3. The family fields come from ``families/<family>/sidecar.py``, with the score
map of each size of a SimCC family (``SCORE_MAPS``, ADR-SW09). The input name and dtypes and the
output names, dtypes and shapes come from the published ONNX files. Then ``sidecar_refs.py
--write`` and ``--check`` fill and check the hashes.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import onnx
import yaml

from openmmlab_exporter.families import FAMILIES, package_name
from openmmlab_exporter.sidecar import SPECS

SCHEMA_VERSION = "2.0.0-alpha.2"  # the current version of model-sidecars in formats.toml of skellyspecs
SOURCE = {"name": "openmmlab-exporter", "version": "1.2.0-alpha.1"}
REFS_TOOL = SPECS / "tools/sidecar_refs.py"
DTYPES = {onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.FLOAT16: "float16", onnx.TensorProto.UINT8: "uint8"}


class _Dumper(yaml.SafeDumper):
    """Block style, with no YAML alias; ``schema_version`` stays a quoted string."""

    def ignore_aliases(self, data) -> bool:
        return True


class _Quoted(str):
    pass


_Dumper.add_representer(_Quoted, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style='"'))


def _tensor(value) -> tuple[str, list[int]]:
    t = value.type.tensor_type
    return DTYPES[t.elem_type], [d.dim_value if d.HasField("dim_value") else -1 for d in t.shape.dim]


def published(folder: Path) -> list[dict]:
    """The lineage records with ``published: true``. Each must be in the lineage of the folder."""
    records = json.loads((folder / "lineage.json").read_text(encoding="utf-8"))["files"]
    if any(r["published"] is None for r in records):
        raise ValueError(f"{folder}: a lineage record has published null; run the batch-conversion check first")
    return [r for r in records if r["published"]]


def mark_published(folder: Path, batch: int) -> None:
    """Set ``published`` of each lineage record of the folder: true for ``batch``, false for the other batches."""
    path = folder / "lineage.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for record in data["files"]:
        record["published"] = record["batch"] == batch
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def build(adapter, family, folder: Path, score_maps: dict | None = None) -> dict:
    """The sidecar mapping of one family, before the hashes. ``score_maps`` replaces ``SCORE_MAPS`` (the fit run only)."""
    records = published(folder)
    batches = {r["batch"] for r in records}
    if len(batches) != 1 or batches.pop() not in (1, 3):
        raise ValueError(f"{folder}: the published files need one batch, 3 or 1")
    batch = records[0]["batch"]
    graphs = {(r["size"], r["precision"]): onnx.load(str(folder / r["file"]), load_external_data=False).graph for r in records}
    first = next(iter(graphs.values()))
    (input_value,) = first.input
    input_dtype, outputs = {}, {o.name: {} for o in first.output}
    for (size, precision), graph in graphs.items():
        input_dtype[precision] = _tensor(graph.input[0])[0]
        for o in graph.output:
            outputs[o.name][precision] = _tensor(o)[0]
    score_maps = getattr(family, "SCORE_MAPS", {}) if score_maps is None else score_maps

    sizes = {}
    for size in adapter.SIZES:
        graph = next(g for (s, _), g in graphs.items() if s == size)
        shape = _tensor(graph.input[0])[1]
        entry = {
            "input": {"shape": [-1, *shape[1:]], "resize": {"target_size": shape[2:4]}},
            "onnx": {
                "precision_artifacts": {r["precision"]: {"filename": r["file"]} for r in records if r["size"] == size},
                "output_shapes": [_tensor(o)[1] for o in graph.output],
            },
        }
        if size in score_maps:
            entry["score_map"] = {**score_maps[size], "fit": dict(family.SCORE_FIT)}
        sizes[size] = entry

    sidecar = {
        "schema_version": _Quoted(SCHEMA_VERSION),
        "source": dict(SOURCE),
        "model_id": adapter.MODEL_ID,
        "display_name": family.DISPLAY_NAME,
        "role": list(family.ROLE),
        "license": family.LICENSE,
        "input": {"name": input_value.name, "dtype": input_dtype, **family.INPUT},
        "batching": {"batch": batch, **({"batch_conversion": {"profile_id": "static-batch-v1"}} if batch == 3 else {})},
        "outputs": [{"name": n, "dtype": d, "semantic": family.OUTPUT_SEMANTICS[n]} for n, d in outputs.items()],
    }
    if "object_detector" in family.ROLE:
        sidecar["object"] = family.OBJECT
    if "keypoint_detector" in family.ROLE:
        sidecar["keypoint"] = family.keypoint_block()
    sidecar["sizes"] = sizes
    return sidecar


def write(root: Path, batch: int | None = None, score_maps: dict | None = None, families=FAMILIES) -> list[Path]:
    """Write and hash the sidecar of each family. Return the paths. ``batch`` first marks the published files."""
    paths = []
    for name in families:
        adapter = importlib.import_module(package_name(name))
        family = importlib.import_module(package_name(name) + ".sidecar")
        folder = root / adapter.FOLDER
        if batch is not None:
            mark_published(folder, batch)
        path = folder / f"{adapter.MODEL_ID}.yaml"
        text = "---\n" + yaml.dump(build(adapter, family, folder, score_maps), Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)
        path.write_text(text, encoding="utf-8", newline="\n")
        for flag in ("--write", "--check"):
            subprocess.run([sys.executable, str(REFS_TOOL), flag, str(path)], check=True)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), int(sys.argv[2]), families=sys.argv[3:] or FAMILIES):
        print(p)
