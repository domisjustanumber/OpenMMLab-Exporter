"""Write the sidecar of each family in its folder of the export root (ADR-EJF8).

    uv run python -m openmmlab_exporter.sidecar.writer <export root> <published batch> [<family> ...]

``published`` in ``lineage.json`` is true for the files of the published batch, and false for the
other verification batches. The batch-conversion verdict decides the batch: ``converts`` gives 3.
The family fields come from ``families/<family>/sidecar.py``, with the score map of each size of a
SimCC family (``SCORE_MAPS``, ADR-SW09). The input name and dtypes and the output names, dtypes and
shapes come from the published ONNX files. Then ``sidecar_refs.py --write`` and ``--check`` fill and
check the hashes. The sidecar and the lineage change only when the check passes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import onnx

from openmmlab_exporter import lineage
from openmmlab_exporter.families import FAMILIES, adapter, sidecar_path, sidecar_values
from openmmlab_exporter.repo import Quoted, specs, write_text, yaml_text

SCHEMA_VERSION = "2.0.0-alpha.2"  # the current version of model-sidecars in formats.toml of skellyspecs
SOURCE = {"name": "openmmlab-exporter", "version": "1.2.0-alpha.1"}
# The batching block of each batch that can be the published form.
BATCHING = {1: {"batch": 1}, 3: {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}}
DTYPES = {onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.FLOAT16: "float16", onnx.TensorProto.UINT8: "uint8"}


def _tensor(value) -> tuple[str, list[int]]:
    t = value.type.tensor_type
    return DTYPES[t.elem_type], [d.dim_value if d.HasField("dim_value") else -1 for d in t.shape.dim]


def _signature(graphs: dict) -> tuple[str, dict, dict]:
    """The input name, the dtypes of the input and of each output for each precision. Each size must give the same values."""
    found: dict = {}
    for (size, precision), graph in graphs.items():
        (input_value,) = graph.input
        names = input_value.name, _tensor(input_value)[0], {o.name: _tensor(o)[0] for o in graph.output}
        if found.setdefault(precision, names) != names:
            raise ValueError(f"{size} {precision}: the inputs or the outputs differ from the other sizes")
    (name, _, outputs), *_ = found.values()
    return name, {p: dtype for p, (_, dtype, _) in found.items()}, {o: {p: d[o] for p, (_, _, d) in found.items()} for o in outputs}


def build(values, family, folder: Path, records: list[dict]) -> dict:
    """The sidecar mapping of one family, before the hashes: ``values`` of the adapter, ``family`` of its ``sidecar`` module."""
    records = [r for r in records if r["published"]]
    (batch,) = {r["batch"] for r in records}
    if family.SCORE_MAPS and family.SCORE_MAPS.keys() != values.SIZES.keys():
        raise ValueError(f"{values.MODEL_ID}: SCORE_MAPS needs each size, and no other")
    graphs = {(r["size"], r["precision"]): onnx.load(str(folder / r["file"]), load_external_data=False).graph for r in records}
    input_name, input_dtype, outputs = _signature(graphs)

    sizes = {}
    for size in values.SIZES:
        files = {r["precision"]: {"filename": r["file"]} for r in records if r["size"] == size}
        graph = graphs[size, next(iter(files))]
        shape = _tensor(graph.input[0])[1]
        sizes[size] = {
            "input": {"shape": [-1, *shape[1:]], "resize": {"target_size": shape[2:4]}},
            "onnx": {"precision_artifacts": files, "output_shapes": [_tensor(o)[1] for o in graph.output]},
        }
        if family.SCORE_MAPS:
            sizes[size]["score_map"] = {**family.SCORE_MAPS[size], "fit": family.SCORE_FIT}

    return {
        "schema_version": Quoted(SCHEMA_VERSION),
        "source": SOURCE,
        "model_id": values.MODEL_ID,
        "display_name": family.DISPLAY_NAME,
        "role": family.ROLE,
        "license": family.LICENSE,
        "input": {"name": input_name, "dtype": input_dtype, **family.INPUT},
        "batching": BATCHING[batch],
        "outputs": [{"name": n, "dtype": d, "semantic": family.OUTPUT_SEMANTICS[n]} for n, d in outputs.items()],
        **family.BLOCKS,
        "sizes": sizes,
    }


def write(root: Path, batch: int, families=FAMILIES) -> list[Path]:
    """Mark the published files, then write and hash the sidecar of each family. Return the paths."""
    if batch not in BATCHING:
        raise ValueError(f"the published batch is one of {[*BATCHING]}, not {batch}")
    refs_tool, paths = specs() / "tools/sidecar_refs.py", []
    for name in families:
        values = adapter(name)
        path = sidecar_path(root, values)
        records, new = lineage.with_published(path.parent, batch), path.with_suffix(".new.yaml")
        # The check runs before the replace, so a failure keeps the last good sidecar and its lineage.
        try:
            write_text(new, "---\n" + yaml_text(build(values, sidecar_values(name), path.parent, records), width=120))
            for flag in ("--write", "--check"):
                subprocess.run([sys.executable, str(refs_tool), flag, str(new)], check=True)
            new.replace(path)
        finally:
            new.unlink(missing_ok=True)
        lineage.save(path.parent, records)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:] or FAMILIES):
        print(p)
