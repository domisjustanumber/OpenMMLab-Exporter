"""The tracked sidecars of `exports/` load in skellytracker, and name the files of their lineage. No test needs an ONNX file."""

import pytest
import yaml
from skellytracker.core.detectors.catalog import load_detector_sidecar

from openmmlab_exporter import lineage
from openmmlab_exporter.export import chain
from openmmlab_exporter.families import FAMILIES, adapter, sidecar_path, sidecar_values
from openmmlab_exporter.repo import PYPROJECT, REPO
from openmmlab_exporter.sidecar.writer import SCHEMA_VERSION, SOURCE


def test_the_source_version_is_the_package_version() -> None:
    assert SOURCE["version"] == PYPROJECT["project"]["version"]


@pytest.mark.parametrize("name", FAMILIES)
def test_the_sidecar_loads_and_names_the_published_files(name: str) -> None:
    path = sidecar_path(REPO / "exports", adapter(name))
    sidecar = load_detector_sidecar(f"{name}@{SOURCE['name']}=={SOURCE['version']}", REPO / "exports")
    assert sidecar.schema_version == SCHEMA_VERSION
    text = path.read_text(encoding="utf-8")
    assert all((record["sha256"] in text) == record["published"] for record in lineage.decided(path.parent))


@pytest.mark.parametrize("name", FAMILIES)
def test_the_values_of_the_sidecar_and_of_the_lineage_are_those_of_the_code(name: str) -> None:
    """The other values come from the ONNX files, which git does not hold."""
    values, family = adapter(name), sidecar_values(name)
    path = sidecar_path(REPO / "exports", values)
    sidecar = yaml.safe_load(path.read_text(encoding="utf-8"))
    from_the_code = {"model_id": values.MODEL_ID, "display_name": family.DISPLAY_NAME, "role": family.ROLE, "license": family.LICENSE, **family.BLOCKS}
    assert {k: sidecar[k] for k in from_the_code} == from_the_code
    assert {k: v for k, v in sidecar["input"].items() if k not in ("name", "dtype")} == family.INPUT
    assert {o["name"]: o["semantic"] for o in sidecar["outputs"]} == family.OUTPUT_SEMANTICS
    maps = {size: {**score_map, "fit": family.SCORE_FIT} for size, score_map in family.SCORE_MAPS.items()}
    assert {size: entry["score_map"] for size, entry in sidecar["sizes"].items() if "score_map" in entry} == maps
    assert sidecar["sizes"].keys() == values.SIZES.keys()
    for record in lineage.decided(path.parent):
        size = values.SIZES[record["size"]]
        assert (record["config"], record["checkpoint_url"], record["checkpoint_sha256"]) == (
            size["config"], values.WEIGHTS_URL + size["checkpoint"], size["sha256"]), record["file"]
        assert record["graph_changes"] == [{"entry": k, "change": v} for k, v in values.GRAPH_CHANGES.items()]
        settings = (record["fp16_conversion"] or {}).get("settings")
        assert settings == (chain.fp16_settings(values, record["size"]) if record["precision"] == "fp16" else None), record["file"]
