"""The tracked sidecars of `exports/` load in skellytracker, and name the files of their lineage. No test needs an ONNX file."""

import importlib
import json
import tomllib
from pathlib import Path

import pytest
from skellytracker.core.detectors.catalog import load_detector_sidecar

from openmmlab_exporter.families import FAMILIES, package_name
from openmmlab_exporter.sidecar.writer import SCHEMA_VERSION, SOURCE

ROOT = Path(__file__).parents[1]


def test_the_source_version_is_the_package_version() -> None:
    assert SOURCE["version"] == tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


@pytest.mark.parametrize("name", FAMILIES)
def test_the_sidecar_loads_and_names_the_published_files(name: str) -> None:
    adapter = importlib.import_module(package_name(name))
    sidecar = load_detector_sidecar(f"{adapter.MODEL_ID}@{SOURCE['name']}=={SOURCE['version']}", ROOT / "exports")
    assert sidecar.schema_version == SCHEMA_VERSION
    records = json.loads((ROOT / "exports" / adapter.FOLDER / "lineage.json").read_text(encoding="utf-8"))["files"]
    text = (ROOT / "exports" / adapter.FOLDER / f"{adapter.MODEL_ID}.yaml").read_text(encoding="utf-8")
    assert all((record["sha256"] in text) == record["published"] for record in records)
