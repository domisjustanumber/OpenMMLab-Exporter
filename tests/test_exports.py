"""The tracked sidecars of `exports/` load in skellytracker, and name the files of their lineage. No test needs an ONNX file."""

import pytest
from skellytracker.core.detectors.catalog import load_detector_sidecar

from openmmlab_exporter import lineage
from openmmlab_exporter.families import FAMILIES, adapter, sidecar_path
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
