"""The tracked pipeline files are the output of the code, and they name the tracked sidecars (ADR-02KE)."""

from pathlib import Path

import pytest
import yaml
from skellytracker.core.pipelines import load_pipeline

from openmmlab_exporter import pipelines

EXPORTS = Path(__file__).parents[1] / "exports"


@pytest.mark.parametrize("family", pipelines.PIPELINES)
def test_file_is_the_output_of_the_code(family):
    path = EXPORTS / "pipelines" / f"{pipelines.PIPELINES[family].pipeline_id}.pipeline.yaml"
    content = path.read_text(encoding="utf-8")
    assert content == pipelines.text(EXPORTS, family)
    assert "rtmw" not in content.replace("yolox-rtmw-wholebody", "").lower()  # each value of RTMW is replaced
    nodes = yaml.safe_load(content)["nodes"]
    refs = [r for n in nodes for r in (n["inputs"].values() if isinstance(n["inputs"], dict) else n["inputs"])]
    assert {r.split(".")[0] for r in refs} <= {n["id"] for n in nodes} | {"frame"}
    assert load_pipeline(path, user_root=EXPORTS).pipeline_id == pipelines.PIPELINES[family].pipeline_id
