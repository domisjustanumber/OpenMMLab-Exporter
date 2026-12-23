"""Check the dependency rules of pyproject.toml (exporter guide, phase 1, gate 1).

- requires-python is exactly ==3.13.18.
- Each dependency has an exact pin (==), except skellytracker, which is a git source at a full commit SHA.
- No onnxruntime* dependency: skellytracker brings ONNX Runtime.
"""

import re
import tomllib
from pathlib import Path

PYPROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))


def _all_dependencies() -> list[str]:
    deps = list(PYPROJECT["project"]["dependencies"])
    for group in PYPROJECT.get("dependency-groups", {}).values():
        deps.extend(group)
    return deps


def test_python_is_exact() -> None:
    assert PYPROJECT["project"]["requires-python"] == "==3.13.18"


def test_each_dependency_has_an_exact_pin() -> None:
    sources = PYPROJECT["tool"]["uv"]["sources"]
    for dep in _all_dependencies():
        name = dep.split("==")[0]
        assert "==" in dep or name in sources, dep
        assert not any(op in dep for op in (">", "<", "~", "!")), dep


def test_skellytracker_is_pinned_to_a_full_commit() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", PYPROJECT["tool"]["uv"]["sources"]["skellytracker"]["rev"])


def test_no_onnxruntime_dependency() -> None:
    assert not [d for d in _all_dependencies() if d.lower().startswith("onnxruntime")]
