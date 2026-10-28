"""Static import-boundary scans for the generic packages and the benchmark scorer."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
GENERIC_PACKAGES = ("report_core", "onnx_runtime", "onnx_convert")
BANNED_IN_GENERIC = {"skellybench", "torch", "torchvision", "exporter", "rtmdet_person", "rtmw", "rtmo", "rtmpose",
                     "dwpose", "yolox_person"}
ADAPTER_PACKAGES = ("rtmdet_person", "rtmw", "rtmo", "rtmpose", "dwpose", "yolox_person")
BANNED_IN_ADAPTER = {"pipeline", "onnx_runtime", "onnxruntime", "skellybench", "torch", "torchvision", "faster_coco_eval"}
HOST_TORCH_FREE = ("pipeline", "report_core", "onnx_runtime", "onnx_convert", *ADAPTER_PACKAGES)
SKIPPED_DIRS = {".venv", ".git", "build", "exports", "plans", "__pycache__", ".claude", "node_modules"}


def _imports(source_file: Path) -> set[str]:
    tree = ast.parse(source_file.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    return imported


@pytest.mark.parametrize("package", GENERIC_PACKAGES)
def test_generic_package_imports_no_family_or_framework_code(package: str) -> None:
    sources = sorted((REPO / package).glob("*.py"))
    assert len(sources) >= 3, f"import scan found only {len(sources)} files in {package}"
    for source_file in sources:
        found = _imports(source_file) & BANNED_IN_GENERIC
        assert not found, f"{source_file.name} imports {sorted(found)}"


@pytest.mark.parametrize("package", ADAPTER_PACKAGES)
def test_adapter_imports_no_pipeline_runtime_or_framework_code(package: str) -> None:
    sources = sorted((REPO / package).glob("*.py"))
    assert len(sources) >= 5, f"import scan found only {len(sources)} files in {package}"
    for source_file in sources:
        found = _imports(source_file) & BANNED_IN_ADAPTER
        assert not found, f"{source_file.name} imports {sorted(found)}"


def test_report_core_uses_only_the_standard_library() -> None:
    for source_file in (REPO / "report_core").glob("*.py"):
        found = _imports(source_file) - {"report_core"}
        assert found <= set(sys.stdlib_module_names), f"{source_file.name}: {sorted(found)}"


def test_providers_does_not_import_onnxruntime_at_module_scope() -> None:
    tree = ast.parse((REPO / "onnx_runtime" / "providers.py").read_text(encoding="utf-8"))
    top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "onnxruntime" not in top_level


def test_only_decision_scripts_import_faster_coco_eval() -> None:
    allowed = REPO / "notes" / "decisions" / "scripts"
    offenders = []
    for source_file in REPO.rglob("*.py"):
        relative = source_file.relative_to(REPO)
        if SKIPPED_DIRS & set(relative.parts) or allowed in source_file.parents:
            continue
        if "faster_coco_eval" in _imports(source_file):
            offenders.append(str(relative))
    assert not offenders, f"faster_coco_eval imported outside notes/decisions/scripts: {offenders}"


def test_pipeline_and_cli_import_no_torch_or_scorer() -> None:
    """The pipeline may import every package, but not torch (D13) and not faster_coco_eval."""
    sources = [*sorted((REPO / "pipeline").glob("*.py")), REPO / "export_all.py"]
    assert len(sources) >= 10
    for source_file in sources:
        found = _imports(source_file) & {"torch", "torchvision", "pycocotools", "faster_coco_eval"}
        assert not found, f"{source_file.name} imports {sorted(found)}"


@pytest.mark.parametrize("package", HOST_TORCH_FREE)
def test_new_host_packages_import_no_torch(package: str) -> None:
    for source_file in sorted((REPO / package).glob("*.py")):
        found = _imports(source_file) & {"torch", "torchvision", "pycocotools"}
        assert not found, f"{source_file.name} imports {sorted(found)}"
