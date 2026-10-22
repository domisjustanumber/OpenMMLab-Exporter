"""Hermetic tests for the container worker flags (plan section 5.1).

The workers run in a Python 3.8 container with mmdet and pycocotools. Here only the pure parts
run: the image-id list, the subset annotation file, the UUID format and the package list. The
tests also guard the 3.8 compatibility of the worker sources.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from exporter.worker import _eval_common as common
from exporter.worker import collect_env

WORKER_DIR = Path(__file__).resolve().parent.parent / "exporter" / "worker"


def _write_annotations(root: Path) -> None:
    annotations = root / "coco" / "annotations"
    annotations.mkdir(parents=True)
    data = {
        "info": {"year": 2017},
        "images": [{"id": i, "file_name": f"{i:012d}.jpg"} for i in (11, 22, 33, 44)],
        "annotations": [{"id": 100 + i, "image_id": i, "category_id": 1} for i in (11, 22, 22, 33, 44)],
        "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}],
    }
    (annotations / "instances_val2017.json").write_text(json.dumps(data), encoding="utf-8")


def test_read_image_ids_keeps_order(tmp_path: Path) -> None:
    path = tmp_path / "ids.json"
    path.write_text("[44, 11, 33]", encoding="utf-8")
    assert common.read_image_ids(str(path)) == [44, 11, 33]


@pytest.mark.parametrize("text", ['{"a": 1}', '["x"]', "[1, 1]"])
def test_read_image_ids_rejects_bad_lists(tmp_path: Path, text: str) -> None:
    path = tmp_path / "ids.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        common.read_image_ids(str(path))


def test_subset_annotations_keep_order_categories_and_only_wanted_annotations(tmp_path: Path) -> None:
    _write_annotations(tmp_path)
    out = tmp_path / "out" / "annotations_subset.json"
    common.write_subset_annotations(str(tmp_path), False, [33, 11], str(out))
    subset = json.loads(out.read_text(encoding="utf-8"))
    assert [image["id"] for image in subset["images"]] == [33, 11]
    assert sorted(a["image_id"] for a in subset["annotations"]) == [11, 33]
    assert [c["id"] for c in subset["categories"]] == [1, 3]
    assert subset["info"] == {"year": 2017}


def test_subset_annotations_reject_unknown_ids(tmp_path: Path) -> None:
    _write_annotations(tmp_path)
    with pytest.raises(ValueError, match="not in the annotation file"):
        common.write_subset_annotations(str(tmp_path), False, [11, 999], str(tmp_path / "x.json"))


def test_derived_config_points_at_the_override_and_keeps_drop_last(tmp_path: Path) -> None:
    out = tmp_path / "cfg.py"
    common.write_derived_cfg(
        "/repo/model.py", str(out), coco_root="/repo/coco_cache", batch_size=3, pose=False,
        ann_override="/repo/build/annotations_subset.json",
    )
    text = out.read_text(encoding="utf-8")
    assert text.count("annotations_subset.json") == 2  # dataset and evaluator
    assert "drop_last=True" in text
    assert "instances_val2017.json" not in text


def test_derived_config_default_is_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "cfg.py"
    common.write_derived_cfg("/repo/model.py", str(out), coco_root="/repo/coco_cache", batch_size=2, pose=False)
    assert "/repo/coco_cache/coco/annotations/instances_val2017.json" in out.read_text(encoding="utf-8")


def test_gpu_uuid_format_matches_nvidia_smi() -> None:
    raw = bytes.fromhex("00112233445566778899aabbccddeeff")
    assert collect_env.format_gpu_uuid(raw) == "GPU-00112233-4455-6677-8899-aabbccddeeff"


def test_all_packages_lists_installed_distributions() -> None:
    packages = collect_env.all_package_versions()
    assert "pytest" in {name.lower() for name in packages}
    assert all(isinstance(version, str) for version in packages.values())


def test_default_collect_has_no_new_keys() -> None:
    payload = collect_env.collect()
    assert set(payload) == {"python_version", "platform", "packages", "gpu"}


def test_flags_add_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_env, "cuda_device_uuid", lambda index=0: "GPU-x")
    monkeypatch.setattr(collect_env, "_cudnn_version", lambda: 8700)
    payload = collect_env.collect(all_packages=True, gpu_uuid=True)
    assert payload["gpu_uuid"] == "GPU-x"
    assert payload["cudnn_version"] == 8700
    assert "all_packages" in payload


@pytest.mark.parametrize("script", sorted(WORKER_DIR.glob("*.py")), ids=lambda path: path.name)
def test_worker_sources_are_python_38_compatible(script: Path) -> None:
    source = script.read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    if "|" in source:
        assert "from __future__ import annotations" in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"removeprefix", "removesuffix"}, f"{script.name}:{node.lineno}"
        # A runtime subscript of a builtin container (dict[...], list[...]) fails on 3.8.
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in {"dict", "list", "tuple", "set"}:
                annotation_nodes = [
                    arg.annotation
                    for func in ast.walk(tree)
                    if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for arg in [*func.args.args, *func.args.kwonlyargs]
                    if arg.annotation is not None
                ] + [
                    func.returns
                    for func in ast.walk(tree)
                    if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) and func.returns is not None
                ] + [
                    stmt.annotation for stmt in ast.walk(tree) if isinstance(stmt, ast.AnnAssign)
                ]
                inside = any(node in list(ast.walk(annotation)) for annotation in annotation_nodes)
                assert inside, f"{script.name}:{node.lineno} subscripts {node.value.id} at runtime"
