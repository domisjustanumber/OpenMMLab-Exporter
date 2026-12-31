"""The run of a published file in batches, the pairs of two row lists, and the commits that an output names."""

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from openmmlab_exporter import host, repo
from openmmlab_exporter.host import HostModel, pair_rows
from openmmlab_exporter.sidecar.inputs import items_b


def test_a_run_pads_the_last_batch_and_cuts_the_padding(tmp_path) -> None:
    graph = helper.make_graph([helper.make_node("Neg", ["x"], ["y"])], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 2])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(tmp_path / "a.onnx"))
    model = SimpleNamespace(file=lambda size, precision: tmp_path / "a.onnx", sidecar=SimpleNamespace(batching=SimpleNamespace(batch=3)))
    for count in (3, 4):
        tensors = np.arange(count * 2, dtype=np.float32).reshape(count, 2)
        assert np.array_equal(HostModel.run(model, "m", "fp32", "cpu", tensors)[0]["y"], -tensors)


def test_two_threads_never_preprocess_at_the_same_time(monkeypatch) -> None:
    """The crop of OpenCV depends on the threads that it gets, so a parallel call changes the input of a reference file."""
    active, most = [], []

    def preprocess(*_):
        active.append(1)
        most.append(len(active))
        time.sleep(0.002)
        active.pop()
        return np.zeros(1), None

    monkeypatch.setattr(host, "preprocess_image", preprocess)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: HostModel.preprocess(SimpleNamespace(sidecar=None), "m", [(None, None)] * 3), range(8)))
    assert len(most) == 24 and max(most) == 1


def test_pair_rows_takes_the_largest_iou_first_and_each_row_one_time() -> None:
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60]], float)
    b = np.array([[0, 0, 10, 9], [80, 80, 90, 90]], float)
    assert pair_rows(a, b) == [(1, 0, 1.0)]
    assert pair_rows(a, b[:0]) == [] and pair_rows(b[:0], a) == []


def test_an_output_names_only_a_commit_that_holds_the_code(monkeypatch) -> None:
    monkeypatch.setattr(repo, "_git", lambda folder, *args: " M openmmlab_exporter/host.py" if args[0] == "status" else "a commit")
    with pytest.raises(SystemExit, match="host.py"):
        repo.head_of_clean_code()
    asked = []
    monkeypatch.setattr(repo, "_git", lambda folder, *args: asked.extend(args) or "")
    repo.head_of_clean_code()
    assert {"openmmlab_exporter", "plugin/openmmlab_plugin", "docker"} <= set(asked) and all((repo.REPO / path).is_dir() for path in repo.CODE)
    monkeypatch.setattr(repo, "_git", lambda folder, *args: "" if args[0] == "status" else "a commit")
    assert repo.head_of_clean_code() == "a commit"


def test_a_new_folder_replaces_the_old_one(tmp_path) -> None:
    new, target = tmp_path / "new", tmp_path / "target"
    for folder, name in ((new, "b"), (target, "a")):
        folder.mkdir(), (folder / name).write_text(name)
    repo.replace_folder(new, target)
    assert [p.name for p in tmp_path.iterdir()] == ["target"] and [p.name for p in target.iterdir()] == ["b"]


def test_the_skellyspecs_clone_must_be_at_the_pin(monkeypatch) -> None:
    repo.specs.cache_clear()
    monkeypatch.setattr(repo, "head", lambda folder: "0" * 40)
    with pytest.raises(ValueError, match="pyproject.toml pins"):
        repo.specs()
    monkeypatch.setattr(repo, "head", lambda folder: repo.PYPROJECT["tool"]["skellyspecs"]["commit"])
    assert repo.specs().name == "skellyspecs"
    repo.specs.cache_clear()


def test_input_b_takes_the_first_six_images_and_refuses_fewer() -> None:
    images = [SimpleNamespace(read=lambda i=i: i, persons=[("p", [0, 0, 9, 9])] if i % 2 else []) for i in range(12)]
    assert [frame for frame, _ in items_b(images, top_down=False)] == [0, 1, 2, 3, 4, 5]
    assert [frame for frame, roi in items_b(images, top_down=True) if roi is not None] == [1, 3, 5, 7, 9, 11]
    with pytest.raises(ValueError, match="gives 5"):
        items_b(images[:10], top_down=True)
