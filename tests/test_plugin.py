"""The FreeMoCap plugin: the safe reader, the files that it writes, and its bundled facts. The environment here has no torch."""

import ast
import io
import os
import pickle
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml
from skellytracker.core.model_spec import load_sidecar

from openmmlab_exporter import plugin_facts
from openmmlab_exporter.repo import REPO, sha256
from plugin.openmmlab_plugin import checkpoint as reader
from plugin.openmmlab_plugin import describe
from tools.pack_plugin import pack

PLUGIN = REPO / "plugin"


def _checkpoint(**changes) -> reader.Checkpoint:
    facts = {
        "kind": "pose", "model": {"backbone": {"widen_factor": 0.5}, "head": {"type": "RTMCCHead"}}, "weights": {}, "names": ("tip", "middle", "base"),
        "count": 3, "links": ((0, 1), (1, 2)), "height": 256, "width": 192, "color": "rgb", "mean": describe.IMAGENET[0], "std": describe.IMAGENET[1]}
    return reader.Checkpoint(**{**facts, **changes})


class _Harmful:
    def __reduce__(self):
        return os.mkdir, ("harm",)


def test_a_harmful_pickle_runs_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = reader.Unpickler(io.BytesIO(pickle.dumps({"state_dict": 1, "hook": _Harmful()}))).load()
    assert isinstance(data["hook"], reader.Inert) and data["state_dict"] == 1 and not Path("harm").exists()


@pytest.mark.parametrize("text", [
    "import os", "a = open('x')", "_base_ = ['x.py']", "a = dict(b=__import__('os'))", "a = [x for x in y]", "a.b = 1", "a = (", "a = -'x'", "a = {**b}"])
def test_a_config_with_code_is_refused(text: str) -> None:
    with pytest.raises(reader.CheckpointError, match="has code in it"):
        reader.read_config(text)


def test_a_config_is_read_as_data() -> None:
    assert reader.read_config("a = dict(b=[1, -2.5], c=(None, 'x'))\nd = dict({'e.f': True})") == {
        "a": {"b": [1, -2.5], "c": (None, "x")}, "d": {"e.f": True}}


@pytest.mark.parametrize("model", [
    {"type": "subprocess.getoutput"}, {"type": "YOLOX", "backbone": {"type": "ResNet"}}, {"type": "YOLOX", "neck": [{"act_cfg": {"type": "eval"}}]},
    {"type": "YOLOX", "test_cfg": {"nms": {"type": "print(1)"}}}, {"type": "YOLOX", "_scope_": "os"}])
def test_an_unknown_model_part_is_refused(model: dict) -> None:
    with pytest.raises(reader.CheckpointError):
        reader._safe_model(model)


def test_the_training_settings_are_removed() -> None:
    model = {"type": "mmdet.models.detectors.yolox.YOLOX", "init_cfg": {"type": "Pretrained"}, "loss_cls": {"type": "x.y"}, "act_cfg": {"type": "torch.nn.SiLU"}}
    assert reader._safe_model(model) == {"type": "YOLOX", "act_cfg": {"type": "SiLU"}}


@pytest.mark.parametrize(("name", "model_id"), [("My stick!", "my-stick"), ("26 points", "model-26-points"), ("CON", "model-con"), ("a" * 60, "a" * 40)])
def test_model_id(name: str, model_id: str) -> None:
    assert describe.model_id_for(name) == model_id


def test_a_name_with_no_letter_is_refused() -> None:
    with pytest.raises(reader.CheckpointError):
        describe.model_id_for("é!")


def test_point_names_become_safe_and_stay_unique() -> None:
    assert describe.with_names(_checkpoint(), ["left ear", "a/b", " c "]).names == ("left_ear", "a_b", "c")
    with pytest.raises(reader.CheckpointError, match="same name"):
        describe.with_names(_checkpoint(), ["a b", "a_b", "c"])
    with pytest.raises(reader.CheckpointError, match="needs 3 names"):
        describe.with_names(_checkpoint(), ["a", "b"])


def test_a_custom_model_gets_files_that_skellytracker_loads(tmp_path) -> None:
    shapes = {"simcc_x": [3, 3, 384], "simcc_y": [3, 3, 512]}
    files = describe.write_pose(tmp_path, _checkpoint(), "my-stick", "My stick", "MIT", "a" * 64, shapes, {"key": "d@e", "size": "m"})
    spec = load_sidecar(files["models"][0], tmp_path, tmp_path)
    assert list(spec.keypoint.point_names) == ["tip", "middle", "base"] and spec.input.normalization == "imagenet"
    fit = yaml.safe_load(files["models"][0].read_text(encoding="utf-8"))["sizes"]["256x192"]["score_map"]["fit"]
    assert fit["recipe"] == "copy of rtmpose-coco17-body7 s, not fitted to this model"
    assert yaml.safe_load(files["pipelines"][0].read_text(encoding="utf-8"))["outputs"]["keypoints"] == "points.keypoints"


def test_a_model_with_human_points_uses_the_human_schema(tmp_path) -> None:
    names = tuple(describe.VENDOR["schemas"]["COCO17"])
    human = _checkpoint(names=names, count=17, links=())
    files = describe.write_pose(tmp_path, human, "runner", "Runner", "MIT", "0" * 64, {"simcc_x": [3, 17, 384], "simcc_y": [3, 17, 512]}, {"key": "d@e", "size": "m"})
    assert files["landmark_schemas"] == []
    assert yaml.safe_load(files["pipelines"][0].read_text(encoding="utf-8"))["outputs"]["wholebody"] == "body.keypoints"
    # The same points in another order are not the same skeleton.
    assert describe.human_schema(_checkpoint(names=names[::-1], count=17)) is None


def test_normalization_in_the_order_of_the_colors() -> None:
    mean, std = describe.IMAGENET
    assert describe._normalization(_checkpoint(color="bgr", mean=mean[::-1], std=std[::-1])) == "imagenet"
    assert describe._normalization(_checkpoint(color="bgr"))["mode"] == "custom"
    assert describe._normalization(_checkpoint(mean=None, std=None)) == "none"


def test_the_bundled_facts_are_current() -> None:
    assert describe.VENDOR == plugin_facts.build(REPO / "exports")


def test_the_network_code_is_python_3_8() -> None:
    ast.parse((PLUGIN / "openmmlab_plugin/networks.py").read_text(encoding="utf-8"), feature_version=(3, 8))


def test_the_plugin_installs_with_no_git_and_no_build() -> None:
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))
    assert all("==" in d for d in project["project"]["dependencies"] if d != "freemocap-plugin-kit")
    assert project["tool"]["uv"]["no-build"] and not project["tool"]["uv"]["package"]
    packages = tomllib.loads((PLUGIN / "uv.lock").read_text(encoding="utf-8"))["package"]
    for package in packages:
        assert "git" not in package["source"], package["name"]
        if package["source"] != {"virtual": "."}:
            assert package["wheels"] and all(w["hash"].startswith("sha256:") for w in package["wheels"]), package["name"]
            for wheel in package["wheels"]:
                if "filename" in wheel:  # a wheel file in this folder: uv does not update its hash when the file changes
                    assert wheel["hash"] == f"sha256:{sha256(PLUGIN / wheel['filename'])}", wheel["filename"]


def test_the_zip_is_the_same_each_time_and_holds_only_the_plugin(tmp_path) -> None:
    first, second = pack(tmp_path / "a"), pack(tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    names = set(zipfile.ZipFile(first).namelist())
    assert {"pyproject.toml", "uv.lock", "LICENSE", "openmmlab_plugin/__main__.py"} < names
    assert {n.partition("/")[0] for n in names if "/" in n} == {"openmmlab_plugin"}
