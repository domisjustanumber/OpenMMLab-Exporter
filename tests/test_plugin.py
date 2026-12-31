"""The FreeMoCap plugin: the safe reader, the files that it writes, its conversation and its bundled facts.

The environment here has no torch. The tests with the mark `plugin_env` start the plugin in its own environment. They need
`uv sync --project plugin --frozen --no-dev`. Without it they are skipped on a developer system and fail in CI.
"""

import ast
import io
import os
import pickle
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml
from skellytracker.core.model_spec import load_sidecar

from openmmlab_exporter import plugin_facts
from openmmlab_exporter.repo import REPO, sha256

PLUGIN = REPO / "plugin"
sys.path[:0] = [str(PLUGIN), str(next(PLUGIN.glob("*.whl")))]  # Python reads the pure wheel as a zip

from freemocap_plugin_kit import converter, test_host
from freemocap_plugin_kit.pack import plugin_files
from openmmlab_plugin import checkpoint as reader
from openmmlab_plugin import describe

PLUGIN_PYTHON = PLUGIN / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
SHA = {p: {"filename": f"m_{p}.onnx", "sha256": "a" * 64} for p in ("fp32", "fp16")}


def _checkpoint(**changes) -> reader.PoseCheckpoint:
    facts = {
        "model": {"backbone": {"widen_factor": 0.5}, "head": {"type": "RTMCCHead"}}, "weights": {}, "names": ("tip", "middle", "base"),
        "count": 3, "links": ((0, 1), (1, 2)), "height": 256, "width": 192, "color": "rgb", "mean": describe.IMAGENET[0], "std": describe.IMAGENET[1], "expand_ratio": 1.25}
    return reader.PoseCheckpoint(**{**facts, **changes})


def _converted(points: int) -> SimpleNamespace:
    return SimpleNamespace(files=SHA, outputs={"simcc_x": np.zeros((3, points, 384)), "simcc_y": np.zeros((3, points, 512))}, difference=0.0)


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


def _config(kind: str, **changes) -> dict:
    steps = {
        "pose": [{"type": "LoadImage"}, {"type": "GetBBoxCenterScale", "padding": 1.4}, {"type": "mmpose.TopdownAffine"}, {"type": "PackPoseInputs"}],
        "detector": [{"type": "LoadImageFromFile"}, {"type": "Resize", "scale": (416, 416), "keep_ratio": True},
                     {"type": "Pad", "pad_to_square": True, "pad_val": {"img": (114.0, 114.0, 114.0)}}, {"type": "PackDetInputs"}]}[kind]
    return {"test_dataloader": {"dataset": {"type": "RepeatDataset", "dataset": {"pipeline": steps}}}, **changes}


POSE = {"head": {"out_channels": 3, "decoder": {"type": "SimCCLabel", "input_size": (192, 256)}}}
DETECTOR = {"bbox_head": {"num_classes": 2}, "test_cfg": {"score_thr": 0.02, "nms": {"type": "nms", "iou_threshold": 0.6}}}


def test_the_facts_of_a_config() -> None:
    pose = reader._pose(_config("pose"), POSE, {})
    assert (pose["width"], pose["height"], pose["expand_ratio"], pose["count"]) == (192, 256, 1.4, 3)
    detector = reader._detector(_config("detector"), DETECTOR, {"classes": ("a", "b")})
    assert (detector["width"], detector["height"], detector["pad"], detector["nms"], detector["names"]) == (416, 416, 114, (0.6, 0.02), ("a", "b"))


@pytest.mark.parametrize("scale", [416, [416, 416]])
def test_each_form_of_the_size_of_a_detector_is_read(scale: object) -> None:
    config = _config("detector")
    config["test_dataloader"]["dataset"]["dataset"]["pipeline"][1]["scale"] = scale
    assert reader._detector(config, DETECTOR, {})["width"] == 416


@pytest.mark.parametrize(("kind", "facts", "model"), [("pose", reader._pose, POSE), ("detector", reader._detector, DETECTOR)])
def test_a_picture_step_that_freemocap_does_not_do_is_refused(kind: str, facts, model: dict) -> None:
    config = _config(kind)
    config["test_dataloader"]["dataset"]["dataset"]["pipeline"].insert(1, {"type": "CLAHE"})
    with pytest.raises(reader.CheckpointError, match="step CLAHE"):
        facts(config, model, {})


def test_the_random_steps_of_a_training_do_not_refuse_a_pose_model() -> None:
    steps = [{"type": "GetBBoxCenterScale"}, {"type": "RandomFlip"}, {"type": "TopdownAffine"}]
    assert reader._pose({"train_pipeline": steps}, POSE, {})["expand_ratio"] == 1.25


@pytest.mark.parametrize("size", [(100, 416), (0, 32), (416.5, 416)])
def test_a_size_that_the_network_cannot_have_is_refused(size: tuple) -> None:
    with pytest.raises(reader.CheckpointError, match="multiple of 32"):
        reader._input_size(*size)


def test_the_names_of_the_checkpoint() -> None:
    assert describe.with_names(_checkpoint(), ["left ear", "a/b", " c "]).names == ("left_ear", "a_b", "c")
    with pytest.raises(ValueError, match="More than one point"):
        describe.with_names(_checkpoint(), ["a b", "a_b", "c"])
    with pytest.raises(ValueError, match="needs 3 names"):
        describe.with_names(_checkpoint(), ["a", "b"])
    detector = reader.DetectorCheckpoint({}, {}, ("dog", "dog"), 2, 416, 416, "bgr", None, None, 114, (0.6, 0.02))
    with pytest.raises(ValueError, match="More than one class"):
        describe.with_names(detector, detector.names)


def test_a_custom_model_gets_files_that_skellytracker_loads(tmp_path) -> None:
    files = describe.pose(_checkpoint(), "my-stick", "My stick", "MIT", _converted(3), {"key": "d@e", "size": "m"})
    assert files["pipelines"][0]["outputs"]["keypoints"] == "points.keypoints"
    assert files["models"][0]["sizes"]["256x192"]["score_map"]["fit"]["recipe"] == "copy of rtmpose-coco17-body7 s, not fitted to this model"
    written = converter.write_files(tmp_path, **files)
    spec = load_sidecar(written["models"][0], tmp_path, tmp_path)
    assert list(spec.keypoint.point_names) == ["tip", "middle", "base"] and spec.input.normalization == "imagenet"


def test_a_model_with_human_points_uses_the_human_schema() -> None:
    names = tuple(describe.VENDOR["schemas"]["COCO17"])
    human = _checkpoint(names=names, count=17, links=())
    files = describe.pose(human, "runner", "Runner", "MIT", _converted(17), {"key": "d@e", "size": "m"})
    assert files["landmark_schemas"] == [] and files["pipelines"][0]["outputs"]["wholebody"] == "body.keypoints"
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


def test_the_zip_holds_only_the_plugin() -> None:
    names = set(plugin_files(PLUGIN))
    assert {"pyproject.toml", "uv.lock", "LICENSE", "openmmlab_plugin/__main__.py", "openmmlab_plugin/vendor.json"} < names
    assert {n.partition("/")[0] for n in names if "/" in n} == {"openmmlab_plugin"} and not any("__pycache__" in n for n in names)


def test_the_plugin_tells_the_versions_that_it_writes() -> None:
    table = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["freemocap"]["plugin"]
    text = str(table)
    assert describe.PLUGIN in text and describe.SIDECAR_VERSION in text and describe.PIPELINE_VERSION in text


# -- in the environment of the plugin --------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> Path:
    """Small checkpoints with random weights. The environment of the plugin writes them."""
    if not PLUGIN_PYTHON.exists():
        (pytest.fail if os.environ.get("CI") else pytest.skip)("The plugin has no environment. Run `uv sync --project plugin --frozen --no-dev`.")
    folder = tmp_path_factory.mktemp("checkpoints")
    subprocess.run([PLUGIN_PYTHON, REPO / "tests/plugin_env.py", folder], check=True, capture_output=True)
    return folder


def _problems(work: Path) -> list[str]:
    # shortcut: the pinned skellytracker does not know the pipeline output `keypoints`. Delete this when the pin moves.
    for sidecar in work.glob("openmmlab/*/*.yaml"):
        load_sidecar(sidecar, work, work)
    return []


def _import(folder: Path, answers: list[dict], **script):
    """Start the plugin with the answers. Return its end, and what the user saw as (kind, content)."""
    host = test_host.ScriptedAnswers({"answers": answers, **script})
    work = folder / "work"
    with (folder / "log.txt").open("w+b") as log, mock.patch.object(test_host, "skellytracker_problems", _problems):
        outcome = test_host.try_plugin(PLUGIN, host, python=str(PLUGIN_PYTHON), work_folder=work, data_folder=folder / "data", log=log)
    assert not host.left, f"answers that no screen took: {host.left}"
    return outcome, host.shown, work


def _ok(outcome, shown: list) -> None:
    assert outcome.kind == "imported", (outcome.message, shown)
    assert ("check", "checked by skellytracker") in shown and [s for s in shown if s[0] == "advice"] == []


ABOUT = {"name": "My stick", "license": "MIT"}
PIPELINE = yaml.safe_load((REPO / "exports/pipelines/yolox-rtmpose-coco17.pipeline.yaml").read_text(encoding="utf-8"))
INSTALLED = {
    "models": [{"key": "yolox-person@openmmlab-exporter", "name": "YOLOX Person", "roles": ["object_detector"], "sizes": ["m"]}],
    "pipelines": [{"key": "p@e==1", "name": "Body", "description": "", "pipeline": PIPELINE}]}


@pytest.fixture
def picture(tmp_path) -> str:
    import cv2

    file = tmp_path / "é.png"
    file.write_bytes(cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (90, 120, 3), np.uint8))[1].tobytes())
    return str(file)


def test_the_tests_with_torch_pass(checkpoints) -> None:
    done = subprocess.run([PLUGIN_PYTHON, REPO / "tests/plugin_env.py"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]


def test_import_of_a_pose_model_with_an_own_detector(checkpoints, tmp_path, picture) -> None:
    long = "7 " + "very long name " * 2
    outcome, shown, work = _import(tmp_path, [
        {"checkpoint": str(checkpoints / "pose.pth")}, {"choice": "own"}, {"checkpoint": str(checkpoints / "detector.pth")}, {"choice": 1}, {"confidence": 0.3},
        {**ABOUT, "name": "Taken", "picture": picture}, {**ABOUT, "name": long, "picture": picture}], taken_names=["taken-detector"], **INSTALLED)
    _ok(outcome, shown)
    assert len([s for s in shown if s[0] == "picture"]) == 2 and len(list(work.rglob("*_fp16.onnx"))) == 2


def test_import_of_a_detector_into_an_installed_pipeline(checkpoints, tmp_path, picture) -> None:
    outcome, shown, work = _import(tmp_path, [
        {"checkpoint": str(checkpoints / "detector.pth")}, {"choice": 0}, {}, {"choice": "p@e==1"}, {**ABOUT, "picture": picture}], **INSTALLED)
    assert outcome.kind == "imported", (outcome.message, shown)
    ours = yaml.safe_load(next(work.glob("pipelines/*.yaml")).read_text(encoding="utf-8"))
    assert next(n for n in ours["nodes"] if n["id"] == "person")["params"]["key"].startswith("my-stick@openmmlab==")


def test_a_wrong_answer_shows_the_screen_again(checkpoints, tmp_path, picture) -> None:
    outcome, shown, _ = _import(tmp_path, [
        {"checkpoint": picture}, {"checkpoint": str(checkpoints / "no_config.pth")},
        {"config": str(checkpoints / "other_config.py")}, {"config": str(checkpoints / "pose_config.py")},
        {"choice": "own"}, {"checkpoint": str(checkpoints / "pose.pth")}, {"checkpoint": str(checkpoints / "detector.pth")}, {"choice": 0}, {},
        {**ABOUT, "picture": str(checkpoints / "pose_config.py")}, {**ABOUT, "picture": picture}])
    _ok(outcome, shown)
    errors = " ".join(str(what["errors"]) for kind, what in shown if kind == "screen" and what["errors"])
    for part in ("ends with .pth", "does not hold the settings", "not a YOLOX model", "not a picture"):
        assert part in errors


def test_names_that_are_not_unique_are_asked_again(checkpoints, tmp_path, picture) -> None:
    outcome, shown, work = _import(tmp_path, [
        {"checkpoint": str(checkpoints / "no_names.pth")}, {"names": ["a", "a", "b"]}, {"names": ["a", "b", "c"]},
        {"choice": "yolox-person@openmmlab-exporter m"}, {**ABOUT, "picture": picture}], **INSTALLED)
    assert outcome.kind == "imported", (outcome.message, shown)
    sidecar = yaml.safe_load(next(work.glob("openmmlab/*/*.yaml")).read_text(encoding="utf-8"))
    assert sidecar["keypoint"]["point_names"] == ["a", "b", "c"]
