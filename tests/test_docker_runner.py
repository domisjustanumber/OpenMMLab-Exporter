from io import StringIO
import subprocess
from pathlib import Path

import pytest

from exporter import docker_runner, models


def test_host_to_container_maps_repo_paths(tmp_path):
    inside = models.REPO_ROOT / "exports" / "a.onnx"
    assert docker_runner.host_to_container(inside) == "/repo/exports/a.onnx"
    with pytest.raises(ValueError):
        docker_runner.host_to_container(tmp_path / "outside.onnx")


def test_run_worker_argv(monkeypatch, capsys):
    captured = {}

    class FakeProcess:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            self.stdout = StringIO("worker output\n")

        def wait(self):
            assert self.stdout.tell() == len("worker output\n")
            return 0

    def fake_popen(command, **kwargs):
        return FakeProcess(command, **kwargs)

    monkeypatch.setattr(docker_runner.subprocess, "Popen", fake_popen)
    result = docker_runner.run_worker(
        "eval_pth.py",
        ["--model-cfg", "/repo/mmdeploy-convert/model_cfgs/x.py", "--batch", "2"],
        coco_cache=Path("C:/cache"),
    )
    command = captured["command"]
    assert command[:4] == ["docker", "run", "--rm", "--entrypoint"]
    assert "python3" in command
    assert command[command.index(models.DOCKER_IMAGE) + 1] == "/repo/exporter/worker/eval_pth.py"
    assert "--gpus" in command
    assert "-e" in command
    assert "PYTHONUNBUFFERED=1" in command
    assert command[command.index("--shm-size") + 1] == "2g"
    assert captured["kwargs"]["stdout"] == subprocess.PIPE
    assert captured["kwargs"]["stderr"] == subprocess.STDOUT
    coco_mount = next(a for a in command if "coco_cache:ro" in a)
    assert coco_mount.endswith(":/repo/coco_cache:ro")
    assert "-v" in command
    assert result.stdout == "worker output\n"
    assert capsys.readouterr().out == "worker output\n"


def test_run_worker_check_raises(monkeypatch):
    class FakeProcess:
        def __init__(self, command, **kwargs):
            self.stdout = StringIO("boom\n")

        def wait(self):
            return 3

    monkeypatch.setattr(docker_runner.subprocess, "Popen", FakeProcess)
    with pytest.raises(RuntimeError, match="boom"):
        docker_runner.run_worker("eval_pth.py", [])


# ---------------------------------------------------------------------------
# Weight verification: the image is the weights root, the checkout is a build
# input, and the two must agree before an export runs.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_verification():
    docker_runner.reset_verification()
    yield
    docker_runner.reset_verification()


def _stub_image(
    monkeypatch, image_index, builds, *, image_present=True, host_index=None,
    built_from="dockerfile-v1",
):
    """Point ensure_image at a fake image/host pair and record rebuilds.

    The checkout's Dockerfile hashes to "dockerfile-v1"; ``built_from`` is the
    hash stamped on the image (None = unstamped). A build re-stamps it.
    """
    stamp = {"value": built_from}

    def fake_build():
        builds.append("build")
        stamp["value"] = "dockerfile-v1"

    monkeypatch.setattr(docker_runner, "image_exists", lambda: image_present)
    monkeypatch.setattr(docker_runner, "build_image", fake_build)
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "dockerfile-v1")
    monkeypatch.setattr(docker_runner, "image_dockerfile_sha256", lambda: stamp["value"])
    monkeypatch.setattr(docker_runner, "image_id", lambda: f"sha256:{'a' * 64}")
    monkeypatch.setattr(docker_runner, "image_weights_index", lambda: dict(image_index))
    if host_index is not None:
        monkeypatch.setattr(docker_runner, "host_weights_index", lambda: dict(host_index))
        monkeypatch.setattr(docker_runner, "_host_weights_present", lambda: bool(host_index))
    else:
        monkeypatch.setattr(docker_runner, "_host_weights_present", lambda: False)
    return builds


def test_weights_drift_classifies_each_direction():
    drift = docker_runner.weights_drift(
        {"same.pth": "h", "added.pth": "h", "edited.pth": "new"},
        {"same.pth": "h", "gone.pth": "i", "edited.pth": "old"},
    )
    assert drift.only_in_host == {"added.pth"}
    assert drift.only_in_image == {"gone.pth"}
    assert drift.changed == {"edited.pth"}
    assert not drift.is_clean
    # replacing or dropping baked bytes is not safe; only additions are
    assert not drift.rebuild_is_safe


def test_weights_drift_clean_and_additive():
    clean = docker_runner.weights_drift({"a.pth": "h"}, {"a.pth": "h"})
    assert clean.is_clean and clean.rebuild_is_safe
    additive = docker_runner.weights_drift({"a.pth": "h", "b.pth": "h"}, {"a.pth": "h"})
    assert not additive.only_in_image and not additive.changed
    assert additive.rebuild_is_safe


def test_ensure_image_in_sync_does_not_rebuild(monkeypatch):
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [], host_index={"a.pth": "h"})
    source = docker_runner.ensure_image()
    assert builds == []
    assert source.host_compared is True
    assert source.sha256("a.pth") == "h"


def test_ensure_image_autorebuilds_when_checkout_has_new_weights(monkeypatch):
    """An added checkpoint cannot lose anything, so it rebuilds without asking."""
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [], host_index={"a.pth": "h", "b.pth": "h"})
    docker_runner.ensure_image()
    assert builds == ["build"]


def test_ensure_image_refuses_rebuild_that_would_drop_baked_weights(monkeypatch):
    """The image holds a checkpoint the checkout lacks: the image is its only copy."""
    builds = _stub_image(monkeypatch, {"a.pth": "h", "only-image.pth": "h"}, [], host_index={"a.pth": "h"})
    with pytest.raises(RuntimeError) as excinfo:
        docker_runner.ensure_image()
    message = str(excinfo.value)
    assert "only-image.pth" in message
    assert "--rebuild-image --force" in message
    assert "--use-image-weights" in message
    assert builds == []


def test_ensure_image_refuses_when_bytes_differ(monkeypatch):
    """Same name, different bytes: a rebuild would overwrite the baked copy."""
    builds = _stub_image(monkeypatch, {"a.pth": "old"}, [], host_index={"a.pth": "new"})
    with pytest.raises(RuntimeError, match="differ between image and checkout"):
        docker_runner.ensure_image()
    assert builds == []


def test_ensure_image_force_rebuilds_anyway(monkeypatch):
    builds = _stub_image(monkeypatch, {"a.pth": "h", "only-image.pth": "h"}, [], host_index={"a.pth": "h"})
    docker_runner.ensure_image(force=True)
    assert builds == ["build"]


def test_ensure_image_rebuild_flag_rebuilds_even_when_clean(monkeypatch):
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [], host_index={"a.pth": "h"})
    docker_runner.ensure_image(rebuild=True)
    assert builds == ["build"]


def test_ensure_image_uses_baked_when_checkout_is_empty(monkeypatch):
    """A restored image on a machine with no checkpoints is the expected path."""
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [])
    source = docker_runner.ensure_image()
    assert builds == []
    assert source.host_compared is False
    assert source.sha256("a.pth") == "h"


def test_ensure_image_use_image_weights_skips_comparison(monkeypatch):
    builds = _stub_image(monkeypatch, {"a.pth": "h", "extra.pth": "h"}, [], host_index={"a.pth": "other"})
    source = docker_runner.ensure_image(use_image_weights=True)
    assert builds == []
    assert source.host_compared is False


def test_ensure_image_raises_when_no_weights_exist_anywhere(monkeypatch):
    """An image built from an empty pth/ bakes nothing; say so instead of exporting."""
    builds = _stub_image(monkeypatch, {}, [])
    with pytest.raises(RuntimeError) as excinfo:
        docker_runner.ensure_image()
    message = str(excinfo.value)
    assert "no model weights found" in message
    assert "download_files.py" in message
    assert builds == []


def test_ensure_image_self_heals_image_built_without_weights(monkeypatch):
    """Checkout has the weights, image has none: a rebuild can only add."""
    builds = _stub_image(monkeypatch, {}, [], host_index={"a.pth": "h"})
    docker_runner.ensure_image()
    assert builds == ["build"]


def test_ensure_image_missing_image_raises_without_build(monkeypatch):
    _stub_image(monkeypatch, {}, [], image_present=False)
    with pytest.raises(RuntimeError, match="not found"):
        docker_runner.ensure_image(build=False)


def test_container_weights_path_points_at_the_baked_copy():
    assert docker_runner.container_weights_path("a.pth") == "/data/pth/a.pth"


def test_container_weights_path_rejects_unbaked_weight():
    source = docker_runner.WeightsSource("sha256:x", {"a.pth": "h"}, {}, True)
    assert docker_runner.container_weights_path("a.pth", source) == "/data/pth/a.pth"
    with pytest.raises(RuntimeError, match="not baked into"):
        docker_runner.container_weights_path("missing.pth", source)


def test_container_weights_path_treats_empty_index_as_missing_weights():
    """An empty index is knowledge (the image bakes nothing), not ignorance."""
    source = docker_runner.WeightsSource("sha256:x", {}, {}, False)
    with pytest.raises(RuntimeError, match="not baked into"):
        docker_runner.container_weights_path("a.pth", source)


@pytest.mark.parametrize("built_from", ["dockerfile-v0", None])
def test_ensure_image_rebuilds_when_dockerfile_changed(monkeypatch, built_from):
    """A Dockerfile edit (e.g. a newly pinned package) must not leave the old image in use."""
    builds = _stub_image(
        monkeypatch, {"a.pth": "h"}, [], host_index={"a.pth": "h"}, built_from=built_from
    )
    docker_runner.ensure_image()
    assert builds == ["build"]


def test_ensure_image_stale_dockerfile_respects_no_build(monkeypatch):
    builds = _stub_image(
        monkeypatch, {"a.pth": "h"}, [], host_index={"a.pth": "h"}, built_from="dockerfile-v0"
    )
    with pytest.raises(RuntimeError, match="has changed since") as excinfo:
        docker_runner.ensure_image(build=False)
    assert "--rebuild-image" in str(excinfo.value)
    assert builds == []


def test_ensure_image_stale_dockerfile_never_drops_baked_weights(monkeypatch):
    """The weights-safety rule still wins: a stale image that is the only weights copy is kept."""
    builds = _stub_image(
        monkeypatch, {"a.pth": "h", "only-image.pth": "h"}, [], host_index={"a.pth": "h"},
        built_from="dockerfile-v0",
    )
    with pytest.raises(RuntimeError, match="only-image.pth"):
        docker_runner.ensure_image()
    assert builds == []


def test_ensure_image_stale_with_empty_checkout_refuses(monkeypatch):
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [], built_from="dockerfile-v0")
    with pytest.raises(RuntimeError, match="would drop every baked weight"):
        docker_runner.ensure_image()
    assert builds == []


def test_ensure_image_stale_with_use_image_weights_warns(monkeypatch, capsys):
    builds = _stub_image(monkeypatch, {"a.pth": "h"}, [], built_from="dockerfile-v0")
    docker_runner.ensure_image(use_image_weights=True)
    assert builds == []
    assert "has changed since" in capsys.readouterr().out


def test_build_image_stamps_dockerfile_hash(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            self.stdout = iter(())

        def wait(self):
            return 0

    monkeypatch.setattr(docker_runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "abc123")
    docker_runner.build_image()
    command = captured["command"]
    assert command[command.index("--label") + 1] == f"{docker_runner.DOCKERFILE_LABEL}=abc123"
