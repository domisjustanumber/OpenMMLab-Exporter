import subprocess
from pathlib import Path

import pytest

from exporter import docker_runner, models


def test_host_to_container_maps_repo_paths(tmp_path):
    inside = models.REPO_ROOT / "exports" / "a.onnx"
    assert docker_runner.host_to_container(inside) == "/repo/exports/a.onnx"
    with pytest.raises(ValueError):
        docker_runner.host_to_container(tmp_path / "outside.onnx")


def test_run_worker_argv(monkeypatch):
    captured = {}

    def fake_run(command, capture_output, text):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_runner.subprocess, "run", fake_run)
    docker_runner.run_worker(
        "eval_pth.py",
        ["--model-cfg", "/repo/mmdeploy-convert/model_cfgs/x.py", "--batch", "2"],
        coco_cache=Path("C:/cache"),
    )
    command = captured["command"]
    assert command[:4] == ["docker", "run", "--rm", "--entrypoint"]
    assert "python3" in command
    assert command[command.index(models.DOCKER_IMAGE) + 1] == "/repo/exporter/worker/eval_pth.py"
    assert "--gpus" in command
    coco_mount = next(a for a in command if "coco_cache:ro" in a)
    assert coco_mount.endswith(":/repo/coco_cache:ro")
    assert "-v" in command


def test_run_worker_check_raises(monkeypatch):
    def fake_run(command, capture_output, text):
        return subprocess.CompletedProcess(command, 3, stdout="boom", stderr="")

    monkeypatch.setattr(docker_runner.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="boom"):
        docker_runner.run_worker("eval_pth.py", [])
