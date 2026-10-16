"""Docker orchestration for in-container exporter workers.

Workers are plain python scripts under exporter/worker/ invoked with the
repository mounted at /repo and (optionally) the COCO val2017 cache mounted
read-only at /repo/coco_cache. The rtm-exporter image is a slim mmdeploy image
(see mmdeploy-convert/Dockerfile.exporter) with no ENTRYPOINT.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from exporter import models

DOCKERFILE = models.MMDEPLOY_DIR / "Dockerfile.exporter"
CONTAINER_REPO = "/repo"
CONTAINER_COCO = "/repo/coco_cache"


def image_exists() -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", models.DOCKER_IMAGE],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def build_image() -> None:
    print(f"building docker image {models.DOCKER_IMAGE} ...")
    process = subprocess.Popen(
        [
            "docker", "build",
            "-f", str(DOCKERFILE),
            "-t", models.DOCKER_IMAGE,
            str(models.REPO_ROOT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
    if process.wait() != 0:
        raise RuntimeError(f"docker build failed for {models.DOCKER_IMAGE}")


def ensure_image(build: bool = True) -> None:
    if image_exists():
        return
    if not build:
        raise RuntimeError(
            f"docker image {models.DOCKER_IMAGE} not found; build it first "
            f"(docker build -f {DOCKERFILE} -t {models.DOCKER_IMAGE} {models.REPO_ROOT})"
        )
    build_image()


def host_to_container(path: Path) -> str:
    """Map a repo-root-anchored host path to its /repo container path."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(models.REPO_ROOT)
    except ValueError as exc:
        raise ValueError(f"path is outside the repository: {resolved}") from exc
    return f"{CONTAINER_REPO}/{relative.as_posix()}"


def worker_path(path: Path) -> str:
    """Path to hand to a worker: /repo mapping when repo-anchored, else the raw absolute path.

    Dev exports roots outside the repository are the caller's responsibility to
    make visible inside the container (e.g. with an extra bind mount).
    """
    try:
        return host_to_container(path)
    except ValueError:
        print(f"warning: {path} is outside the repo; passing the host path to the worker")
        return str(Path(path).resolve())


def run_worker(
    script: str,
    args: list[str],
    *,
    coco_cache: Path | None = None,
    gpus: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run exporter/worker/<script> in the exporter container."""
    command = [
        "docker", "run", "--rm",
        "--entrypoint", "python3",
        "-v", f"{models.REPO_ROOT}:{CONTAINER_REPO}",
        "-e", "TZ=UTC",
    ]
    if coco_cache is not None:
        command.append("-v")
        command.append(f"{Path(coco_cache).resolve()}:{CONTAINER_COCO}:ro")
    if gpus:
        command.append("--gpus")
        command.append("all")
    command.append(models.DOCKER_IMAGE)
    command.append(f"{CONTAINER_REPO}/exporter/worker/{script}")
    command.extend(args)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="")
    if check and result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise RuntimeError(f"worker {script} failed (exit {result.returncode}):\n{tail}")
    return result
