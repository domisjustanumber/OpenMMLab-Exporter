"""Shared path and image constants for the Docker bridge, the workers and the weights downloader.

This module uses ASD-STE100 Simplified Technical English.

The model identities are not here. Each family adapter (``rtmdet_person``, ``yolox_person``, ``rtmw``,
``rtmo``, ``rtmpose``, ``dwpose``) holds its own identities (decision D3). This module keeps only the
constants that ``exporter.docker_runner``, the adapters' export code and
``mmdeploy-convert/download_files.py`` need.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MMDEPLOY_DIR = REPO_ROOT / "mmdeploy-convert"
PTH_DIR = MMDEPLOY_DIR / "pth"
"""A build input for the image only. Weights come from the published image at run time (D24)."""
MODEL_CFG_DIR = MMDEPLOY_DIR / "model_cfgs"
DEPLOY_CFG_DIR = MMDEPLOY_DIR / "deploy_cfgs"

BUILD_ROOT = REPO_ROOT / "build"
"""Disposable files: raw exports, container work files and the image work folder."""

DOCKER_REPOSITORY = "domscott/openmmlab-exporter"
"""The Docker Hub repository. The tag is ``df-<sha of Dockerfile.exporter>`` (docker_runner.image_ref)."""
CONTAINER_DATA = "/data"
CONTAINER_PTH = f"{CONTAINER_DATA}/pth"
"""The weights root inside the container. The image holds the weights."""
