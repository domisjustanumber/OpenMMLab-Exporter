"""The Docker image of the run: weights lookup and the published image workflow (D24, D31).

This module uses ASD-STE100 Simplified Technical English.

All families use one image. The image is the only source of weights at run time. The pipeline uses
it through an :class:`ImageService`:

- ``lookup_weights()`` reads the weights label of the image (local, else registry). It is read only:
  it does not pull, run or build. The pipeline uses it to compute the reuse keys (D10, D11), before
  it knows if the run needs the container.
- ``ensure(build=..., rebuild=...)`` runs the image workflow of plan section 6 and returns the
  weights index of the image. The pipeline calls it at most one time, and only when D31 says that
  the run needs the container: an export, a source pass that it cannot reuse, or
  ``--rebuild-docker``.
- ``plan(build=..., rebuild=...)`` tells what ``ensure`` would do, for ``--dry-run``.

:class:`ImageWeights` is the ``image_weights`` function that ``export_all.py`` gives to each adapter.
It returns the index that the pipeline knows now, and raises before the pipeline knows one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol, runtime_checkable


@runtime_checkable
class ImageService(Protocol):
    """The image operations that the pipeline uses. Tests supply a fake."""

    def ref(self) -> str:
        """Return the image reference that this checkout wants (``<repository>:df-<sha>``)."""

    def lookup_weights(self) -> dict[str, str] | None:
        """Return the weights label of the image without a pull, a run or a build, or ``None``."""

    def ensure(self, *, build: bool, rebuild: bool, required: Iterable[str] = ()) -> dict[str, str]:
        """Make the image available (pull, build, publish as needed). Return its weights index.

        *required* lists the checkpoint filenames that the run needs. One that the image lacks starts
        the rebuild (D29).
        """

    def plan(self, *, build: bool, rebuild: bool, required: Iterable[str] = ()) -> str:
        """Return the text of what :meth:`ensure` would do. Change nothing."""


class DockerImage:
    """The :class:`ImageService` of ``exporter.docker_runner``."""

    def ref(self) -> str:
        from exporter import docker_runner

        return docker_runner.image_ref()

    def lookup_weights(self) -> dict[str, str] | None:
        from exporter import docker_runner

        return docker_runner.lookup_weights_index()

    def ensure(self, *, build: bool, rebuild: bool, required: Iterable[str] = ()) -> dict[str, str]:
        from exporter import docker_runner

        return dict(docker_runner.ensure_image(build, rebuild=rebuild, required=required).index)

    def plan(self, *, build: bool, rebuild: bool, required: Iterable[str] = ()) -> str:
        from exporter import docker_runner

        plan = docker_runner.plan_image(build=build, rebuild=rebuild, required=required)
        return plan.render()


class ImageWeights:
    """The ``image_weights`` function of the adapters: the weights index that the run knows now."""

    def __init__(self, index: Mapping[str, str] | None = None) -> None:
        self.index: dict[str, str] | None = dict(index) if index is not None else None

    def set(self, index: Mapping[str, str] | None) -> None:
        self.index = dict(index) if index is not None else None

    def __call__(self) -> dict[str, str]:
        if self.index is None:
            raise RuntimeError("the image weights index is not known yet; the pipeline sets it first")
        return dict(self.index)


__all__ = ["DockerImage", "ImageService", "ImageWeights"]
