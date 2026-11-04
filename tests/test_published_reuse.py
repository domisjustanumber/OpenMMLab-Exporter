"""Tests of the reuse of a published fp32 artifact (ADR-04Q8, item 6).

A published fp32 must have the ``raw_sha256`` of the creation record of its raw export. Otherwise
the run stops, and ``--force`` replaces the file. When the checkpoint is not in the image weights
label, the run cannot compute the export key. It reuses the file and warns.

The tests use the fake adapters and temporary paths only. No test runs Docker or a real export.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import export_all
from pipeline import ImageWeights, reuse
from pipeline.artifacts import ArtifactSpec, raw_export_path, reuse_artifact
from pipeline.errors import LineageError
from report_core import sha256_file
from skellybench.render import read_run_state
from tests._pipeline_fakes import FakeAdapter, FakeImage, Settings, make_capture, weights_index, write_graph

STEM = "fake-pose-nano_b3_fp32"


class World(SimpleNamespace):
    """One fake machine with one export-only family. ``run(*argv)`` calls the CLI with the fakes."""

    def run(self, *argv: str) -> int:
        base = ["--exports-root", str(self.exports), "--build-root", str(self.build),
                "--cache-root", str(self.build / "cache"), "--coco-root", str(self.data),
                "--sizes", "nano", "--fp32", "--skip-validation"]
        return export_all.main([*base, *argv], adapters=[self.adapter], image=self.image,
                               capture=self.capture, image_weights=self.weights)

    @property
    def fp32(self) -> Path:
        return self.adapter.family_dir(self.exports) / f"{STEM}.onnx"

    def recorded_sha256(self) -> str:
        record = reuse.read_raw_record(raw_export_path(self.build, STEM))
        assert record is not None
        return record.raw_sha256

    def summary(self) -> dict[str, Any]:
        runs = sorted((self.exports / "runs").glob("*.html"))
        return read_run_state(runs[-1])


@pytest.fixture
def world(tmp_path: Path) -> World:
    settings = Settings()
    weights = ImageWeights()
    adapter = FakeAdapter(settings, family="fake-pose", accuracy=False, performance=False, sidecar=False,
                          image_weights=weights)
    image = FakeImage(settings, weights_index(adapter))
    return World(settings=settings, adapter=adapter, image=image, weights=weights, capture=make_capture(),
                 exports=tmp_path / "exports", build=tmp_path / "build", data=tmp_path / "data")


# --------------------------------------------------------------------------- the hash check


def test_published_fp32_that_differs_from_its_creation_record_stops_the_run(world: World) -> None:
    assert world.run() == 0
    expected = world.recorded_sha256()
    write_graph(world.fp32, 3, doc="edited by hand")
    actual = sha256_file(world.fp32)
    assert world.run() == 1
    error = world.summary()["error"]
    assert error.startswith("LineageError: ")
    assert f"{STEM}.onnx" in error and f"{STEM}.creation.json" in error
    assert actual in error and expected in error
    assert "--force" in error
    assert world.settings.exports == [STEM]


def test_force_replaces_a_published_fp32_that_differs_from_its_creation_record(world: World) -> None:
    assert world.run() == 0
    write_graph(world.fp32, 3, doc="edited by hand")
    assert world.run() == 1
    assert world.run("--force") == 0
    assert sha256_file(world.fp32) == world.recorded_sha256()
    assert world.run() == 0


def test_published_fp32_is_hash_checked_when_its_checkpoint_is_not_in_the_label(world: World) -> None:
    assert world.run() == 0
    world.image.label = {}
    world.image.calls.clear()
    write_graph(world.fp32, 3, doc="edited by hand")
    assert world.run() == 1
    assert "creation record" in world.summary()["error"]
    assert world.image.calls == ["lookup"]  # no image workflow, so no checkpoint


def test_unchanged_published_fp32_is_reused_without_a_warning(world: World) -> None:
    assert world.run() == 0
    assert world.run() == 0
    assert world.settings.exports == [STEM]
    assert not any(STEM in warning for warning in world.summary()["warnings"])


# --------------------------------------------------------------------------- no export-key check


def test_checkpoint_not_in_the_label_reuses_the_published_fp32_with_a_warning(world: World) -> None:
    assert world.run() == 0
    world.image.label = {}
    assert world.run() == 0
    assert world.settings.exports == [STEM]
    warnings = [warning for warning in world.summary()["warnings"] if warning.startswith(f"{STEM}: ")]
    assert len(warnings) == 1
    assert "not in the image weights label" in warnings[0]
    assert "no export-key check" in warnings[0]
    assert "--force" in warnings[0]


# --------------------------------------------------------------------------- reuse_artifact


def _published(tmp_path: Path, *, record: str | None) -> tuple[ArtifactSpec, Path, Path]:
    """Publish one fake fp32. *record* is ``"same"``, ``"other"`` (another raw SHA-256) or ``None``."""
    adapter = FakeAdapter(Settings())
    spec = ArtifactSpec(adapter, adapter.identities()[0], 3, "fp32")
    exports, build = tmp_path / "exports", tmp_path / "build"
    published = write_graph(spec.path(exports), 3, doc="published")
    if record is not None:
        raw = write_graph(raw_export_path(build, spec.stem), 3, doc="published" if record == "same" else "other")
        reuse.write_raw_record(raw, export_key="k", export_key_inputs={"k": 1}, raw_sha256=sha256_file(raw),
                               blocks={"run": {"run_id": "r"}, "host": {}, "environment": {}}, steps=[])
    return spec, exports, build


@pytest.mark.parametrize("record", ["same", None])
def test_reuse_artifact_accepts_the_recorded_file_and_a_file_without_a_record(tmp_path: Path,
                                                                            record: str | None) -> None:
    spec, exports, build = _published(tmp_path, record=record)
    info = reuse_artifact(spec, exports_root=exports, build_root=build, checkpoint_sha256="c" * 64)
    assert info is not None and not info.created
    assert info.sha256 == sha256_file(spec.path(exports))


def test_reuse_artifact_stops_on_a_file_that_is_not_its_recorded_raw_export(tmp_path: Path) -> None:
    spec, exports, build = _published(tmp_path, record="other")
    with pytest.raises(LineageError, match="raw_sha256") as caught:
        reuse_artifact(spec, exports_root=exports, build_root=build, checkpoint_sha256="c" * 64)
    message = str(caught.value)
    assert sha256_file(spec.path(exports)) in message
    assert sha256_file(raw_export_path(build, spec.stem)) in message
    assert "--force" in message
