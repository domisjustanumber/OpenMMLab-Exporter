"""Tests of the hand-over tool (``pipeline/handover.py``, plan item D5).

The tests are hermetic: a tiny COCO-like dataset, tiny graphs, fake vector files in a fake
skellytracker checkout and a fake subprocess. No test runs uv, git, Docker or the real dataset.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from onnx_runtime.preprocess import affine_person_crop, make_normalizer
from pipeline import handover as ho
from pipeline import sidecar as sc
from tests._pipeline_fakes import FakeAdapter, Settings, make_dataset, write_graph

REPO_HEAD = "a" * 40
SPEC_HEAD = "b" * 40
FIELD_KEYS = ["bundle_format", "kind", "name", "contributor", "source_commit", "spec_commit", "sections", "related",
              "verdict", "batch_conversion", "batch_conversion_reason", "batch_forced", "batch_forced_reason",
              "no_static_reason", "external"]
EXTERNAL_KEYS = {"path", "role", "size", "batch", "precision", "published"}
SECTIONS = ["format.versioning", "pre.resize.letterbox", "pre.normalize", "post.object.decode",
            "post.object.selection.top_k"]

LETTERBOX_VECTORS = """\
section: pre.resize.letterbox
tolerance: 0.0001
unverified: "test copy"
cases:
  - id: top-left-half-up-landscape
    params: {target_size: [640, 640], pad_position: top_left, rounding: half_up}
    input: {src_w: 1920, src_h: 1080}
    expect: {n_w: 640, n_h: 360, left: 0, top: 0}
  - id: top-left-half-up-landscape-inverse
    function: inverse
    params: {target_size: [640, 640], pad_position: top_left, rounding: half_up}
    input: {src_w: 1920, src_h: 1080, model_xy: [320, 180]}
    expect: {source_xy: [960, 540]}
  - id: center-rounding-tie-half-up-inverse
    function: inverse
    params: {target_size: [640, 640], pad_position: center, rounding: half_up}
    input: {src_w: 1280, src_h: 101, model_xy: [320, 320]}
    expect: {source_xy: [640, 51.490196]}
"""

NORMALIZE_VECTORS = """\
section: pre.normalize
tolerance: 0.00001
unverified: "test copy"
cases:
  - id: imagenet-bgr
    params: {normalization: imagenet, color_format: bgr}
    input: {pixels_bgr: [[0, 0, 0], [255, 255, 255], [10, 128, 250], [200, 100, 50]]}
    expect:
      resolved_mode: imagenet
      channel_order: bgr
      values:
        - [-1.804444, -2.035714, -2.117904]
        - [2.64, 2.428571, 2.248908]
        - [-1.630153, 0.205182, 2.163285]
        - [1.681394, -0.285014, -1.261666]
  - id: unit-float-rgb
    params: {normalization: unit_float, color_format: rgb}
    input: {pixels_bgr: [[0, 0, 0]]}
    expect: {resolved_mode: unit_float, channel_order: rgb, values: [[0, 0, 0]]}
  - id: color-format-is-required
    function: none
    params: {}
    input: {sidecar: {input: {name: input}}}
    expect: {failed: [V-pre.normalize-1]}
"""

DATA_ONLY_VECTORS = """\
section: post.object.decode
tolerance: 0.00001
unverified: "test copy"
cases:
  - id: no-class-source-needs-is-person-only
    function: none
    params: {}
    input: {sidecar: {decode: {selection: nms}}}
    expect: {failed: [V-post.object.decode-9]}
"""

TOP_K_VECTORS = """\
section: post.object.selection.top_k
tolerance: 0.00001
unverified: "test copy"
cases:
  - id: keeps-the-top-k
    params: {top_k: 1}
    input: {scores: [0.5, 0.75]}
    expect: {kept_rows: [1]}
"""


class HandoverAdapter(FakeAdapter):
    """The fake detector with the hand-over hook."""

    def __init__(self, *args: Any, sections: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sections = list(SECTIONS if sections is None else sections)

    def sidecar_sections(self) -> list[str]:
        return list(self._sections)


class FakeRun:
    """The fake ``subprocess.run`` of git and of the batch check."""

    def __init__(self, repo: Path, spec: Path, *, verdict: str = "converts", reason: str | None = None,
                 returncode: int = 0) -> None:
        self.repo, self.spec = repo.resolve(), spec.resolve()
        self.verdict, self.reason, self.returncode = verdict, reason, returncode
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((list(command), dict(kwargs)))
        if command[0] == "git":
            head = REPO_HEAD if Path(command[2]).resolve() == self.repo else SPEC_HEAD
            return subprocess.CompletedProcess(command, 0, stdout=head + "\n", stderr="")
        if self.returncode:
            return subprocess.CompletedProcess(command, self.returncode, stdout="", stderr="error: import failed\n")
        out = Path(kwargs["cwd"]) / command[command.index("--out") + 1]
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps({"batch_conversion": self.verdict,
                                                     "batch_conversion_reason": self.reason}), encoding="utf-8")
        if self.verdict == "converts":
            (out / "conversion.yaml").write_text(json.dumps({"batching": {"batch_conversion": {
                "profile_id": "static-batch-v1"}}}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=f"batch_conversion: {self.verdict}\n", stderr="")

    def batch_calls(self) -> list[tuple[list[str], dict[str, Any]]]:
        return [call for call in self.calls if call[0][0] == "uv"]


class World:
    """A repository, a skellytracker checkout and a dataset beside each other in *tmp_path*."""

    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "OpenMMLab-Exporter"
        self.exports = self.repo / "exports"
        self.handover = self.repo / "plans" / "handover"
        self.spec = tmp_path / "freemocap" / "skellytracker"
        self.vectors = self.spec / "specs" / "model-sidecar" / "vectors"
        self.vectors.mkdir(parents=True)
        for name, text in (("pre.resize.letterbox", LETTERBOX_VECTORS), ("pre.normalize", NORMALIZE_VECTORS),
                           ("post.object.decode", DATA_ONLY_VECTORS), ("post.object.selection.top_k", TOP_K_VECTORS)):
            (self.vectors / f"{name}.yaml").write_bytes(text.encode("utf-8"))
        self.coco = make_dataset(tmp_path / "data")
        self.adapter = HandoverAdapter(Settings())
        self.family_dir = self.adapter.family_dir(self.exports)
        for identity in self.adapter.identities():
            for precision in self.adapter.precisions:
                for batch in ho.VERIFICATION_BATCHES:
                    write_graph(self.family_dir / f"{self.adapter.artifact_stem(identity, batch, precision)}.onnx",
                                batch)
        self.folder = self.handover / "model-fake-det@openmmlab-exporter"

    def run(self, fake: FakeRun | None = None, adapters: list[Any] | None = None,
            **kwargs: Any) -> tuple[int, list[str], FakeRun]:
        fake = fake or FakeRun(self.repo, self.spec)
        lines: list[str] = []
        status = ho.run_handover(adapters or [self.adapter], exports_root=self.exports, coco_root=kwargs.pop(
            "coco_root", self.coco), handover_root=self.handover, repo_root=self.repo, spec_root=self.spec, run=fake,
            out=lines.append, **kwargs)
        return status, lines, fake

    def spec_files(self) -> list[Path]:
        return sorted(path for path in self.spec.rglob("*") if path.is_file())


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# --------------------------------------------------------------------------- the full run


def test_run_writes_every_step_for_a_converting_family(world: World) -> None:
    before = world.spec_files()
    status, lines, fake = world.run()
    assert status == 0, lines

    fields = json.loads((world.folder / "fields.json").read_text(encoding="utf-8"))
    assert list(fields) == FIELD_KEYS
    assert fields["kind"] == "model" and fields["name"] == "fake-det" and fields["contributor"] == "openmmlab-exporter"
    assert fields["bundle_format"] == 1 and fields["related"] == []
    assert fields["source_commit"] == REPO_HEAD and fields["spec_commit"] == SPEC_HEAD
    assert fields["sections"] == SECTIONS
    assert fields["verdict"] == "pending" and fields["batch_conversion"] == "to run"
    assert fields["batch_conversion_reason"] is None
    assert fields["batch_forced"] is None and fields["batch_forced_reason"] is None
    assert fields["no_static_reason"] is None
    external = fields["external"]
    assert len(external) == 2 * 2 * 4
    assert all(set(item) == EXTERNAL_KEYS for item in external)
    assert all(item["path"].startswith("../../OpenMMLab-Exporter/exports/detectors/fake-det/") for item in external)
    assert all((world.spec / item["path"]).resolve().is_file() for item in external)
    assert all(item["published"] is (item["batch"] == 3) for item in external)
    assert all(item["role"] == "artifact" for item in external)
    assert [(item["size"], item["precision"], item["batch"]) for item in external[:5]] == [
        ("nano", "fp32", 1), ("nano", "fp32", 2), ("nano", "fp32", 3), ("nano", "fp32", 6), ("nano", "fp16", 1)]
    assert (world.folder / "fields.json").read_bytes().count(b"\r") == 0

    for size in ("nano", "medium"):
        items = np.load(world.folder / "payload" / "batch" / "inputs" / f"{size}.npy", allow_pickle=False)
        assert items.shape == (ho.INPUT_B_ITEMS, 3, 64, 64) and items.dtype == np.float32
        assert len(np.unique(items.reshape(4, -1), axis=0)) == 4

    ((command, options),) = fake.batch_calls()
    assert command == ["uv", "run", "--project", "../freemocap/skellytracker", "--no-sync", "python", "-B",
                       "../freemocap/skellytracker/tools/intake_bundle.py", "batch",
                       "--fields", "plans/handover/model-fake-det@openmmlab-exporter/fields.json",
                       "--out", "plans/handover/model-fake-det@openmmlab-exporter/payload/batch"]
    assert Path(options["cwd"]).resolve() == world.repo.resolve()

    runs = yaml.safe_load((world.folder / "payload" / "vector-runs.yaml").read_text(encoding="utf-8"))
    assert list(runs) == ["exporter", "commit", "runs"]
    assert runs["exporter"] == "OpenMMLab-Exporter" and runs["commit"] == REPO_HEAD
    keyed = {(run["section"], run["function"]): run for run in runs["runs"]}
    assert list(keyed) == [("format.versioning", "none"),
                           ("pre.resize.letterbox", "onnx_runtime/preprocess.py::letterbox"),
                           ("pre.resize.letterbox", "onnx_runtime/unprojection.py::inverse_points"),
                           ("pre.normalize", "onnx_runtime/preprocess.py::make_normalizer"),
                           ("post.object.decode", "none")]
    assert all(set(run) == {"section", "function", "vectors_sha256", "cases", "result"} for run in runs["runs"])
    assert keyed["format.versioning", "none"]["result"] == "no vectors"
    # A vector file with validator cases only also gets a no vectors run (skellytracker, 2026-11-09).
    assert keyed["post.object.decode", "none"] == {"section": "post.object.decode", "function": "none",
                                                "vectors_sha256": None, "cases": None, "result": "no vectors"}
    letterbox_run = keyed["pre.resize.letterbox", "onnx_runtime/preprocess.py::letterbox"]
    inverse_run = keyed["pre.resize.letterbox", "onnx_runtime/unprojection.py::inverse_points"]
    assert letterbox_run["cases"] == {"top-left-half-up-landscape": "pass"} and letterbox_run["result"] == "pass"
    # The fake family block uses top_left, half_up, imagenet and bgr (hand-over.md, Payload: not used).
    assert inverse_run["cases"] == {"top-left-half-up-landscape-inverse": "pass",
                                    "center-rounding-tie-half-up-inverse": "not used"}
    assert inverse_run["result"] == "pass"
    digest = ho.hashlib.sha256(LETTERBOX_VECTORS.encode()).hexdigest()
    assert letterbox_run["vectors_sha256"] == inverse_run["vectors_sha256"] == digest
    normalize_run = keyed["pre.normalize", "onnx_runtime/preprocess.py::make_normalizer"]
    assert normalize_run["cases"] == {"imagenet-bgr": "pass", "unit-float-rgb": "not used"}
    assert normalize_run["result"] == "pass"
    assert ("fake-det: vector runs: not used: pre.resize.letterbox center-rounding-tie-half-up-inverse: "
            "pad_position center (model: top_left)") in lines
    assert ("fake-det: vector runs: not used: pre.normalize unit-float-rgb: normalization unit_float "
            "(model: imagenet); color_format rgb (model: bgr)") in lines
    assert any("post.object.decode: the vector file has no numeric case" in line for line in lines)
    assert any("post.object.selection.top_k: the vector file has 1 numeric cases, but no host function" in line
               for line in lines)
    assert not any("vector runs: fail:" in line for line in lines)

    draft = world.folder / "sidecar" / "detectors" / "fake-det" / "fake-det.yaml"
    text = draft.read_text(encoding="utf-8")
    assert 'schema_version: "2.0.0"' in text and "\r" not in text
    document = yaml.safe_load(text)
    assert document["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    assert all("_b3_" in artifact["filename"] for size in document["sizes"].values()
               for artifact in size["onnx"]["precision_artifacts"].values())

    summary = (world.folder / "summary.txt").read_text(encoding="utf-8")
    assert summary.splitlines() == lines
    assert any("pack: not run" in line for line in lines)
    assert not list(world.folder.rglob("*.onnx"))
    assert world.spec_files() == before  # the tool writes nothing in the skellytracker checkout
    assert not (world.family_dir / "fake-det.yaml").exists()  # nor a sidecar in exports/


def test_a_to_run_verdict_writes_no_draft_and_gives_the_reason(world: World) -> None:
    draft = world.folder / "sidecar" / "detectors" / "fake-det" / "fake-det.yaml"
    draft.parent.mkdir(parents=True)
    draft.write_text("old draft\n", encoding="utf-8")
    status, lines, _fake = world.run(FakeRun(world.repo, world.spec, verdict="to run", reason="no-signal"))
    assert status == 0
    assert not draft.exists()  # an old draft does not agree with this run
    fields = json.loads((world.folder / "fields.json").read_text(encoding="utf-8"))
    assert fields["batch_conversion"] == "to run" and fields["batch_conversion_reason"] == "no-signal"
    message = [line for line in lines if "draft sidecar: not written" in line]
    assert message and "V-common.sizes_and_artifacts-12" in message[0]
    assert message[0] in (world.folder / "summary.txt").read_text(encoding="utf-8")
    assert any("verdict to run" in line for line in lines)


def test_a_missing_verification_batch_sets_the_reason(world: World) -> None:
    for path in world.family_dir.glob("*_b6_*.onnx"):
        path.unlink()
    stale = world.folder / "payload" / "batch" / "inputs" / "gone.npy"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    status, lines, _fake = world.run(FakeRun(world.repo, world.spec, verdict="to run",
                                             reason="missing-verification-batch"))
    assert status == 0
    fields = json.loads((world.folder / "fields.json").read_text(encoding="utf-8"))
    assert fields["batch_conversion_reason"] == "missing-verification-batch"
    assert {item["batch"] for item in fields["external"]} == {1, 2, 3}
    assert any("nano/fp32/b6" in line for line in lines)
    assert not stale.exists()  # input B of an earlier run does not stay in the payload


def test_a_failed_batch_command_exits_1(world: World) -> None:
    status, lines, _fake = world.run(FakeRun(world.repo, world.spec, returncode=1))
    assert status == 1
    assert any("batch: exit code 1: error: import failed" in line for line in lines)
    assert any("verdict missing" in line for line in lines)
    assert any("draft sidecar: not written" in line for line in lines)


def _draft(world: World) -> Path:
    return world.folder / "sidecar" / "detectors" / "fake-det" / "fake-det.yaml"


def test_missing_coco_data_skips_the_batch_check(world: World, tmp_path: Path) -> None:
    status, lines, fake = world.run(coco_root=tmp_path / "no-data")
    assert status == 1
    assert not fake.batch_calls()
    assert any("error: input B:" in line for line in lines)
    assert any("batch: not run" in line for line in lines)
    assert (world.folder / "payload" / "vector-runs.yaml").is_file()


class StoppedRun(FakeRun):
    """A batch check that stops before it writes or removes its files (as a wrong venv does)."""

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if command[0] == "git":
            return super().__call__(command, **kwargs)
        self.calls.append((list(command), dict(kwargs)))
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="error: batch runs only in the .venv\n")


class FailingRun(FakeRun):
    """A batch command that does not start."""

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if command[0] == "git":
            return super().__call__(command, **kwargs)
        raise FileNotFoundError("uv")


@pytest.mark.parametrize("second", ["no input B", "stopped", "did not start"])
def test_a_later_run_never_takes_the_verdict_of_an_earlier_run(world: World, tmp_path: Path, second: str) -> None:
    status, _lines, _fake = world.run(FakeRun(world.repo, world.spec, verdict="to run", reason="no-signal"))
    assert status == 0
    status, _lines, _fake = world.run()  # converts
    assert status == 0 and _draft(world).is_file()
    batch_dir = world.folder / "payload" / "batch"
    assert (batch_dir / "conversion.yaml").is_file() and list((batch_dir / "inputs").glob("*.npy"))
    # An old 'to run' report with a reason must not reach the fields file either.
    (batch_dir / "report.json").write_text(json.dumps({"batch_conversion": "to run",
                                                       "batch_conversion_reason": "no-signal"}), encoding="utf-8")

    if second == "no input B":
        status, lines, _fake = world.run(coco_root=tmp_path / "no-data")
    elif second == "stopped":
        status, lines, _fake = world.run(StoppedRun(world.repo, world.spec))
    else:
        status, lines, _fake = world.run(FailingRun(world.repo, world.spec))
    assert status == 1
    assert any("verdict missing: the batch check of this run did not complete" in line for line in lines)
    assert not any("verdict converts" in line for line in lines)
    assert not _draft(world).exists()
    assert any("draft sidecar: not written" in line for line in lines)
    assert not any((batch_dir / name).exists() for name in ho.BATCH_OUTPUTS)
    fields = json.loads((world.folder / "fields.json").read_text(encoding="utf-8"))
    assert fields["batch_conversion_reason"] is None
    if second == "no input B":
        assert not list((batch_dir / "inputs").glob("*.npy"))  # input B of the earlier run is gone
    # The run sidecar reads the same folder, so it does not see the earlier verdict either.
    assert sc.batch_conversion_verdict("fake-det", handover_root=world.handover)[0] != "converts"


def _dataset_paths(world: World) -> tuple[Path, Path]:
    coco = world.coco / "coco"
    return coco / "annotations" / "instances_val2017.json", coco / "images" / "val2017"


def test_write_input_b_removes_its_files_when_a_size_fails(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts = ho.verification_artifacts(world.adapter, world.exports)
    images = ho.select_images(*_dataset_paths(world))
    real = ho.input_b
    calls = {"count": 0}

    def flaky(*args: Any, **kwargs: Any) -> np.ndarray:
        calls["count"] += 1
        if calls["count"] == 2:
            raise ho.HandoverError("the second size fails")
        return real(*args, **kwargs)

    monkeypatch.setattr(ho, "input_b", flaky)
    inputs = world.folder / "payload" / "batch" / "inputs"
    with pytest.raises(ho.HandoverError, match="the second size fails"):
        ho.write_input_b(world.adapter, artifacts, inputs, images)
    assert not list(inputs.glob("*.npy"))


def test_only_families_with_a_2_0_0_writer_get_a_hand_over(world: World) -> None:
    draft_writer = HandoverAdapter(Settings(), family="draft-det", sidecar_writer=False)
    status, lines, _fake = world.run(adapters=[draft_writer])
    assert status == 2
    assert lines[0] == "draft-det: no hand-over: capabilities['sidecar_writer'] is False (a draft sidecar writer)"
    assert not (world.handover / "model-draft-det@openmmlab-exporter").exists()
    status, lines, _fake = world.run(adapters=[draft_writer, world.adapter])
    assert status == 0 and (world.folder / "fields.json").is_file()


def test_a_family_without_the_hook_is_an_error(world: World) -> None:
    status, lines, _fake = world.run(adapters=[FakeAdapter(Settings())])
    assert status == 1
    assert any("fake-det: error:" in line and "sidecar_sections" in line for line in lines)


def test_a_family_without_artifacts_is_an_error(world: World) -> None:
    other = HandoverAdapter(Settings(), family="empty-det")
    status, lines, _fake = world.run(adapters=[other])
    assert status == 1
    assert any("no valid artifact of the verification batches 1, 2, 3 and 6" in line for line in lines)


# --------------------------------------------------------------------------- fields helpers


def test_external_path_starts_at_the_skellytracker_root(world: World) -> None:
    path = world.family_dir / "fake-det-nano_b3_fp32.onnx"
    assert ho.external_path(path, world.spec) == "../../OpenMMLab-Exporter/exports/detectors/fake-det/" + path.name
    with pytest.raises(ho.HandoverError, match="inside the skellytracker checkout"):
        ho.external_path(world.vectors / "pre.normalize.yaml", world.spec)


def test_missing_verification_batches_lists_each_pair() -> None:
    external = [{"size": "s", "precision": "fp32", "batch": batch} for batch in (1, 3)]
    assert ho.missing_verification_batches(external) == ["s/fp32/b2", "s/fp32/b6"]
    assert ho.missing_verification_batches([]) == []


def test_fields_document_without_git_uses_the_no_git_text() -> None:
    fields = ho.fields_document(model_id="m", sections=["format.versioning"], external=[], source_commit=None,
                                spec_commit=SPEC_HEAD)
    assert fields["source_commit"] == "none (no git repo)"
    assert list(fields) == FIELD_KEYS


def test_git_head_accepts_only_40_hex() -> None:
    def run(command, **_kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="not a sha\n")

    assert ho.git_head(Path("."), run) is None
    assert ho.git_head(Path("."), lambda c, **k: subprocess.CompletedProcess(c, 0, stdout=REPO_HEAD)) == REPO_HEAD
    assert ho.git_head(Path("."), lambda c, **k: subprocess.CompletedProcess(c, 128, stdout=REPO_HEAD)) is None


# --------------------------------------------------------------------------- input B


def _annotations(tmp_path: Path, annotations: list[dict[str, Any]], image_ids: list[int]) -> tuple[Path, Path]:
    images = tmp_path / "images"
    images.mkdir()
    for image_id in image_ids:
        Image.new("RGB", (8, 8), color=(image_id, 0, 0)).save(images / f"{image_id:012d}.jpg")
    file = tmp_path / "instances.json"
    file.write_text(json.dumps({
        "images": [{"id": image_id, "file_name": f"{image_id:012d}.jpg"} for image_id in image_ids],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}],
    }), encoding="utf-8")
    return file, images


def test_select_images_takes_the_lowest_ids_with_a_non_crowd_person(tmp_path: Path) -> None:
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "iscrowd": 1},  # crowd only
        {"id": 2, "image_id": 2, "category_id": 2, "bbox": [0, 0, 5, 5], "iscrowd": 0},  # no person
        {"id": 3, "image_id": 3, "category_id": 1, "bbox": [0, 0, 0, 5], "iscrowd": 0},  # empty box
        {"id": 4, "image_id": 4, "category_id": 1, "bbox": [1, 1, 2, 2], "iscrowd": 0},
        {"id": 5, "image_id": 4, "category_id": 1, "bbox": [0, 0, 4, 5], "iscrowd": 0},  # the largest box
        {"id": 6, "image_id": 4, "category_id": 1, "bbox": [2, 2, 5, 4], "iscrowd": 0},  # same area: first wins
        {"id": 7, "image_id": 9, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},
        {"id": 8, "image_id": 7, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},
        {"id": 9, "image_id": 6, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},
        {"id": 10, "image_id": 5, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},
        {"id": 11, "image_id": 8, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},  # no image file
    ]
    file, images = _annotations(tmp_path, annotations, [1, 2, 3, 4, 5, 6, 7, 9])
    chosen = ho.select_images(file, images, count=4)
    assert [item.image_id for item in chosen] == [4, 5, 6, 7]
    assert chosen[0].person_xyxy == (0.0, 0.0, 4.0, 5.0)
    assert chosen[1].person_xyxy == (1.0, 2.0, 4.0, 6.0)
    with pytest.raises(ho.HandoverError, match="only 5 exist"):  # 4, 5, 6, 7 and 9
        ho.select_images(file, images)  # the default count is INPUT_B_ITEMS (6)


def test_preprocess_image_uses_the_affine_crop_for_affine_person_crop() -> None:
    image = np.arange(40 * 30 * 3, dtype=np.uint8).reshape(40, 30, 3)
    resize = {"method": "affine_crop", "interpolation": "linear",
              "crop_policy": {"expand_ratio": 1.25, "maintain_aspect_ratio": True, "pad_value": 0}}
    spec = {"height": 32, "width": 24, "resize": resize, "normalization": "imagenet_rgb", "color_format": "rgb"}
    tensor = ho.preprocess_image(image, (2, 3, 20, 35), spec)
    crop, _meta = affine_person_crop(image, (2, 3, 20, 35), (32, 24), resize, color_format="rgb")
    assert tensor.shape == (3, 32, 24)
    np.testing.assert_array_equal(tensor, make_normalizer("imagenet_rgb", "rgb")(crop))
    # A float32 resize gives a float32 crop. The normalizer takes its fractional pixels.
    float_resize = {**resize, "compute_dtype": "float32"}
    float_tensor = ho.preprocess_image(image, (2, 3, 20, 35), {**spec, "resize": float_resize})
    float_crop, _meta = affine_person_crop(image, (2, 3, 20, 35), (32, 24), float_resize, color_format="rgb")
    assert float_crop.dtype == np.float32
    np.testing.assert_array_equal(float_tensor, make_normalizer("imagenet_rgb", "rgb")(float_crop))
    with pytest.raises(ho.HandoverError, match="no preprocessing for input.resize.method 'stretch'"):
        ho.preprocess_image(image, (0, 0, 1, 1), {**spec, "resize": {"method": "stretch"}})


def test_preprocess_image_gives_the_compute_dtype_to_the_normalizer(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.arange(40 * 30 * 3, dtype=np.uint8).reshape(40, 30, 3)
    resize = {"method": "affine_crop", "interpolation": "linear", "crop_policy": {"expand_ratio": 1.25}}
    spec = {"height": 32, "width": 24, "resize": resize, "normalization": "imagenet_rgb", "color_format": "rgb"}
    seen: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("compute_dtype"))
        return make_normalizer(*args, **kwargs)

    monkeypatch.setattr(ho, "make_normalizer", spy)
    ho.preprocess_image(image, (2, 3, 20, 35), spec)
    ho.preprocess_image(image, (2, 3, 20, 35), {**spec, "resize": {**resize, "compute_dtype": "float32"}})
    assert seen == ["uint8", "float32"]


def test_preprocess_image_refuses_a_float32_letterbox() -> None:
    # The host letterbox resizes only in uint8 (pre/interpolation.md: the host resizes in compute_dtype).
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    resize = {"method": "letterbox", "interpolation": "linear"}
    spec = {"height": 4, "width": 4, "resize": resize, "normalization": "none", "color_format": "bgr"}
    assert ho.preprocess_image(image, (0, 0, 1, 1), {**spec, "resize": {**resize, "compute_dtype": "uint8"}}).shape \
        == (3, 4, 4)
    with pytest.raises(ho.HandoverError, match="letterbox resizes only in uint8, not compute_dtype 'float32'"):
        ho.preprocess_image(image, (0, 0, 1, 1), {**spec, "resize": {**resize, "compute_dtype": "float32"}})


def test_input_b_has_the_graph_dtype_and_refuses_repeats(world: World) -> None:
    dataset_images = sorted((world.coco / "coco" / "images" / "val2017").glob("*.jpg"))
    images = [ho.InputImage(index, path, (10.0, 10.0, 30.0, 30.0)) for index, path in enumerate(dataset_images[:4])]
    spec = world.adapter.onnx_input(world.adapter.identities()[0])
    items = ho.input_b({**spec, "normalization": "none"}, images, np.uint8, [3, 3, 64, 64])
    assert items.dtype == np.uint8 and items.shape == (4, 3, 64, 64)
    with pytest.raises(ho.HandoverError, match="needs normalization none"):
        ho.input_b(spec, images, np.uint8, [3, 3, 64, 64])
    float_resize = {**spec["resize"], "compute_dtype": "float32"}
    with pytest.raises(ho.HandoverError, match="needs an 8-bit resize"):
        ho.input_b({**spec, "normalization": "none", "resize": float_resize}, images, np.uint8, [3, 3, 64, 64])
    with pytest.raises(ho.HandoverError, match=r"shape \[3, 64, 64\], but the graph input is \[3, 3, 32, 32\]"):
        ho.input_b(spec, images, np.float32, [3, 3, 32, 32])
    with pytest.raises(ho.HandoverError, match="more than once"):
        ho.input_b(spec, [images[0], images[0], images[1], images[2]], np.float32, [3, 3, 64, 64])


def test_graph_input_reads_the_first_input(world: World) -> None:
    dtype, dims = ho.graph_input(world.family_dir / "fake-det-nano_b3_fp16.onnx")
    assert dtype is np.float32 and dims == [3, 3, 64, 64]


# --------------------------------------------------------------------------- vector runs


def test_agrees_follows_vector_form() -> None:
    assert ho.agrees({"a": 5}, {"a": 5.0}) is True
    assert ho.agrees({"a": 1.0}, {"a": 1.00001}, tolerance=0.0001) is True
    assert ho.agrees({"a": 5}, {"a": 6}, tolerance=10) is False  # integers on both sides must be equal
    assert ho.agrees({"a": float("nan")}, {"a": float("nan")}) is True
    assert ho.agrees({"a": 1}, {"a": 1, "b": 2}) is False
    assert ho.agrees({"a": 0.0}, {"a": 359.99}, {"compare": {"a": {"atol": 0.1, "period": 360}}}) is True
    assert ho.agrees({"a": None}, {"a": None}) is True
    assert ho.agrees({"a": [1, 2]}, {"a": [1]}) is False


def test_is_host_case_leaves_out_validator_cases() -> None:
    assert ho.is_host_case({"id": "a", "params": {}, "input": {}, "expect": {"x": 1}})
    assert not ho.is_host_case({"id": "b", "function": "none", "params": {}, "input": {}, "expect": {"failed": []}})
    assert not ho.is_host_case({"id": "c", "params": {}, "input": {}, "expect": {"error": "V-x-1"}})
    assert ho.is_host_case({"id": "d", "function": "border", "params": {}, "input": {}, "expect": {"border": [0]}})


def _vector_file(root: Path, section: str, cases: list[dict[str, Any]], tolerance: float = 0.0001) -> Path:
    path = root / "specs" / "model-sidecar" / "vectors" / f"{section}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"section": section, "tolerance": tolerance, "unverified": "test",
                                    "cases": cases}, sort_keys=False), encoding="utf-8")
    return path


def _case(case_id: str, params: dict, given: dict, expect: dict, function: str | None = None) -> dict[str, Any]:
    case: dict[str, Any] = {"id": case_id}
    if function:
        case["function"] = function
    case.update({"params": params, "input": given, "expect": expect})
    return case


def _outcomes(tmp_path: Path, section: str, cases: list[dict[str, Any]], method: str | None = None,
              tolerance: float = 0.0001) -> tuple[dict, ho.VectorRuns]:
    _vector_file(tmp_path, section, cases, tolerance)
    result = ho.run_vectors([section], spec_root=tmp_path, resize_method=method)
    return result.runs[0], result


def test_affine_cases_run_through_the_host_crop(tmp_path: Path) -> None:
    params = {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True}
    cases = [
        _case("tall-box-grows-width", params, {"bbox_xyxy": [100, 50, 300, 450]},
              {"center": [200, 250], "crop_w": 375, "crop_h": 500, "matrix": [[0.512, 0, -6.4], [0, 0.512, 0]]}),
        _case("tall-box-grows-width-inverse", params, {"bbox_xyxy": [100, 50, 300, 450], "model_xy": [96, 128]},
              {"source_xy": [200, 250]}, "inverse"),
        _case("scalar-pad-fills-each-channel", {**params, "pad_value": 114},
              {"src_w": 640, "src_h": 480, "bbox_xyxy": [0, 0, 200, 400]}, {"border": [114, 114, 114]}, "border"),
        _case("wrong-expect", params, {"bbox_xyxy": [100, 50, 300, 450], "model_xy": [96, 128]},
              {"source_xy": [201, 250]}, "inverse"),
        _case("unknown-function", params, {"bbox_xyxy": [100, 50, 300, 450]}, {"x": 1}, "rotate"),
    ]
    _vector_file(tmp_path, "pre.resize.affine_crop", cases, 0.0001)
    result = ho.run_vectors(["pre.resize.affine_crop"], spec_root=tmp_path, resize_method=None)
    runs = {run["function"]: run for run in result.runs}
    assert list(runs) == ["onnx_runtime/preprocess.py::affine_crop_geometry",
                          "onnx_runtime/preprocess.py::unproject_affine",
                          "onnx_runtime/preprocess.py::affine_person_crop"]
    # A case that the host cannot express belongs to the default function of the section.
    assert runs["onnx_runtime/preprocess.py::affine_crop_geometry"]["cases"] == {
        "tall-box-grows-width": "pass", "unknown-function": "fail"}
    assert runs["onnx_runtime/preprocess.py::unproject_affine"]["cases"] == {
        "tall-box-grows-width-inverse": "pass", "wrong-expect": "fail"}
    assert runs["onnx_runtime/preprocess.py::affine_person_crop"] == {
        "section": "pre.resize.affine_crop", "function": "onnx_runtime/preprocess.py::affine_person_crop",
        "vectors_sha256": runs["onnx_runtime/preprocess.py::unproject_affine"]["vectors_sha256"],
        "cases": {"scalar-pad-fills-each-channel": "pass"}, "result": "pass"}
    assert [run["result"] for run in result.runs] == ["fail", "fail", "pass"]
    assert any("wrong-expect: got" in line and line.endswith("(run: onnx_runtime/preprocess.py::unproject_affine)")
               for line in result.failures)
    assert any("unknown-function: cannot express" in line
               and line.endswith("(run: onnx_runtime/preprocess.py::affine_crop_geometry)") for line in result.failures)


NMS_BASE = {"classes": ["person"], "iou_threshold": 0.5, "score_threshold": 0.05, "min_score": 0}
NMS_FIELDS = ["x1", "y1", "x2", "y2", "score", "class_index"]
LETTERBOX_512 = {"method": "letterbox", "target_size": [512, 512], "pad_position": "center", "rounding": "half_even"}


def test_nms_cases_run_through_the_host_decoder(tmp_path: Path) -> None:
    # Copies of cases of vectors/post.object.selection.nms.yaml (skellytracker 139d965), with their ids.
    person = NMS_BASE
    cases = [
        _case("suppress-overlap-and-threshold", {**person, "class_agnostic": False},
              {"boxes": [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 10]],
               "scores": [0.9, 0.8, 0.7, 0.04]},
              {"kept_rows": [0, 2], "scores": [0.9, 0.7], "class_indices": [0, 0],
               "boxes_xyxy": [[0, 0, 10, 10], [20, 20, 30, 30]], "boxes_space": "model_input"}),
        _case("class-agnostic-suppresses-across-classes",
              {**NMS_BASE, "classes": ["person", "car"], "score_field": "score", "class_field": "class_index",
               "class_agnostic": True},
              {"fields": NMS_FIELDS, "rows": [[0, 0, 10, 10, 0.875, 0], [0, 0, 10, 10, 0.75, 1]]},
              {"kept_rows": [0], "scores": [0.875], "class_indices": [0], "boxes_xyxy": [[0, 0, 10, 10]],
               "boxes_space": "model_input"}),
        _case("class-is-the-model-class-index",
              {**NMS_BASE, "classes": ["person", "car", "bicycle"], "score_field": "score",
               "class_field": "class_index"},
              {"fields": NMS_FIELDS, "rows": [[0, 0, 8, 8, 0.75, 0], [10, 0, 18, 8, 0.5, 2]]},
              {"kept_rows": [0, 1], "scores": [0.75, 0.5], "class_indices": [0, 2],
               "boxes_xyxy": [[0, 0, 8, 8], [10, 0, 18, 8]], "boxes_space": "model_input"}),
        _case("class-filter-comes-before-nms",
              {**NMS_BASE, "classes": ["person", "car"], "score_field": "score", "class_field": "class_index",
               "class_agnostic": True, "keep_classes": ["person"]},
              {"fields": NMS_FIELDS, "rows": [[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 10, 0.8, 0]]},
              {"kept_rows": [1], "scores": [0.8], "class_indices": [0], "boxes_xyxy": [[0, 0, 10, 10]],
               "boxes_space": "model_input"}),
        _case("box-format-cxcywh", {**person, "box_format": "cxcywh"},
              {"boxes": [[6, 5, 12, 10], [10, 5, 12, 10]], "scores": [0.75, 0.5]},
              {"kept_rows": [0, 1], "scores": [0.75, 0.5], "class_indices": [0, 0],
               "boxes_xyxy": [[0, 0, 12, 10], [4, 0, 16, 10]], "boxes_space": "model_input"}),
        _case("size-filter-comes-after-post-nms-top-k",
              {**person, "post_nms_top_k": 2, "min_box_size": 10, "input_size": [100, 100],
               "resize": {"method": "none"}},
              {"src_w": 100, "src_h": 100, "boxes": [[0, 0, 10, 10], [50, 50, 70, 70], [20, 0, 40, 20]],
               "scores": [0.9, 0.8, 0.7]},
              {"kept_rows": [1], "scores": [0.8], "class_indices": [0], "boxes_xyxy": [[50, 50, 70, 70]],
               "boxes_space": "source"}),
        _case("nms-comes-before-the-clamp", {**person, "input_size": [100, 100], "resize": {"method": "none"}},
              {"src_w": 100, "src_h": 100, "boxes": [[-20, 0, 10, 10], [0, 0, 10, 10]], "scores": [0.9, 0.8]},
              {"kept_rows": [0, 1], "scores": [0.9, 0.8], "class_indices": [0, 0],
               "boxes_xyxy": [[0, 0, 10, 10], [0, 0, 10, 10]], "boxes_space": "source"}),
        _case("size-filter-uses-source-pixels",
              {**person, "min_box_size": 100, "input_size": [512, 512], "resize": LETTERBOX_512},
              {"src_w": 1920, "src_h": 1080, "boxes": [[100, 150, 200, 250], [300, 150, 330, 200]],
               "scores": [0.9, 0.8]},
              {"kept_rows": [0, 1], "scores": [0.9, 0.8], "class_indices": [0, 0],
               "boxes_xyxy": [[375, 142.5, 750, 517.5], [1125, 142.5, 1237.5, 330]], "boxes_space": "source"}),
        # Two test-only cases: a parameter that the host does not have, and a wrong expect.
        _case("unknown-parameter", {**person, "soft_nms": True}, {"boxes": [[0, 0, 8, 8]], "scores": [0.9]},
              {"kept_rows": [0]}),
        _case("wrong-class-index", person, {"boxes": [[0, 0, 8, 8]], "scores": [0.9]},
              {"kept_rows": [0], "scores": [0.9], "class_indices": [1], "boxes_xyxy": [[0, 0, 8, 8]],
               "boxes_space": "model_input"}),
    ]
    run, result = _outcomes(tmp_path, "post.object.selection.nms", cases, tolerance=0.00001)
    assert run["function"] == "onnx_runtime/decode_nms.py::NmsDecoder" and len(result.runs) == 1
    assert run["cases"] == {**{case["id"]: "pass" for case in cases[:-2]}, "unknown-parameter": "fail",
                            "wrong-class-index": "fail"}
    assert any("unknown-parameter: cannot express: the host has no parameter soft_nms" in line
               for line in result.failures)
    assert any("wrong-class-index: got" in line for line in result.failures)


def test_unprojection_cases_route_points_boxes_and_the_size_filter(tmp_path: Path) -> None:
    # Copies of cases of vectors/post.unprojection.yaml (skellytracker 8351b7f), with their ids.
    letterbox_resize = {"method": "letterbox", "target_size": [640, 640], "pad_position": "center",
                        "rounding": "half_even"}
    affine_resize = {"method": "affine_crop", "target_size": [256, 192], "expand_ratio": 1,
                     "maintain_aspect_ratio": True}
    box = {"scale": "pixel", "input_size": [640, 640], "resize": letterbox_resize}
    cases = [
        _case("normalized-11-affine-person-crop", {"scale": "normalized_11", "input_size": [256, 192],
                                                   "resize": affine_resize},
              {"bbox_xyxy": [100, 200, 196, 328], "decoded_xy": [0, 0]},
              {"model_xy": [96, 128], "source_xy": [148, 264]}),
        _case("normalized-01-top-left-corner", {"scale": "normalized_01", "input_size": [640, 640],
                                                "resize": letterbox_resize},
              {"src_w": 1920, "src_h": 1080, "decoded_xy": [0, 0]}, {"model_xy": [0, 0], "source_xy": [0, -420]}),
        _case("box-clamp-default-is-true", box, {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 200, 400]},
              {"model_xyxy": [-20, 100, 200, 400], "source_xyxy": [-60, -120, 600, 780],
               "output_xyxy": [0, 0, 600, 780]}),
        _case("box-clamp-boxes-false-keeps-negative-values", {**box, "clamp_boxes": False},
              {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 200, 400]},
              {"model_xyxy": [-20, 100, 200, 400], "source_xyxy": [-60, -120, 600, 780],
               "output_xyxy": [-60, -120, 600, 780]}),
        _case("normalized-01-stretch", {"scale": "normalized_01", "input_size": [640, 640],
                                        "resize": {"method": "stretch", "target_size": [640, 640]}},
              {"src_w": 1920, "src_h": 1080, "decoded_xy": [0.25, 0.75]},
              {"model_xy": [160, 480], "source_xy": [480, 810]}),
        _case("normalized-01-fit", {"scale": "normalized_01", "input_size": [640, 640],
                                    "resize": {"method": "fit", "target_size": [640, 640]}},
              {"src_w": 1280, "src_h": 720, "decoded_xy": [0.25, 0.5]},
              {"model_xy": [160, 320], "source_xy": [320, 360]}),
        _case("normalized-01-no-resize", {"scale": "normalized_01", "input_size": [480, 640],
                                          "resize": {"method": "none"}},
              {"src_w": 640, "src_h": 480, "decoded_xy": [0.5, 0.25]},
              {"model_xy": [320, 120], "source_xy": [320, 120]}),
        _case("box-width-above-min-box-size-is-kept", {**box, "min_box_size": 29.5},
              {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [100, 200, 110, 300]},
              {"model_xyxy": [100, 200, 110, 300], "source_xyxy": [300, 180, 330, 480],
               "output_xyxy": [300, 180, 330, 480]}),
        _case("box-min-box-size-after-the-clamp", {**box, "min_box_size": 20},
              {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 5, 400]},
              {"model_xyxy": [-20, 100, 5, 400], "source_xyxy": [-60, -120, 15, 780], "output_xyxy": None}),
    ]
    _vector_file(tmp_path, "post.unprojection", cases, 0.0001)
    expected = [
        ("onnx_runtime/unprojection.py::unproject_points",
         {"normalized-11-affine-person-crop": "pass", "normalized-01-top-left-corner": "pass",
          "normalized-01-stretch": "pass", "normalized-01-fit": "pass", "normalized-01-no-resize": "pass"}, "pass"),
        ("onnx_runtime/unprojection.py::unproject_boxes",
         {"box-clamp-default-is-true": "pass", "box-clamp-boxes-false-keeps-negative-values": "pass"}, "pass"),
        ("onnx_runtime/decode_nms.py::NmsDecoder",
         {"box-width-above-min-box-size-is-kept": "pass", "box-min-box-size-after-the-clamp": "pass"}, "pass"),
    ]
    # The case selects the host function, not the resize method of the family.
    for method in ("affine_crop", "letterbox"):
        result = ho.run_vectors(["post.unprojection"], spec_root=tmp_path, resize_method=method)
        assert [(run["function"], run["cases"], run["result"]) for run in result.runs] == expected
        assert result.failures == []


def test_unprojection_box_filter_case_takes_each_field_from_the_decoder() -> None:
    resize = {"method": "letterbox", "target_size": [640, 640], "pad_position": "center", "rounding": "half_even"}
    params = {"scale": "pixel", "input_size": [640, 640], "resize": resize, "min_box_size": 20}
    given = {"src_w": 1920, "src_h": 1080, "decoded_xyxy": [-20, 100, 5, 400]}
    result = ho.plain(ho.unprojection_case(ho.HostFunctions(), "run", params, given))
    assert result == {"model_xyxy": [-20, 100, 5, 400], "source_xyxy": [-60, -120, 15, 780], "output_xyxy": None}
    kept = ho.plain(ho.unprojection_case(ho.HostFunctions(), "run", {**params, "clamp_boxes": False}, given))
    assert kept["output_xyxy"] == [-60, -120, 15, 780]  # box-min-box-size-with-clamp-boxes-false


def test_normalize_cases_run_every_mode_of_the_host_normalizer(tmp_path: Path) -> None:
    # Copies of cases of vectors/pre.normalize.yaml (skellytracker 8351b7f), with their ids.
    pixels = [[0, 0, 0], [255, 255, 255], [10, 128, 250], [200, 100, 50]]
    none_rgb = [[0, 0, 0], [255, 255, 255], [250, 128, 10], [50, 100, 200]]
    cases = [
        _case("none-uint8", {"normalization": "none", "color_format": "rgb", "dtype": "uint8"},
              {"pixels_bgr": pixels}, {"resolved_mode": "none", "channel_order": "rgb", "values": none_rgb}),
        _case("imagenet-rgb", {"normalization": "imagenet", "color_format": "rgb"}, {"pixels_bgr": pixels},
              {"resolved_mode": "imagenet", "channel_order": "rgb",
               "values": [[-2.117904, -2.035714, -1.804444], [2.248908, 2.428571, 2.64],
                          [2.163285, 0.205182, -1.630153], [-1.261666, -0.285014, 1.681394]]}),
        _case("unit-float-rgb", {"normalization": "unit_float", "color_format": "rgb"}, {"pixels_bgr": pixels},
              {"resolved_mode": "unit_float", "channel_order": "rgb",
               "values": [[0, 0, 0], [1, 1, 1], [0.980392, 0.501961, 0.039216], [0.196078, 0.392157, 0.784314]]}),
        _case("custom-scale-defaults-to-one",
              {"normalization": {"mode": "custom", "mean": [1, 2, 3], "std": [2, 2, 2]}, "color_format": "bgr"},
              {"pixels_bgr": pixels},
              {"resolved_mode": "custom", "channel_order": "bgr",
               "values": [[-0.5, -1, -1.5], [127, 126.5, 126], [4.5, 63, 123.5], [99.5, 49, 23.5]]}),
        _case("precision-override", {"normalization": "unit_float", "normalization_by_precision": {"fp16": "none"},
                                     "precision": "fp16", "color_format": "rgb", "dtype": "uint8"},
              {"pixels_bgr": pixels}, {"resolved_mode": "none", "channel_order": "rgb", "values": none_rgb}),
        # Two test-only cases: a parameter that the host does not have, and a refusal of the host.
        _case("unknown-parameter", {"normalization": "none", "color_format": "rgb", "gamma": 2.2},
              {"pixels_bgr": pixels}, {"resolved_mode": "none"}),
        _case("unit-float-cannot-be-uint8", {"normalization": "unit_float", "color_format": "rgb", "dtype": "uint8"},
              {"pixels_bgr": pixels}, {"resolved_mode": "unit_float"}),
    ]
    run, result = _outcomes(tmp_path, "pre.normalize", cases, tolerance=0.00001)
    assert run["function"] == "onnx_runtime/preprocess.py::make_normalizer"
    assert run["cases"] == {**{case["id"]: "pass" for case in cases[:-2]}, "unknown-parameter": "fail",
                            "unit-float-cannot-be-uint8": "fail"}
    assert any("unknown-parameter: cannot express: the host has no parameter gamma" in line for line in result.failures)
    assert any("unit-float-cannot-be-uint8: ValueError: a uint8 input needs normalization none" in line
               for line in result.failures)


def test_normalize_cases_take_the_compute_dtype_of_resize(tmp_path: Path) -> None:
    # float32-resize-pixels of vectors/pre.normalize.yaml (skellytracker 0631470), with its id.
    cases = [
        _case("float32-resize-pixels",
              {"normalization": "unit_float", "color_format": "bgr", "dtype": "float32",
               "resize": {"compute_dtype": "float32"}},
              {"pixels_bgr": [[127.5, 0.25, 254.75], [-3.5, 260, 128]]},
              {"resolved_mode": "unit_float", "channel_order": "bgr",
               "values": [[0.5, 0.00098, 0.99902], [-0.013725, 1.019608, 0.501961]]}),
        # Test-only cases: fractional pixels of an 8-bit resize, and a float32 resize for a uint8 input.
        _case("uint8-pixels-are-integers", {"normalization": "none", "color_format": "bgr", "dtype": "float32"},
              {"pixels_bgr": [[127.5, 0, 0]]}, {"resolved_mode": "none", "channel_order": "bgr",
                                                "values": [[127.5, 0, 0]]}),
        _case("uint8-needs-an-8-bit-resize",
              {"normalization": "none", "color_format": "bgr", "dtype": "uint8",
               "resize": {"compute_dtype": "float32"}},
              {"pixels_bgr": [[1, 2, 3]]}, {"resolved_mode": "none", "channel_order": "bgr", "values": [[1, 2, 3]]}),
        _case("resize-is-not-a-map", {"normalization": "none", "color_format": "bgr", "resize": "float32"},
              {"pixels_bgr": [[1, 2, 3]]}, {"resolved_mode": "none"}),
    ]
    run, result = _outcomes(tmp_path, "pre.normalize", cases, tolerance=0.00001)
    assert run["cases"] == {"float32-resize-pixels": "pass", "uint8-pixels-are-integers": "fail",
                            "uint8-needs-an-8-bit-resize": "fail", "resize-is-not-a-map": "fail"}
    assert any("uint8-pixels-are-integers: ValueError: the pixels of an 8-bit resize must be integers" in line
               for line in result.failures)
    assert any("uint8-needs-an-8-bit-resize: ValueError: a uint8 input needs input.resize.compute_dtype" in line
               for line in result.failures)
    assert any("resize-is-not-a-map: cannot express: the host takes resize as a map" in line
               for line in result.failures)


def test_simcc_cases_run_through_the_host_decode(tmp_path: Path) -> None:
    # Copies of cases of vectors/post.keypoint.decode.simcc.yaml (skellytracker 0631470), with their ids.
    target = {"target_size": [4, 3]}
    nan = float("nan")
    cases = [
        _case("score-is-the-y-peak", target,
              {"simcc_x": [[[0.1, 0.9, 0.2, 0, 0, 0]]], "simcc_y": [[[0, 0, 0.6, 0.1, 0, 0, 0, 0]]]},
              {"bins": [[[1, 2]]], "keypoints": [[[0.5, 1]]], "scores": [[0.6]]}),
        _case("nan-in-x-gives-a-nan-score", target,
              {"simcc_x": [[[-0.1, -0.2, -0.3, nan, -0.5, -0.6]]], "simcc_y": [[[0, 0, 0.6, 0.1, 0, 0, 0, 0]]]},
              {"bins": [[[3, 2]]], "keypoints": [[[1.5, 1]]], "scores": [[nan]]}),
        _case("shapes-of-x-and-y-differ", target,
              {"simcc_x": [[[0, 0.5, 0, 0, 0, 0]]],
               "simcc_y": [[[0, 0.5, 0, 0, 0, 0, 0, 0]], [[0, 0.5, 0, 0, 0, 0, 0, 0]]]}, {"error": "no-rule"}),
        # Test-only cases: a parameter that the host does not have, and a function that it does not have.
        _case("unknown-parameter", {**target, "split_ratio": 2.0},
              {"simcc_x": [[[0, 1]]], "simcc_y": [[[0, 1]]]}, {"bins": [[[1, 1]]]}),
        _case("unknown-function", target, {"simcc_x": [[[0, 1]]], "simcc_y": [[[0, 1]]]}, {"bins": [[[1, 1]]]},
              "softmax"),
    ]
    run, result = _outcomes(tmp_path, "post.keypoint.decode.simcc", cases, tolerance=0.000001)
    assert len(result.runs) == 1 and run["function"] == "onnx_runtime/simcc.py::decode_simcc"
    # The error case is not a host run.
    assert run["cases"] == {"score-is-the-y-peak": "pass", "nan-in-x-gives-a-nan-score": "pass",
                            "unknown-parameter": "fail", "unknown-function": "fail"}
    assert any("unknown-parameter: cannot express: the host has no parameter split_ratio" in line
               for line in result.failures)
    assert any("unknown-function: cannot express: the host has no function 'softmax'" in line
               for line in result.failures)
    with pytest.raises(ValueError, match="same N and K"):
        ho.simcc_case(ho.HostFunctions(), "run", target, cases[2]["input"])


def test_a_section_without_a_vector_file_has_no_vectors(tmp_path: Path) -> None:
    result = ho.run_vectors(["post.keypoint.decode.simcc"], spec_root=tmp_path, resize_method=None)
    assert result.runs == [{"section": "post.keypoint.decode.simcc", "function": "none", "vectors_sha256": None,
                            "cases": None, "result": "no vectors"}]
    assert result.not_run == [] and result.failures == []


def test_score_map_cases_run_from_a_vector_file_outside_the_spec_root(tmp_path: Path) -> None:
    """A proposal vector file (not landed) runs through map_scores; its SHA-256 is in the run."""
    cases = [
        _case("size-pair", {"score_map": {"method": "logistic", "a": 8, "b": -4}}, {"raw": [[0.5, 0]]},
              {"scores": [[0.5, 0]]}),
        _case("group-pair", {"score_map": {"method": "logistic", "a": 8, "b": -4, "groups": {"face": {"a": 2, "b": -1}}},
                             "point_groups": ["body", "face"]}, {"raw": [[0.5, 0.5]]}, {"scores": [[0.5, 0.5]]}),
        _case("wrong-expect", {"score_map": {"method": "logistic", "a": 8, "b": -4}}, {"raw": [[0.5]]},
              {"scores": [[0.6]]}),
    ]
    landed = tmp_path / "spec"
    proposal = _vector_file(tmp_path / "bundle", "post.keypoint.score_map", cases, 0.000001)
    result = ho.run_vectors(["post.keypoint.score_map"], spec_root=landed, resize_method=None,
                            vector_files={"post.keypoint.score_map": proposal})
    (run,) = result.runs
    assert run["function"] == "onnx_runtime/score_map.py::map_scores"
    assert run["cases"] == {"size-pair": "pass", "group-pair": "pass", "wrong-expect": "fail"}
    assert run["vectors_sha256"] == hashlib.sha256(proposal.read_bytes()).hexdigest()
    assert any(proposal.as_posix() in line for line in result.not_run)
    # Without the override, the section has no vector file in the spec root.
    assert ho.run_vectors(["post.keypoint.score_map"], spec_root=landed, resize_method=None).runs[0]["result"] == \
        "no vectors"


POSE_BLOCK = {
    "input": {"dtype": {"fp32": "float32", "fp16": "float32"}, "color_format": "rgb",
              "normalization": {"mode": "custom", "mean": [1, 2, 3], "std": [4, 5, 6]},
              "resize": {"method": "affine_crop", "crop_policy": {"expand_ratio": 1.25,
                                                                          "maintain_aspect_ratio": True}}},
    "sizes": {"m": {"input": {"resize": {"target_size": [256, 192]}},
                    "onnx": {"precision_artifacts": {"fp32": {}, "fp16": {}}}},
              "l": {"input": {"resize": {"compute_dtype": "float32"}},
                    "onnx": {"precision_artifacts": {"fp32": {}}}}},
}


def test_family_modes_reads_each_block_the_defaults_and_the_presence_keys() -> None:
    modes = ho.family_modes(POSE_BLOCK)
    assert modes["resize.method"] == {"affine_crop"}
    assert modes["resize.maintain_aspect_ratio"] == {True}
    assert modes["normalization"] == {"custom"}  # the mode of a custom normalization
    assert modes["dtype"] == {"float32"}  # each value of the precision mapping
    assert modes["resize.compute_dtype"] == {"float32"}  # a sizes block adds its value
    assert modes["precision"] == {"fp32", "fp16"}
    assert modes["clamp_boxes"] == {True}  # the spec default
    assert modes["normalization_by_precision"] == modes["score_field"] == {False}  # absent: not used
    assert "box_space" not in modes and "resize.pad_position" not in modes  # unknown: each value is used
    assert ho.family_modes({"input": {"resize": {}}})["resize.compute_dtype"] == {"uint8"}
    assert ho.family_modes({"input": {"normalization_by_precision": {"fp16": "none"}}})[
        "normalization_by_precision"] == {True}


def test_unused_modes_names_each_mode_that_the_model_does_not_use() -> None:
    modes = {"resize.pad_position": frozenset({"top_left"}), "resize.rounding": frozenset({"half_up"}),
             "resize.method": frozenset({"letterbox"}), "normalization": frozenset({"none"}),
             "normalization_by_precision": frozenset({False}), "color_format": frozenset({"bgr"})}
    used = {"params": {"target_size": [640, 640], "pad_position": "top_left", "rounding": "half_up"}}
    assert ho.unused_modes("pre.resize.letterbox", used, modes) == []
    centre = {"params": {"target_size": [8, 8], "pad_position": "center", "rounding": "half_even"}}
    assert ho.unused_modes("pre.resize.letterbox", centre, modes) == [
        "pad_position center (model: top_left)", "rounding half_even (model: half_up)"]
    assert ho.unused_modes("pre.resize.letterbox", centre, None) == []  # no modes: each case is used
    override = {"params": {"normalization": {"mode": "custom", "scale": 0.5},
                           "normalization_by_precision": {"fp16": "none"}, "color_format": "bgr"}}
    assert ho.unused_modes("pre.normalize", override, modes) == [
        "normalization custom (model: none)", "normalization_by_precision present (model: absent)"]
    nested = {"params": {"iou_threshold": 0.5, "class_agnostic": True, "resize": {"method": "none"}}}
    # class_agnostic is not in the modes (unknown), so only the nested resize method is not used.
    assert ho.unused_modes("post.object.selection.nms", nested, modes) == ["resize.method none (model: letterbox)"]
    assert ho.unused_modes("post.keypoint.decode.simcc", centre, modes) == []  # a section with no mode parameter


def test_a_not_used_case_does_not_run_and_does_not_block_the_run(tmp_path: Path) -> None:
    params = {"target_size": [640, 640], "pad_position": "top_left", "rounding": "half_up"}
    cases = [
        _case("used", params, {"src_w": 1920, "src_h": 1080}, {"n_w": 640, "n_h": 360, "left": 0, "top": 0}),
        # A wrong expect: the case would fail if it ran.
        _case("centre", {**params, "pad_position": "center"}, {"src_w": 1920, "src_h": 1080},
              {"n_w": 1, "n_h": 1, "left": 0, "top": 0}),
    ]
    _vector_file(tmp_path, "pre.resize.letterbox", cases)
    modes = {"resize.pad_position": frozenset({"top_left"}), "resize.rounding": frozenset({"half_up"})}
    result = ho.run_vectors(["pre.resize.letterbox"], spec_root=tmp_path, resize_method="letterbox", modes=modes)
    assert result.runs[0]["cases"] == {"used": "pass", "centre": "not used"}
    assert result.runs[0]["result"] == "pass"
    assert result.failures == []
    assert result.not_used == ["pre.resize.letterbox centre: pad_position center (model: top_left)"]
    # A used case that fails still fails the run.
    modes["resize.pad_position"] = frozenset({"top_left", "center"})
    result = ho.run_vectors(["pre.resize.letterbox"], spec_root=tmp_path, resize_method="letterbox", modes=modes)
    assert result.runs[0]["cases"] == {"used": "pass", "centre": "fail"} and result.runs[0]["result"] == "fail"


def test_yolox_person_modes_come_from_its_family_block() -> None:
    import yolox_person

    adapter = yolox_person.ADAPTER
    artifacts = [{"identity": identity, "batch": 3, "precision": precision, "sha256": "0" * 64,
                  "path": Path(f"{adapter.artifact_stem(identity, 3, precision)}.onnx"),
                  "output_shapes": [[3, 1, 4], [3, 1]]}
                 for identity in adapter.identities() for precision in adapter.precisions]
    modes = ho.family_modes(adapter.sidecar(artifacts))
    assert modes["resize.method"] == {"letterbox"}
    assert modes["resize.pad_position"] == {"top_left"} and modes["resize.rounding"] == {"half_up"}
    assert modes["normalization"] == {"none"} and modes["color_format"] == {"bgr"} and modes["dtype"] == {"float32"}
    assert modes["box_space"] == {"pixel"} and modes["clamp_boxes"] == {False}
    assert modes["score_field"] == modes["class_field"] == modes["keep_classes"] == {False}


def test_a_family_block_without_modes_runs_each_case_and_is_an_error(
        world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ho, "model_modes", lambda adapter, exports_root: (None, "no valid artifacts of batch 3"))
    status, lines, _fake = world.run()
    assert status == 1
    assert any("cannot read the modes of the family block (no valid artifacts of batch 3)" in line for line in lines)
    runs = yaml.safe_load((world.folder / "payload" / "vector-runs.yaml").read_text(encoding="utf-8"))
    normalize = next(run for run in runs["runs"] if run["section"] == "pre.normalize")
    assert normalize["cases"] == {"imagenet-bgr": "pass", "unit-float-rgb": "pass"}


def test_vector_runs_text_has_the_payload_form() -> None:
    runs = [{"section": "pre.normalize", "function": "f.py::g", "vectors_sha256": "c" * 64, "cases": {"a": "pass"},
             "result": "pass"}]
    text = ho.vector_runs_text(runs, REPO_HEAD)
    assert yaml.safe_load(text) == {"exporter": "OpenMMLab-Exporter", "commit": REPO_HEAD, "runs": runs}
    assert text.startswith("exporter: OpenMMLab-Exporter\ncommit: " + REPO_HEAD)


# --------------------------------------------------------------------------- the real adapters


SECTION_ID = re.compile(r"(format|common|pre|post)\.[a-z_]+(\.[a-z_]+)*")


@pytest.mark.parametrize("package, method", [("yolox_person", "letterbox"), ("rtmw", "affine_crop")])
def test_the_2_0_0_writers_supply_the_hand_over_hook(package: str, method: str) -> None:
    import importlib

    adapter = importlib.import_module(package).ADAPTER
    assert adapter.capabilities["sidecar_writer"] is True
    sections = ho.sidecar_sections(adapter)
    assert all(SECTION_ID.fullmatch(section) for section in sections)
    assert f"pre.resize.{method}" in sections and "post.unprojection" in sections
    assert all(adapter.onnx_input(identity)["resize"]["method"] == method for identity in adapter.identities())
    model_id = ho.model_id_of(adapter)
    assert sc.handover_dir(model_id, Path("root")).name == f"model-{model_id}@openmmlab-exporter"


RESIZE_SECTION_METHODS = {
    "pre.resize.letterbox": {"letterbox"},
    "pre.resize.stretch": {"stretch"},
    "pre.resize.fit": {"fit"},
    "pre.resize.none": {"none"},
    "pre.resize.affine_crop": {"affine_crop"},
    "pre.resize.interpolation": {"letterbox", "stretch", "fit", "affine_crop"},
}
"""A copy of the ``input.resize.method=<m>`` selectors in the front matter of the ``pre/`` section files."""


@pytest.mark.parametrize("package", ["yolox_person", "rtmw"])
def test_the_hand_over_sections_hold_each_resize_section_that_applies(package: str) -> None:
    import importlib

    adapter = importlib.import_module(package).ADAPTER
    sections = ho.sidecar_sections(adapter)
    methods = {adapter.onnx_input(identity)["resize"]["method"] for identity in adapter.identities()}
    applies = {section for section, selected in RESIZE_SECTION_METHODS.items() if selected & methods}
    assert {section for section in sections if section in RESIZE_SECTION_METHODS} == applies
    assert "pre.resize.interpolation" in sections
