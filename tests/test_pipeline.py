"""End-to-end pipeline tests through ``export_all.main`` with fake adapters, sessions and probes.

No test runs Docker, a real export, the GPU or the real dataset. The image service, the source
tool, the ONNX Runtime sessions and the decoder are fakes. skellybench writes, validates and scores
the reports for real.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import onnx
import pytest
import yaml

import export_all
import pipeline.accuracy as accuracy_module
import pipeline.artifacts as artifacts_module
import pipeline.benchmark as benchmark_module
import pipeline.coco_dataset as coco_dataset_module
import pipeline.devices as devices_module
import pipeline.sidecar as sidecar_module
from onnx_convert import FP16_CONVERSION_VERSION, read_fp16_conversion_version
from onnx_convert.fp16 import FP16_VERSION_METADATA_KEY
from pipeline import ImageWeights
from pipeline.orchestrator import EXPORT_ONLY_REASON
from pipeline.sidecar import SCHEMA_VERSION
from skellybench import read_json, validate_benchmark_report, validate_model_report
from skellybench.render import read_run_state
from skellybench.schema import reject_local_paths
from tests._pipeline_fakes import (
    GPU_UUID,
    IMAGE_COUNT,
    OTHER_UUID,
    FakeAdapter,
    FakeImage,
    FakeSession,
    Settings,
    fake_bundle,
    fake_decoder,
    local_probe,
    make_capture,
    make_dataset,
    sidecar_filenames,
    weights_index,
    write_conversion_verdict,
)


class World(SimpleNamespace):
    """One fake machine. ``run(*argv)`` calls the CLI with the fakes."""

    def run(self, *argv: str, adapters: list[Any] | None = None) -> int:
        base = ["--exports-root", str(self.exports), "--build-root", str(self.build),
                "--cache-root", str(self.build / "cache"), "--coco-root", str(self.data)]
        return export_all.main([*base, *argv], adapters=adapters or self.adapters, image=self.image,
                               capture=self.capture, image_weights=self.weights)

    def family(self, adapter: FakeAdapter | None = None) -> Path:
        return (adapter or self.adapter).family_dir(self.exports)

    def jsons(self) -> list[Path]:
        return sorted(self.exports.rglob("*.json"))

    def reports(self, kind: str, **match: Any) -> list[dict[str, Any]]:
        found = []
        for path in self.jsons():
            if path.name.endswith(".predictions.json"):
                continue
            payload = read_json(path)
            if not isinstance(payload, dict) or payload.get("kind") != kind:
                continue
            if all(payload.get(key) == value for key, value in match.items()):
                found.append(payload)
        return found

    def summary(self) -> dict[str, Any]:
        runs = sorted((self.exports / "runs").glob("*.html"))
        return read_run_state(runs[-1])


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    settings = Settings()
    weights = ImageWeights()
    adapter = FakeAdapter(settings, image_weights=weights)
    pose = FakeAdapter(settings, family="fake-pose", accuracy=False, performance=False, image_weights=weights)
    index = weights_index(adapter, pose)
    image = FakeImage(settings, index)
    data = make_dataset(tmp_path / "data")
    monkeypatch.setattr(coco_dataset_module, "EXPECTED_IMAGE_COUNT", IMAGE_COUNT)
    monkeypatch.setattr(devices_module, "loaded_libraries", lambda _provider: {})
    handover = tmp_path / "handover"
    monkeypatch.setattr(sidecar_module, "HANDOVER_ROOT", handover)
    for family in ("fake-det", "fake-pose"):
        write_conversion_verdict(handover, family)

    def create_session(path, *, provider, precision, batch_size, **_kwargs):
        settings.events.append(("load", Path(path).stem))
        shift = settings.fp16_shift if precision == "fp16" else 0.0
        return fake_bundle(FakeSession(batch_size, shift), provider)

    monkeypatch.setattr(accuracy_module, "create_session", create_session)
    monkeypatch.setattr(accuracy_module, "build_decoder", fake_decoder)
    monkeypatch.setattr(accuracy_module, "_release", lambda *_objects: settings.events.append("free"))

    converted: list[Path] = []

    def export_fp16(fp32_path, out_path, *, output_names=None):
        converted.append(Path(fp32_path))
        model = onnx.load(str(fp32_path))
        model.doc_string += "-fp16"
        # Like the real conversion: the current version in the metadata (else the fp16 is stale).
        model.metadata_props.add(key=FP16_VERSION_METADATA_KEY, value=str(FP16_CONVERSION_VERSION))
        onnx.save(model, str(out_path))
        return Path(out_path), {"output_consumers": 0, "input_consumers": 0, "cast_output_types": 0}

    monkeypatch.setattr(artifacts_module, "export_fp16_with_record", export_fp16)

    def resolve_provider(provider, **_kwargs):
        if provider == "cpu":
            return SimpleNamespace(available=True, reason="available", library_path=None, registration_name=None)
        return SimpleNamespace(available=False, reason=f"{provider} is not installed")

    def bench_session(path, *, provider, batch_size, **_kwargs):
        settings.events.append(("bench", Path(path).stem, provider))
        return fake_bundle(FakeSession(batch_size, 0.0), provider)

    monkeypatch.setattr(benchmark_module, "resolve_provider", resolve_provider)
    monkeypatch.setattr(benchmark_module, "create_session", bench_session)
    monkeypatch.setattr(benchmark_module, "build_decoder", fake_decoder)

    return World(settings=settings, adapter=adapter, pose=pose, adapters=[adapter], image=image,
                 data=data, exports=tmp_path / "exports", build=tmp_path / "build", capture=make_capture(),
                 converted=converted, weights=weights, index=index, handover=handover)


FAST_BENCH = ["--benchmark-images", "3", "--benchmark-passes", "1", "--benchmark-warmup-passes", "0",
              "--benchmark-min-pass-seconds", "0", "--benchmark-max-pass-seconds", "1"]


def _no_absolute_paths_and_valid(world: World) -> None:
    for path in world.jsons():
        payload = json.loads(path.read_text(encoding="utf-8"))
        reject_local_paths(payload)
        if payload.get("kind") == "benchmark_report":
            validate_benchmark_report(payload)
        elif payload.get("kind") == "model_report":
            validate_model_report(payload)


# --------------------------------------------------------------------------- full run


def test_full_run_writes_valid_reports_without_local_paths(world: World) -> None:
    code = world.run("--sizes", "nano", "--benchmark-providers", "cpu,openvino_gpu", *FAST_BENCH)
    assert code == 0
    family = world.family()
    for stem in ("fake-det-nano_b3_fp32", "fake-det-nano_b3_fp16"):
        assert (family / f"{stem}.onnx").is_file()
        assert (family / f"{stem}.model.json").is_file()
    assert (family / "fake-det-nano_source.model.json").is_file()
    sidecar = yaml.safe_load((family / "fake-det.yaml").read_text(encoding="utf-8"))
    assert sidecar_filenames(sidecar) == ["fake-det-nano_b3_fp16.onnx", "fake-det-nano_b3_fp32.onnx"]
    assert sidecar["source"]["name"] == "openmmlab-exporter"
    assert sidecar["schema_version"] == SCHEMA_VERSION
    assert sidecar["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    _no_absolute_paths_and_valid(world)
    assert world.summary()["status"] == "finished"


def test_default_batch_is_three_and_fp16_implies_fp32() -> None:
    args = export_all.parse_args([])
    assert args.batch_sizes == [3]
    assert args.precisions == ["fp32", "fp16"]
    assert export_all.parse_args(["--fp32"]).precisions == ["fp32"]


def test_source_report_has_tool_metrics_and_external_environment(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    (source,) = world.reports("benchmark_report", benchmark_type="accuracy",
                              report_id=next(r["report_id"] for r in world.reports("benchmark_report")
                                             if r["subject"]["subject_id"] == "fake-det-nano_source"))
    accuracy = source["accuracy"]
    assert accuracy["method"]["scored_by"] == "source_tool"
    assert accuracy["metrics"]["tool"] == "pycocotools"
    assert accuracy["metrics"]["values"]["ap"] == 1.0
    assert source["environment"]["collected_by"] == "exporter:docker"
    assert source["environment"]["container"]["image"] == "domscott/openmmlab-exporter"
    assert source["execution"]["device"]["host_gpu_uuid"] == GPU_UUID
    assert source["protocol"]["params"]["source_key"]
    onnx_reports = [r for r in world.reports("benchmark_report", benchmark_type="accuracy")
                    if r["subject"]["format"] == "onnx"]
    assert {r["accuracy"]["method"]["scored_by"] for r in onnx_reports} == {"skellybench"}
    assert all(r["accuracy"]["evaluation"]["category_ids"] == [1] for r in onnx_reports)


def test_all_passes_use_the_same_images_in_order(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    (call,) = world.settings.source_calls
    assert call[2] == (101, 102, 103, 104, 105, 106)
    hashes = {r["dataset"]["image_list_sha256"] for r in world.reports("benchmark_report", benchmark_type="accuracy")}
    assert len(hashes) == 1


def test_accuracy_passes_run_one_after_another_and_free_each_model(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    events = [event for event in world.settings.events if event != "ensure" and event[0] != "export"]
    assert events == [
        ("source", "fake-det-nano", 3),
        ("load", "fake-det-nano_b3_fp32"), "free",
        ("load", "fake-det-nano_b3_fp16"), "free",
    ]


def test_notes_reach_the_model_report(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    report = read_json(world.family() / "fake-det-nano_b3_fp32.model.json")
    assert report["accuracy_notes"].startswith("The fake decode differs")
    assert "performance_notes" not in report
    assert report["accuracy"]["comparison"]["thresholds"] == {"warn_ap": 0.005, "fail_ap": 0.005}


def test_creation_steps_chain_from_the_checkpoint(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    report = read_json(world.family() / "fake-det-nano_b3_fp32.model.json")
    steps = report["creation"]["steps"]
    assert [step["step"] for step in steps] == ["fake_export", "specialize_batch", "publish_fp32"]
    assert steps[0]["input_sha256"] == report["creation"]["parent"]["sha256"]
    assert all("input_sha256" not in step for step in steps[1:])
    assert steps[-1]["output_sha256"] == report["model"]["artifact"]["sha256"]
    assert {step["run_id"] for step in steps} == {report["created_run_id"]}


# --------------------------------------------------------------------------- run id and summary


def test_claimed_run_id_exits_1(world: World) -> None:
    assert world.run("--sizes", "nano", "--skip-validation") == 0
    world.capture.minutes[0] -= 1  # the same minute again: the same run id
    assert world.run("--sizes", "nano", "--skip-validation") == 1


def test_dry_run_and_render_reports_claim_no_run_and_never_ensure(world: World, capsys) -> None:
    assert world.run("--sizes", "nano", "--dry-run") == 0
    output = capsys.readouterr().out
    assert "export" in output and "source pass" in output and "image plan" in output
    assert world.run("--render-reports") == 0
    assert not (world.exports / "runs").exists()
    assert not any(isinstance(call, tuple) and call[0] == "ensure" for call in world.image.calls)


def test_failed_run_writes_a_failed_summary(world: World) -> None:
    world.settings.fail_export = True
    with pytest.raises(RuntimeError, match="export worker failed"):
        world.run("--sizes", "nano")
    state = world.summary()
    assert state["status"] == "failed"
    assert "export worker failed" in state["error"]


def test_container_without_host_hostname_warns(world: World) -> None:
    world.capture = make_capture(container={"runtime": "docker", "host_hostname": None})
    assert world.run("--sizes", "nano", "--skip-validation") == 0
    assert any("SKELLYBENCH_HOST_HOSTNAME" in warning for warning in world.summary()["warnings"])


# --------------------------------------------------------------------------- lineage


def test_fp16_converts_from_the_published_fp32_without_build_raw(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32", "--skip-validation") == 0
    shutil.rmtree(world.build)
    assert world.run("--sizes", "nano", "--fp16", "--skip-validation") == 0
    assert world.converted == [world.family() / "fake-det-nano_b3_fp32.onnx"]
    assert world.settings.exports == ["fake-det-nano_b3_fp32"]


def test_force_on_fp32_also_makes_the_fp16_child_again(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    assert world.run("--sizes", "nano", "--fp32", "--force") == 0
    assert len(world.converted) == 2
    superseded = list((world.family() / "superseded").glob("*/*.model.json"))
    assert {path.name for path in superseded} >= {"fake-det-nano_b3_fp32.model.json", "fake-det-nano_b3_fp16.model.json"}


def test_reused_fp16_with_another_parent_stops_the_run(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    from tests._pipeline_fakes import write_graph

    write_graph(world.family() / "fake-det-nano_b3_fp32.onnx", 3, doc="another fp32")
    # Without a creation record, the run reuses the fp32 with a warning, so the test reaches
    # check_fp16_parent. tests/test_published_reuse.py covers a record that does not match.
    (world.build / "raw" / "fake-det-nano_b3_fp32.creation.json").unlink()
    assert world.run("--sizes", "nano", "--skip-validation") == 1
    assert "converted from another fp32" in world.summary()["error"]


def test_changed_checkpoint_stops_the_run_and_force_supersedes_the_lineage(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    nano = world.adapter.identities()[0]
    world.image.index[nano.weights] = world.image.label[nano.weights] = "e" * 64
    assert world.run("--sizes", "nano") == 1
    assert "differs from its source model report" in world.summary()["error"]
    assert world.run("--sizes", "nano", "--force") == 0
    report = read_json(world.family() / "fake-det-nano_source.model.json")
    assert report["creation"]["source"]["sha256"] == "e" * 64
    superseded = {path.name for path in (world.family() / "superseded").glob("*/*.model.json")}
    assert "fake-det-nano_source.model.json" in superseded


def test_limit_and_skip_validation_write_no_model_reports(world: World) -> None:
    assert world.run("--sizes", "nano", "--limit", "3") == 0
    assert world.reports("model_report") == []
    assert len(world.reports("benchmark_report", benchmark_type="accuracy")) == 3
    (call,) = world.settings.source_calls
    assert len(call[2]) == 3
    assert world.run("--sizes", "medium", "--skip-validation") == 0
    assert world.reports("model_report") == []


def test_failed_comparison_blocks_the_sidecar_and_exits_1(world: World) -> None:
    world.settings.fp16_shift = 8.0
    assert world.run("--sizes", "nano") == 1
    report = read_json(world.family() / "fake-det-nano_b3_fp16.model.json")
    assert report["accuracy"]["comparison"]["status"] == "fail"
    sidecar = yaml.safe_load((world.family() / "fake-det.yaml").read_text(encoding="utf-8"))
    assert sidecar_filenames(sidecar) == ["fake-det-nano_b3_fp32.onnx"]


def test_published_ap_gate_stops_the_run(world: World) -> None:
    world.settings.reference_ap = 0.9
    assert world.run("--sizes", "nano") == 1
    assert "published AP" in world.summary()["error"]
    world.settings.reference_ap = 0.995
    assert world.run("--sizes", "nano") == 0


def test_published_ap_gate_ignores_a_limit_run(world: World) -> None:
    world.settings.reference_ap = 0.5
    assert world.run("--sizes", "nano", "--limit", "3") == 0


def test_container_on_another_gpu_stops_the_run(world: World) -> None:
    world.settings.container_uuid = OTHER_UUID
    assert world.run("--sizes", "nano") == 1
    assert "host CUDA device" in world.summary()["error"]


# --------------------------------------------------------------------------- reuse (D10, D11)


def test_second_run_reuses_the_raw_export_and_the_source_pass(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    first = read_json(world.family() / "fake-det-nano_b3_fp32.model.json")
    for path in world.family().glob("fake-det-nano_b3_*"):
        path.unlink()
    world.image.calls.clear()
    assert world.run("--sizes", "nano") == 0
    assert world.settings.exports == ["fake-det-nano_b3_fp32"]
    assert len(world.settings.source_calls) == 1
    assert not any(isinstance(call, tuple) and call[0] == "ensure" for call in world.image.calls)
    report = read_json(world.family() / "fake-det-nano_b3_fp32.model.json")
    assert report["created_run_id"] != first["created_run_id"]
    assert report["accuracy"]["parent_run_id"] == first["created_run_id"]
    steps = report["creation"]["steps"]
    assert steps[0]["run_id"] == first["created_run_id"]
    assert steps[-1]["run_id"] == report["created_run_id"]
    assert steps[-1]["settings"]["raw_export_reused"] is True
    validate_model_report(report)


def test_a_changed_export_key_misses_and_a_changed_dataset_misses(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    for path in world.family().glob("fake-det-nano_b3_*"):
        path.unlink()
    world.settings.export_version = "v2"
    assert world.run("--sizes", "nano") == 0
    assert world.settings.exports == ["fake-det-nano_b3_fp32", "fake-det-nano_b3_fp32"]
    assert len(world.settings.source_calls) == 1
    annotation = world.data / "coco" / "annotations" / "instances_val2017.json"
    annotation.write_text(annotation.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert world.run("--sizes", "nano") == 0
    assert len(world.settings.source_calls) == 2


def test_force_ignores_both_caches(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    assert world.run("--sizes", "nano", "--force") == 0
    assert len(world.settings.exports) == 2
    assert len(world.settings.source_calls) == 2


def test_limit_does_not_reuse_a_source_pass(world: World) -> None:
    assert world.run("--sizes", "nano", "--limit", "3") == 0
    assert world.run("--sizes", "nano", "--limit", "3") == 0
    assert len(world.settings.source_calls) == 2


# --------------------------------------------------------------------------- Docker (D31)


def _ensures(world: World) -> list[tuple]:
    return [call for call in world.image.calls if isinstance(call, tuple) and call[0] == "ensure"]


def test_image_workflow_runs_once_when_an_export_needs_it(world: World) -> None:
    assert world.run("--sizes", "nano,medium") == 0
    assert _ensures(world) == [("ensure", True, False)]


def test_no_image_workflow_when_everything_is_reused(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    world.image.calls.clear()
    assert world.run("--sizes", "nano") == 0
    assert _ensures(world) == []


def test_rebuild_docker_rebuilds_when_everything_is_reused(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    world.image.calls.clear()
    assert world.run("--sizes", "nano", "--rebuild-docker") == 0
    assert _ensures(world) == [("ensure", True, True)]
    assert len(world.settings.exports) == 1


def test_image_workflow_gets_the_needed_checkpoint_filenames(world: World) -> None:
    assert world.run("--sizes", "nano,medium") == 0
    assert len(world.image.required) == 1
    assert len(world.image.required[0]) == 2 and world.image.required[0] == sorted(world.image.required[0])


def test_no_docker_build_is_passed_to_the_image_workflow(world: World) -> None:
    assert world.run("--sizes", "nano", "--no-docker-build") == 0
    assert _ensures(world) == [("ensure", False, False)]


def test_missing_label_runs_the_image_workflow_before_the_keys(world: World) -> None:
    world.image.label = None
    assert world.run("--sizes", "nano") == 0
    assert _ensures(world) == [("ensure", True, False)]
    assert world.image.calls.index(("ensure", True, False)) == 1


def test_benchmark_only_never_touches_docker_and_checks_the_contract(world: World) -> None:
    assert world.run("--sizes", "nano", "--skip-validation") == 0
    world.image.calls.clear()
    assert world.run("--sizes", "nano", "--benchmark-only", "--benchmark-providers", "cpu", *FAST_BENCH) == 0
    assert world.image.calls == []
    from tests._pipeline_fakes import write_graph

    write_graph(world.family() / "fake-det-nano_b3_fp16.onnx", 1)
    assert world.run("--sizes", "nano", "--benchmark-only", "--benchmark-providers", "cpu", *FAST_BENCH) == 1
    assert "artifact contract" in world.summary()["error"]


@pytest.mark.parametrize("other", ["--no-docker-build", "--dry-run", "--render-reports"])
def test_rebuild_docker_contradictions_exit_2(world: World, other: str) -> None:
    assert world.run("--rebuild-docker", other) == 2
    assert not world.exports.exists()


def test_unknown_size_exits_2(world: World) -> None:
    assert world.run("--sizes", "huge") == 2


def test_a_size_key_selects_every_family_with_it(world: World) -> None:
    pairs = export_all.select_identities([world.adapter, world.pose], ["nano"])
    assert [(adapter.family, identity.size_key) for adapter, identity in pairs] == [
        ("fake-det", "nano"), ("fake-pose", "nano")]


def test_models_selects_the_matrix_by_size_id(world: World, capsys) -> None:
    adapters = [world.adapter, world.pose]
    assert world.run("--models", "fake-pose-medium", "--dry-run", adapters=adapters) == 0
    planned = [line.strip() for line in capsys.readouterr().out.splitlines() if line.startswith("  fake-")]
    assert planned and all(line.startswith("fake-pose medium b3 ") for line in planned)
    assert world.run("--models", "fake-*-nano", "--sizes", "nano", adapters=adapters) == 2
    assert not (world.exports / "runs").exists()


# --------------------------------------------------------------------------- benchmarks


def test_one_performance_report_per_provider_also_when_unavailable(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32", "--skip-validation", "--benchmark-providers",
                     "cpu,cuda,openvino_gpu", *FAST_BENCH) == 0
    reports = world.reports("benchmark_report", benchmark_type="performance")
    assert sorted((r["execution"]["provider"]["key"], r["status"]) for r in reports) == [
        ("cpu", "measured"), ("cuda", "unavailable"), ("openvino_gpu", "unavailable")]
    measured = next(r for r in reports if r["status"] == "measured")
    assert measured["protocol"]["timing_scope"] == "end_to_end"
    assert measured["protocol"]["excluded_stages"] == ["letterbox"]
    record = measured["performance"]["records"][0]
    assert set(record["timing"]["stages_ms_per_image"]) == {"preprocess", "inference", "postprocess"}
    assert {r["mode"] for r in measured["performance"]["records"]} == {"device", "host"}


def test_performance_records_have_stages_providers_and_the_letterbox_time(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32", "--skip-validation", "--benchmark-providers", "cpu",
                     *FAST_BENCH) == 0
    (report,) = world.reports("benchmark_report", benchmark_type="performance")
    assert report["protocol"]["stage_definitions"] == benchmark_module.STAGE_DEFINITIONS
    for record in report["performance"]["records"]:
        timing = record["timing"]
        assert "stage_ms_per_image" not in timing
        stages = timing["stages_ms_per_image"]
        assert list(stages) == ["preprocess", "inference", "postprocess"]
        assert all(isinstance(value, float) and value >= 0 for value in stages.values())
        assert sum(stages.values()) <= timing["ms_per_image"] * 1.05
        assert timing["stage_providers"] == {"preprocess": None, "inference": "CPUExecutionProvider",
                                             "postprocess": "CPUExecutionProvider"}
        assert set(timing["excluded_ms_per_image"]) == {"letterbox"}
        assert timing["excluded_ms_per_image"]["letterbox"] >= 0


def test_performance_dataset_states_the_images_and_no_annotations(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32", "--skip-validation", "--benchmark-providers", "cpu",
                     *FAST_BENCH) == 0
    (report,) = world.reports("benchmark_report", benchmark_type="performance")
    dataset = report["dataset"]
    assert (dataset["name"], dataset["split"]) == ("coco-val2017", "val2017")
    assert dataset["annotation_file"] is None and dataset["categories"] is None
    assert dataset["annotation_sha256"] is None
    assert dataset["image_list_sha256"] and dataset["selection"].startswith("stride sample of")


def test_source_pass_writes_no_stage_split(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32") == 0
    (source,) = [r for r in world.reports("benchmark_report", benchmark_type="accuracy")
                 if r["subject"]["subject_id"] == "fake-det-nano_source"]
    (record,) = source["performance"]["records"]
    assert record["timing"]["stages_ms_per_image"] == {"preprocess": None, "inference": None, "postprocess": None}
    assert "stage_providers" not in record["timing"]
    assert "stage_definitions" not in source["protocol"]


def test_onnx_accuracy_pass_has_its_own_stage_definitions(world: World) -> None:
    assert world.run("--sizes", "nano", "--fp32") == 0
    (onnx_report,) = [r for r in world.reports("benchmark_report", benchmark_type="accuracy")
                      if r["subject"]["format"] == "onnx"]
    assert onnx_report["protocol"]["stage_definitions"] == accuracy_module.ACCURACY_STAGE_DEFINITIONS
    assert "letterbox" in onnx_report["protocol"]["stage_definitions"]["host"]["preprocess"]
    (record,) = onnx_report["performance"]["records"]
    timing = record["timing"]
    assert record["mode"] == "host"
    assert all(value is not None and value >= 0 for value in timing["stages_ms_per_image"].values())
    assert timing["stage_providers"] == {"preprocess": None, "inference": "CUDAExecutionProvider",
                                         "postprocess": "CUDAExecutionProvider"}
    assert "excluded_ms_per_image" not in timing


def test_accuracy_datasets_and_model_reports_state_the_annotations(world: World) -> None:
    assert world.run("--sizes", "nano") == 0
    annotation = world.data / "coco" / "annotations" / "instances_val2017.json"
    for report in world.reports("benchmark_report", benchmark_type="accuracy"):
        dataset = report["dataset"]
        assert (dataset["name"], dataset["split"]) == ("coco-val2017", "val2017")
        assert dataset["annotation_file"] == "instances_val2017.json"
        assert dataset["categories"] == [{"id": 1, "name": "person"}]
        assert dataset["annotation_sha256"] == coco_dataset_module.annotation_sha256(annotation)
    models = world.reports("model_report")
    assert len(models) == 3
    for model in models:
        own = model["accuracy"]["self"]["snapshot"]["dataset"]
        assert model["dataset"] == {key: own[key] for key in model["dataset"]}
        assert model["dataset"]["split"] == "val2017"
        assert model["dataset"]["categories"] == [{"id": 1, "name": "person"}]


# --------------------------------------------------------------------------- export-only families


def test_export_only_family_gets_a_sidecar_and_no_reports(world: World) -> None:
    adapters = [world.adapter, world.pose]
    assert world.run("--sizes", "nano", "--benchmark-providers", "cpu", *FAST_BENCH, adapters=adapters) == 0
    pose_dir = world.family(world.pose)
    assert (pose_dir / "fake-pose-nano_b3_fp32.onnx").is_file()
    assert sidecar_filenames(yaml.safe_load((pose_dir / "fake-pose.yaml").read_text(encoding="utf-8"))) == [
        "fake-pose-nano_b3_fp16.onnx", "fake-pose-nano_b3_fp32.onnx"]
    assert not (pose_dir / "benchmarks").exists()
    assert not list(pose_dir.glob("*.model.json"))
    assert any("fake-pose: export only" in warning for warning in world.summary()["warnings"])
    assert world.reports("model_report")  # the accuracy family still has its reports


def test_export_only_reason_cites_d6_and_0058() -> None:
    assert "(D6, 0058)" in EXPORT_ONLY_REASON
    assert "fake-pose: export only" in EXPORT_ONLY_REASON.format(family="fake-pose")


def test_export_only_family_alone_needs_no_dataset(world: World, tmp_path: Path) -> None:
    world.data = tmp_path / "missing"
    assert world.run("--sizes", "nano", adapters=[world.pose]) == 0


def _model_only_pose(world: World) -> FakeAdapter:
    return FakeAdapter(world.settings, family="fake-pose", accuracy=False, performance=False, sidecar=False,
                       image_weights=world.weights)


def test_family_without_the_sidecar_capability_gets_artifacts_and_no_sidecar(world: World) -> None:
    pose = _model_only_pose(world)
    adapters = [world.adapter, pose]
    assert world.run("--sizes", "nano", "--benchmark-providers", "cpu", *FAST_BENCH, adapters=adapters) == 0
    pose_dir = world.family(pose)
    assert (pose_dir / "fake-pose-nano_b3_fp32.onnx").is_file()
    assert (pose_dir / "fake-pose-nano_b3_fp16.onnx").is_file()
    assert not (pose_dir / "fake-pose.yaml").exists()
    assert (world.family() / "fake-det.yaml").is_file()  # the default is True
    warnings = world.summary()["warnings"]
    assert any("fake-pose: no sidecar" in warning and "fake-pose.yaml" in warning for warning in warnings)
    assert not any("fake-det: no sidecar" in warning for warning in warnings)
    assert not any("earlier run" in warning for warning in warnings)


def test_switching_the_sidecar_off_leaves_an_earlier_sidecar(world: World) -> None:
    adapters = [world.pose]
    assert world.run("--sizes", "nano", adapters=adapters) == 0
    sidecar = world.family(world.pose) / "fake-pose.yaml"
    before = sidecar.read_bytes()
    world.pose.capabilities["sidecar"] = False
    assert world.run("--sizes", "nano", adapters=adapters) == 0
    assert sidecar.read_bytes() == before
    warnings = world.summary()["warnings"]
    assert any("fake-pose: no sidecar" in warning for warning in warnings)
    assert any("fake-pose.yaml" in warning and "earlier run" in warning for warning in warnings)


def test_draft_writer_is_never_called(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    pose = FakeAdapter(world.settings, family="fake-pose", accuracy=False, performance=False,
                       sidecar_writer=False, image_weights=world.weights)

    def draft_writer(_artifacts):
        raise AssertionError("the run called a draft sidecar writer")

    monkeypatch.setattr(pose, "sidecar", draft_writer)
    assert world.run("--sizes", "nano", adapters=[pose]) == 0
    assert (world.family(pose) / "fake-pose-nano_b3_fp32.onnx").is_file()
    assert not (world.family(pose) / "fake-pose.yaml").exists()
    warnings = world.summary()["warnings"]
    assert any("fake-pose: no sidecar" in warning and "sidecar_writer" in warning for warning in warnings)


@pytest.mark.parametrize("verdict", ["does not convert", "to run", None])
def test_no_converts_verdict_writes_no_sidecar_and_warns(world: World, verdict: str | None) -> None:
    shutil.rmtree(world.handover / "model-fake-pose@openmmlab-exporter")
    if verdict is not None:
        write_conversion_verdict(world.handover, "fake-pose", verdict,
                                 "missing-verification-batch" if verdict == "to run" else None)
    assert world.run("--sizes", "nano", adapters=[world.pose]) == 0
    assert (world.family(world.pose) / "fake-pose-nano_b3_fp16.onnx").is_file()
    assert not (world.family(world.pose) / "fake-pose.yaml").exists()
    (warning,) = [warning for warning in world.summary()["warnings"] if "fake-pose: no sidecar" in warning]
    assert f"'{verdict or 'missing'}'" in warning
    assert "converts" in warning and "fake-pose.yaml" in warning
    if verdict == "to run":
        assert "missing-verification-batch" in warning


def test_sidecar_lists_only_the_published_batch(world: World) -> None:
    assert world.run("--sizes", "nano", "--batch", "1,3", adapters=[world.pose]) == 0
    pose_dir = world.family(world.pose)
    assert (pose_dir / "fake-pose-nano_b1_fp32.onnx").is_file()
    sidecar = yaml.safe_load((pose_dir / "fake-pose.yaml").read_text(encoding="utf-8"))
    assert sidecar_filenames(sidecar) == ["fake-pose-nano_b3_fp16.onnx", "fake-pose-nano_b3_fp32.onnx"]
    assert sidecar["sizes"]["nano"]["onnx"]["output_shapes"] == [[3, 6, 4], [3, 6]]


def test_dry_run_tells_that_a_family_writes_no_sidecar(world: World, capsys) -> None:
    assert world.run("--sizes", "nano", "--dry-run", adapters=[world.adapter, _model_only_pose(world)]) == 0
    output = capsys.readouterr().out
    assert "fake-pose: no sidecar" in output
    assert "fake-det: no sidecar" not in output
    assert not (world.exports / "runs").exists()


# --------------------------------------------------------------------------- devices


def test_no_cuda_device_writes_unavailable_accuracy_and_no_model_reports(world: World) -> None:
    probe = local_probe()
    probe["cuda_devices"] = None
    world.capture = make_capture(probe=probe)
    assert world.run("--sizes", "nano") == 0
    accuracy = world.reports("benchmark_report", benchmark_type="accuracy")
    assert {r["status"] for r in accuracy} == {"unavailable"}
    assert world.reports("model_report") == []
    assert world.settings.source_calls == []


def test_cuda_device_order_is_never_set(world: World) -> None:
    before = os.environ.get("CUDA_DEVICE_ORDER")
    assert world.run("--sizes", "nano") == 0
    assert os.environ.get("CUDA_DEVICE_ORDER") == before


def test_changed_export_inputs_make_the_published_artifacts_again(world: World) -> None:
    """A published artifact from other export inputs is stale (0032: a config change for RTMW-L)."""
    adapters = [world.pose]
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    fp32 = world.family(world.pose) / "fake-pose-nano_b3_fp32.onnx"
    fp16 = world.family(world.pose) / "fake-pose-nano_b3_fp16.onnx"
    before = (fp32.read_bytes(), fp16.read_bytes())
    exports = len(world.settings.exports)

    # Same inputs: the artifacts are reused.
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    assert len(world.settings.exports) == exports and (fp32.read_bytes(), fp16.read_bytes()) == before

    # Other inputs, and only fp32 requested: fp32 is exported again, and its fp16 child on disk is
    # converted again from the new fp32.
    world.settings.export_version = "changed"
    assert world.run("--sizes", "nano", "--fp32", "--skip-validation", adapters=adapters) == 0
    assert len(world.settings.exports) == exports + 1
    assert fp32.read_bytes() != before[0] and fp16.read_bytes() != before[1]
    assert any("export inputs changed" in warning for warning in world.summary()["warnings"])


def test_an_fp16_of_an_old_conversion_version_is_converted_again(world: World) -> None:
    """An fp16 without the current FP16_CONVERSION_VERSION is stale. The fp32 parent stays."""
    adapters = [world.pose]
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    fp32 = world.family(world.pose) / "fake-pose-nano_b3_fp32.onnx"
    fp16 = world.family(world.pose) / "fake-pose-nano_b3_fp16.onnx"
    current = (fp32.read_bytes(), fp16.read_bytes())

    # Make the fp16 of version 1: the same graph with no version in its metadata.
    model = onnx.load(str(fp16))
    kept = [prop for prop in model.metadata_props if prop.key != FP16_VERSION_METADATA_KEY]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    onnx.save(model, str(fp16))
    assert read_fp16_conversion_version(fp16) is None
    exports = len(world.settings.exports)

    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    assert len(world.settings.exports) == exports  # no new raw export
    assert fp32.read_bytes() == current[0]
    assert fp16.read_bytes() == current[1]  # the current conversion of the same fp32
    assert any("fp16 conversion version is 1, not 2" in warning for warning in world.summary()["warnings"])

    # The current version is reused.
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    assert fp16.read_bytes() == current[1]
    assert not any("conversion version" in warning for warning in world.summary()["warnings"])


def test_an_fp16_with_a_version_that_is_not_valid_is_converted_again(world: World) -> None:
    """A version value that is not an integer is stale, and the warning names the value."""
    adapters = [world.pose]
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    fp16 = world.family(world.pose) / "fake-pose-nano_b3_fp16.onnx"
    current = fp16.read_bytes()
    model = onnx.load(str(fp16))
    for prop in model.metadata_props:
        if prop.key == FP16_VERSION_METADATA_KEY:
            prop.value = "abc"
    onnx.save(model, str(fp16))

    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    assert fp16.read_bytes() == current
    warnings = world.summary()["warnings"]
    assert any("fp16 conversion version 'abc' is not an integer, not 2" in warning for warning in warnings)
    assert not any("version is 1" in warning for warning in warnings)


def test_published_artifact_without_a_creation_record_is_reused_with_a_warning(world: World) -> None:
    adapters = [world.pose]
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    for record in (world.build / "raw").glob("*.creation.json"):
        record.unlink()
    exports = len(world.settings.exports)
    world.settings.export_version = "changed"
    assert world.run("--sizes", "nano", "--skip-validation", adapters=adapters) == 0
    assert len(world.settings.exports) == exports
    assert any("no creation record" in warning for warning in world.summary()["warnings"])
