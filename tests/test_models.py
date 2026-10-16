import pytest

from exporter import models


def test_registry_covers_models_json_entries():
    assert len(models.RTMDET_MODELS) == 6
    assert len(models.RTMW_MODELS) == 5
    assert len(models.ALL_MODELS) == 11
    assert {m.family for m in models.ALL_MODELS} == {models.FAMILY_RTMDET, models.FAMILY_RTMW}


def test_detector_person_only_flags():
    person_only = {m.size_key for m in models.RTMDET_MODELS if m.person_only}
    assert person_only == {"nano", "medium"}
    assert all(m.num_classes == 80 for m in models.RTMDET_MODELS if not m.person_only)


def test_baseline_model_cfg_defaults_to_export_cfg_for_pose():
    for identity in models.RTMW_MODELS:
        assert identity.baseline_model_cfg_path == identity.model_cfg_path


def test_artifact_filename_and_paths(tmp_path):
    identity = models.RTMDET_BY_SIZE["medium"]
    assert models.artifact_filename(identity, 2, "fp16") == "rtmdet-medium_b2_fp16.onnx"
    path = models.artifact_path(identity, 2, "fp16", tmp_path)
    assert path == tmp_path / "detectors/object_detectors/rtmdet/rtmdet-medium_b2_fp16.onnx"
    assert models.report_json_path(path).name == "rtmdet-medium_b2_fp16.onnx.report.json"
    assert models.report_html_path(path).name == "rtmdet-medium_b2_fp16.onnx.report.html"
    assert models.pipeline_json_path(path).name == "rtmdet-medium_b2_fp16.pipeline.json"
    with pytest.raises(ValueError):
        models.artifact_filename(identity, 1, "fp64")


def test_sidecar_paths():
    assert models.sidecar_path(models.FAMILY_RTMDET).name == "rtmdet.yaml"
    assert "keypoint_detectors" in models.sidecar_path(models.FAMILY_RTMW).as_posix()


def test_selected_identities_defaults_to_both_roles():
    identities = models.selected_identities(False, False, None)
    assert len(identities) == 11
    assert models.selected_identities(True, False, ("nano",)) == (models.RTMDET_BY_SIZE["nano"],)
    pose_only = models.selected_identities(False, True, ("m", "x-384"))
    assert [m.size_key for m in pose_only] == ["m", "x-384"]


def test_find_family_artifacts_roundtrip(tmp_path):
    identity = models.RTMDET_BY_SIZE["small"]
    path = models.artifact_path(identity, 4, "fp32", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"onnx")
    (path.parent / "junk.onnx").write_bytes(b"junk")
    found = models.find_family_artifacts(models.FAMILY_RTMDET, tmp_path)
    assert found == [(path, identity, 4, "fp32")]
