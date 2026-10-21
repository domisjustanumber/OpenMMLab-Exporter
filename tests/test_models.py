import pytest

from exporter import models


def test_registry_covers_models_json_entries():
    assert len(models.RTMDET_PERSON_MODELS) == 2
    assert models.RTMDET_MODELS == models.RTMDET_PERSON_MODELS  # person-only detectors
    assert len(models.RTMW_MODELS) == 5
    assert len(models.ALL_MODELS) == 7
    assert {m.family for m in models.ALL_MODELS} == {
        models.FAMILY_RTMDET_PERSON,
        models.FAMILY_RTMW,
    }
    assert set(models.FAMILIES) == {
        models.FAMILY_RTMDET_PERSON,
        models.FAMILY_RTMW,
        models.FAMILY_RTMO_BODY7,
    }
    assert len(models.RTMO_BODY7_MODELS) == 1
    assert models.RTMO_BODY7_MODELS[0].sidecar_only
    assert models.RTMO_BODY7_MODELS[0].keypoint_count == 17


def test_detector_person_only_flags():
    person_only = {m.size_key for m in models.RTMDET_PERSON_MODELS if m.person_only}
    assert person_only == {"nano", "medium"}
    assert all(m.family == models.FAMILY_RTMDET_PERSON for m in models.RTMDET_PERSON_MODELS)


def test_detectors_export_from_upstream_configs():
    """No raw-head variants: the export and the PyTorch baseline use the same config."""
    for identity in models.ALL_MODELS:
        assert "no-nms" not in identity.model_cfg


def test_artifact_filename_and_paths(tmp_path):
    identity = models.RTMDET_PERSON_BY_SIZE["medium"]
    assert models.artifact_filename(identity, 2, "fp16") == "rtmdet-person-medium_b2_fp16.onnx"
    path = models.artifact_path(identity, 2, "fp16", tmp_path)
    assert path == tmp_path / "detectors/object_detectors/rtmdet-person/rtmdet-person-medium_b2_fp16.onnx"
    assert models.report_json_path(path).name == "rtmdet-person-medium_b2_fp16.onnx.report.json"
    assert models.report_html_path(path).name == "rtmdet-person-medium_b2_fp16.onnx.report.html"
    assert models.pipeline_json_path(path).name == "rtmdet-person-medium_b2_fp16.pipeline.json"
    with pytest.raises(ValueError):
        models.artifact_filename(identity, 1, "fp64")


def test_sidecar_paths():
    assert models.sidecar_path(models.FAMILY_RTMDET_PERSON).name == "rtmdet-person.yaml"
    assert models.family_dir(models.FAMILY_RTMDET_PERSON) != models.family_dir(models.FAMILY_RTMW)
    assert "keypoint_detectors" in models.sidecar_path(models.FAMILY_RTMW).as_posix()
    rtmo = models.sidecar_path(models.FAMILY_RTMO_BODY7)
    assert rtmo.name == "rtmo-body7.yaml"
    assert rtmo.as_posix().endswith("keypoint_detectors/rtmo/body7/rtmo-body7.yaml")


def test_default_coco_cache_uses_shared_datasets_root():
    assert models._DEFAULT_COCO_CACHE.parts[-3:] == (
        "_datasets",
        "coco_data",
        "coco_val2017",
    )


def test_selected_identities_defaults_to_both_roles():
    identities = models.selected_identities(False, False, None)
    assert len(identities) == 7
    assert models.selected_identities(True, False, ("nano",)) == (
        models.RTMDET_PERSON_BY_SIZE["nano"],
    )
    assert models.selected_identities(True, False, ("medium",)) == (
        models.RTMDET_PERSON_BY_SIZE["medium"],
    )
    assert models.selected_identities(True, False, None) == models.RTMDET_PERSON_MODELS
    pose_only = models.selected_identities(False, True, ("m", "x-384"))
    assert [m.size_key for m in pose_only] == ["m", "x-384"]
    # RTMO sidecars are supported, but RTMO is not part of the export matrix.
    assert models.RTMO_BODY7_MODELS[0] not in identities
    assert models.RTMO_BODY7_MODELS[0] not in pose_only


def test_find_family_artifacts_roundtrip(tmp_path):
    identity = models.RTMW_BY_SIZE["m"]
    path = models.artifact_path(identity, 4, "fp32", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"onnx")
    (path.parent / "junk.onnx").write_bytes(b"junk")
    found = models.find_family_artifacts(models.FAMILY_RTMW, tmp_path)
    assert found == [(path, identity, 4, "fp32")]
    person_path = models.artifact_path(models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32", tmp_path)
    person_path.parent.mkdir(parents=True)
    person_path.write_bytes(b"onnx")
    assert models.find_family_artifacts(models.FAMILY_RTMW, tmp_path) == [(path, identity, 4, "fp32")]
    assert models.find_family_artifacts(models.FAMILY_RTMDET_PERSON, tmp_path) == [
        (person_path, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32")
    ]

    int8_path = models.artifact_path(
        models.RTMDET_PERSON_BY_SIZE["nano"], 1, "int8", tmp_path
    )
    int8_path.write_bytes(b"onnx")
    assert models.find_family_artifacts(models.FAMILY_RTMDET_PERSON, tmp_path) == [
        (person_path, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "fp32"),
        (int8_path, models.RTMDET_PERSON_BY_SIZE["nano"], 1, "int8"),
    ]

    rtmo = models.RTMO_BODY7_BY_SIZE["m"]
    rtmo_path = models.artifact_path(rtmo, 1, "fp32", tmp_path)
    rtmo_path.parent.mkdir(parents=True, exist_ok=True)
    rtmo_path.write_bytes(b"onnx")
    assert models.find_family_artifacts(models.FAMILY_RTMO_BODY7, tmp_path) == [
        (rtmo_path, rtmo, 1, "fp32"),
    ]


def _wh_pair(text: str, pattern: str) -> tuple[int, int]:
    import re

    match = re.search(pattern + r"\s*=\s*[\[(]\s*(\d+)\s*,\s*(\d+)\s*[\])]", text)
    assert match, pattern
    return int(match.group(1)), int(match.group(2))


@pytest.mark.parametrize("identity", models.ALL_MODELS, ids=lambda m: m.model_id)
def test_input_size_matches_configs_width_height_order(identity):
    """OpenMMLab configs write sizes as (w, h); the registry stores H and W."""
    from exporter.worker.export_fp32 import onnx_input_shape

    deploy_wh = _wh_pair(identity.deploy_cfg_path.read_text(encoding="utf-8"), "input_shape")
    assert (identity.input_width, identity.input_height) == deploy_wh
    # the export worker hands mmdeploy the same (w, h) the deploy config declares
    assert onnx_input_shape(identity.input_height, identity.input_width) == deploy_wh
    if identity.role == models.ROLE_POSE_ESTIMATOR:
        codec_wh = _wh_pair(identity.model_cfg_path.read_text(encoding="utf-8"), "input_size")
        assert (identity.input_width, identity.input_height) == codec_wh
        # "256x192" in the name is H x W
        assert f"{identity.input_height}x{identity.input_width}" in identity.model_cfg


def _local_channel_order(cfg_name: str) -> str:
    """Channel order a model config declares, following its local `_base_` chain.

    The nearest `bgr_to_rgb=` wins. A chain that ends in an upstream mmdet::
    RTMDet config without declaring one inherits mmdet's CSPNeXt default, BGR.
    """
    import re

    name = cfg_name
    while True:
        text = (models.MODEL_CFG_DIR / name).read_text(encoding="utf-8")
        flags = re.findall(r"bgr_to_rgb\s*=\s*(True|False)", text)
        if flags:
            return models.CHANNEL_ORDER_RGB if flags[-1] == "True" else models.CHANNEL_ORDER_BGR
        base = re.search(r"_base_\s*=\s*\[?\s*'([^']+)'", text)
        if base is None or base.group(1).startswith("mmdet::"):
            return models.CHANNEL_ORDER_BGR
        name = base.group(1).rsplit("/", 1)[-1]


@pytest.mark.parametrize("identity", models.ALL_MODELS, ids=lambda m: m.model_id)
def test_family_channel_order_matches_configs(identity):
    """Every model sits in a family whose channel order its configs were trained on."""
    assert _local_channel_order(identity.model_cfg) == identity.channel_order
