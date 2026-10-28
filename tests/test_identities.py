"""Config guards for the family identities: input size per decision 0003, channel order per 0004."""

from __future__ import annotations

import re

import pytest

from dwpose.identity import IDENTITIES as DWPOSE_IDENTITIES
from exporter import models
from exporter.worker.export_fp32 import onnx_input_shape
from rtmdet_person.identity import IDENTITIES as RTMDET_IDENTITIES
from rtmo.identity import IDENTITIES as RTMO_IDENTITIES
from rtmpose.identity import IDENTITIES as RTMPOSE_IDENTITIES
from rtmw.identity import IDENTITIES as RTMW_IDENTITIES
from yolox_person.identity import IDENTITIES as YOLOX_IDENTITIES

TOP_DOWN_IDENTITIES = (*RTMW_IDENTITIES, *RTMPOSE_IDENTITIES, *DWPOSE_IDENTITIES)
POSE_IDENTITIES = (*TOP_DOWN_IDENTITIES, *RTMO_IDENTITIES)
DETECTOR_IDENTITIES = (*RTMDET_IDENTITIES, *YOLOX_IDENTITIES)
ALL_IDENTITIES = (*DETECTOR_IDENTITIES, *POSE_IDENTITIES)


def test_family_counts_and_keys() -> None:
    assert [i.size_key for i in RTMDET_IDENTITIES] == ["nano", "medium"]
    assert [i.size_key for i in YOLOX_IDENTITIES] == ["n", "t", "s", "m", "l", "x"]
    assert [i.size_key for i in RTMW_IDENTITIES] == ["m", "l-256", "x-256", "l-384", "x-384"]
    assert [i.size_key for i in RTMO_IDENTITIES] == ["t", "s", "m", "l"]
    assert [i.size_key for i in RTMPOSE_IDENTITIES] == ["t", "s", "m-256", "l-256", "m-384", "l-384", "x"]
    assert [i.size_key for i in DWPOSE_IDENTITIES] == ["t", "s", "m", "l-256", "l-384"]
    assert len({i.model_id for i in ALL_IDENTITIES}) == len(ALL_IDENTITIES)


def test_detectors_export_from_upstream_configs() -> None:
    """No raw-head variants: the export and the source pass use the same config (decision 0007)."""
    for identity in ALL_IDENTITIES:
        assert "no-nms" not in identity.model_cfg


def test_shared_paths() -> None:
    assert models.MODEL_CFG_DIR == models.MMDEPLOY_DIR / "model_cfgs"
    assert models.DEPLOY_CFG_DIR == models.MMDEPLOY_DIR / "deploy_cfgs"
    assert models.PTH_DIR == models.MMDEPLOY_DIR / "pth"
    assert models.CONTAINER_PTH == "/data/pth"


def _wh_pair(text: str, pattern: str) -> tuple[int, int]:
    match = re.search(pattern + r"\s*=\s*[\[(]\s*(\d+)\s*,\s*(\d+)\s*[\])]", text)
    assert match, pattern
    return int(match.group(1)), int(match.group(2))


@pytest.mark.parametrize("identity", ALL_IDENTITIES, ids=lambda m: m.model_id)
def test_input_size_matches_configs_width_height_order(identity) -> None:
    """OpenMMLab configs write sizes as (w, h); the identity stores H and W."""
    deploy_wh = _wh_pair(identity.deploy_cfg_path.read_text(encoding="utf-8"), "input_shape")
    assert (identity.input_width, identity.input_height) == deploy_wh
    # the export worker hands mmdeploy the same (w, h) that the deploy config declares
    assert onnx_input_shape(identity.input_height, identity.input_width) == deploy_wh
    if identity in POSE_IDENTITIES:
        codec_wh = _wh_pair(identity.model_cfg_path.read_text(encoding="utf-8"), "input_size")
        assert (identity.input_width, identity.input_height) == codec_wh


@pytest.mark.parametrize("identity", TOP_DOWN_IDENTITIES, ids=lambda m: m.model_id)
def test_top_down_config_name_gives_height_then_width(identity) -> None:
    """``256x192`` in the config name is H x W."""
    assert f"{identity.input_height}x{identity.input_width}" in identity.model_cfg


def _local_channel_order(cfg_name: str) -> str:
    """Channel order a model config declares, following its local ``_base_`` chain.

    The nearest ``bgr_to_rgb=`` wins. A chain that ends in an upstream ``mmdet::`` or ``mmpose::`` config
    without declaring one inherits the default, BGR.
    """
    name = cfg_name
    while True:
        text = (models.MODEL_CFG_DIR / name).read_text(encoding="utf-8")
        flags = re.findall(r"bgr_to_rgb\s*=\s*(True|False)", text)
        if flags:
            return "rgb" if flags[-1] == "True" else "bgr"
        base = re.search(r"_base_\s*=\s*\[?\s*'([^']+)'", text)
        if base is None or base.group(1).startswith(("mmdet::", "mmpose::")):
            return "bgr"
        name = base.group(1).rsplit("/", 1)[-1]


@pytest.mark.parametrize("identity", ALL_IDENTITIES, ids=lambda m: m.model_id)
def test_channel_order_matches_configs(identity) -> None:
    """Every model sits in a family whose channel order its configs were trained on."""
    assert _local_channel_order(identity.model_cfg) == identity.channel_order


def test_channel_order_per_family() -> None:
    assert {i.channel_order for i in RTMDET_IDENTITIES} == {"bgr"}
    assert {i.channel_order for i in YOLOX_IDENTITIES} == {"bgr"}
    assert {i.channel_order for i in RTMW_IDENTITIES} == {"rgb"}
    assert {i.channel_order for i in RTMO_IDENTITIES} == {"bgr"}
    assert {i.channel_order for i in RTMPOSE_IDENTITIES} == {"rgb"}
    assert {i.channel_order for i in DWPOSE_IDENTITIES} == {"rgb"}
