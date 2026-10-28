"""Every mmdeploy config must be referenced, and every reference must resolve.

The two dead `rtmdet-m-onnx-*-deploy.py` files sat in deploy_cfgs/ unreferenced
for months because nothing checked. These tests make that impossible: a config
nothing uses fails, a reference to a missing config fails, and a config missing
from CONFIG_SOURCES.md fails so the provenance doc cannot rot.
"""

from dwpose.identity import IDENTITIES as DWPOSE_IDENTITIES
from exporter import models
from rtmdet_person.identity import IDENTITIES as RTMDET_IDENTITIES
from rtmo.identity import IDENTITIES as RTMO_IDENTITIES
from rtmpose.identity import IDENTITIES as RTMPOSE_IDENTITIES
from rtmw.identity import IDENTITIES as RTMW_IDENTITIES
from yolox_person.identity import IDENTITIES as YOLOX_IDENTITIES

DOC = models.MMDEPLOY_DIR / "CONFIG_SOURCES.md"


def _referenced() -> tuple[set[str], set[str]]:
    model_cfgs: set[str] = set()
    deploy_cfgs: set[str] = set()
    for identity in (*RTMDET_IDENTITIES, *YOLOX_IDENTITIES, *RTMW_IDENTITIES, *RTMO_IDENTITIES, *RTMPOSE_IDENTITIES,
                     *DWPOSE_IDENTITIES):
        model_cfgs.add(identity.model_cfg)
        deploy_cfgs.add(identity.deploy_cfg)
    return model_cfgs, deploy_cfgs


def _shipped() -> tuple[set[str], set[str]]:
    return (
        {path.name for path in models.MODEL_CFG_DIR.glob("*.py")},
        {path.name for path in models.DEPLOY_CFG_DIR.glob("*.py")},
    )


def test_every_referenced_config_exists():
    model_cfgs, deploy_cfgs = _referenced()
    missing = [name for name in sorted(model_cfgs) if not (models.MODEL_CFG_DIR / name).is_file()]
    missing += [name for name in sorted(deploy_cfgs) if not (models.DEPLOY_CFG_DIR / name).is_file()]
    assert missing == []


def test_no_unreferenced_config_is_shipped():
    model_cfgs, deploy_cfgs = _referenced()
    shipped_model, shipped_deploy = _shipped()
    assert sorted(shipped_model - model_cfgs) == []
    assert sorted(shipped_deploy - deploy_cfgs) == []


def test_config_sources_documents_every_shipped_config():
    text = DOC.read_text(encoding="utf-8")
    shipped_model, shipped_deploy = _shipped()
    undocumented = sorted(
        name for name in shipped_model | shipped_deploy if name not in text
    )
    assert undocumented == []


def test_config_sources_marks_locally_authored_configs():
    """A local-only config cannot be re-fetched, so the doc has to say so."""
    text = DOC.read_text(encoding="utf-8")
    assert "local only" in text
    for name in (
        "detection_onnxruntime_dynamic-416x416.py",
        "detection_onnxruntime_dynamic-640x640.py",
        "pose-detection_onnxruntime_dynamic-256x192.py",
        "pose-detection_rtmo_onnxruntime_dynamic-640x640.py",
        "pose-detection_rtmo_onnxruntime_dynamic-416x416.py",
    ):
        line = next(line for line in text.splitlines() if name in line)
        assert "local only" in line, name
