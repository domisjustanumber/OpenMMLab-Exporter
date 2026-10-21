import json
import sys
from types import ModuleType
from pathlib import Path

import pytest
from exporter import models, validation
from exporter.worker import _eval_common
from PIL import Image
import numpy as np


def test_write_derived_cfg_disables_inherited_dataloader_workers(tmp_path):
    out = _eval_common.write_derived_cfg(
        "/repo/mmdeploy-convert/model_cfgs/rtmdet_x.py",
        str(tmp_path / "_model_cfg.py"),
        coco_root="/repo/coco_cache",
        batch_size=3,
        pose=False,
    )

    text = Path(out).read_text(encoding="utf-8")
    assert "batch_size=3," in text
    assert "drop_last=True," in text
    assert "num_workers=0," in text
    assert "persistent_workers=False," in text


@pytest.mark.parametrize("person_only", [False, True])
def test_evaluate_pkl_rejects_empty_detections(
    tmp_path, monkeypatch, person_only
):
    class FakeCOCO:
        def __init__(self, ann_file=None):
            self.dataset = {
                "images": [{"id": 1}],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1}],
            }

        def createIndex(self):
            self.indexed_annotations = self.dataset["annotations"]

        def getCatIds(self, catNms=None):
            return [1]

        def loadRes(self, results):
            raise AssertionError(f"loadRes should not receive empty results: {results}")

    mmengine = ModuleType("mmengine")
    mmengine.load = lambda path: [
        {
            "img_id": 1,
            "pred_instances": {
                "bboxes": [],
                "labels": [],
                "scores": [],
            },
        }
    ]
    coco_module = ModuleType("pycocotools.coco")
    coco_module.COCO = FakeCOCO
    cocoeval_module = ModuleType("pycocotools.cocoeval")
    cocoeval_module.COCOeval = object
    package_module = ModuleType("pycocotools")
    monkeypatch.setitem(sys.modules, "mmengine", mmengine)
    monkeypatch.setitem(sys.modules, "pycocotools", package_module)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", coco_module)
    monkeypatch.setitem(sys.modules, "pycocotools.cocoeval", cocoeval_module)

    with pytest.raises(RuntimeError, match="evaluation produced no COCO predictions") as exc:
        _eval_common.evaluate_pkl(
            str(tmp_path / "predictions.pkl"),
            str(tmp_path),
            batch_size=1,
            pose=False,
            person_only=person_only,
        )
    assert "0 detection candidate(s)" in str(exc.value)


def _write(p: Path, content: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _fake_weights(tmp_path, name="ckpt.pth") -> Path:
    return _write(tmp_path / "mmdeploy-convert" / "pth" / name, "weights")


def test_count_val_images(tmp_path):
    assert validation.count_val_images(tmp_path) == 0
    val_dir = tmp_path / "coco" / "images" / "val2017"
    val_dir.mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(val_dir / f"{i}.jpg")
    assert validation.count_val_images(tmp_path) == 3


def test_weights_sha256_stable(tmp_path):
    path = _write(tmp_path / "w.pth", "abc")
    assert validation.weights_sha256(path) == validation.weights_sha256(path)
    assert len(validation.weights_sha256(path)) == 64


def test_baseline_cache_path_and_flow(tmp_path, monkeypatch):
    identity = models.RTMDET_PERSON_BY_SIZE["nano"]
    weights = _fake_weights(tmp_path, identity.weights)
    monkeypatch.setattr(models, "PTH_DIR", tmp_path / "mmdeploy-convert" / "pth")
    cache_root = tmp_path / "eval_cache"
    build_root = tmp_path / "build"

    calls = []

    def fake_run_worker(script, args, **kwargs):
        calls.append((script, args))
        out = Path(args[args.index("--out") + 1].replace("/repo", str(tmp_path)))
        _write(out, json.dumps({"ap": 0.40, "ar": 0.6, "metrics_detail": {"box_ap": 0.40, "box_ar": 0.6}}))

    monkeypatch.setattr(validation, "run_worker", fake_run_worker)
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha-1")
    monkeypatch.setattr(models, "EVAL_CACHE", cache_root)

    baseline = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, build_root=build_root
    )
    assert baseline["ap"] == 0.40
    assert baseline["scorer_version"] == validation.BASELINE_SCORER_VERSION
    assert baseline["from_cache"] is False
    assert baseline["weights_sha256"] == "sha-1"
    assert len(calls) == 1

    # cached on second call (same fingerprint)
    baseline2 = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, build_root=build_root
    )
    assert baseline2["from_cache"] is True
    assert len(calls) == 1

    # fingerprint change re-runs
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha-2")
    baseline3 = validation.get_or_create_source_baseline(
        identity, 2, coco_cache=tmp_path, build_root=build_root
    )
    assert baseline3["from_cache"] is False
    assert len(calls) == 2


def test_baseline_uses_baseline_cfg_and_pose_flag(tmp_path, monkeypatch):
    identity = models.RTMW_BY_SIZE["m"]
    monkeypatch.setattr(models, "PTH_DIR", tmp_path / "pth")
    monkeypatch.setattr(models, "MODEL_CFG_DIR", tmp_path / "model_cfgs")
    monkeypatch.setattr(models, "EVAL_CACHE", tmp_path / "eval_cache")
    _write(tmp_path / "pth" / identity.weights, "w")
    _write(tmp_path / "model_cfgs" / identity.model_cfg, "# cfg")
    captured = {}

    def fake_run_worker(script, args, **kwargs):
        captured["script"] = script
        captured["args"] = args
        out = Path(args[args.index("--out") + 1].replace("/repo", str(tmp_path)))
        _write(out, json.dumps({"ap": 0.7, "ar": 0.8, "metrics_detail": {"pose_ap": 0.7, "pose_ar": 0.8}}))

    monkeypatch.setattr(validation, "run_worker", fake_run_worker)
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha")
    baseline = validation.get_or_create_source_baseline(
        identity, 1, coco_cache=tmp_path, build_root=tmp_path / "build"
    )
    assert baseline["ap"] == 0.7
    assert captured["script"] == "eval_pth.py"
    assert "--pose" in captured["args"]
    assert "--model-cfg" in captured["args"]


def test_validate_onnx_detector_runs_host_eval_against_family_sidecar(tmp_path, monkeypatch):
    from exporter import onnx_eval

    identity = models.RTMDET_PERSON_BY_SIZE["nano"]
    artifact = tmp_path / "rtmdet-person-nano_b4_fp32.onnx"
    captured = {}

    def fake_evaluate(artifact_path, sidecar_path, size_key, coco_cache):
        captured.update(artifact=artifact_path, sidecar=sidecar_path, size=size_key)
        return {"ap": 0.41, "ar": 0.6, "evaluated_image_count": 8}

    monkeypatch.setattr(onnx_eval, "evaluate_detector", fake_evaluate)
    monkeypatch.setattr(validation, "run_worker", lambda *a, **k: pytest.fail("no container ONNX eval"))
    result = validation.validate_onnx_artifact(
        identity, 4, "fp32", artifact, coco_cache=tmp_path,
        exports_root=tmp_path / "exports", build_root=tmp_path / "build",
    )
    assert result["ap"] == 0.41
    assert captured == {
        "artifact": artifact,
        "sidecar": models.sidecar_path(models.FAMILY_RTMDET_PERSON, tmp_path / "exports"),
        "size": "nano",
    }
    written = json.loads(validation._metrics_out(tmp_path / "build", "rtmdet-person-nano_fp32_b4_metrics.json")
                         .read_text(encoding="utf-8"))
    assert written["ap"] == 0.41


def test_validate_onnx_pose_is_not_evaluated_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "count_val_images", lambda cache: 10)
    monkeypatch.setattr(validation, "run_worker", lambda *a, **k: pytest.fail("no container ONNX eval"))
    result = validation.validate_onnx_artifact(
        models.RTMW_BY_SIZE["m"], 4, "fp16", tmp_path / "x.onnx", coco_cache=tmp_path, build_root=tmp_path
    )
    assert result["ap"] is None and result["onnx_eval"] == "not_implemented_for_pose"
    assert result["evaluated_image_count"] == 8
    assert result["dropped_image_count"] == 2


# COCO's 80 category ids are non-contiguous: 12, 26, 29, 30, 45, 66, 68, 69, 71
# and 83 are unused.
_COCO80_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]


def test_label_to_category_id_uses_sorted_coco_ids():
    assert len(_COCO80_IDS) == 80
    assert _eval_common.label_to_category_id(0, _COCO80_IDS) == 1
    assert _eval_common.label_to_category_id(11, _COCO80_IDS) == 13  # stop sign, not 12
    assert _eval_common.label_to_category_id(79, _COCO80_IDS) == 90


def _install_fake_coco(monkeypatch, cat_ids, captured, stats):
    """Fake pycocotools recording what evaluate_pkl hands to COCOeval."""

    class FakeCOCO:
        def __init__(self, ann_file=None):
            pass

        def getCatIds(self, catNms=None):
            return [1] if catNms == ["person"] else list(reversed(cat_ids))

        def loadRes(self, results):
            captured["results"] = results
            return "dt"

    class FakeCOCOeval:
        def __init__(self, gt, dt, iouType):
            self.params = type("Params", (), {"catIds": list(cat_ids)})()
            self.stats = stats

        def evaluate(self):
            captured.setdefault("cat_ids_evaluated", []).append(list(self.params.catIds))

        def accumulate(self):
            pass

        def summarize(self):
            pass

    coco_module = ModuleType("pycocotools.coco")
    coco_module.COCO = FakeCOCO
    cocoeval_module = ModuleType("pycocotools.cocoeval")
    cocoeval_module.COCOeval = FakeCOCOeval
    monkeypatch.setitem(sys.modules, "pycocotools", ModuleType("pycocotools"))
    monkeypatch.setitem(sys.modules, "pycocotools.coco", coco_module)
    monkeypatch.setitem(sys.modules, "pycocotools.cocoeval", cocoeval_module)


def _install_fake_predictions(monkeypatch, labels):
    mmengine = ModuleType("mmengine")
    mmengine.load = lambda path: [
        {
            "img_id": 7,
            "pred_instances": {
                "bboxes": [[0, 0, 10, 20]] * len(labels),
                "labels": labels,
                "scores": [0.9] * len(labels),
            },
        }
    ]
    monkeypatch.setitem(sys.modules, "mmengine", mmengine)


def _stats(ap, ar):
    return [ap] + [0.0] * 7 + [ar] + [0.0] * 3


def test_evaluate_pkl_maps_coco80_labels_to_category_ids(tmp_path, monkeypatch):
    captured = {}
    _install_fake_coco(monkeypatch, _COCO80_IDS, captured, _stats(0.41, 0.6))
    _install_fake_predictions(monkeypatch, [0, 11, 79])

    metrics = _eval_common.evaluate_pkl(
        str(tmp_path / "p.pkl"), str(tmp_path), batch_size=1, pose=False
    )

    assert [r["category_id"] for r in captured["results"]] == [1, 13, 90]
    assert metrics["ap"] == 0.41


def test_evaluate_pkl_person_only_uses_standard_person_stats(tmp_path, monkeypatch):
    captured = {}
    _install_fake_coco(monkeypatch, _COCO80_IDS, captured, _stats(0.403, 0.55))
    _install_fake_predictions(monkeypatch, [0, 0])

    metrics = _eval_common.evaluate_pkl(
        str(tmp_path / "p.pkl"), str(tmp_path), batch_size=1, pose=False, person_only=True
    )

    assert {r["category_id"] for r in captured["results"]} == {1}
    # the headline eval is re-run restricted to the person category
    assert captured["cat_ids_evaluated"][-1] == [1]
    assert metrics["ap"] == 0.403
    assert metrics["ar"] == 0.55
    assert metrics["metrics_detail"]["person_ap"] == 0.403


def test_check_published_ap_catches_mapping_bug():
    nano = models.RTMDET_PERSON_BY_SIZE["nano"]
    validation.check_published_ap(nano, nano.published_ap + 0.009)
    with pytest.raises(validation.BaselineMismatchError, match="rtmdet-person-nano"):
        validation.check_published_ap(nano, 0.066)  # e.g. the old label + 1 result on COCO-80
    with pytest.raises(validation.BaselineMismatchError):
        validation.check_published_ap(nano, None)


def test_check_published_ap_skips_models_without_reference():
    rtmw = models.RTMW_BY_SIZE["m"]
    assert rtmw.published_ap is None
    validation.check_published_ap(rtmw, 0.01)


def test_every_detector_has_published_ap():
    for identity in models.RTMDET_MODELS:
        assert identity.published_ap is not None, identity.model_id


def _baseline_fixture(tmp_path, monkeypatch, ap):
    identity = models.RTMDET_PERSON_BY_SIZE["nano"]
    _fake_weights(tmp_path, identity.weights)
    monkeypatch.setattr(models, "PTH_DIR", tmp_path / "mmdeploy-convert" / "pth")
    monkeypatch.setattr(models, "EVAL_CACHE", tmp_path / "eval_cache")
    monkeypatch.setattr(validation, "weights_sha256", lambda p: "sha")
    calls = []

    def fake_run_worker(script, args, **kwargs):
        calls.append(script)
        out = Path(args[args.index("--out") + 1].replace("/repo", str(tmp_path)))
        _write(out, json.dumps({"ap": ap, "ar": 0.5, "metrics_detail": {}}))

    monkeypatch.setattr(validation, "run_worker", fake_run_worker)
    return identity, calls


def test_baseline_mismatch_raises_after_caching(tmp_path, monkeypatch):
    identity, calls = _baseline_fixture(tmp_path, monkeypatch, ap=0.066)
    for _ in range(2):
        with pytest.raises(validation.BaselineMismatchError):
            validation.get_or_create_source_baseline(
                identity, 1, coco_cache=tmp_path, build_root=tmp_path / "build"
            )
    # the bad result is cached, so the second call raises without re-running
    assert calls == ["eval_pth.py"]


def test_baseline_from_older_scorer_is_re_evaluated(tmp_path, monkeypatch):
    identity, calls = _baseline_fixture(tmp_path, monkeypatch, ap=0.41)
    validation.get_or_create_source_baseline(
        identity, 1, coco_cache=tmp_path, build_root=tmp_path / "build"
    )
    cache_path = validation.baseline_cache_path(identity, 1)
    stale = json.loads(cache_path.read_text(encoding="utf-8"))
    stale.pop("scorer_version")
    stale["ap"] = 0.066
    cache_path.write_text(json.dumps(stale), encoding="utf-8")

    baseline = validation.get_or_create_source_baseline(
        identity, 1, coco_cache=tmp_path, build_root=tmp_path / "build"
    )
    assert baseline["from_cache"] is False
    assert baseline["ap"] == 0.41
    assert calls == ["eval_pth.py", "eval_pth.py"]
