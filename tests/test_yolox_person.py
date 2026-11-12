"""Hermetic tests for the yolox_person adapter (family ``yolox-person``, decision 0058).

No test runs Docker. The container worker is replaced with a fake that writes the ONNX and JSON
files a real worker would write. The graphs are synthetic (``tests/_graphs.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import yaml
from onnx import helper, numpy_helper

from exporter import docker_runner
from onnx_convert import argmax_score, nms_cut
from onnx_convert.fp16 import export_fp16
from pipeline import sidecar as core_sidecar
from pipeline.family import check_adapter
from pipeline.orchestrator import has
from report_core.hashing import sha256_file
from tests._graphs import make_yolox_test_model
from yolox_person import ADAPTER, YoloxPersonAdapter, contract, export
from yolox_person import license as yolox_license
from yolox_person.identity import (
    BY_SIZE,
    IDENTITIES,
    MODEL_CFG_DIR,
    NUM_HEAD_CLASSES,
    SCORE_CLASS,
    STRIDES,
    TEST_CFG,
)

REPO = Path(__file__).resolve().parent.parent
N = BY_SIZE["n"]
T = BY_SIZE["t"]
S = BY_SIZE["s"]
M = BY_SIZE["m"]
X = BY_SIZE["x"]
WEIGHTS = {identity.weights: f"{index}" * 64 for index, identity in enumerate(IDENTITIES)}
RTMPOSEV1 = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
CONFIG_BASE = "https://github.com/open-mmlab/mmpose/blob/v1.3.2/projects/rtmpose/yolox/humanart/"
FIXTURE_SIDE = 8  # make_yolox_test_model: an 8 x 8 input gives 64 anchors

# (config, checkpoint) pairs of mmpose v1.3.2 projects/rtmpose/README.md (the YOLOX HumanArt table).
UPSTREAM_PAIRS = {
    "yolox_nano_8xb8-300e_humanart.py": "yolox_nano_8xb8-300e_humanart-40f6f0d0.pth",
    "yolox_tiny_8xb8-300e_humanart.py": "yolox_tiny_8xb8-300e_humanart-6f3252f9.pth",
    "yolox_s_8xb8-300e_humanart.py": "yolox_s_8xb8-300e_humanart-3ef259a7.pth",
    "yolox_m_8xb8-300e_humanart.py": "yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
    "yolox_l_8xb8-300e_humanart.py": "yolox_l_8xb8-300e_humanart-ce1d7a62.pth",
    "yolox_x_8xb8-300e_humanart.py": "yolox_x_8xb8-300e_humanart-a39d44ed.pth",
}

# SHA-256 of each upstream config file at mmpose v1.3.2. The phase 0 probe (decision 0058) found the
# same values in the image clone of mmpose. The copies are byte copies (decision 0007).
UPSTREAM_SHA256 = {
    "yolox_nano_8xb8-300e_humanart.py": "ed6248fe642b8b97661978f8372f14982327d298c2ce0e3f74c3645ca1a5f8e9",
    "yolox_tiny_8xb8-300e_humanart.py": "cbe11af8a12d4d1858150b0008ee751e28e04ecedaa247748989a4ba76bf59ac",
    "yolox_s_8xb8-300e_humanart.py": "743c35f51fbf26f6f27734084a635dc065aae047070a71c2e61a9cacadbcbebf",
    "yolox_m_8xb8-300e_humanart.py": "f706b0efdcb0bdf08af1d48167b9fc6ff87c85f60f809181fa34a82552aabb64",
    "yolox_l_8xb8-300e_humanart.py": "f5d5a477f69247457ecb532e5a13ce077506ec22917156812a3ee6b2d856cbd8",
    "yolox_x_8xb8-300e_humanart.py": "b6ff2acbd0376fed479ae6654c61f33a90cba85cd21fcb5be36deb313157ea7b",
}


@pytest.fixture
def adapter():
    return YoloxPersonAdapter(image_weights=lambda: WEIGHTS)


def _local_base_chain(cfg_name: str) -> tuple[str, ...]:
    """Return the local ``_base_`` chain of a config, nearest first.

    The parser reads the first ``_base_`` string of each file, as ``_local_channel_order`` of
    ``tests/test_identities.py`` does. The chain stops at an ``mmdet::`` entry.
    """
    chain: list[str] = []
    name = cfg_name
    while True:
        text = (MODEL_CFG_DIR / name).read_text(encoding="utf-8")
        base = re.search(r"_base_\s*=\s*\[?\s*'([^']+)'", text)
        if base is None or base.group(1).startswith("mmdet::"):
            return tuple(chain)
        name = base.group(1).rsplit("/", 1)[-1]
        chain.append(name)


def _chain_texts(identity) -> list[str]:
    return [path.read_text(encoding="utf-8") for path in (identity.model_cfg_path, *identity.base_cfg_paths)]


def _test_resize_wh(identity) -> tuple[int, int]:
    """Return the (w, h) of the ``Resize`` in the nearest ``test_pipeline`` of the chain."""
    for text in _chain_texts(identity):
        block = re.search(r"^test_pipeline = \[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
        if block is None:
            continue
        scale = re.search(r"type='Resize',\s*scale=([^,]+?|\(\d+,\s*\d+\)),\s*keep_ratio=True", block.group(1))
        assert scale, identity.model_cfg
        value = scale.group(1)
        if value == "img_scale":
            value = re.search(r"^img_scale = (\(\d+, \d+\))", text, re.MULTILINE).group(1)
        width, height = (int(part) for part in re.findall(r"\d+", value))
        assert "pad_to_square=True" in block.group(1)
        assert "pad_val=dict(img=(114.0, 114.0, 114.0))" in block.group(1)
        return width, height
    raise AssertionError(f"no test_pipeline in the chain of {identity.model_cfg}")


# --------------------------------------------------------------------------- interface and identity


def test_adapter_satisfies_the_family_interface() -> None:
    assert check_adapter(ADAPTER) == []
    assert ADAPTER.family == "yolox-person"
    assert ADAPTER.capabilities == {"accuracy": False, "performance": False, "sidecar": False, "sidecar_writer": True}
    assert ADAPTER.precisions == ("fp32", "fp16")


def test_writes_no_sidecar_while_the_spec_is_pending() -> None:
    """Decision 0050 item 7: a new family whose sidecar spec is pending sets ``sidecar`` to False explicitly.

    The writer follows spec 2.0.0 (``sidecar_writer`` True), but the run does not write the file yet.
    """
    assert "sidecar" in ADAPTER.capabilities  # the default of a missing key is True
    assert ADAPTER.capabilities["sidecar"] is False
    assert has(ADAPTER, "sidecar") is False
    assert has(ADAPTER, "sidecar_writer") is True
    assert has(ADAPTER, "accuracy") is False and has(ADAPTER, "performance") is False
    assert ADAPTER.sidecar_filename() == "yolox-person.yaml"


def test_identities() -> None:
    assert [i.size_key for i in ADAPTER.identities()] == ["n", "t", "s", "m", "l", "x"]
    assert [ADAPTER.size_rank(i) for i in IDENTITIES] == list(range(6))
    for identity in IDENTITIES:
        assert identity.family == "yolox-person"
        assert identity.channel_order == "bgr"
        assert identity.model_id == f"yolox-person-{identity.size_key}"
        assert identity.all_weights == (identity.weights,)
        assert identity.model_cfg_path.is_file() and identity.deploy_cfg_path.is_file()
        assert (identity.num_head_classes, identity.score_class) == (80, 0)
        assert 0 < identity.published_ap_humanart < 1
    assert [i.published_ap_humanart for i in IDENTITIES] == [0.389, 0.477, 0.546, 0.591, 0.602, 0.613]
    assert (N.display_name, T.display_name, M.display_name) == (
        "YOLOX Person Nano", "YOLOX Person Tiny", "YOLOX Person M")


def test_input_sizes_and_anchors() -> None:
    """n and t are 416, not the 640 of the upstream README. A is 3549 at 416 and 8400 at 640."""
    assert STRIDES == (8, 16, 32)
    for identity in IDENTITIES:
        side = 416 if identity.size_key in ("n", "t") else 640
        assert (identity.input_height, identity.input_width) == (side, side)
        assert identity.anchors == {416: 3549, 640: 8400}[side]
        assert identity.deploy_cfg == f"detection_onnxruntime_dynamic-{side}x{side}.py"


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.model_id)
def test_identity_matches_its_config(identity) -> None:
    """The test pipeline of the chain gives the input size. The head has 80 classes, with no mean and no std."""
    assert _test_resize_wh(identity) == (identity.input_width, identity.input_height)
    texts = _chain_texts(identity)
    assert re.findall(r"num_classes=(\d+)", "\n".join(texts)) == [str(NUM_HEAD_CLASSES)]
    assert not any(re.search(r"\b(mean|std)\s*=", text) for text in texts)
    assert not any("bgr_to_rgb" in text for text in texts)
    assert re.search(r"test_cfg=dict\(score_thr=0\.01, nms=dict\(type='nms', iou_threshold=0\.65\)\)",
                     texts[-1] if identity.base_cfgs else texts[0])
    assert TEST_CFG == {"score_thr": 0.01, "nms": {"type": "nms", "iou_threshold": 0.65}}


@pytest.mark.parametrize("identity", IDENTITIES, ids=lambda i: i.model_id)
def test_base_cfgs_are_the_local_base_chain(identity) -> None:
    assert identity.base_cfgs == _local_base_chain(identity.model_cfg)
    assert identity.base_cfg_paths == tuple(MODEL_CFG_DIR / name for name in identity.base_cfgs)


def test_base_chains() -> None:
    s_cfg = "yolox_s_8xb8-300e_humanart.py"
    assert S.base_cfgs == ()
    assert N.base_cfgs == ("yolox_tiny_8xb8-300e_humanart.py", s_cfg)
    for size in ("t", "m", "l", "x"):
        assert BY_SIZE[size].base_cfgs == (s_cfg,)
    first = S.model_cfg_path.read_text(encoding="utf-8").split("]", 1)[0]
    assert re.findall(r"'([^']+)'", first) == [
        "mmdet::_base_/schedules/schedule_1x.py", "mmdet::_base_/default_runtime.py", "mmdet::yolox/yolox_tta.py"]


def test_model_configs_are_byte_copies_of_upstream() -> None:
    """Decision 0007: each file is the upstream file, byte for byte, with the upstream name."""
    assert {identity.model_cfg for identity in IDENTITIES} == set(UPSTREAM_SHA256)
    for name, sha256 in UPSTREAM_SHA256.items():
        assert hashlib.sha256((MODEL_CFG_DIR / name).read_bytes()).hexdigest() == sha256, name


def test_each_checkpoint_uses_its_upstream_config() -> None:
    assert {identity.model_cfg: identity.weights for identity in IDENTITIES} == UPSTREAM_PAIRS


def test_layout_and_stems(tmp_path: Path) -> None:
    assert ADAPTER.family_dir(tmp_path) == tmp_path / "detectors" / "object_detectors" / "yolox-person"
    assert ADAPTER.artifact_stem(T, 3, "fp32") == "yolox-person-t_b3_fp32"
    assert ADAPTER.artifact_stem(X, 1, "fp16") == "yolox-person-x_b1_fp16"
    assert all(identity.model_id == f"{ADAPTER.family}-{identity.size_key}" for identity in IDENTITIES)
    assert ADAPTER.sidecar_filename() == f"{ADAPTER.family}.yaml"


def test_config_urls_are_listed_in_config_sources() -> None:
    sources = (REPO / "mmdeploy-convert" / "CONFIG_SOURCES.md").read_text(encoding="utf-8")
    for identity in IDENTITIES:
        assert identity.config_url == CONFIG_BASE + identity.model_cfg
        assert identity.config_url in sources
        assert identity.deploy_cfg in sources
    line = next(line for line in sources.splitlines() if "detection_onnxruntime_dynamic-416x416.py" in line)
    assert "local only" in line


# --------------------------------------------------------------------------- manifest


def test_manifest_entries_match_the_upstream_urls() -> None:
    manifest = docker_runner.manifest_checkpoints()
    for identity in IDENTITIES:
        assert manifest[identity.weights] == RTMPOSEV1 + identity.weights
        # D30: the filename has a sha256 prefix, so a download is checked against it.
        prefix = docker_runner.embedded_hash_prefix(identity.weights)
        assert prefix is not None and identity.weights.endswith(f"-{prefix}.pth")


def test_checkpoint_record(adapter) -> None:
    record = adapter.checkpoint(T, WEIGHTS)
    assert record["url"] == RTMPOSEV1 + T.weights
    assert (record["filename"], record["sha256"], record["md5"]) == (T.weights, WEIGHTS[T.weights], None)
    assert record["config_sidecar"] == {"url": T.config_url, "sha256": sha256_file(T.model_cfg_path)}
    with pytest.raises(RuntimeError):
        adapter.checkpoint(T, {})


# --------------------------------------------------------------------------- export


def test_graph_version_matches_the_cut_modules() -> None:
    expected = f"{nms_cut.DETECTOR_GRAPH_VERSION}-{nms_cut.SCORE_CLASS_VERSION}-{argmax_score.ARGMAX_SCORE_VERSION}"
    assert export.GRAPH_VERSION == expected
    assert export.GRAPH_VERSION == "nmscut1-class1-argmax1"  # decision Y7JK: every yolox artifact is made again


def test_export_raw_rejects_another_cut_version(adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(nms_cut, "SCORE_CLASS_VERSION", "class2")
    with pytest.raises(RuntimeError, match="GRAPH_VERSION does not match"):
        adapter.export_raw(M, 1, tmp_path)
    monkeypatch.setattr(nms_cut, "SCORE_CLASS_VERSION", "class1")
    monkeypatch.setattr(nms_cut, "DETECTOR_GRAPH_VERSION", "nmscut2")
    with pytest.raises(RuntimeError, match="GRAPH_VERSION does not match"):
        adapter.export_raw(M, 1, tmp_path)
    monkeypatch.setattr(nms_cut, "DETECTOR_GRAPH_VERSION", "nmscut1")
    monkeypatch.setattr(argmax_score, "ARGMAX_SCORE_VERSION", "argmax2")
    with pytest.raises(RuntimeError, match="GRAPH_VERSION does not match"):
        adapter.export_raw(M, 1, tmp_path)
    assert calls == []


def test_export_key_covers_every_input(adapter, monkeypatch: pytest.MonkeyPatch) -> None:
    base = adapter.export_key(M, 3)
    assert (base["family"], base["model_id"]) == ("yolox-person", "yolox-person-m")
    assert base["checkpoint_sha256"] == WEIGHTS[M.weights]
    assert base["model_cfg_sha256"] == sha256_file(M.model_cfg_path)
    assert base["base_cfg_sha256"] == [sha256_file(S.model_cfg_path)]
    assert base["deploy_cfg_sha256"] == sha256_file(M.deploy_cfg_path)
    assert base["export_worker_sha256"] == sha256_file(export.EXPORT_WORKER)
    assert base["graph_version"] == "nmscut1-class1-argmax1"
    assert base["score_class"] == SCORE_CLASS == 0
    assert base["onnx_version"] == onnx.__version__
    assert (base["input_size"], base["batch"]) == ([640, 640], 3)
    assert adapter.export_key(N, 3)["base_cfg_sha256"] == [sha256_file(path) for path in N.base_cfg_paths]
    assert adapter.export_key(S, 3)["base_cfg_sha256"] == []
    assert base == adapter.export_key(M, 3)
    assert adapter.export_key(M, 2) != base
    assert adapter.export_key(M, 1) != base
    assert adapter.export_key(X, 3) != base
    monkeypatch.setattr(export, "GRAPH_VERSION", "nmscut1-class2")
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(export, "SCORE_CLASS", 1)
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(onnx, "__version__", "0.0.1")
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: "d" * 64)
    assert adapter.export_key(M, 3) != base
    monkeypatch.undo()
    changed = {**WEIGHTS, M.weights: "f" * 64}
    assert YoloxPersonAdapter(image_weights=lambda: changed).export_key(M, 3) != base


def test_a_change_to_the_s_config_changes_the_keys_that_inherit_from_it(
    adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D10: t, m, l, x and n inherit from the s config, so an edit of s changes their keys."""
    before = {identity.size_key: adapter.export_key(identity, 3) for identity in IDENTITIES}
    real = export.sha256_file

    def edited(path):
        return "e" * 64 if Path(path) == S.model_cfg_path else real(path)

    monkeypatch.setattr(export, "sha256_file", edited)
    after = {identity.size_key: adapter.export_key(identity, 3) for identity in IDENTITIES}
    for size in ("n", "t", "s", "m", "l", "x"):
        assert after[size] != before[size], size
    assert after["t"]["model_cfg_sha256"] == before["t"]["model_cfg_sha256"]
    assert after["t"]["base_cfg_sha256"] == ["e" * 64]


def _fake_export_worker(calls: list):
    def fake(script, args, **kwargs):
        calls.append((script, args, kwargs))
        options = dict(zip(args[::2], args[1::2]))
        make_yolox_test_model(Path(options["--out"]), classes=NUM_HEAD_CLASSES, anchors_side=FIXTURE_SIDE)
        Path(options["--env-out"]).write_text(json.dumps({"packages": {"mmdeploy": "1.3.1"}}), encoding="utf-8")

    return fake


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_export_raw_runs_the_worker_cuts_class_0_masks_the_argmax_and_specializes(
    adapter, batch: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    monkeypatch.setattr(docker_runner, "run_worker", _fake_export_worker(calls))
    result = adapter.export_raw(T, batch, tmp_path)

    assert result["path"] == tmp_path / "raw" / f"yolox-person-t_b{batch}_fp32.onnx"
    ((script, args, _),) = calls
    options = dict(zip(args[::2], args[1::2]))
    assert script == "export_fp32.py"
    assert options["--model-cfg"] == f"/repo/mmdeploy-convert/model_cfgs/{T.model_cfg}"
    assert options["--deploy-cfg"] == "/repo/mmdeploy-convert/deploy_cfgs/detection_onnxruntime_dynamic-416x416.py"
    assert options["--weights"] == f"/data/pth/{T.weights}"
    assert (options["--img-h"], options["--img-w"]) == ("416", "416")

    model = onnx.load(str(result["path"]))
    onnx.checker.check_model(model, full_check=True)
    anchors = FIXTURE_SIDE * FIXTURE_SIDE
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
    assert shapes == {"boxes": [batch, anchors, 4], "scores": [batch, anchors]}
    assert [o.name for o in model.graph.output] == ["boxes", "scores"]
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_value == batch
    assert not {"TopK", "NonMaxSuppression"} & {n.op_type for n in model.graph.node}
    initializers = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    assert int(initializers["score_class_index"]) == 0

    names = {n.name: n.op_type for n in model.graph.node}
    assert names[argmax_score.ARGMAX_NODE] == "ArgMax" and names[argmax_score.WHERE_NODE] == "Where"

    dynamic, cut, mask, specialize = result["steps"]
    assert [s["step"] for s in result["steps"]] == ["mmdeploy_export", "nms_cut", "argmax_score", "specialize_batch"]
    assert (dynamic["tool"], dynamic["version"]) == ("mmdeploy", "1.3.1")
    assert dynamic["settings"]["image"] == docker_runner.image_ref()
    assert dynamic["settings"]["checkpoint"] == T.weights
    assert dynamic["settings"]["base_cfgs"] == list(T.base_cfgs)
    assert dynamic["settings"]["base_cfg_sha256"] == [sha256_file(S.model_cfg_path)]
    assert dynamic["settings"]["dynamic_batch"] is True
    assert dynamic["input_sha256"] == WEIGHTS[T.weights]
    assert cut["version"] == "nmscut1+class1"
    assert cut["settings"] == {
        "outputs": {"boxes": ["batch_size", anchors, 4], "scores": ["batch_size", anchors]},
        "onnx_version": onnx.__version__,
        "score_class": 0,
        "head_classes": 80,
    }
    assert (mask["tool"], mask["version"]) == ("onnx_convert.argmax_score", "argmax1")
    assert mask["settings"] == {
        "score_class": 0,
        "classes": 80,
        "class_tensor": "cls_scores",
        "onnx_version": onnx.__version__,
    }
    assert specialize["settings"] == {"batch_size": batch}
    # the steps link: each input is the output of the step before
    assert cut["input_sha256"] == dynamic["output_sha256"]
    assert mask["input_sha256"] == cut["output_sha256"]
    assert specialize["input_sha256"] == mask["output_sha256"]
    assert specialize["output_sha256"] == sha256_file(result["path"])
    # the large intermediates are gone
    assert not list((tmp_path / "raw" / "work").rglob("*.onnx"))


def test_export_raw_gives_the_upstream_argmax_person_score_and_meets_the_contract(
    adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decision Y7JK: scores is sigmoid(cls_0) x sigmoid(obj) when class 0 is the argmax, else 0."""
    monkeypatch.setattr(docker_runner, "run_worker", _fake_export_worker([]))
    result = adapter.export_raw(T, 2, tmp_path)
    reference_graph = make_yolox_test_model(tmp_path / "ref.onnx", classes=NUM_HEAD_CLASSES, anchors_side=FIXTURE_SIDE)
    reference = onnx.load(str(reference_graph))
    reference.graph.output.extend([onnx.ValueInfoProto(name="cls_scores"), onnx.ValueInfoProto(name="obj_scores")])
    x = np.random.default_rng(11).standard_normal((2, 3, FIXTURE_SIDE, FIXTURE_SIDE)).astype(np.float32) * 4
    providers = ["CPUExecutionProvider"]
    cls, obj = ort.InferenceSession(reference.SerializeToString(), providers=providers).run(
        ["cls_scores", "obj_scores"], {"input": x}
    )
    expected = np.where(np.argmax(cls, -1) == 0, cls[..., 0] * obj, np.float32(0))
    assert 0 < (expected == 0).sum() < expected.size  # the fixture has anchors with another top class
    scores = ort.InferenceSession(str(result["path"]), providers=providers).run(["scores"], {"input": x})[0]
    np.testing.assert_array_equal(scores, expected)

    # the contract still holds, for fp32 and fp16 (a fixture identity: the fixture graph has 64 anchors)
    fixture = SimpleNamespace(input_height=FIXTURE_SIDE, input_width=FIXTURE_SIDE, anchors=FIXTURE_SIDE**2)
    assert contract.validate(onnx.load(str(result["path"])), fixture, 2) == []
    half = export_fp16(result["path"], tmp_path / "fp16.onnx", output_names=contract.OUTPUT_NAMES)
    assert contract.validate(onnx.load(str(half)), fixture, 2) == []
    assert contract.validate(onnx.load(str(result["path"])), T, 2)  # the real identity has other sizes


def test_export_raw_rejects_a_head_with_another_class_count(
    adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(script, args, **kwargs):
        options = dict(zip(args[::2], args[1::2]))
        make_yolox_test_model(Path(options["--out"]), classes=3)

    monkeypatch.setattr(docker_runner, "run_worker", fake)
    with pytest.raises(nms_cut.NmsCutError, match="has 3 classes, expected 80"):
        adapter.export_raw(M, 1, tmp_path)


def test_export_raw_needs_the_checkpoint_in_the_image(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="does not hold"):
        YoloxPersonAdapter(image_weights=dict).export_raw(T, 1, tmp_path)


# --------------------------------------------------------------------------- contract


def _artifact_graph(
    batch, identity=M, *, in_type=onnx.TensorProto.FLOAT, extra_nodes=(), outputs=None, argmax=True
):
    """A valid-by-the-checker graph; the shapes in the value infos are the ones under test.

    *argmax* adds an ``ArgMax`` node with the name of the argmax-score step (decision Y7JK).
    """
    rows = identity.anchors
    out_names = outputs or ["boxes", "scores"]
    shapes = {"boxes": [batch, rows, 4], "scores": [batch, rows], "class_logits": [batch, rows, 80]}
    in_dims = [batch, 3, identity.input_height, identity.input_width]
    infos = [helper.make_tensor_value_info(name, in_type, shapes[name]) for name in out_names]
    nodes = [
        helper.make_node(
            "ConstantOfShape", [f"{name}_shape"], [name], value=helper.make_tensor("v", in_type, [1], [0.0])
        )
        for name in out_names
    ]
    inits = [
        helper.make_tensor(f"{name}_shape", onnx.TensorProto.INT64, [len(shapes[name])], shapes[name])
        for name in out_names
    ]
    if argmax:
        inits.append(helper.make_tensor("argmax_cls", onnx.TensorProto.FLOAT, [1, 2, 3], [0.0] * 6))
        nodes.append(helper.make_node("ArgMax", ["argmax_cls"], ["argmax_top"], name=contract.ARGMAX_NODE,
                                      axis=2, keepdims=0))
    graph = helper.make_graph(
        [*nodes, *extra_nodes], "artifact",
        [helper.make_tensor_value_info("input", in_type, in_dims)], infos, inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def test_contract_accepts_a_valid_artifact(adapter) -> None:
    for identity in IDENTITIES:
        for batch in (1, 2, 3):
            assert adapter.validate_artifact(_artifact_graph(batch, identity), identity, batch) == []
    assert adapter.output_names(T) == ["boxes", "scores"] == contract.OUTPUT_NAMES


def test_contract_rejects_wrong_names_and_class_logits(adapter) -> None:
    problems = adapter.validate_artifact(_artifact_graph(1, outputs=["boxes", "class_logits"]), M, 1)
    assert any("outputs are" in p for p in problems)
    problems = adapter.validate_artifact(_artifact_graph(1, outputs=["boxes", "scores", "class_logits"]), M, 1)
    assert any("outputs are" in p for p in problems)
    problems = adapter.validate_artifact(_artifact_graph(1, outputs=["scores", "boxes"]), M, 1)
    assert any("outputs are" in p for p in problems)
    model = _artifact_graph(1)
    model.graph.input[0].name = "images"
    assert any("inputs are" in p for p in adapter.validate_artifact(model, M, 1))


def test_contract_rejects_a_dynamic_dim(adapter) -> None:
    model = _artifact_graph(1)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    assert any("input" in p and "static" in p for p in adapter.validate_artifact(model, M, 1))
    model = _artifact_graph(1)
    model.graph.output[1].type.tensor_type.shape.dim[1].dim_param = "anchors"
    assert any("'scores'" in p and "static" in p for p in adapter.validate_artifact(model, M, 1))


def test_contract_rejects_wrong_size_batch_and_types(adapter) -> None:
    assert any("[2, 3, 640, 640]" in p for p in adapter.validate_artifact(_artifact_graph(2), M, 3))
    assert adapter.validate_artifact(_artifact_graph(1, M), T, 1)  # 640 graph against a 416 identity
    half = _artifact_graph(1, in_type=onnx.TensorProto.FLOAT16)
    assert any("not FLOAT" in p for p in adapter.validate_artifact(half, M, 1))


def test_contract_rejects_nms_nodes(adapter) -> None:
    extra = [helper.make_node("TopK", ["scores", "k"], ["tv", "ti"]),
             helper.make_node("NonMaxSuppression", ["boxes", "scores3"], ["selected"])]
    model = _artifact_graph(1, extra_nodes=extra)
    model.graph.initializer.append(helper.make_tensor("k", onnx.TensorProto.INT64, [1], [1]))
    problems = adapter.validate_artifact(model, M, 1)
    assert any("TopK" in p and "NonMaxSuppression" in p for p in problems)


def test_contract_needs_the_argmax_score_node(adapter) -> None:
    assert contract.ARGMAX_NODE == argmax_score.ARGMAX_NODE
    # an old class-0-only graph (before decision Y7JK) has no argmax node
    problems = adapter.validate_artifact(_artifact_graph(1, argmax=False), M, 1)
    assert any("argmax-score step is missing" in p for p in problems), problems
    # the name alone is not enough: the node must be an ArgMax
    model = _artifact_graph(1, argmax=False)
    model.graph.node.append(helper.make_node("Identity", ["scores"], ["scores_copy"], name=contract.ARGMAX_NODE))
    assert any("argmax-score step is missing" in p for p in adapter.validate_artifact(model, M, 1))


def test_contract_rejects_the_class_0_cut_without_the_argmax_step(adapter, tmp_path: Path) -> None:
    """The real ``score_class`` cut of the fixture graph, without ``argmax_score``, fails the contract."""
    source = make_yolox_test_model(
        tmp_path / "source.onnx", classes=NUM_HEAD_CLASSES, anchors_side=FIXTURE_SIDE, batch_dim=1
    )
    cut = tmp_path / "cut.onnx"
    nms_cut.cut_nms(source, cut, score_class=0, head_classes=NUM_HEAD_CLASSES)
    fixture = SimpleNamespace(input_height=FIXTURE_SIDE, input_width=FIXTURE_SIDE, anchors=FIXTURE_SIDE**2)
    problems = contract.validate(onnx.load(str(cut)), fixture, 1)
    assert problems == [f"the graph has no {contract.ARGMAX_NODE!r} node; "
                        "the argmax-score step is missing (a class-0-only graph)"]
    masked = tmp_path / "masked.onnx"
    argmax_score.fix_argmax_score(cut, masked)
    assert contract.validate(onnx.load(str(masked)), fixture, 1) == []


# --------------------------------------------------------------------------- accuracy methods and reports


def test_accuracy_methods_follow_d6(adapter, tmp_path: Path) -> None:
    calls = (
        lambda: adapter.run_source_validation(T, 1, [1], tmp_path, tmp_path),
        lambda: adapter.source_key(T, 1, {}),
        lambda: adapter.evaluation(T),
        lambda: adapter.dataset(T),
        lambda: adapter.onnx_decode(T),
        adapter.category_map,
    )
    for call in calls:
        with pytest.raises(NotImplementedError, match=r"yolox-person is an export-only family \(D6, 0058\)"):
            call()
    with pytest.raises(ValueError, match="at least one artifact"):
        adapter.sidecar([])
    assert adapter.reference_ap(M) is None
    assert adapter.thresholds("fp32") == {"warn_ap": 0.005, "fail_ap": 0.005}
    assert adapter.thresholds("fp16") == {"warn_ap": 0.01, "fail_ap": 0.01}


def test_onnx_input_declares_the_upstream_test_pipeline(adapter) -> None:
    assert adapter.onnx_input(T) == {
        "height": 416,
        "width": 416,
        "resize": {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up", "pad_value": 114,
                   "interpolation": "linear"},
        "normalization": "none",
        "color_format": "bgr",
    }
    first = adapter.onnx_input(M)
    assert (first["height"], first["width"]) == (640, 640)
    first["resize"]["pad_value"] = 0
    assert adapter.onnx_input(M)["resize"]["pad_value"] == 114  # a new dictionary at each call


def test_report_blocks(adapter) -> None:
    subject = adapter.subject_block(M, 3, "fp16")
    assert subject["subject_id"] == adapter.artifact_stem(M, 3, "fp16") == "yolox-person-m_b3_fp16"
    assert subject["input"] == {"width": 640, "height": 640}
    assert adapter.subject_block(T, None, None)["subject_id"] == "yolox-person-t_source"
    block = adapter.model_block(N, 2, "fp32")
    assert block["task"] == "object-detection"
    assert block["variant"] == {"family": "yolox-person", "size": "n", "size_rank": 0, "precision": "fp32",
                                "batch_size": 2}
    assert [output["shape"] for output in block["outputs"]] == [[2, 3549, 4], [2, 3549]]
    assert "decode" not in block
    assert block["upstream_test_cfg"] == {"score_thr": 0.01, "nms": {"type": "nms", "iou_threshold": 0.65},
                                          "head_classes": 80, "score_class": 0}
    assert adapter.model_block(X, None, None)["outputs"] == []
    assert adapter.notes(T, "fp32") == {"accuracy_notes": None, "performance_notes": None}


# --------------------------------------------------------------------------- sidecar (spec 2.0.0)

# Allow-lists copied from the Fields tables of skellytracker specs/model-sidecar (spec 2.0.0).
# Top level of an object_detector sidecar: common/identity.md, common/input.md, common/batching.md,
# common/outputs.md, common/license.md and post/object/decode.md (the object block, skellytracker ADR-88WQ).
# The pipeline writes schema_version, source and batching.
SPEC_TOP_KEYS = {"schema_version", "source", "model_id", "display_name", "role", "license", "sizes", "input",
                 "batching", "outputs", "object"}
# post/object/decode.md (Fields): object.classes and object.decode.
SPEC_OBJECT_KEYS = {"classes", "decode"}
# common/input.md (Fields) and pre/normalization.md (Fields).
SPEC_INPUT_KEYS = {"name", "dtype", "color_format", "resize", "normalization", "normalization_by_precision"}
# common/input.md (input.resize), pre/resize-letterbox.md and pre/interpolation.md. target_size is per size.
SPEC_LETTERBOX_KEYS = {"method", "pad_value", "pad_position", "rounding", "interpolation", "compute_dtype"}
# common/outputs.md and post/object/outputs.md.
SPEC_OUTPUT_KEYS = {"name", "dtype", "shape", "semantic", "fields", "class_axis", "packed_keypoints"}
# post/object/decode.md (object.decode) and post/object/selection-nms.md. A boxes primary output has no
# score_field and no class_field (V-post.object.decode-2). selection nms has no class_logits_output, top_k or
# max_detections (V-post.object.selection.nms-1).
SPEC_NMS_DECODE_KEYS = {"selection", "boxes_output", "scores_output", "box_format", "box_space", "keep_classes",
                        "min_score", "clamp_boxes", "min_box_size", "nms"}
SPEC_NMS_KEYS = {"iou_threshold", "score_threshold", "class_agnostic", "post_nms_top_k"}
# common/sizes-and-artifacts.md (sizes, sizes.<size>.onnx and the per-precision artifact fields).
SPEC_SIZE_KEYS = {"input", "onnx"}
SPEC_SIZE_INPUT_KEYS = {"shape", "resize"}
SPEC_SIZE_RESIZE_KEYS = {"target_size"}
SPEC_ONNX_KEYS = {"precision_artifacts", "output_shapes"}
SPEC_ARTIFACT_KEYS = {"filename", "sha256", "url", "url_sha256"}


def _fake_entries(batch: int = 3, identities=IDENTITIES, precisions=("fp32", "fp16")) -> list[dict]:
    """Return sidecar entries (``pipeline.family.SidecarArtifact``) without files, in a mixed order."""
    entries = []
    for index, identity in enumerate(reversed(identities)):
        for precision in reversed(precisions):
            entries.append({
                "identity": identity,
                "batch": batch,
                "precision": precision,
                "path": Path("nowhere") / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx",
                "sha256": f"{index:x}{precision[-1]}".ljust(64, "a"),
                "output_shapes": [[batch, identity.anchors, 4], [batch, identity.anchors]],
            })
    return entries


def test_sidecar_document_has_the_exact_spec_keys_and_values(adapter) -> None:
    entries = _fake_entries()
    document = adapter.sidecar(entries)

    assert list(document) == ["model_id", "display_name", "role", "license", "input", "outputs", "object", "sizes"]
    assert set(document) <= SPEC_TOP_KEYS
    assert not {"schema_version", "source", "batching"} & set(document)  # the pipeline writes these
    assert (document["model_id"], document["display_name"], document["role"]) == (
        "yolox-person", "YOLOX Person", ["object_detector"])
    assert document["model_id"] == Path(adapter.sidecar_filename()).stem  # V-common.identity-1

    inp = document["input"]
    assert list(inp) == ["name", "dtype", "color_format", "normalization", "resize"]
    assert set(inp) <= SPEC_INPUT_KEYS
    assert inp["name"] == contract.INPUT_NAME == "input"
    assert inp["dtype"] == {"fp32": "float32", "fp16": "float32"}
    assert (inp["color_format"], inp["normalization"]) == ("bgr", "none")
    assert set(inp["resize"]) <= SPEC_LETTERBOX_KEYS
    assert inp["resize"] == {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
                             "pad_value": 114, "interpolation": "linear"}

    assert [output["name"] for output in document["outputs"]] == contract.OUTPUT_NAMES
    for output in document["outputs"]:
        assert list(output) == ["name", "dtype", "shape", "semantic"]
        assert set(output) <= SPEC_OUTPUT_KEYS
    assert document["outputs"] == [
        {"name": "boxes", "dtype": {"fp32": "float32", "fp16": "float32"}, "shape": [-1, -1, 4],
         "semantic": "boxes"},
        {"name": "scores", "dtype": {"fp32": "float32", "fp16": "float32"}, "shape": [-1, -1],
         "semantic": "scores"},
    ]

    block = document["object"]
    assert list(block) == ["classes", "decode"]
    assert set(block) <= SPEC_OBJECT_KEYS
    # V-post.object.decode-9 and -10: no class source, so one class; the graph keeps head class SCORE_CLASS.
    assert block["classes"] == ["person"] and SCORE_CLASS == 0
    decode = block["decode"]
    assert set(decode) <= SPEC_NMS_DECODE_KEYS
    assert set(decode["nms"]) <= SPEC_NMS_KEYS
    assert decode == {
        "selection": "nms",
        "boxes_output": "boxes",
        "scores_output": "scores",
        "box_format": "xyxy",
        "box_space": "pixel",
        "min_score": 0.7,
        "clamp_boxes": False,  # YOLOXHead._bbox_post_process does not clip (mmdet 3.3.0)
        "nms": {"iou_threshold": 0.65, "score_threshold": 0.01, "class_agnostic": False},
    }
    assert "min_box_size" not in decode and "post_nms_top_k" not in decode["nms"]
    assert "keep_classes" not in decode  # the host keeps each row of the one class
    assert decode["nms"]["iou_threshold"] == TEST_CFG["nms"]["iou_threshold"]
    assert decode["nms"]["score_threshold"] == TEST_CFG["score_thr"]

    sizes = document["sizes"]
    assert list(sizes) == ["n", "t", "s", "m", "l", "x"]  # the size rank, not alphabetical
    by_name = {entry["path"].name: entry for entry in entries}
    for identity in IDENTITIES:
        size = sizes[identity.size_key]
        assert set(size) == SPEC_SIZE_KEYS
        assert set(size["input"]) == SPEC_SIZE_INPUT_KEYS
        assert set(size["input"]["resize"]) == SPEC_SIZE_RESIZE_KEYS
        side = identity.input_height
        assert size["input"] == {"shape": [-1, 3, side, side], "resize": {"target_size": [side, side]}}
        assert list(size["onnx"]) == ["precision_artifacts", "output_shapes"]
        assert set(size["onnx"]) == SPEC_ONNX_KEYS
        artifacts = size["onnx"]["precision_artifacts"]
        assert list(artifacts) == ["fp32", "fp16"]
        for precision, artifact in artifacts.items():
            assert list(artifact) == ["filename", "sha256"]
            assert set(artifact) <= SPEC_ARTIFACT_KEYS
            assert artifact["filename"] == f"yolox-person-{identity.size_key}_b3_{precision}.onnx"
            assert artifact["sha256"] == by_name[artifact["filename"]]["sha256"]
        assert size["onnx"]["output_shapes"] == [[3, identity.anchors, 4], [3, identity.anchors]]


def test_sidecar_license_block_is_the_family_constant_and_passes_the_pipeline_check(adapter) -> None:
    """The writer writes the SE3Y license block (ADR-EC75). The pipeline check of -1 to -7 accepts it."""
    document = adapter.sidecar(_fake_entries())
    block = document["license"]
    assert block == yolox_license.LICENSE
    assert list(block) == ["model", "training_data"]
    assert block["model"] == {"id": "Apache-2.0", "url": "https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE"}
    assert [(entry["name"], entry["use"], entry["license"]["id"]) for entry in block["training_data"]] == [
        ("COCO 2017 (train2017, person annotations)", "training", "CC-BY-4.0 AND LicenseRef-COCO-Images"),
        ("Human-Art", "training", "CC-BY-NC-SA-4.0"),
    ]
    for entry in block["training_data"]:
        assert list(entry) == ["name", "url", "use", "license"]
        assert list(entry["license"]) == ["id", "url"]
    core_sidecar.check_sidecar_license(document)
    # The sidecar uses common.license, so the hand-over sections list it after common.outputs.
    sections = adapter.sidecar_sections()
    assert sections.index("common.license") == sections.index("common.outputs") + 1
    block["training_data"][0]["license"]["id"] = "changed"
    assert adapter.sidecar(_fake_entries())["license"] == yolox_license.LICENSE  # a new copy at each call


def test_sidecar_lists_only_the_sizes_and_precisions_it_gets(adapter) -> None:
    document = adapter.sidecar(_fake_entries(identities=(M, T), precisions=("fp32",)))
    assert list(document["sizes"]) == ["t", "m"]
    assert document["input"]["dtype"] == {"fp32": "float32"}
    assert all(output["dtype"] == {"fp32": "float32"} for output in document["outputs"])
    assert list(document["sizes"]["m"]["onnx"]["precision_artifacts"]) == ["fp32"]


def test_sidecar_returns_new_data_at_each_call(adapter) -> None:
    first = adapter.sidecar(_fake_entries())
    first["input"]["resize"]["pad_value"] = 0
    first["object"]["decode"]["nms"]["iou_threshold"] = 0.1
    second = adapter.sidecar(_fake_entries())
    assert second["input"]["resize"]["pad_value"] == 114
    assert second["object"]["decode"]["nms"]["iou_threshold"] == 0.65


def test_sidecar_rejects_bad_entries(adapter) -> None:
    with pytest.raises(ValueError, match="more than one batch"):
        adapter.sidecar(_fake_entries(batch=3) + _fake_entries(batch=1, identities=(M,)))
    with pytest.raises(ValueError, match="two artifacts for size m fp32"):
        adapter.sidecar(_fake_entries(identities=(M,), precisions=("fp32",)) * 2)
    with pytest.raises(ValueError, match="precision 'int8'"):
        adapter.sidecar(_fake_entries(identities=(M,), precisions=("int8",)))
    other = _fake_entries(identities=(M,))
    other[0]["identity"] = "rtmdet-person-m"
    with pytest.raises(ValueError, match="not an identity of the family"):
        adapter.sidecar(other)


def _write_artifacts(family_dir: Path, batches=(1, 3)) -> None:
    """Write a valid synthetic artifact for each size, batch and precision. The fp16 bytes differ from fp32."""
    family_dir.mkdir(parents=True, exist_ok=True)
    for identity in IDENTITIES:
        for batch in batches:
            for precision in ("fp32", "fp16"):
                model = _artifact_graph(batch, identity)
                model.doc_string = precision
                onnx.save(model, str(family_dir / f"{ADAPTER.artifact_stem(identity, batch, precision)}.onnx"))


def test_pipeline_builds_a_valid_sidecar_from_the_family_dir(adapter, tmp_path: Path) -> None:
    """The core path (build, render, write) gives a document that passes ``check_sidecar_artifacts``."""
    family_dir = adapter.family_dir(tmp_path)
    _write_artifacts(family_dir)
    assert len(list(family_dir.glob("*.onnx"))) == 6 * 2 * 2

    document, reason = core_sidecar.build_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None and document is not None
    assert list(document) == ["schema_version", "source", "model_id", "display_name", "role", "license", "input",
                              "batching", "outputs", "object", "sizes"]
    assert document["license"] == yolox_license.LICENSE
    assert set(document) <= SPEC_TOP_KEYS
    assert document["batching"] == {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}}
    assert list(document["sizes"]) == ["n", "t", "s", "m", "l", "x"]
    found = core_sidecar.discover_artifacts(adapter, family_dir, batch=core_sidecar.PUBLISHED_BATCH)
    assert len(found) == 12 and {entry["batch"] for entry in found} == {3}
    core_sidecar.check_sidecar_artifacts(document, found, core_sidecar.PUBLISHED_BATCH)
    for identity in IDENTITIES:
        artifacts = document["sizes"][identity.size_key]["onnx"]["precision_artifacts"]
        for precision, artifact in artifacts.items():
            assert artifact["filename"] == f"{adapter.artifact_stem(identity, 3, precision)}.onnx"
            assert artifact["sha256"] == sha256_file(family_dir / artifact["filename"])
        assert artifacts["fp32"]["sha256"] != artifacts["fp16"]["sha256"]

    text, reason = core_sidecar.render_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None
    assert text.startswith('---\nschema_version: "2.0.0"\n')
    assert yaml.safe_load(text) == document
    assert not (family_dir / adapter.sidecar_filename()).exists()  # render writes nothing

    path, reason = core_sidecar.write_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None and path == family_dir / "yolox-person.yaml"
    raw = path.read_bytes()
    assert b"\r\n" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    assert yaml.safe_load(raw.decode("utf-8")) == document


def test_pipeline_writes_no_sidecar_without_the_conversion_verdict(adapter, tmp_path: Path) -> None:
    _write_artifacts(adapter.family_dir(tmp_path))
    document, reason = core_sidecar.build_family_sidecar(adapter, tmp_path, batch_conversion=False)
    assert document is None and "V-common.sizes_and_artifacts-12" in reason
