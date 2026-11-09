"""Hermetic tests for onnx_runtime: contract, sessions, providers, preprocessing, throughput."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import onnx_runtime
from onnx_runtime import (
    DEFAULT_RESIZE,
    LetterboxMeta,
    ProviderResolution,
    StageTimer,
    assert_contract,
    assert_fixed_batch,
    check_contract,
    create_session,
    describe_model,
    graph_batch_size,
    graph_input_size,
    input_signature,
    letterbox,
    make_normalizer,
    match_output_roles,
    output_names,
    preprocess_batch,
    provider_options,
    provider_spec,
    resolve_provider,
    run_passes,
    run_raw,
    sanitize_provider_options,
)
from onnx_runtime import preprocess
from onnx_runtime import session as session_module


def _graph(batch: int | str = 1, out_names: tuple[str, str] = ("boxes", "scores")) -> onnx.ModelProto:
    nodes = [
        helper.make_node(
            "Constant", [], [out_names[0]], value=numpy_helper.from_array(np.zeros((1, 4, 4), dtype=np.float32))
        ),
        helper.make_node(
            "Constant", [], [out_names[1]], value=numpy_helper.from_array(np.zeros((1, 4), dtype=np.float32))
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "contract_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, 16, 16])],
        [
            helper.make_tensor_value_info(out_names[0], TensorProto.FLOAT, [1, 4, 4]),
            helper.make_tensor_value_info(out_names[1], TensorProto.FLOAT, [1, 4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model.metadata_props.add(key="note", value="probe")
    onnx.checker.check_model(model)
    return model


def _write(tmp_path: Path, name: str = "model.onnx", **kwargs: object) -> Path:
    path = tmp_path / name
    onnx.save(_graph(**kwargs), str(path))  # type: ignore[arg-type]
    return path


class _FakeInput:
    name = "input"
    shape = [1, 3, 16, 16]


class _FakeOutput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    def __init__(self, providers: list[str] | None = None) -> None:
        self._providers = providers or ["CPUExecutionProvider"]

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def get_outputs(self) -> list[_FakeOutput]:
        return [_FakeOutput("boxes"), _FakeOutput("scores")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def run(self, _outputs: object, _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [np.zeros((1, 4, 4), dtype=np.float32), np.zeros((1, 4), dtype=np.float32)]


class _FakeOrt:
    class GraphOptimizationLevel:
        ORT_DISABLE_ALL = 0
        ORT_ENABLE_ALL = 1

    class SessionOptions:
        pass

    def __init__(self, providers: list[str] | None = None, *, preload: bool = True) -> None:
        self._providers = providers
        self.events: list[str] = []
        if preload:
            self.preload_dlls = self._preload

    def _preload(self) -> None:
        self.events.append("preload_dlls")

    def get_available_providers(self) -> list[str]:
        return ["CPUExecutionProvider", "CUDAExecutionProvider"]

    def get_ep_devices(self) -> list[object]:
        return []

    def InferenceSession(self, *_args: object, providers: object = None, **_kwargs: object) -> _FakeSession:
        self.events.append("InferenceSession")
        if providers is None:
            return _FakeSession(self._providers)
        if isinstance(providers, list) and providers and isinstance(providers[0], tuple):
            return _FakeSession(self._providers or ["CPUExecutionProvider"])
        return _FakeSession([str(providers[0])] if isinstance(providers, list) else ["CPUExecutionProvider"])


# --------------------------------------------------------------------------- contract


def test_contract_reads_static_shape_and_metadata(tmp_path: Path) -> None:
    path = _write(tmp_path)
    assert graph_batch_size(path) == 1
    assert graph_input_size(path) == (16, 16)
    assert output_names(path) == ["boxes", "scores"]
    signature = input_signature(path)
    assert signature["batch_size"] == 1
    assert signature["dtype"] == "float32"
    assert signature["layout"] == "NCHW"
    assert signature["metadata"]["note"] == "probe"
    description = describe_model(path)
    assert [entry["name"] for entry in description["outputs"]] == ["boxes", "scores"]


def test_contract_rejects_wrong_static_batch(tmp_path: Path) -> None:
    path = _write(tmp_path)
    assert_fixed_batch(path, 1)
    with pytest.raises(RuntimeError, match="not a static batch-2 graph"):
        assert_fixed_batch(path, 2)


def test_check_contract_takes_expected_output_names() -> None:
    model = _graph()
    assert check_contract(model, output_names=["boxes", "scores"], batch=1) == []
    problems = check_contract(model, output_names=["dets", "keypoints"], batch=1)
    assert any("outputs are" in problem for problem in problems)
    assert check_contract(model, output_names=["boxes", "scores"], input_dtype="float16")


def test_check_contract_flags_a_dynamic_batch(tmp_path: Path) -> None:
    dynamic = _graph(batch="batch_size")
    problems = check_contract(dynamic, output_names=["boxes", "scores"], batch=1)
    assert any("static batch-1" in problem for problem in problems)
    assert check_contract(dynamic, output_names=["boxes", "scores"], batch=None) == []
    path = _write(tmp_path, batch="batch_size")
    with pytest.raises(RuntimeError, match="graph contract"):
        assert_contract(path, output_names=["boxes", "scores"], batch=1)


def test_match_output_roles() -> None:
    assert match_output_roles(["boxes", "scores"], ("boxes", "scores")) == {
        "boxes": "boxes",
        "scores": "scores",
    }
    with pytest.raises(ValueError, match="exactly one"):
        match_output_roles(["boxes", "boxes_extra"], ("boxes",))


# --------------------------------------------------------------------------- providers


def test_run_raw_returns_named_outputs() -> None:
    outputs = run_raw(_FakeSession(), np.zeros((1, 3, 16, 16), dtype=np.float32))
    assert set(outputs) == {"boxes", "scores"}
    assert outputs["boxes"].shape == (1, 4, 4)


def test_provider_spec_and_options() -> None:
    assert provider_spec("cpu").ep_name == "CPUExecutionProvider"
    with pytest.raises(ValueError, match="unknown provider"):
        provider_spec("not-a-provider")
    assert provider_options("cpu") == {}
    assert provider_options("cuda")["cudnn_conv_algo_search"] == "HEURISTIC"


def test_provider_names_carry_no_other_project_prefix() -> None:
    spec = provider_spec("tensorrt_rtx")
    assert spec.plugin_env == "OPENMMLAB_EXPORTER_TRT_RTX_EP_LIB"
    assert not any(
        "RF_" in str(value) or "rfdetr" in str(value).lower() for value in vars(spec).values()
    )


def test_sanitize_provider_options_drops_local_paths() -> None:
    options = {"nv_runtime_cache_path": "C:/x", "enable_cuda_graph": "1"}
    assert sanitize_provider_options(options) == {"enable_cuda_graph": "1"}
    cleaned = sanitize_provider_options(provider_options("openvino_gpu", cache_root=None))
    assert "CACHE_DIR" not in cleaned["load_config"]


def test_cuda_provider_is_built_in_and_needs_no_plugin() -> None:
    spec = provider_spec("cuda")
    assert spec.plugin_env is None
    assert spec.plugin_package is None
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    resolution = resolve_provider("cuda", ort_module=fake)
    assert resolution.available
    assert resolution.library_path is None


def test_missing_provider_is_reported_unavailable() -> None:
    class _CpuOnly(_FakeOrt):
        def get_available_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    resolution = resolve_provider("cuda", ort_module=_CpuOnly())
    assert not resolution.available
    assert "CUDAExecutionProvider" in resolution.reason


# --------------------------------------------------------------------------- sessions


def test_create_session_cpu_with_fake_runtime(tmp_path: Path) -> None:
    fake = _FakeOrt()
    bundle = create_session(_write(tmp_path), provider="cpu", ort_module=fake, run_first_inference=False)
    assert bundle.providers == ["CPUExecutionProvider"]
    assert bundle.input_name == "input"
    assert bundle.first_inference_ms is None


def test_create_session_accepts_model_bytes() -> None:
    fake = _FakeOrt()
    bundle = create_session(_graph().SerializeToString(), provider="cpu", ort_module=fake)
    assert bundle.first_inference_ms is not None


def test_create_cuda_session_uses_string_device_id(tmp_path: Path) -> None:
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    bundle = create_session(
        _write(tmp_path), provider="cuda", device_id=2, ort_module=fake, run_first_inference=False
    )
    assert bundle.providers[0] == "CUDAExecutionProvider"
    assert bundle.provider_options["device_id"] == "2"


def test_create_cuda_session_leaves_out_device_id_for_device_0(tmp_path: Path) -> None:
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    bundle = create_session(
        _write(tmp_path), provider="cuda", device_id=0, ort_module=fake, run_first_inference=False
    )
    assert bundle.providers[0] == "CUDAExecutionProvider"
    assert "device_id" not in bundle.provider_options


def test_create_cuda_session_keeps_device_id_for_device_1(tmp_path: Path) -> None:
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    bundle = create_session(
        _write(tmp_path), provider="cuda", device_id=1, ort_module=fake, run_first_inference=False
    )
    assert bundle.provider_options["device_id"] == "1"


def test_create_session_rejects_a_silent_cpu_fallback(tmp_path: Path) -> None:
    fake = _FakeOrt()  # session reports only the CPU provider
    resolution = ProviderResolution(True, "available", None, None, "CUDAExecutionProvider")
    with pytest.raises(RuntimeError, match="fell back"):
        create_session(
            _write(tmp_path),
            provider="cuda",
            resolution=resolution,
            ort_module=fake,
            run_first_inference=False,
        )


class _FakeEpDevice:
    def __init__(self, ov_device: str) -> None:
        self.ep_name = "OpenVINOExecutionProvider"
        self.ep_metadata = {"ov_device": ov_device}


class _FakeOpenVinoOrt(_FakeOrt):
    """The OpenVINO plugin lists the CPU first here, so taking the first device would pick the CPU."""

    def __init__(self, ov_devices: list[str]) -> None:
        super().__init__(providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"])
        self._devices = [_FakeEpDevice(name) for name in ov_devices]
        self.passed_devices: list[str] = []
        fake = self

        class SessionOptions:
            def add_provider_for_devices(self, devices: list[_FakeEpDevice], _options: object) -> None:
                fake.passed_devices = [device.ep_metadata["ov_device"] for device in devices]

        self.SessionOptions = SessionOptions

    def get_ep_devices(self) -> list[object]:
        return list(self._devices)


_OPENVINO = ProviderResolution(True, "available", None, None, "OpenVINOExecutionProvider")


def test_create_openvino_session_passes_only_the_gpu_device(tmp_path: Path) -> None:
    fake = _FakeOpenVinoOrt(["CPU", "GPU.0"])
    bundle = create_session(
        _write(tmp_path), provider="openvino_gpu", resolution=_OPENVINO, ort_module=fake,
        run_first_inference=False,
    )
    assert fake.passed_devices == ["GPU.0"]
    assert bundle.providers[0] == "OpenVINOExecutionProvider"


def test_create_openvino_session_passes_one_gpu_when_several_are_listed(tmp_path: Path) -> None:
    fake = _FakeOpenVinoOrt(["CPU", "GPU.0", "GPU.1"])
    create_session(
        _write(tmp_path), provider="openvino_gpu", resolution=_OPENVINO, ort_module=fake,
        run_first_inference=False,
    )
    assert fake.passed_devices == ["GPU.0"]


def test_create_openvino_session_fails_without_a_gpu_device(tmp_path: Path) -> None:
    fake = _FakeOpenVinoOrt(["CPU"])
    with pytest.raises(RuntimeError, match="no OpenVINOExecutionProvider GPU device available"):
        create_session(_write(tmp_path), provider="openvino_gpu", resolution=_OPENVINO, ort_module=fake)
    assert "InferenceSession" not in fake.events


def test_create_session_fails_when_the_provider_is_unavailable(tmp_path: Path) -> None:
    class _CpuOnly(_FakeOrt):
        def get_available_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    fake = _CpuOnly()
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider is not available"):
        create_session(_write(tmp_path), provider="cuda", ort_module=fake)
    assert "InferenceSession" not in fake.events


def test_create_session_calls_preload_dlls_before_creating_the_session(tmp_path: Path) -> None:
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    create_session(_write(tmp_path), provider="cuda", ort_module=fake, run_first_inference=False)
    assert fake.events[0] == "preload_dlls"
    assert fake.events.index("preload_dlls") < fake.events.index("InferenceSession")


def test_create_session_preloads_the_real_onnxruntime_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnxruntime

    events: list[str] = []
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda *a, **k: events.append("preload_dlls"))
    real_session = onnxruntime.InferenceSession

    def recording_session(*args: object, **kwargs: object) -> object:
        events.append("InferenceSession")
        return real_session(*args, **kwargs)

    monkeypatch.setattr(onnxruntime, "InferenceSession", recording_session)
    create_session(_write(tmp_path), provider="cpu", run_first_inference=False)
    assert events == ["preload_dlls", "InferenceSession"]


def test_preload_dlls_tolerates_a_build_without_it() -> None:
    session_module.preload_dlls(_FakeOrt(preload=False))


def test_real_cpu_session_runs_a_graph(tmp_path: Path) -> None:
    bundle = create_session(_write(tmp_path), provider="cpu", batch_size=1)
    assert bundle.providers[0] == "CPUExecutionProvider"
    assert bundle.first_inference_ms is not None
    outputs = run_raw(bundle.session, np.zeros((1, 3, 16, 16), np.float32))
    assert list(outputs) == ["boxes", "scores"]


# --------------------------------------------------------------------------- preprocessing

RESIZE = dict(DEFAULT_RESIZE)


def test_letterbox_top_left_half_up_matches_mmdet() -> None:
    # 501 x 333 into 640: scale 640/501; 333 * 640/501 = 425.38 -> 425
    image = np.full((333, 501, 3), 7, np.uint8)
    canvas, meta = letterbox(image, (640, 640), RESIZE)
    assert meta == LetterboxMeta(0, 0, 640, 425, 501, 333)
    assert canvas.shape == (640, 640, 3)
    assert (canvas[:425, :640] == 7).all()
    assert (canvas[425:] == 114).all()


def test_letterbox_meta_exposes_scale_and_padding() -> None:
    canvas, meta = letterbox(np.zeros((240, 320, 3), np.uint8), (64, 64), RESIZE)
    assert meta.scale_x == pytest.approx(64 / 320)
    assert meta.scale_y == pytest.approx(48 / 240)
    assert (meta.left, meta.top) == (0, 0)
    assert (canvas[48:] == 114).all()


def test_letterbox_rounding_half_up_versus_half_even() -> None:
    # 2.5 rounds to 3 (half_up) or 2 (half_even); width 5 -> scale 0.5 -> new_w 2.5
    image = np.zeros((4, 5, 3), np.uint8)
    up = letterbox(image, (4, 5), {**RESIZE})[1]
    assert (up.new_w, up.new_h) == (5, 4)
    half = np.zeros((4, 5, 3), np.uint8)
    _, meta_up = letterbox(half, (2, 2), {**RESIZE, "rounding": "half_up"})
    _, meta_even = letterbox(half, (2, 2), {**RESIZE, "rounding": "half_even"})
    assert meta_up.new_w == 2 and meta_up.new_h == 2  # scale 0.4: 2.0 and 1.6 -> 2
    assert (meta_even.new_w, meta_even.new_h) == (2, 2)
    assert onnx_runtime.preprocess.round_size(2.5, "half_up") == 3
    assert onnx_runtime.preprocess.round_size(2.5, "half_even") == 2


def test_letterbox_center_offsets_and_bad_options() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    _, meta = letterbox(image, (64, 64), {**RESIZE, "pad_position": "center"})
    assert (meta.new_w, meta.new_h, meta.left, meta.top) == (64, 32, 0, 16)
    with pytest.raises(ValueError, match="pad_position"):
        letterbox(image, (64, 64), {**RESIZE, "pad_position": "bottom"})
    with pytest.raises(ValueError, match="method"):
        letterbox(image, (64, 64), {**RESIZE, "method": "stretch"})


def test_normalizer_modes() -> None:
    bgr_mean = np.array([[[103.53, 116.28, 123.675]]], np.float32)
    np.testing.assert_allclose(make_normalizer("imagenet_bgr")(bgr_mean), 0.0, atol=1e-5)
    # images are BGR; imagenet_rgb flips them before it applies the RGB statistics
    np.testing.assert_allclose(make_normalizer("imagenet_rgb")(bgr_mean), 0.0, atol=1e-5)
    pixel = np.array([[[10, 20, 30]]], np.uint8)
    raw = make_normalizer("none")(pixel)
    assert raw.shape == (3, 1, 1) and raw.dtype == np.float32
    assert raw[:, 0, 0].tolist() == [10.0, 20.0, 30.0]
    assert make_normalizer("none", "rgb")(pixel)[:, 0, 0].tolist() == [30.0, 20.0, 10.0]
    with pytest.raises(ValueError, match="normalization"):
        make_normalizer("caffe")


def test_normalizer_takes_float32_pixels_of_a_float32_resize() -> None:
    # float32-resize-pixels of vectors/pre.normalize.yaml (skellytracker 0631470).
    pixels = np.array([[[127.5, 0.25, 254.75], [-3.5, 260, 128]]], np.float32)
    tensor = make_normalizer("unit_float", "bgr", dtype="float32", compute_dtype="float32")(pixels)
    assert tensor.dtype == np.float32 and tensor.shape == (3, 1, 2)
    expect = [[0.5, 0.00098, 0.99902], [-0.013725, 1.019608, 0.501961]]
    np.testing.assert_allclose(tensor.reshape(3, -1).T, expect, atol=1e-5)
    # A float64 canvas is cast to float32 first. A uint8 canvas keeps its values.
    wide = make_normalizer("none", "rgb", compute_dtype="float32")(np.array([[[0.1, 2.5, 300.0]]]))
    assert wide[:, 0, 0].tolist() == np.float32([300.0, 2.5, 0.1]).tolist()


def test_normalizer_compute_dtype_keeps_the_uint8_canvas_bytes() -> None:
    # Existing callers give a uint8 canvas and no compute_dtype. Each compute_dtype gives the same bytes.
    canvas = np.random.default_rng(5).integers(0, 256, (6, 4, 3), dtype=np.uint8)
    for normalization in ("imagenet_bgr", "imagenet_rgb", "none", "unit_float", "imagenet", {"mode": "custom"}):
        for dtype in ("float32", "float16"):
            default = make_normalizer(normalization, "rgb", dtype=dtype)(canvas)
            for compute_dtype in ("uint8", "float32"):
                other = make_normalizer(normalization, "rgb", dtype=dtype, compute_dtype=compute_dtype)(canvas)
                assert other.dtype == default.dtype and other.tobytes() == default.tobytes()
    # The default canvas has no check: fractional pixels go through as before.
    np.testing.assert_allclose(make_normalizer("none")(np.array([[[0.5, 1.5, 2.5]]]))[:, 0, 0], [0.5, 1.5, 2.5])


@pytest.mark.parametrize("pixel", [[127.5, 0, 0], [256, 0, 0], [-1, 0, 0], [float("nan"), 0, 0]])
def test_normalizer_refuses_pixels_that_an_8_bit_resize_cannot_give(pixel: list[float]) -> None:
    # uint8-resize-pixels-are-integers: an 8-bit resize gives integers from 0 to 255.
    normalize = make_normalizer("none", "bgr", dtype="float32", compute_dtype="uint8")
    with pytest.raises(ValueError, match="integers from 0 to 255"):
        normalize(np.array([[pixel]], np.float64))
    integers = normalize(np.array([[[255.0, 0.0, 7.0]]]))
    assert integers[:, 0, 0].tolist() == [255.0, 0.0, 7.0]


def test_normalizer_refuses_what_v_pre_normalize_3_refuses() -> None:
    # uint8-needs-an-8-bit-resize: a uint8 input needs compute_dtype uint8 or absent.
    with pytest.raises(ValueError, match=r"compute_dtype uint8 or absent.*V-pre\.normalize-3"):
        make_normalizer("none", "rgb", dtype="uint8", compute_dtype="float32")
    # uint8-needs-normalization-none: the fp16 entry resolves to imagenet.
    with pytest.raises(ValueError, match="a uint8 input needs normalization none"):
        make_normalizer("imagenet", "rgb", precision="fp16", dtype="uint8", compute_dtype="uint8")
    # uint8-with-override-none-is-valid.
    normalize = make_normalizer("unit_float", "rgb", normalization_by_precision={"fp16": "none"}, precision="fp16",
                                dtype="uint8", compute_dtype="uint8")
    assert normalize(np.array([[[1, 2, 3]]], np.uint8)).dtype == np.uint8
    assert make_normalizer("none", "rgb", dtype="uint8")(np.array([[[1, 2, 3]]], np.uint8)).dtype == np.uint8
    with pytest.raises(ValueError, match="unsupported compute_dtype"):
        make_normalizer("none", "rgb", compute_dtype="float16")


def test_preprocess_batch_stacks_nchw_float32_with_metas() -> None:
    images = [np.full((30 + index, 40, 3), index, np.uint8) for index in range(3)]
    batch, metas = preprocess_batch(images, (32, 32), normalization="imagenet_bgr")
    assert batch.shape == (3, 3, 32, 32)
    assert batch.dtype == np.float32
    assert batch.flags["C_CONTIGUOUS"]
    assert [meta.src_h for meta in metas] == [30, 31, 32]
    padded = (114 - 103.53) / 57.375  # pad pixel, blue channel
    assert batch[0, 0, 31, 31] == pytest.approx(padded, rel=1e-5)


# --------------------------------------------------------------------------- affine person crop

# The `tolerance` of vectors/pre.resize.affine_person_crop.yaml and vectors/post.unprojection.yaml
# in skellytracker/specs/model-sidecar. The cases below are literal copies of those files.
VECTOR_TOLERANCE = 0.0001

# The `compare` block of the float32-step cases (skellytracker ADR-3S5G): atol 1e-6 on each field.
_FLOAT32_COMPARE = {key: {"atol": 0.000001} for key in ("center", "crop_w", "crop_h", "matrix")}

# (case id, params, input, expect, compare) from vectors/pre.resize.affine_person_crop.yaml, run
# cases. An empty compare uses the file tolerance for each field.
AFFINE_CROP_CASES = [
    (
        "tall-box-grows-width",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [100, 50, 300, 450]},
        {"center": [200, 250], "crop_w": 375, "crop_h": 500, "matrix": [[0.512, 0, -6.4], [0, 0.512, 0]]},
        {},
    ),
    (
        "wide-box-grows-height",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [0, 0, 400, 200]},
        {
            "center": [200, 100],
            "crop_w": 500,
            "crop_h": 666.666687,
            "matrix": [[0.384, 0, 19.2], [0, 0.384, 89.6]],
        },
        {},
    ),
    (
        "aspect-ratio-not-kept",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": False},
        {"bbox_xyxy": [100, 50, 300, 450]},
        {"center": [200, 250], "crop_w": 250, "crop_h": 500, "matrix": [[0.768, 0, -57.6], [0, 0.512, 0]]},
        {},
    ),
    (
        "target-384x288",
        {"target_size": [384, 288], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [320, 100, 520, 600]},
        {
            "center": [420, 350],
            "crop_w": 468.75,
            "crop_h": 625,
            "matrix": [[0.6144, 0, -114.048], [0, 0.6144, -23.04]],
        },
        {},
    ),
    (
        "coco-tall-box-float32-steps",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [525.26, 280.49, 561.64, 344.97]},
        {
            "center": [543.450012, 312.72998],
            "crop_w": 60.450012,
            "crop_h": 80.600014,
            "matrix": [[3.176175, 0, -1630.09224], [0, 3.176175, -865.285087]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "coco-wide-box-float32-steps",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [600.12, 379.28, 640, 426]},
        {
            "center": [620.059998, 402.640015],
            "crop_w": 49.850006,
            "crop_h": 66.466675,
            "matrix": [[3.851557, 0, -2292.196145], [0, 3.851557, -1422.790786]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "coco-box-target-384x288-float32-steps",
        {"target_size": [384, 288], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [380.51, 37.97, 416.12, 83.38]},
        {
            "center": [398.315002, 60.674999],
            "crop_w": 44.512482,
            "crop_h": 59.349976,
            "matrix": [[6.4701, 0, -2433.137805], [0, 6.470099, -200.573231]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "aspect-fix-divides-by-a",
        {"target_size": [384, 256], "expand_ratio": 1, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [0, 0, 64.02, 10]},
        {
            "center": [32.009998, 5],
            "crop_w": 64.019997,
            "crop_h": 96.029991,
            "matrix": [[3.998751, 0, 0], [0, 3.998751, 172.006247]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "aspect-fix-tie-keeps-h",
        {"target_size": [384, 256], "expand_ratio": 1, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [0, 0, 66.66667175292969, 100]},
        {
            "center": [33.333336, 50],
            "crop_w": 66.666672,
            "crop_h": 100,
            "matrix": [[3.84, 0, 0], [0, 3.84, 0.000015]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "aspect-ratio-not-kept-float32-steps",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": False},
        {"bbox_xyxy": [525.26, 280.49, 561.64, 344.97]},
        {
            "center": [543.450012, 312.72998],
            "crop_w": 45.475006,
            "crop_h": 80.600014,
            "matrix": [[4.222102, 0, -2198.501558], [0, 3.176177, -865.285839]],
        },
        _FLOAT32_COMPARE,
    ),
    (
        "expand-ratio-rounds-to-float32",
        {"target_size": [256, 192], "expand_ratio": 1.1, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [380.51, 37.97, 416.12, 83.38]},
        {
            "center": [398.315002, 60.674999],
            "crop_w": 39.170986,
            "crop_h": 52.227982,
            "matrix": [[4.90159, 0, -1856.377003], [0, 4.901589, -169.403938]],
        },
        _FLOAT32_COMPARE,
    ),
]

# (case id, params, input, expect) from vectors/pre.resize.affine_person_crop.yaml, inverse cases.
AFFINE_INVERSE_CASES = [
    (
        "wide-box-grows-height-inverse",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [0, 0, 400, 200], "model_xy": [0, 0]},
        {"source_xy": [-50, -233.333333]},
    ),
    (
        "aspect-ratio-not-kept-inverse",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": False},
        {"bbox_xyxy": [100, 50, 300, 450], "model_xy": [192, 256]},
        {"source_xy": [325, 500]},
    ),
    (
        "square-target-inverse",
        {"target_size": [288, 288], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [0, 0, 100, 100], "model_xy": [288, 288]},
        {"source_xy": [112.5, 112.5]},
    ),
    (
        "coco-tall-box-float32-steps-inverse",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True},
        {"bbox_xyxy": [525.26, 280.49, 561.64, 344.97], "model_xy": [0, 0]},
        {"source_xy": [513.224976, 272.429932]},
    ),
    (
        "aspect-ratio-not-kept-float32-steps-inverse",
        {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": False},
        {"bbox_xyxy": [525.26, 280.49, 561.64, 344.97], "model_xy": [192, 256]},
        {"source_xy": [566.1875, 353.029999]},
    ),
]

_UNPROJECTION_AFFINE_RESIZE = {
    "method": "affine_person_crop",
    "target_size": [256, 192],
    "expand_ratio": 1,
    "maintain_aspect_ratio": True,
}

# (case id, params, input, expect) from vectors/post.unprojection.yaml, affine cases.
UNPROJECTION_AFFINE_CASES = [
    (
        "pixel-affine-person-crop",
        {"scale": "pixel", "input_size": [256, 192], "resize": _UNPROJECTION_AFFINE_RESIZE},
        {"bbox_xyxy": [100, 200, 196, 328], "decoded_xy": [96, 128]},
        {"model_xy": [96, 128], "source_xy": [148, 264]},
    ),
    (
        "normalized-11-affine-person-crop",
        {"scale": "normalized_11", "input_size": [256, 192], "resize": _UNPROJECTION_AFFINE_RESIZE},
        {"bbox_xyxy": [100, 200, 196, 328], "decoded_xy": [0, 0]},
        {"model_xy": [96, 128], "source_xy": [148, 264]},
    ),
]


def _affine_resize(params: dict) -> dict:
    """Turn the flat vector params into a sidecar ``input.resize`` block."""
    policy = {key: params[key] for key in ("expand_ratio", "maintain_aspect_ratio", "pad_value") if key in params}
    return {"method": "affine_person_crop", "interpolation": "linear", "crop_policy": policy}


def _assert_agrees(computed: dict, expect: dict, compare: dict | None = None) -> None:
    """Compare a host result with a vector ``expect``, as vector_form.agrees does.

    ``compare`` is the ``compare`` block of the case. Its ``atol`` replaces the file tolerance for
    its field. The other fields use the file tolerance.
    """
    assert computed.keys() == expect.keys()
    compare = compare or {}
    for key, value in expect.items():
        atol = compare.get(key, {}).get("atol", VECTOR_TOLERANCE)
        np.testing.assert_allclose(computed[key], value, rtol=0, atol=atol, err_msg=key)


def _geometry(bbox: list, params: dict) -> preprocess.AffineCropMeta:
    return preprocess.affine_crop_geometry(bbox, tuple(params["target_size"]), _affine_resize(params))


@pytest.mark.parametrize(("case_id", "params", "inputs", "expect", "compare"), AFFINE_CROP_CASES)
def test_affine_crop_geometry_agrees_with_the_spec_vectors(
    case_id: str, params: dict, inputs: dict, expect: dict, compare: dict
) -> None:
    meta = _geometry(inputs["bbox_xyxy"], params)
    computed = {
        "center": [meta.center_x, meta.center_y],
        "crop_w": meta.crop_w,
        "crop_h": meta.crop_h,
        "matrix": meta.matrix.tolist(),
    }
    _assert_agrees(computed, expect, compare)
    assert (meta.target_h, meta.target_w) == tuple(params["target_size"])


@pytest.mark.parametrize(("case_id", "params", "inputs", "expect", "compare"), AFFINE_CROP_CASES)
def test_affine_inverse_matrix_equals_cv2_invert_affine_transform(
    case_id: str, params: dict, inputs: dict, expect: dict, compare: dict
) -> None:
    # The spec Inverse is the float64 inverse of M. The reference module uses cv2.invertAffineTransform.
    import cv2

    meta = _geometry(inputs["bbox_xyxy"], params)
    np.testing.assert_array_equal(meta.inverse_matrix, cv2.invertAffineTransform(meta.matrix))


@pytest.mark.parametrize(("case_id", "params", "inputs", "expect"), AFFINE_INVERSE_CASES)
def test_unproject_affine_agrees_with_the_spec_inverse_vectors(
    case_id: str, params: dict, inputs: dict, expect: dict
) -> None:
    meta = _geometry(inputs["bbox_xyxy"], params)
    source = preprocess.unproject_affine(inputs["model_xy"], meta)
    _assert_agrees({"source_xy": source.tolist()}, expect)


@pytest.mark.parametrize(("case_id", "params", "inputs", "expect"), UNPROJECTION_AFFINE_CASES)
def test_unprojection_of_affine_keypoints_agrees_with_the_spec_vectors(
    case_id: str, params: dict, inputs: dict, expect: dict
) -> None:
    meta = _geometry(inputs["bbox_xyxy"], params["resize"])
    model = preprocess.to_model_pixels(inputs["decoded_xy"], params["scale"], tuple(params["input_size"]))
    source = preprocess.unproject_affine(inputs["decoded_xy"], meta, scale=params["scale"])
    _assert_agrees({"model_xy": model.tolist(), "source_xy": source.tolist()}, expect)


def test_affine_crop_scalar_pad_fills_each_channel() -> None:
    # vectors/pre.resize.affine_person_crop.yaml, case scalar-pad-fills-each-channel (function border):
    # pixel (0, 0) of the crop maps to (-87.5, -50), outside the source, so it holds the border.
    params = {"target_size": [256, 192], "expand_ratio": 1.25, "maintain_aspect_ratio": True, "pad_value": 114}
    image = np.full((480, 640, 3), 7, np.uint8)
    crop, meta = preprocess.affine_person_crop(image, [0, 0, 200, 400], (256, 192), _affine_resize(params))
    assert crop.shape == (256, 192, 3) and crop.dtype == np.uint8
    _assert_agrees({"border": crop[0, 0].tolist()}, {"border": [114, 114, 114]})
    np.testing.assert_allclose(preprocess.unproject_affine([0, 0], meta), [-87.5, -50], atol=VECTOR_TOLERANCE)
    assert preprocess.border_value(114) == (114.0, 114.0, 114.0)


def test_affine_crop_samples_at_integer_pixel_centres() -> None:
    # Spec decision G79P: a 2x upscale of [0, 10, 20, 30] gives 5.0 at x = 1 with cv2.warpAffine
    # (cv2.resize gives 2.5). The box [0, 0, 4, 4] at expand 1 into 8x8 makes M = 2 * identity.
    row = np.array([0, 10, 20, 30], np.uint8)
    image = np.repeat(np.repeat(row[None, :, None], 4, axis=0), 3, axis=2)
    resize = {"method": "affine_person_crop", "crop_policy": {"expand_ratio": 1.0}, "compute_dtype": "float32"}
    crop, meta = preprocess.affine_person_crop(image, [0, 0, 4, 4], (8, 8), resize)
    np.testing.assert_array_equal(meta.matrix, [[2, 0, 0], [0, 2, 0]])
    assert crop.dtype == np.float32
    assert crop[2, 1, 0] == pytest.approx(5.0)
    assert crop[2, 0, 0] == pytest.approx(0.0)
    # The inverse adds no 0.5 offset: crop pixel 1 is source position 0.5.
    np.testing.assert_allclose(preprocess.unproject_affine([[1, 2]], meta), [[0.5, 1.0]])


def test_affine_crop_round_trip_and_compute_dtype() -> None:
    meta = preprocess.affine_crop_geometry([37.5, 12.25, 211.0, 390.5], (384, 288))
    assert meta.crop_w / meta.crop_h == pytest.approx(288 / 384)
    points = np.array([[0.0, 0.0], [143.5, 191.25], [287.0, 383.0]])
    source = preprocess.unproject_affine(points, meta)
    forward = source @ meta.matrix[:, :2].T + meta.matrix[:, 2]
    np.testing.assert_allclose(forward, points, atol=1e-9)
    full = np.vstack([meta.matrix, [0, 0, 1]])
    np.testing.assert_allclose(meta.inverse_matrix @ full, np.eye(3)[:2], atol=1e-12)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    as_uint8, _ = preprocess.affine_person_crop(image, [20, 10, 90, 110], (64, 48))
    as_float, _ = preprocess.affine_person_crop(
        image, [20, 10, 90, 110], (64, 48), {"method": "affine_person_crop", "compute_dtype": "float32"}
    )
    assert as_uint8.dtype == np.uint8 and as_float.dtype == np.float32
    # float32 keeps the unrounded filter output. uint8 rounds it to the 8-bit step.
    assert np.abs(as_float - as_uint8.astype(np.float32)).max() <= 0.5 + 1e-3
    assert not np.array_equal(as_float, np.round(as_float))


def test_affine_crop_pad_array_follows_the_color_format() -> None:
    image = np.zeros((40, 40, 3), np.uint8)
    resize = {"method": "affine_person_crop", "crop_policy": {"pad_value": [10, 20, 30]}}
    bgr, _ = preprocess.affine_person_crop(image, [0, 0, 20, 40], (64, 48), resize)
    rgb, _ = preprocess.affine_person_crop(image, [0, 0, 20, 40], (64, 48), resize, color_format="rgb")
    assert bgr[0, 0].tolist() == [10, 20, 30]
    assert rgb[0, 0].tolist() == [30, 20, 10]  # the BGR crop holds the RGB pad in reverse


def test_affine_crop_refuses_bad_options() -> None:
    image = np.zeros((10, 10, 3), np.uint8)
    method = {"method": "affine_person_crop"}
    with pytest.raises(ValueError, match="method"):
        preprocess.affine_person_crop(image, [0, 0, 5, 5], (8, 8), {"method": "letterbox"})
    with pytest.raises(ValueError, match="expand_ratio"):
        preprocess.affine_crop_geometry([0, 0, 5, 5], (8, 8), {**method, "crop_policy": {"expand_ratio": -1.25}})
    with pytest.raises(ValueError, match="maintain_aspect_ratio"):
        preprocess.crop_policy({**method, "crop_policy": {"maintain_aspect_ratio": "yes"}})
    with pytest.raises(ValueError, match="crop_policy keys"):
        preprocess.crop_policy({**method, "crop_policy": {"rotation": 0}})
    with pytest.raises(ValueError, match="empty crop"):
        preprocess.affine_crop_geometry([3, 3, 3, 3], (8, 8))
    with pytest.raises(ValueError, match="interpolation"):
        preprocess.affine_person_crop(image, [0, 0, 5, 5], (8, 8), {**method, "interpolation": "lanczos"})
    with pytest.raises(ValueError, match="compute_dtype"):
        preprocess.affine_person_crop(image, [0, 0, 5, 5], (8, 8), {**method, "compute_dtype": "float16"})
    with pytest.raises(ValueError, match="pad_value"):
        preprocess.border_value([1, 2])
    with pytest.raises(ValueError, match="scale"):
        preprocess.to_model_pixels([0, 0], "normalized_02", (8, 8))
    with pytest.raises(ValueError, match="shape"):
        preprocess.to_model_pixels([0, 0, 0], "pixel", (8, 8))


# --------------------------------------------------------------------------- throughput


def test_run_passes_is_adaptive_and_reports_images_per_second() -> None:
    ticks = iter([index * 0.001 for index in range(100)])
    timing = run_passes(
        lambda _index: None,
        batch_count=2,
        batch_rows=4,
        protocol={"warmup_passes": 0, "passes": 2, "min_pass_seconds": 0.0, "max_pass_seconds": 100.0},
        clock=lambda: next(ticks),
    )
    assert timing["images_per_second"] > 0
    assert timing["ms_per_image"] is not None
    assert len(timing["pass_throughputs"]) == 2
    assert timing["iterations"] == 4
    assert timing["batch_ms_p50"] <= timing["batch_ms_p95"] <= timing["batch_ms_p99"]
    assert timing["pass_seconds_min"] <= timing["pass_seconds_max"]
    assert "stages_ms_per_image" not in timing


def test_run_passes_times_stages_and_excludes_untimed_work() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    timer = StageTimer(clock)

    def runner(_index: int) -> None:
        now[0] += 0.5  # letterbox-like work outside the timed region is not in the runner
        with timer.stage("preprocess"):
            now[0] += 0.001
        with timer.stage("inference"):
            now[0] += 0.004
        with timer.stage("postprocess"):
            now[0] += 0.002

    timing = run_passes(
        runner,
        batch_count=1,
        batch_rows=2,
        protocol={"warmup_passes": 1, "passes": 1, "min_pass_seconds": 0.0, "max_pass_seconds": 100.0},
        clock=clock,
        stage_timer=timer,
    )
    # warmup time was reset; one timed iteration of two images
    assert timing["iterations"] == 1
    assert timing["stages_ms_per_image"] == {
        "preprocess": pytest.approx(0.5),
        "inference": pytest.approx(2.0),
        "postprocess": pytest.approx(1.0),
    }


def test_run_passes_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="batch_count"):
        run_passes(lambda _i: None, batch_count=0, batch_rows=1, protocol={})
    with pytest.raises(ValueError, match="durations"):
        run_passes(
            lambda _i: None,
            batch_count=1,
            batch_rows=1,
            protocol={"min_pass_seconds": 2.0, "max_pass_seconds": 1.0},
        )
