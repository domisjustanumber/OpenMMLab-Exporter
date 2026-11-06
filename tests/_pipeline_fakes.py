"""Fakes for the hermetic pipeline tests: adapters, image service, probes, sessions and a dataset.

No fake runs Docker, a real export, a GPU or the real COCO dataset. The dataset is a few generated
images with a matching annotation file. skellybench scores the ONNX passes for real with
faster-coco-eval on that tiny dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from onnx_runtime.preprocess import DEFAULT_RESIZE

GPU_UUID = "GPU-23465ec5-1fad-462f-0ca0-f27b67213a4b"
OTHER_UUID = "GPU-ffffffff-1fad-462f-0ca0-f27b67213a4b"
SIDE = 64
ANCHORS = 6
IMAGE_COUNT = 6


@dataclass(frozen=True)
class FakeIdentity:
    family: str
    size_key: str
    model_id: str
    display_name: str
    weights: str
    size_rank: int
    input_height: int = SIDE
    input_width: int = SIDE


def write_graph(path: Path, batch: int, *, doc: str = "") -> Path:
    """Write a tiny contract-valid graph: input [B,3,64,64] -> boxes [B,A,4], scores [B,A]."""
    nodes = [
        helper.make_node("Constant", [], ["boxes"],
                         value=numpy_helper.from_array(np.zeros((batch, ANCHORS, 4), dtype=np.float32))),
        helper.make_node("Constant", [], ["scores"],
                         value=numpy_helper.from_array(np.zeros((batch, ANCHORS), dtype=np.float32))),
    ]
    graph = helper.make_graph(
        nodes, "fake",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, SIDE, SIDE])],
        [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [batch, ANCHORS, 4]),
         helper.make_tensor_value_info("scores", TensorProto.FLOAT, [batch, ANCHORS])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.doc_string = doc
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


@dataclass
class Settings:
    """Knobs and a shared event log of one fake world."""

    events: list[Any] = field(default_factory=list)
    source_ap: float = 1.0
    reference_ap: float | None = None
    fp16_shift: float = 0.0
    export_version: str = "v1"
    container_uuid: str = GPU_UUID
    exports: list[str] = field(default_factory=list)
    source_calls: list[tuple[str, int, tuple[int, ...]]] = field(default_factory=list)
    fail_export: bool = False


class FakeAdapter:
    """A detector family adapter with the full interface and plain-data results."""

    precisions = ("fp32", "fp16")

    def __init__(self, settings: Settings, *, family: str = "fake-det", accuracy: bool = True,
                 performance: bool = True, sidecar: bool | None = None, sidecar_writer: bool | None = True,
                 image_weights=None, sizes: tuple[str, ...] | None = None) -> None:
        self.settings = settings
        self.family = family
        self.capabilities = {"accuracy": accuracy, "performance": performance}
        if sidecar is not None:
            self.capabilities["sidecar"] = sidecar
        if sidecar_writer is not None:
            self.capabilities["sidecar_writer"] = sidecar_writer
        self._image_weights = image_weights
        if sizes is None:
            self._identities = (
                FakeIdentity(family, "nano", f"{family}-nano", "Fake Nano", f"{family}-nano-0123abcd.pth", 0),
                FakeIdentity(family, "medium", f"{family}-medium", "Fake Medium", f"{family}-medium-4567abcd.pth", 1),
            )
        else:
            # *sizes* in size-rank order, for the size-selection tests (for example m, m-256, m-384).
            self._identities = tuple(
                FakeIdentity(family, size, f"{family}-{size}", f"Fake {size}", f"{family}-{size}-{rank:04d}abcd.pth",
                             rank)
                for rank, size in enumerate(sizes)
            )

    # identity and layout
    def identities(self):
        return self._identities

    def size_rank(self, identity):
        return identity.size_rank

    def family_dir(self, exports_root):
        return Path(exports_root) / "detectors" / self.family

    def artifact_stem(self, identity, batch, precision):
        return f"{identity.model_id}_b{batch}_{precision}"

    # source and export
    def _sha(self, identity) -> str:
        return self._image_weights()[identity.weights]

    def checkpoint(self, identity, image_weights):
        sha = image_weights.get(identity.weights)
        if sha is None:
            raise RuntimeError(f"no {identity.weights}")
        return {"url": f"https://example.invalid/{identity.weights}", "filename": identity.weights,
                "sha256": sha, "md5": None,
                "config_sidecar": {"url": "https://example.invalid/config.py", "sha256": "c" * 64}}

    def export_key(self, identity, batch):
        return {"model_id": identity.model_id, "checkpoint_sha256": self._sha(identity), "batch": batch,
                "version": self.settings.export_version}

    def export_raw(self, identity, batch, build_root):
        if self.settings.fail_export:
            raise RuntimeError("the export worker failed")
        stem = self.artifact_stem(identity, batch, "fp32")
        self.settings.exports.append(stem)
        self.settings.events.append(("export", stem))
        path = write_graph(Path(build_root) / "raw" / f"{stem}.onnx", batch, doc=f"raw-{len(self.settings.exports)}")
        from report_core import sha256_file

        middle = "d" * 64
        return {"path": path, "steps": [
            {"step": "fake_export", "tool": "fake", "version": "1", "settings": {"batch": batch},
             "input_sha256": self._sha(identity), "output_sha256": middle},
            {"step": "specialize_batch", "tool": "fake", "version": "1", "settings": {"batch_size": batch},
             "input_sha256": middle, "output_sha256": sha256_file(path)},
        ]}

    def output_names(self, identity):
        return ["boxes", "scores"]

    def validate_artifact(self, model, identity, batch):
        problems = []
        dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        if dims != [batch, 3, identity.input_height, identity.input_width]:
            problems.append(f"input shape {dims}")
        if [o.name for o in model.graph.output] != ["boxes", "scores"]:
            problems.append("outputs")
        return problems

    # accuracy
    def source_key(self, identity, batch, dataset):
        if not self.capabilities["accuracy"]:
            raise NotImplementedError("export only")
        return {"model_id": identity.model_id, "checkpoint_sha256": self._sha(identity), "batch": batch,
                "dataset": dict(dataset), "tool": "fake-tool 1"}

    def run_source_validation(self, identity, batch, image_ids, dataset_root, build_root):
        if not self.capabilities["accuracy"]:
            raise NotImplementedError("export only")
        self.settings.source_calls.append((identity.model_id, batch, tuple(image_ids)))
        self.settings.events.append(("source", identity.model_id, batch))
        ap = self.settings.source_ap
        names = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
        return {
            "metrics": {name: (ap if index in (0, 1, 2, 3) else 1.0 if index in (6, 7, 8, 9) else -1.0)
                        for index, name in enumerate(names)},
            "scorer": {"tool": "pycocotools", "version": "2.0.10"},
            "decode": {"nms_pre": 1000, "score_thr": 0.05},
            "detections": [{"image_id": int(i), "category_id": 1, "bbox_xywh": (10.0, 10.0, 20.0, 20.0), "score": 0.9}
                           for i in image_ids],
            "timing": {"wall_seconds": 2.0, "image_count": float(len(image_ids))},
            "environment": {
                "python": {"implementation": "CPython", "version": "3.8.20", "platform": "Linux"},
                "packages": {"mmdet": "3.3.0", "torch": "2.0.0"},
                "package_sources": {"mmdet": {"vcs": "git", "url": "https://github.com/open-mmlab/mmdetection.git",
                                              "commit": "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a"}},
                "container": {"image": "domscott/openmmlab-exporter", "tag": "df-abc", "digest": None,
                              "dockerfile_sha256": "a" * 64, "published": False},
                "collected_by": "exporter:docker",
            },
            "gpu_uuid": self.settings.container_uuid,
        }

    def evaluation(self, identity):
        return {"annotation": "instances_val2017.json", "category_ids": [1], "iou_type": "bbox", "max_dets": 100}

    def dataset(self, identity):
        if not self.capabilities["accuracy"] and not self.capabilities["performance"]:
            raise NotImplementedError("export only")
        return {"name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
                "categories": [{"id": 1, "name": "person"}]}

    def onnx_input(self, identity):
        return {"height": SIDE, "width": SIDE, "resize": dict(DEFAULT_RESIZE), "normalization": "imagenet_bgr",
                "color_format": "bgr"}

    def onnx_decode(self, identity):
        return {"key": "nms_boxes_scores", "params": {"selection": "nms", "boxes_output": "boxes",
                                                      "scores_output": "scores", "confidence_threshold_default": 0.7,
                                                      "nms": {"iou_threshold": 0.6, "score_threshold": 0.05}}}

    def category_map(self):
        return {0: 1}

    def thresholds(self, precision):
        value = {"fp32": 0.005, "fp16": 0.01}[precision]
        return {"warn_ap": value, "fail_ap": value}

    def reference_ap(self, identity):
        return self.settings.reference_ap

    # reports
    def subject_block(self, identity, batch, precision):
        if precision is None:
            subject_id = f"{identity.model_id}_source"
            return {"subject_id": subject_id, "model_report_id": subject_id, "model_id": identity.model_id,
                    "format": "pytorch_checkpoint", "precision": "fp32", "batch_size": batch,
                    "batch_agnostic": True, "input": {"width": SIDE, "height": SIDE}}
        subject_id = self.artifact_stem(identity, batch, precision)
        return {"subject_id": subject_id, "model_report_id": subject_id, "model_id": identity.model_id,
                "format": "onnx", "precision": precision, "batch_size": batch, "batch_agnostic": False,
                "input": {"width": SIDE, "height": SIDE}}

    def model_block(self, identity, batch, precision):
        source = precision is None
        return {"model_id": identity.model_id, "display_name": identity.display_name, "task": "object-detection",
                "format": "pytorch_checkpoint" if source else "onnx", "precision": precision or "fp32",
                "batch_size": None if source else batch,
                "variant": {"family": self.family, "size": identity.size_key, "size_rank": identity.size_rank,
                            "precision": precision or "fp32", "batch_size": None if source else batch},
                "input": {"width": SIDE, "height": SIDE}, "outputs": [], "decode": {"selection": "nms"}}

    def notes(self, identity, precision):
        return {"accuracy_notes": "The fake decode differs. Measured AP difference: 0.0001.",
                "performance_notes": None}

    # sidecar
    def sidecar_filename(self):
        return f"{self.family}.yaml"

    def sidecar(self, artifacts):
        """Return a spec 2.0.0 document without schema_version, source and batching."""
        sizes = {}
        for identity in sorted({entry["identity"] for entry in artifacts}, key=lambda item: item.size_rank):
            entries = [entry for entry in artifacts if entry["identity"] == identity]
            sizes[identity.size_key] = {
                "input": {"shape": [-1, 3, identity.input_height, identity.input_width],
                          "resize": {"target_size": [identity.input_height, identity.input_width]}},
                "onnx": {
                    "precision_artifacts": {
                        entry["precision"]: {"filename": Path(entry["path"]).name, "sha256": entry["sha256"]}
                        for entry in sorted(entries, key=lambda item: self.precisions.index(item["precision"]))
                    },
                    "output_shapes": entries[0]["output_shapes"],
                },
            }
        dtype = {"fp32": "float32", "fp16": "float32"}
        return {
            "model_id": self.family,
            "display_name": "Fake Detector",
            "role": ["object_detector"],
            "license": fake_license(),
            "input": {"name": "input", "dtype": dict(dtype), "color_format": "bgr", "normalization": "imagenet",
                      "resize": {"method": "letterbox", "pad_position": "top_left", "rounding": "half_up",
                                 "pad_value": 114, "interpolation": "linear"}},
            "outputs": [
                {"name": "boxes", "dtype": dict(dtype), "shape": [-1, -1, 4], "semantic": "boxes"},
                {"name": "scores", "dtype": dict(dtype), "shape": [-1, -1], "semantic": "scores"},
            ],
            "decode": {"selection": "nms", "boxes_output": "boxes", "scores_output": "scores"},
            "sizes": sizes,
        }


def fake_license() -> dict[str, Any]:
    """Return a valid ``license`` block (skellytracker ADR-SE3Y) with a LicenseRef id and an unknown id."""
    return {
        "model": {"id": "Apache-2.0", "url": "https://example.invalid/LICENSE"},
        "training_data": [
            {"name": "Fake Images", "url": "https://example.invalid/images", "use": "training",
             "license": {"id": "CC-BY-4.0 AND LicenseRef-Fake-Images", "url": "https://example.invalid/terms"}},
            {"name": "Fake Pretraining", "use": "pretraining",
             "license": {"id": "unknown", "unknown_reason": "Checked 2026-11-06: the fake page has no license."}},
        ],
    }


def sidecar_filenames(document) -> list[str]:
    """Return the sorted artifact file names of a 2.0.0 sidecar document."""
    return sorted(artifact["filename"] for size in document["sizes"].values()
                  for artifact in size["onnx"]["precision_artifacts"].values())


def write_conversion_verdict(handover_root: Path, model_id: str, verdict: str = "converts",
                             reason: str | None = None) -> Path:
    """Write the output of a fake hand-over batch check, as ``tools/intake_bundle.py batch`` writes it."""
    folder = Path(handover_root) / f"model-{model_id}@openmmlab-exporter" / "payload" / "batch"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps({"batch_conversion": verdict, "batch_conversion_reason": reason}),
                                        encoding="utf-8")
    if verdict == "converts":
        (folder / "conversion.yaml").write_text(
            json.dumps({"batching": {"batch_conversion": {"profile_id": "static-batch-v1"}}}), encoding="utf-8")
    return folder


class FakeImage:
    """An image service: a weights label, and an image workflow that only records the call."""

    def __init__(self, settings: Settings, index: dict[str, str], *, label: dict[str, str] | None | str = "same") -> None:
        self.settings = settings
        self.index = dict(index)
        self.label = dict(index) if label == "same" else label
        self.calls: list[Any] = []
        self.required: list[list[str]] = []

    def ref(self) -> str:
        return "domscott/openmmlab-exporter:df-abc"

    def lookup_weights(self):
        self.calls.append("lookup")
        return dict(self.label) if self.label is not None else None

    def ensure(self, *, build, rebuild, required=()):
        self.required.append(list(required))
        self.calls.append(("ensure", build, rebuild))
        self.settings.events.append("ensure")
        return dict(self.index)

    def plan(self, *, build, rebuild, required=()):
        self.calls.append(("plan", build, rebuild))
        return "image plan: build needed"


def weights_index(*adapters: FakeAdapter) -> dict[str, str]:
    index = {}
    for number, adapter in enumerate(adapters):
        for offset, identity in enumerate(adapter.identities()):
            index[identity.weights] = f"{number}{offset}" * 32
    return index


def local_probe(hostname: str = "Gerald") -> dict[str, Any]:
    return {
        "hostname": hostname,
        "os": {"name": "Windows", "version": "10", "distribution": "Windows-11", "arch": "AMD64"},
        "cpu": {"name": "Intel(R) Core(TM) i7-14700K", "physical_cores": 20, "logical_cores": 28},
        "memory_total_mb": 65244,
        "gpus": [{"uuid": GPU_UUID, "vendor": "nvidia", "pci_bus_id": "00000000:01:00.0",
                  "name": "NVIDIA GeForce RTX 3070", "driver": "610.88", "vram_mb": 8192}],
        "virtualization": {"is_wsl": False, "is_vm": False, "hypervisor": None},
        "python": {"implementation": "CPython", "version": "3.14.2", "build": "main"},
        "packages": {"onnxruntime-gpu": "1.31.0"},
        "package_sources": {},
        "git": {"commit": "b34e351", "dirty": False, "diff_sha256": None},
        "lock_file_sha256": "c" * 64,
        "command": "uv run python export_all.py",
        "cuda_device_order": None,
        "cuda_devices": [{"cuda_index": 0, "uuid": GPU_UUID, "name": "NVIDIA GeForce RTX 3070",
                          "pci_bus_id": "0000:01:00.0"}],
    }


def make_capture(*, probe: dict[str, Any] | None = None, container: dict[str, Any] | None = None):
    """A capture function: each call is one minute later, so runs get distinct run IDs."""
    from pipeline.run_context import capture_run_context

    minutes = [0]

    def capture(exports_root):
        minutes[0] += 1
        return capture_run_context(
            exports_root,
            collect_local=lambda **_kwargs: dict(probe or local_probe()),
            collect_docker=lambda: container,
            now=datetime(2026, 10, 21, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=minutes[0]),
        )

    capture.minutes = minutes  # type: ignore[attr-defined]
    return capture


def make_dataset(root: Path, count: int = IMAGE_COUNT) -> Path:
    """Write ``<root>/coco/images/val2017`` and the instances JSON. Each image has one person."""
    images = root / "coco" / "images" / "val2017"
    images.mkdir(parents=True)
    names = []
    for index in range(1, count + 1):
        name = f"{index:012d}.jpg"
        Image.new("RGB", (SIDE, SIDE), color=(index * 30, 64, 32)).save(images / name)
        names.append(name)
    annotations = root / "coco" / "annotations"
    annotations.mkdir(parents=True)
    (annotations / "instances_val2017.json").write_text(json.dumps({
        "images": [{"id": 100 + index, "file_name": name, "width": SIDE, "height": SIDE}
                   for index, name in enumerate(names, 1)],
        "annotations": [{"id": index, "image_id": 100 + index, "category_id": 1, "bbox": [10, 10, 20, 20],
                         "area": 400, "iscrowd": 0} for index in range(1, count + 1)],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}],
    }), encoding="utf-8")
    return root


class FakeSession:
    """An ONNX Runtime session whose boxes carry a shift that the fake decoder applies."""

    def __init__(self, batch: int, shift: float) -> None:
        self.batch = batch
        self.shift = shift

    def get_outputs(self):
        return [SimpleNamespace(name="boxes", shape=[self.batch, ANCHORS, 4]),
                SimpleNamespace(name="scores", shape=[self.batch, ANCHORS])]

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[self.batch, 3, SIDE, SIDE])]

    def run(self, _names, feeds):
        batch = next(iter(feeds.values())).shape[0]
        return [np.full((batch, ANCHORS, 4), self.shift, np.float32), np.zeros((batch, ANCHORS), np.float32)]

    def io_binding(self):
        return FakeBinding(self)

    def run_with_iobinding(self, binding):
        binding.outputs = self.run(None, binding.inputs)


class FakeBinding:
    """An IO binding: an ``OrtValue`` input, outputs copied to the host on request."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.inputs: dict[str, Any] = {}
        self.values: list[tuple[str, Any]] = []
        self.bound: list[tuple[str, str]] = []
        self.outputs: list[Any] = []

    def bind_ortvalue_input(self, name, value):
        self.values.append((name, value))
        self.inputs[name] = value.numpy()

    def bind_output(self, name, device):
        self.bound.append((name, device))

    def copy_outputs_to_cpu(self):
        return list(self.outputs)


def fake_bundle(session: Any, provider: str = "cuda") -> SimpleNamespace:
    from onnx_runtime.providers import provider_spec

    ep_name = provider_spec(provider).ep_name
    return SimpleNamespace(session=session, input_name="input", ep_name=ep_name,
                           providers=[ep_name, "CPUExecutionProvider"], provider_options={},
                           create_ms=1.0, first_inference_ms=0.5, binding_device="cpu", library_path=None,
                           registration_name=None)


def fake_decoder(_onnx_decode, **_kwargs):
    """Decode one box per image at (10 + shift, 10, 30, 30), score 0.9, class 0."""

    def decode(outputs, metas):
        shift = float(outputs["boxes"].reshape(-1)[0]) if outputs["boxes"].size else 0.0
        return [(np.array([[10.0 + shift, 10.0, 30.0 + shift, 30.0]], np.float32), np.array([0.9], np.float32),
                 np.array([0], np.int64)) for _ in metas]

    return decode
