"""Read a checkpoint of the user, and run no code of it.

A ``.pth`` file is a pickle, and a pickle can call any function. A config can too: mmengine imports and calls each
dotted name in a ``type`` when it builds a model, and it runs a config file that ``metainfo`` or ``init_cfg`` names. So this
module puts an inert object in the place of each class that the weights do not need, reads the config as data, and accepts
only the parts of ``PARTS`` and the layer types of ``LAYERS``.
"""

from __future__ import annotations

import ast
import pickle
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterator

_TORCH = {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter"}
# `torch.load` handles the storage classes before it asks for a class here.
ALLOWED = {
    ("_codecs", "encode"), ("collections", "OrderedDict"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    *(("torch._utils", name) for name in _TORCH),
}
# The registered types of the three model kinds. mmcv calls `eval` on the type of the `nms` settings, so it is here too.
LAYERS = {
    "TopdownPoseEstimator", "PoseDataPreprocessor", "CSPNeXt", "CSPNeXtPAFPN", "RTMCCHead", "RTMWHead", "SimCCLabel",
    "YOLOX", "DetDataPreprocessor", "CSPDarknet", "YOLOXPAFPN", "YOLOXHead", "BN", "SyncBN", "SiLU", "Swish", "ReLU", "nms",
}
# The class names of the newer config style of mmengine that differ from the registered name.
_REGISTERED = {"SyncBatchNorm": "SyncBN", "BatchNorm2d": "BN"}
_LIBRARIES = ("mmpose.", "mmdet.", "mmcv.", "torch.nn.")
# The settings of a model that its network needs. Each other one is dropped: `metainfo`, for example, can open and run a file.
PARTS = {"type", "_scope_", "backbone", "neck", "head", "bbox_head", "data_preprocessor", "test_cfg"}
# Settings of a part that change only the training. They can name more classes and load more files.
_TRAINING = {"init_cfg", "train_cfg", "batch_augments"}
# The steps that prepare a test picture in the configs of the three model kinds. Another step changes the picture in a way that FreeMoCap does not know.
_LOAD_STEPS = {"LoadImage", "LoadImageFromFile", "LoadAnnotations"}
POSE_STEPS = _LOAD_STEPS | {"GetBBoxCenterScale", "TopdownAffine", "PackPoseInputs"}
DETECTOR_STEPS = _LOAD_STEPS | {"Resize", "Pad", "PackDetInputs"}
STRIDE = 32  # each side of the input of these networks is a multiple of it


class CheckpointError(Exception):
    """The plugin cannot convert the checkpoint. The text is a sentence for the user."""


class ConfigNeededError(CheckpointError):
    """The checkpoint holds no config of its model."""


class Inert:
    """It takes the place of an object that the weights do not need. It keeps nothing and runs nothing."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Inert:
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def __setstate__(self, state: Any) -> None: ...
    def __setitem__(self, key: Any, value: Any) -> None: ...
    def append(self, item: Any) -> None: ...
    def extend(self, items: Any) -> None: ...
    def add(self, item: Any) -> None: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Inert:
        return self


class _Fixed:
    """An allowed function. A pickle can set the attributes of a function, and torch writes a file for some of them."""

    __slots__ = ("_function",)

    def __init__(self, function: Any) -> None:
        self._function = function

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._function(*args, **kwargs)

    def __setstate__(self, state: Any) -> None: ...


class Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        module = module.replace("numpy._core", "numpy.core")  # a file that numpy 2 wrote
        if (module, name) not in ALLOWED:
            return Inert
        found = super().find_class(module, name)
        return _Fixed(found) if isinstance(found, types.FunctionType) else found


SAFE_PICKLE = types.SimpleNamespace(
    Unpickler=Unpickler, load=lambda file, **settings: Unpickler(file, **settings).load(), __name__="safe_pickle")


def read_config(text: str) -> dict[str, Any]:
    """The values of a config that mmengine wrote. A config with code in it is refused."""

    def value(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [value(n) for n in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(value(n) for n in node.elts)
        if isinstance(node, ast.Dict) and None not in node.keys:
            return {value(k): value(v) for k, v in zip(node.keys, node.values, strict=True)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return -node.operand.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and len(node.args) < 2:
            if all(isinstance(a, ast.Dict) for a in node.args) and all(k.arg for k in node.keywords):
                return {**(value(node.args[0]) if node.args else {}), **{k.arg: value(k.value) for k in node.keywords}}
        raise ValueError

    problem = CheckpointError(
        "This config file has code in it, so it cannot be opened safely. mmengine saves a copy with plain values in the "
        "folder of each training run (often `work_dirs`). Choose that copy.")
    result = {}
    try:
        for line in ast.parse(text).body:
            if not (isinstance(line, ast.Assign) and len(line.targets) == 1 and isinstance(line.targets[0], ast.Name)):
                raise problem
            result[line.targets[0].id] = value(line.value)
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError) as error:
        raise problem from error
    if "_base_" in result:
        raise problem
    return result


def _short(name: Any) -> str:
    """The registered name of a layer. The newer config style writes the path of the class. The caller compares the result with a list."""
    name = str(name)
    if name.startswith(_LIBRARIES):
        name = name.rpartition(".")[2]
    return _REGISTERED.get(name, name)


def _safe_model(value: Any) -> Any:
    """The model settings with registered layer types only, and with no training setting."""
    if isinstance(value, (list, tuple)):
        return type(value)(_safe_model(v) for v in value)
    if not isinstance(value, dict):
        return value
    kept = {k: _safe_model(v) for k, v in value.items() if k not in _TRAINING and not str(k).startswith("loss")}
    if kept.get("_scope_", "mmdet") not in ("mmdet", "mmpose"):
        raise CheckpointError(f"The model uses parts of {kept['_scope_']}. The plugin converts RTMPose, RTMW and YOLOX models only.")
    for key in ("type", "act_fn"):
        if key in kept:
            kept[key] = _short(kept[key])
            if kept[key] not in LAYERS:
                raise CheckpointError(f"The model has a part that the plugin does not know: {kept[key]}. It converts RTMPose, RTMW and YOLOX models.")
    return kept


@dataclass(frozen=True)
class Checkpoint:
    """What a checkpoint says about its model. Each value comes from the file of the user."""

    library: ClassVar[str]
    role: ClassVar[str]
    noun: ClassVar[str]
    parts: ClassVar[str]

    model: dict[str, Any]
    weights: dict[str, Any]
    names: tuple[str, ...]
    """The names of the points or of the classes. Empty when the file does not name each of them."""
    count: int
    """The number of points or classes of the network."""
    height: int
    width: int
    color: str
    """`rgb` or `bgr`: the channel order of the input, of `mean` and of `std`."""
    mean: tuple[float, ...] | None
    std: tuple[float, ...] | None


@dataclass(frozen=True)
class PoseCheckpoint(Checkpoint):
    library, role, noun, parts = "mmpose", "keypoint_detector", "point model", "points"
    pad: ClassVar[int] = 0
    links: tuple[tuple[int, int], ...]
    expand_ratio: float
    """How much larger the crop is than the box."""


@dataclass(frozen=True)
class DetectorCheckpoint(Checkpoint):
    library, role, noun, parts = "mmdet", "object_detector", "detector", "things to detect"
    pad: int
    """The value of the border."""
    nms: tuple[float, float]
    """The IoU threshold and the score threshold."""


def _steps(config: dict[str, Any], *places: str) -> Iterator[list[dict[str, Any]]]:
    """Each picture pipeline of the config, in the order of ``places``, with the short name of each step."""
    for place in places:
        found = config.get(place)
        while isinstance(found, dict):
            yield from _steps(found, "pipeline")
            found = found.get("dataset")
        if isinstance(found, list):
            yield [{**s, "type": _short(s.get("type", "")).rpartition(".")[2]} for s in found if isinstance(s, dict)]


def _test_steps(config: dict[str, Any], needed: str, known: set[str]) -> list[dict[str, Any]] | None:
    """The first test pipeline with the step ``needed``. Each step must be in ``known``."""
    places = ("test_dataloader", "val_dataloader", "test_pipeline", "val_pipeline")
    found = next((p for p in _steps(config, *places) if _step(p, needed)), None)
    if other := next((s["type"] for s in found or () if s["type"] not in known), None):
        raise CheckpointError(f"The config prepares each picture with the step {other}, which FreeMoCap cannot do.")
    return found


def _input_size(width: Any, height: Any) -> dict[str, int]:
    if any(int(side) != side or side <= 0 or side % STRIDE for side in (width, height)):
        raise CheckpointError(f"The picture size of the model is {width} x {height}. The plugin converts a model only when each side is a multiple of {STRIDE}.")
    return {"width": int(width), "height": int(height)}


def _step(pipeline: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((s for s in pipeline if s["type"] == name), None)


def _pixels(model: dict[str, Any]) -> dict[str, Any]:
    settings = model.get("data_preprocessor") or {}
    swap = settings.get("bgr_to_rgb") or settings.get("rgb_to_bgr")  # each of the two swaps the channels of the BGR picture
    numbers = [tuple(map(float, settings[k])) if settings.get(k) is not None else None for k in ("mean", "std")]
    return {"color": "rgb" if swap else "bgr", "mean": numbers[0], "std": numbers[1]}


def _links(meta: dict[str, Any], count: int) -> tuple[tuple[int, int], ...]:
    pairs = [tuple(int(i) for i in link) for link in meta.get("skeleton_links") or []]
    return tuple(p for p in pairs if len(p) == 2 and all(0 <= i < count for i in p))


def _pose(config: dict[str, Any], model: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    head = model["head"]
    codec = head.get("decoder") or config.get("codec") or {}
    if _short(codec.get("type")) != "SimCCLabel" or codec.get("use_dark"):
        raise CheckpointError("The model does not give its points in the SimCC form. The plugin converts RTMPose and RTMW models.")
    needed = "GetBBoxCenterScale"
    # The steps of a training pipeline also change the picture at random, so only the crop is read from it.
    crop = _test_steps(config, needed, POSE_STEPS) or next((p for p in _steps(config, "train_dataloader", "train_pipeline") if _step(p, needed)), None)
    if not crop:
        raise CheckpointError("The config does not say how the training cropped the pictures (GetBBoxCenterScale).")
    if (_step(crop, "TopdownAffine") or {}).get("use_udp"):
        raise CheckpointError("The model was trained with UDP crops (use_udp), which FreeMoCap cannot make.")
    count = int(head["out_channels"])
    by_index = meta.get("keypoint_id2name") or {}
    names = tuple(str(by_index[i]) for i in range(len(by_index))) if set(by_index) == set(range(len(by_index))) else ()
    return {"count": count, "names": names, "links": _links(meta, count), **_input_size(*codec["input_size"]),
            "expand_ratio": float(_step(crop, needed).get("padding", 1.25))}


def _detector(config: dict[str, Any], model: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    steps = _test_steps(config, "Resize", DETECTOR_STEPS)
    if not steps:
        raise CheckpointError("The config has no test pipeline, so the plugin cannot tell the picture size of the detector.")
    resize, pad = _step(steps, "Resize"), _step(steps, "Pad") or {}
    scale = resize.get("scale")
    scale = (scale, scale) if isinstance(scale, int) else tuple(scale or ())
    square = len(scale) == 2 and scale[0] == scale[1]
    if not square or not resize.get("keep_ratio") or not (pad.get("pad_to_square") or tuple(pad.get("size") or ()) == scale):
        raise CheckpointError("The detector does not use a square picture with a border, as YOLOX does. The plugin cannot convert it.")
    border = pad.get("pad_val", 0)
    border = border.get("img", 0) if isinstance(border, dict) else border
    border = set(border) if isinstance(border, (list, tuple)) else {border}
    if len(border) != 1 or not float(value := border.pop()).is_integer():
        raise CheckpointError("The border color of the detector is not one whole number. The plugin cannot convert it.")
    settings = model.get("test_cfg") or {}
    nms = settings.get("nms") or {}
    if nms.get("type") != "nms" or "iou_threshold" not in nms:
        raise CheckpointError("The detector does not use the standard selection of boxes (nms). The plugin cannot convert it.")
    names = meta.get("classes") or meta.get("CLASSES") or ()
    names = (names,) if isinstance(names, str) else tuple(map(str, names))
    return {"count": int(model["bbox_head"]["num_classes"]), "names": names, **_input_size(*scale),
            "pad": int(value), "nms": (float(nms["iou_threshold"]), float(settings.get("score_thr", 0.01)))}


def read_checkpoint(path: Path, config_text: str | None = None) -> Checkpoint:
    """Read the checkpoint. ``config_text`` replaces the config in the file. Raise ``CheckpointError`` with a sentence for the user."""
    import torch

    script = False
    try:
        with open(path, "rb") as file:
            if torch.serialization._is_zipfile(file):
                # `torch.load` gives a TorchScript file to another reader, so this asks the zip reader of torch. The one of Python can see another list.
                script = "constants.pkl" in torch._C.PyTorchFileReader(file).get_all_records()
        data = None if script else torch.load(path, map_location="cpu", pickle_module=SAFE_PICKLE)
    except Exception as error:  # each damaged file gives another error
        raise CheckpointError(f"{Path(path).name} is not a checkpoint that PyTorch can read.") from error
    if script:
        raise CheckpointError("The file is a TorchScript program, not a checkpoint. Choose the .pth file that the training saved.")
    meta = data.get("meta") if isinstance(data, dict) else None
    weights = data.get("state_dict") if isinstance(data, dict) else None
    if not isinstance(meta, dict) or not isinstance(weights, dict) or not weights:
        raise CheckpointError("The file is not a checkpoint of MMPose 1 or MMDetection 3. Choose the .pth file that the training saved.")
    if not all(isinstance(v, torch.Tensor) for v in weights.values()):
        raise CheckpointError("The weights in the checkpoint are not plain numbers.")
    text = config_text if config_text is not None else meta.get("cfg")
    config = read_config(text) if isinstance(text, str) and text.strip() else {}
    if "backbone" not in (config.get("model") or {}):
        raise ConfigNeededError("The checkpoint does not hold the settings of its model.")
    names = meta.get("dataset_meta")
    names = names if isinstance(names, dict) else {}
    model = _safe_model({k: v for k, v in config["model"].items() if k in PARTS})
    try:
        kind, facts_of = {
            ("TopdownPoseEstimator", "RTMCCHead"): (PoseCheckpoint, _pose), ("TopdownPoseEstimator", "RTMWHead"): (PoseCheckpoint, _pose),
            ("YOLOX", "YOLOXHead"): (DetectorCheckpoint, _detector),
        }.get((model.get("type"), (model.get("head") or model.get("bbox_head") or {}).get("type")), (None, None))
        if kind is None:
            raise CheckpointError("The plugin converts RTMPose, RTMW and YOLOX models. This is another kind of model.")
        facts = facts_of(config, model, names)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise CheckpointError("The settings in the checkpoint are not complete, so the plugin cannot convert it.") from error
    if len(facts["names"]) != facts["count"]:
        facts["names"] = ()  # for example the 80 COCO names that mmdet writes for a dataset with no names
    return kind(model=model, weights=dict(weights), **facts, **_pixels(model))
