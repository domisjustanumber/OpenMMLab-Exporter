"""Export a size from its checkpoint file only, in a plain Python 3.11 environment with no container, and compare with the lineage.

    <environment>/python decisions/scripts/no_container_export.py <family> <size> [<batch> ...]

The environment has the packages of ``decisions/evidence/V5NJ-packages.txt``. The script reads the checkpoint
with an allow-list of names (``Unpickler``) and the config text of the checkpoint as data (``read_config``).
mmengine imports and calls each dotted name in a ``type`` of a config, for example ``subprocess.getoutput``.
So ``safe_model`` refuses each type that is not in ``MODEL_TYPES``, and the script builds only the model of
the config, not its dataset. A distilled checkpoint stores the config of the distiller, which has no
``backbone``. For such a checkpoint the script opens the config file in the installed mmpose package. The
network, the wrapper and the export call are those of the package. It prints one JSON line for each batch, and
exits with 1 when a SHA-256 is not that of ``lineage.json``.
"""

import ast
import hashlib
import importlib
import json
import pickle
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ALLOWED = {
    ("_codecs", "encode"), ("collections", "OrderedDict"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("torch", "FloatStorage"), ("torch", "LongStorage"),
    ("torch._utils", "_rebuild_tensor_v2"),
}

# The registered names that the models of the four families use. mmcv calls ``eval`` on the type of the ``nms`` settings.
MODEL_TYPES = {
    "TopdownPoseEstimator", "PoseDataPreprocessor", "CSPNeXt", "CSPNeXtPAFPN", "RTMCCHead", "RTMWHead", "KLDiscretLoss",
    "SimCCLabel", "YOLOX", "DetDataPreprocessor", "BatchSyncRandomResize", "CSPDarknet", "YOLOXPAFPN", "YOLOXHead",
    "CrossEntropyLoss", "IoULoss", "L1Loss", "SimOTAAssigner", "BN", "SyncBN", "SiLU", "Swish", "ReLU", "nms",
}
# The class of a config in the newer style of mmengine, and its registered name.
CLASS_NAMES = {"torch.nn.SiLU": "SiLU", "torch.nn.SyncBatchNorm": "SyncBN", "mmpose.codecs.SimCCLabel": "SimCCLabel"}


class Unpickler(pickle.Unpickler):
    """An unpickler that refuses each name that is not in ``ALLOWED``."""

    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"the checkpoint wants {module}.{name}")
        return super().find_class(module, name)


SAFE_PICKLE = types.SimpleNamespace(Unpickler=Unpickler, load=lambda file, **settings: Unpickler(file, **settings).load(), __name__="safe_pickle")


def read_config(text: str) -> dict:
    """The values of a config that mmengine wrote. It refuses each expression that is not plain data."""

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            found = [value(n) for n in node.elts]
            return found if isinstance(node, ast.List) else tuple(found)
        if isinstance(node, ast.Dict) and None not in node.keys:
            return {value(k): value(v) for k, v in zip(node.keys, node.values, strict=True)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and len(node.args) < 2:
            if all(isinstance(a, ast.Dict) for a in node.args) and all(k.arg for k in node.keywords):
                return {**(value(node.args[0]) if node.args else {}), **{k.arg: value(k.value) for k in node.keywords}}
        raise ValueError(f"line {node.lineno} of the config is not plain data: {ast.unparse(node)[:80]}")

    result = {}
    for line in ast.parse(text).body:
        if not (isinstance(line, ast.Assign) and len(line.targets) == 1 and isinstance(line.targets[0], ast.Name)):
            raise ValueError(f"line {line.lineno} of the config is not a value: {ast.unparse(line)[:80]}")
        result[line.targets[0].id] = value(line.value)
    return result


def safe_model(value):
    """The model settings with registered type names only, and with no ``init_cfg``, which can load a second checkpoint."""
    if isinstance(value, (list, tuple)):
        return type(value)(safe_model(v) for v in value)
    if not isinstance(value, dict):
        return value
    result = {k: safe_model(v) for k, v in value.items() if k != "init_cfg"}
    if result.get("_scope_", "mmdet") not in ("mmdet", "mmpose"):
        raise ValueError(f"the config wants the registry of {result['_scope_']}")
    for key in {"type", "act_fn"} & set(result):
        name = CLASS_NAMES.get(result[key], str(result[key]).removeprefix("mmpose.models."))
        if name not in MODEL_TYPES:
            raise ValueError(f"the config wants {result[key]}")
        result[key] = name
    return result


def main(family: str, size: str, *batches: str) -> bool:
    import mmpose
    import torch
    from mmengine.config import Config
    from mmengine.model import revert_sync_batchnorm
    from mmengine.registry import init_default_scope

    from openmmlab_exporter.export import raw
    from openmmlab_exporter.families import adapter, package_name

    values = adapter(family)
    checkpoint = torch.load(ROOT / "weights" / values.SIZES[size]["checkpoint"], map_location="cpu", pickle_module=SAFE_PICKLE)
    config, source = Config(read_config(checkpoint["meta"]["cfg"])), "checkpoint"
    if "backbone" not in config.model:
        config, source = Config.fromfile(Path(mmpose.__file__).parent / ".mim" / values.SIZES[size]["config"]), "mmpose package"
    config.model = safe_model(config.model.to_dict())
    # ``build`` of the package gets this model and the weights of the checkpoint, in place of the paths in the container.
    importlib.import_module(package_name(family) + ".model")
    detector = values.LIBRARY["name"] == "mmdet"
    library = importlib.import_module("mmdet" if detector else "mmpose")
    apis = importlib.import_module(library.__name__ + ".apis")
    models = importlib.import_module(library.__name__ + ".registry").MODELS

    def init(path, weights, device):
        init_default_scope(library.__name__)
        model = revert_sync_batchnorm(models.build(config.model))
        model.cfg = config
        return model

    setattr(apis, "init_detector" if detector else "init_model", init)
    module = sys.modules[package_name(family) + ".model" if detector else "openmmlab_exporter.families.topdown_simcc"]
    module.load_checkpoint = lambda model, path, map_location, strict: model.load_state_dict(checkpoint["state_dict"], strict=strict)

    records = json.loads((ROOT / "exports" / values.FOLDER / "lineage.json").read_text(encoding="utf-8"))["files"]
    expected = {r["file"]: r["sha256"] for r in records}
    equal = True
    with tempfile.TemporaryDirectory() as folder:
        for batch in batches or ("3",):
            start = time.perf_counter()
            path = Path(folder) / f"{family}-{size}_b{batch}_fp32.onnx"
            raw.export(family, size, int(batch), str(path))
            same = file_sha256(path) == expected[path.name]
            equal &= same
            print(json.dumps({"file": path.name, "equal": same, "config": source, "seconds": round(time.perf_counter() - start, 1)}), flush=True)
    return equal


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.exit(not main(*sys.argv[1:]))
