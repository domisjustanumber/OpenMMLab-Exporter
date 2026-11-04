"""Container worker: the config, key and network checks of the YOLOX phase 0 probe.

This file uses ASD-STE100 Simplified Technical English.

The host driver ``interim_yolox_export.py`` (subcommand ``keycheck``) starts this worker in the exporter
image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8, mmdet 3.3.0, mmdeploy 1.3.1). Keep this
file compatible with Python 3.8. Do not import a host package. The host mounts the repository read-only at
``/repo``, the weights read-only at ``/weights`` and the output folder at ``/out``. The container has no
network and no GPU.

The worker does these checks (``plans/yolox-PLAN.md`` section 3.3):

1. Clone files: the SHA-256 of each file in the mmpose clone folder
   ``projects/rtmpose/yolox/humanart/``. The host compares them with the v1.3.2 copies.
2. Config load: ``Config.fromfile`` of each case. The ``mmdet::`` scope and the sibling ``_base_`` paths
   must resolve.
3. ``init_cfg``: a text search of the resolved ``model`` value for ``init_cfg``, ``Pretrained`` and
   ``checkpoint``.
4. Strict key check: the model is built as mmdeploy 1.3.1 ``build_pytorch_model`` does, without a
   checkpoint and without ``init_weights()``. Then ``load_state_dict(strict=True)``. Then the export path
   (``task.build_pytorch_model`` with the checkpoint, the mmengine loader, not strict) and a tensor
   compare with the checkpoint.
5. Network: the interfaces, a name resolution and an HTTPS request to ``download.openmmlab.com``.

usage (in the container)::

    python3 /scripts/interim_yolox_keycheck_worker.py --job /out/keycheck_job.json --out /out/keycheck.json
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import socket
import sys
import time
import urllib.request

HUMANART = "/root/workspace/mmpose/projects/rtmpose/yolox/humanart"
BACKEND_ONNXRUNTIME = "/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py"
CHECK_HOST = "download.openmmlab.com"
MISMATCH_TEXT = "do not match exactly"
"""The text of the mmengine ``load_state_dict`` message when the keys or the shapes do not agree."""


def log(message: str) -> None:
    print("[yolox-keycheck] " + message, flush=True)


def error_text(error: BaseException) -> str:
    return "%s: %s" % (type(error).__name__, error)


def package_versions() -> dict:
    from importlib import metadata

    versions = {}
    for name in ("torch", "mmdet", "mmdeploy", "mmengine", "mmcv", "mmpose", "onnx", "onnxruntime", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except Exception as error:  # a package that is not installed
            versions[name] = "missing: " + error_text(error)
    return versions


def network_record() -> dict:
    record = {}
    try:
        record["interfaces"] = sorted(os.listdir("/sys/class/net"))
    except OSError as error:
        record["interfaces"] = error_text(error)
    try:
        socket.getaddrinfo(CHECK_HOST, 443)
        record["dns"] = "resolved"
    except Exception as error:  # the container must not resolve the name
        record["dns"] = "failed: " + error_text(error)
    try:
        urllib.request.urlopen("https://" + CHECK_HOST + "/", timeout=5)
        record["https"] = "connected"
    except Exception as error:  # the container must not connect
        record["https"] = "failed: " + error_text(error)
    record["no_network"] = (
        record["interfaces"] == ["lo"] and record["dns"].startswith("failed") and record["https"].startswith("failed")
    )
    return record


def clone_hashes() -> dict:
    hashes = {}
    for name in sorted(os.listdir(HUMANART)):
        path = os.path.join(HUMANART, name)
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                hashes[name] = hashlib.sha256(handle.read()).hexdigest()
    return hashes


def merged_deploy_cfg(deploy_cfg_path: str, height: int, width: int):
    """Return the deploy config as ``exporter/worker/export_fp32.py`` merges it (onnxruntime backend)."""
    from mmengine import Config

    backend_cfg = Config.fromfile(BACKEND_ONNXRUNTIME)
    shape_cfg = Config.fromfile(deploy_cfg_path)
    cfg = Config(backend_cfg.to_dict())
    cfg.merge_from_dict(shape_cfg.to_dict())
    cfg.onnx_config.input_shape = (width, height)
    return cfg


def build_like_mmdeploy(task):
    """Build the model as ``build_pytorch_model`` of mmdeploy 1.3.1 does, without a checkpoint."""
    from mmengine.registry import MODELS

    model = copy.deepcopy(task.model_cfg.model)
    model.pop("pretrained", None)
    preprocess_cfg = copy.deepcopy(task.model_cfg.get("preprocess_cfg", {}))
    preprocess_cfg.update(copy.deepcopy(task.model_cfg.get("data_preprocessor", {})))
    model.setdefault("data_preprocessor", preprocess_cfg)
    return MODELS.build(model)


def checkpoint_state(path: str):
    import torch

    checkpoint = torch.load(path, map_location="cpu")
    top_keys = sorted(checkpoint.keys()) if isinstance(checkpoint, dict) else []
    state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state = {re.sub(r"^module\.", "", key): value for key, value in state.items()}
    return state, top_keys


def key_check(case: dict) -> dict:
    import torch
    from mmdeploy.apis.utils import build_task_processor
    from mmengine import Config

    started = time.time()
    record = {"size": case["size"], "model_cfg": case["model_cfg"], "weights": case["weights"]}
    model_cfg = Config.fromfile(case["model_cfg"])
    record["config_load"] = "ok"
    model_text = json.dumps(model_cfg.to_dict().get("model"), default=str)
    record["init_cfg_search"] = {
        word: len(re.findall(word, model_text)) for word in ("init_cfg", "Pretrained", "checkpoint")
    }
    record["init_cfg_values"] = sorted(set(re.findall(r'"init_cfg": (\{[^}]*\})', model_text)))[:20]
    record["num_classes"] = model_cfg.model.bbox_head.get("num_classes")
    record["test_cfg"] = model_cfg.model.get("test_cfg")
    record["data_preprocessor"] = model_cfg.model.get("data_preprocessor")
    deploy_cfg = merged_deploy_cfg(case["deploy_cfg"], case["input_height"], case["input_width"])
    task = build_task_processor(model_cfg, deploy_cfg, "cpu")

    model = build_like_mmdeploy(task)
    model_state = model.state_dict()
    state, top_keys = checkpoint_state(case["weights"])
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    mismatches = [
        {"key": key, "model": list(model_state[key].shape), "checkpoint": list(state[key].shape)}
        for key in sorted(set(model_state) & set(state))
        if list(model_state[key].shape) != list(state[key].shape)
    ]
    record["state_dict"] = {
        "model_entries": len(model_state),
        "checkpoint_entries": len(state),
        "checkpoint_top_level_keys": top_keys,
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    record["missing_keys"] = missing[:50]
    record["unexpected_keys"] = unexpected[:50]
    record["shape_mismatches"] = mismatches[:50]
    try:
        model.load_state_dict(state, strict=True)
        record["strict_load"] = "ok"
    except Exception as error:  # torch raises RuntimeError with the key list
        record["strict_load"] = "failed: " + error_text(error)[:2000]

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        export_model = task.build_pytorch_model(case["weights"])
    message = captured.getvalue()
    export_state = export_model.state_dict()
    not_equal = [
        key for key, value in state.items()
        if key not in export_state or not torch.equal(export_state[key].detach().cpu(), value.detach().cpu())
    ]
    record["export_path_load"] = {
        "mismatch_message": MISMATCH_TEXT in message,
        "tensors_compared": len(state),
        "tensors_not_equal": not_equal[:50],
        "model_entries_not_in_checkpoint": sorted(set(export_state) - set(state))[:50],
    }
    record["seconds"] = round(time.time() - started, 1)
    record["result"] = "pass" if (
        not missing and not unexpected and not mismatches and record["strict_load"] == "ok"
        and not record["export_path_load"]["mismatch_message"] and not not_equal
        and not record["export_path_load"]["model_entries_not_in_checkpoint"]
    ) else "fail"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    output = {"python": sys.version.split()[0], "packages": package_versions(), "network": network_record(),
              "clone_sha256": clone_hashes(), "cases": {}}
    log("network: %s" % json.dumps(output["network"]))
    for case in job["cases"]:
        log("case " + case["size"])
        try:
            output["cases"][case["size"]] = key_check(case)
        except Exception as error:  # record the error and go on with the next case
            import traceback

            output["cases"][case["size"]] = {"result": "error", "error": error_text(error),
                                             "traceback": traceback.format_exc()[-4000:]}
        log("result %s: %s" % (case["size"], output["cases"][case["size"]].get("result")))
    temporary = args.out + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, default=str)
    os.replace(temporary, args.out)
    log("wrote " + args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
