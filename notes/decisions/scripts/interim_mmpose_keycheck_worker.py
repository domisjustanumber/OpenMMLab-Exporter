"""Container worker: the key check and the backbone-file check of the interim mmpose pose exports.

This file uses ASD-STE100 Simplified Technical English.

The host driver ``notes/decisions/scripts/interim_mmpose_export.py`` (subcommand ``keycheck``) starts this
worker in the exporter image ``domscott/openmmlab-exporter:df-dcab32049439`` (Python 3.8, mmpose 1.3.2,
mmdeploy 1.3.1, mmengine 0.10.3, mmcv 2.1.0, torch 2.0.0). Keep this file compatible with Python 3.8. Do
not import a host package. The host mounts the repository read-only at ``/repo``, the weights read-only at
``/weights`` and the output folder at ``/out``. The container has no network and no GPU.

The job file (JSON) gives the family and one case for each size. A case gives the size key, the config of
the export, the committed config, the upstream config in the mmpose clone of the image, the deploy config
and the checkpoint. The worker does these checks (``plans/pose-models-PLAN.md`` step 2.2):

1. Key check (step 2.2 (c)). The worker builds the task processor of mmdeploy, as ``torch2onnx`` does.
   Then it builds the model with a copy of ``build_pytorch_model`` (mmdeploy 1.3.1,
   ``mmdeploy/codebase/base/task.py:114-120``): ``MODELS.build`` of ``cfg.model`` without ``pretrained``,
   with the ``data_preprocessor`` of the config. It does not load a checkpoint and it does not call
   ``init_weights()``. It reads the checkpoint with ``torch.load`` and takes ``state_dict``. It removes the
   prefix ``module.``, as mmengine does. It gives the missing keys, the unexpected keys and the keys with a
   different shape. Then it loads the state dict with ``strict=True``.
2. Export path. The worker calls ``build_pytorch_model`` of the task processor with the checkpoint. This
   is the model that the export traces. The mmengine loader is not strict, so the worker captures its
   message. Then it compares each tensor of the model with the tensor of the checkpoint.
3. Backbone files (step 2.2 (a)). The worker reads the ``init_cfg`` checkpoint of the backbone from each
   config. It looks for a file with that name in the file system of the container (not in ``/proc``,
   ``/sys`` and ``/dev``) and in the torch hub folder. It checks that the container has no network: the
   network interfaces, the name resolution of ``download.openmmlab.com`` and an HTTPS request to it.
   Negative control: the worker calls ``init_weights()`` on a new model of each config. This call reads
   the backbone file, so it must fail in this container. Thus an export that reads the file also fails.
4. Pairs. The worker compares each config and checkpoint pair with the upstream pair in the mmpose clone:
   the metafile ``rtmpose_body8-halpe26.yml`` (Halpe26) or the "Config" column of
   ``configs/wholebody_2d_keypoint/dwpose/README.md`` (DWPose).
5. Config text. The worker compares the committed config and the config of the export with the upstream
   config, line by line. It gives the line ranges that differ. When the config of the export is not the
   committed config, it also compares the ``model`` and ``codec`` values and the test pipeline of the two
   parsed configs. The ``model`` value holds the ``data_preprocessor``.

usage (in the container)::

    python3 interim_mmpose_keycheck_worker.py --job /out/<model_id>/work/keycheck_job.json
        --out /out/<model_id>/keycheck.json
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import difflib
import io
import json
import os
import platform
import re
import socket
import sys
import time
import traceback
import urllib.request

MMPOSE_ROOT = "/root/workspace/mmpose"
HALPE26_METAFILE = MMPOSE_ROOT + "/configs/body_2d_keypoint/rtmpose/body8/rtmpose_body8-halpe26.yml"
DWPOSE_README = MMPOSE_ROOT + "/configs/wholebody_2d_keypoint/dwpose/README.md"
BACKEND_ONNXRUNTIME = "/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py"
SKIPPED_ROOTS = ("/proc", "/sys", "/dev")
CHECK_HOST = "download.openmmlab.com"
MISMATCH_TEXT = "do not match exactly"
"""The text of the mmengine ``load_state_dict`` message when the keys or the shapes do not agree."""


def log(message: str) -> None:
    print("[keycheck] " + message, flush=True)


def package_versions() -> dict:
    from importlib import metadata

    versions = {}
    for name in ("torch", "mmpose", "mmdeploy", "mmengine", "mmcv", "mmdet", "onnx", "onnxruntime", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def error_text(error: BaseException) -> str:
    return "%s: %s" % (type(error).__name__, error)


# ---------------------------------------------------------------------------
# Network and backbone files (step 2.2 (a))
# ---------------------------------------------------------------------------


def network_record() -> dict:
    """Return the network interfaces and the result of two requests to the download server."""
    record = {}
    try:
        record["interfaces"] = sorted(os.listdir("/sys/class/net"))
    except OSError as error:
        record["interfaces"] = error_text(error)
    try:
        socket.getaddrinfo(CHECK_HOST, 443)
        record["dns_" + CHECK_HOST] = "resolved"
    except Exception as error:  # the container must not resolve the name
        record["dns_" + CHECK_HOST] = "failed: " + error_text(error)
    try:
        urllib.request.urlopen("https://" + CHECK_HOST + "/", timeout=5)
        record["https_" + CHECK_HOST] = "connected"
    except Exception as error:  # the container must not connect
        record["https_" + CHECK_HOST] = "failed: " + error_text(error)
    record["no_network"] = (
        record["interfaces"] == ["lo"]
        and record["dns_" + CHECK_HOST].startswith("failed")
        and record["https_" + CHECK_HOST].startswith("failed")
    )
    return record


def find_files(names: set) -> dict:
    """Look for each file name in the container file system. Return the paths of each name."""
    matches = {name: [] for name in sorted(names)}
    scanned = 0
    started = time.time()
    for root, directories, files in os.walk("/", topdown=True, followlinks=False):
        if root == "/":
            directories[:] = [name for name in directories if "/" + name not in SKIPPED_ROOTS]
        scanned += len(files)
        for name in files:
            if name in matches:
                matches[name].append(os.path.join(root, name))
    return {
        "skipped_roots": list(SKIPPED_ROOTS),
        "files_scanned": scanned,
        "seconds": round(time.time() - started, 1),
        "matches": matches,
        "absent": all(not paths for paths in matches.values()),
    }


def torch_hub_record(names: set) -> dict:
    import torch

    hub = torch.hub.get_dir()
    checkpoints = os.path.join(hub, "checkpoints")
    present = sorted(os.listdir(checkpoints)) if os.path.isdir(checkpoints) else []
    return {
        "hub_dir": hub,
        "checkpoints_dir_exists": os.path.isdir(checkpoints),
        "files": present,
        "absent": not any(name in present for name in names),
    }


def backbone_init(cfg) -> dict:
    """Return the ``init_cfg`` of the backbone: type, prefix, checkpoint URL and the file name."""
    init_cfg = cfg.model.backbone.get("init_cfg")
    if init_cfg is None:
        return {"init_cfg": None, "file": None}
    record = {key: init_cfg[key] for key in init_cfg}
    checkpoint = record.get("checkpoint")
    record["file"] = os.path.basename(checkpoint) if checkpoint else None
    return record


# ---------------------------------------------------------------------------
# Upstream pairs and config text
# ---------------------------------------------------------------------------


def upstream_pairs(family: str) -> dict:
    """Return ``{config file name: checkpoint file name}`` from the upstream metafile or README."""
    pairs = {}
    if family == "rtmpose-halpe26":
        import yaml

        with open(HALPE26_METAFILE, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        for model in data.get("Models", []):
            config = os.path.basename(model["Config"])
            pairs[config] = os.path.basename(model["Weights"])
        return {"source": HALPE26_METAFILE, "pairs": pairs}
    if family == "dwpose-wholebody133-ubody":
        pattern_config = re.compile(r"\(\.\./rtmpose/ubody/([^)]+\.py)\)")
        pattern_weights = re.compile(r"\((https://[^)]+\.pth)\)")
        with open(DWPOSE_README, encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("|"):
                    continue
                first_cell = line.split("|")[1]
                config = pattern_config.search(first_cell)
                weights = pattern_weights.findall(line)
                if config and weights:
                    pairs[config.group(1)] = os.path.basename(weights[-1])
        return {"source": DWPOSE_README + " (the Config and Download columns)", "pairs": pairs}
    raise ValueError("unknown family " + family)


def read_lines(path: str) -> list:
    with open(path, encoding="utf-8") as handle:
        return handle.read().splitlines()


def line_diff(local_path: str, upstream_path: str) -> list:
    """Return the line ranges where *local_path* differs from *upstream_path* (1-based, both files)."""
    local = read_lines(local_path)
    upstream = read_lines(upstream_path)
    changes = []
    matcher = difflib.SequenceMatcher(a=upstream, b=local, autojunk=False)
    for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        changes.append({
            "change": tag,
            "upstream_lines": [a_start + 1, a_end],
            "local_lines": [b_start + 1, b_end],
            "upstream_text": upstream[a_start:a_end],
            "local_text": local[b_start:b_end],
        })
    return changes


def plain(value):
    """Return a JSON-safe copy of a config value (ConfigDict, tuple and other types)."""
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def parsed_config_compare(used_path: str, committed_path: str) -> dict:
    from mmengine import Config

    used = Config.fromfile(used_path)
    committed = Config.fromfile(committed_path)
    record = {}
    for key in ("model", "codec"):
        record[key + "_equal"] = plain(used.get(key)) == plain(committed.get(key))
    used_pipeline = plain(used.test_dataloader.dataset.pipeline)
    committed_pipeline = plain(committed.test_dataloader.dataset.pipeline)
    differences = []
    for index, (first, second) in enumerate(zip(used_pipeline, committed_pipeline)):
        if first != second:
            differences.append({"index": index, "used": first, "committed": second})
    record["test_pipeline_length_equal"] = len(used_pipeline) == len(committed_pipeline)
    record["test_pipeline_differences"] = differences
    return record


# ---------------------------------------------------------------------------
# Key check (step 2.2 (c))
# ---------------------------------------------------------------------------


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
    meta = checkpoint.get("meta", {}) if isinstance(checkpoint, dict) else {}
    return state, top_keys, meta


def key_check(case: dict) -> dict:
    import torch
    from mmdeploy.apis.utils import build_task_processor
    from mmengine import Config

    started = time.time()
    record = {"size_id": case["size_id"], "model_cfg": case["model_cfg"], "weights": case["weights"]}
    model_cfg = Config.fromfile(case["model_cfg"])
    deploy_cfg = merged_deploy_cfg(case["deploy_cfg"], case["input_height"], case["input_width"])
    task = build_task_processor(model_cfg, deploy_cfg, "cpu")
    record["backbone_init_cfg"] = backbone_init(task.model_cfg)
    record["codec_input_size_wh"] = list(task.model_cfg.codec["input_size"])

    model = build_like_mmdeploy(task)
    record["model_is_init"] = bool(getattr(model, "is_init", False))
    record["switch_to_deploy_modules"] = sorted(
        name or "<root>" for name, module in model.named_modules()
        if callable(getattr(module, "switch_to_deploy", None))
    )
    model_state = model.state_dict()
    state, top_keys, meta = checkpoint_state(case["weights"])
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    mismatches = []
    for key in sorted(set(model_state) & set(state)):
        model_shape = list(model_state[key].shape)
        checkpoint_shape = list(state[key].shape)
        if model_shape != checkpoint_shape:
            mismatches.append({"key": key, "model": model_shape, "checkpoint": checkpoint_shape})
    record["state_dict"] = {
        "model_entries": len(model_state),
        "checkpoint_entries": len(state),
        "checkpoint_top_level_keys": top_keys,
        "checkpoint_meta_keys": sorted(meta.keys()) if isinstance(meta, dict) else [],
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    record["missing_keys"] = missing
    record["unexpected_keys"] = unexpected
    record["shape_mismatches"] = mismatches
    try:
        result = model.load_state_dict(state, strict=True)
        record["strict_load"] = "ok"
        record["strict_load_result"] = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
    except Exception as error:  # torch raises RuntimeError with the key list
        record["strict_load"] = "failed: " + error_text(error)[:2000]

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        export_model = task.build_pytorch_model(case["weights"])
    message = captured.getvalue()
    export_state = export_model.state_dict()
    not_equal = []
    for key, value in state.items():
        if key not in export_state or not torch.equal(export_state[key].detach().cpu(), value.detach().cpu()):
            not_equal.append(key)
    record["export_path_load"] = {
        "loader": "mmdeploy PoseDetection.build_pytorch_model (mmengine load_checkpoint, strict=False)",
        "mismatch_message": MISMATCH_TEXT in message,
        "message_lines": [line for line in message.splitlines() if line.strip()][:20],
        "tensors_compared": len(state),
        "tensors_not_equal": not_equal[:50],
        "model_entries_not_in_checkpoint": sorted(set(export_state) - set(state))[:50],
    }
    control = build_like_mmdeploy(task)
    try:
        control.init_weights()
        record["init_weights_control"] = {"failed": False, "result": "no error"}
    except Exception as error:  # expected: no network, so the backbone file cannot load
        record["init_weights_control"] = {"failed": True, "result": error_text(error)[:600]}
    record["seconds"] = round(time.time() - started, 1)
    record["result"] = "pass" if (
        not missing and not unexpected and not mismatches and record["strict_load"] == "ok"
        and not record["export_path_load"]["mismatch_message"] and not not_equal
        and not record["export_path_load"]["model_entries_not_in_checkpoint"]
        and not record["model_is_init"]
    ) else "fail"
    return record


def run(job: dict) -> dict:
    family = job["family"]
    output = {
        "worker": "notes/decisions/scripts/interim_mmpose_keycheck_worker.py",
        "family": family,
        "python": platform.python_version(),
        "packages": package_versions(),
        "cwd": os.getcwd(),
        "network": network_record(),
    }
    log("network: %s" % json.dumps(output["network"]))
    pairs = upstream_pairs(family)
    output["upstream_pairs"] = pairs
    cases = {}
    backbone_files = set()
    for case in job["cases"]:
        size_key = case["size_key"]
        log("case %s: %s" % (size_key, case["size_id"]))
        try:
            record = key_check(case)
        except Exception as error:  # record the failure of one case and go on
            record = {"size_id": case["size_id"], "result": "error", "error": error_text(error),
                      "traceback": traceback.format_exc()[-4000:]}
        config_name = os.path.basename(case["committed_cfg"])
        weights_name = os.path.basename(case["weights"])
        upstream_weights = pairs["pairs"].get(config_name)
        record["upstream_pair"] = {
            "config": config_name,
            "upstream_weights": upstream_weights,
            "job_weights": weights_name,
            "match": upstream_weights == weights_name,
        }
        record["config_text"] = {
            "upstream_cfg": case["upstream_cfg"],
            "committed_vs_upstream": line_diff(case["committed_cfg"], case["upstream_cfg"]),
        }
        if case["model_cfg"] != case["committed_cfg"]:
            record["config_text"]["used_vs_upstream"] = line_diff(case["model_cfg"], case["upstream_cfg"])
            record["config_text"]["used_vs_committed"] = line_diff(case["model_cfg"], case["committed_cfg"])
            record["config_text"]["parsed_used_vs_committed"] = parsed_config_compare(
                case["model_cfg"], case["committed_cfg"]
            )
        backbone = record.get("backbone_init_cfg", {}).get("file")
        if backbone:
            backbone_files.add(backbone)
        cases[size_key] = record
        log("case %s: %s (missing %d, unexpected %d, shape %d, strict %s)" % (
            size_key, record.get("result"), len(record.get("missing_keys", [])),
            len(record.get("unexpected_keys", [])), len(record.get("shape_mismatches", [])),
            record.get("strict_load"),
        ))
    output["cases"] = cases
    log("search for %d backbone files" % len(backbone_files))
    output["backbone_files"] = {
        "names": sorted(backbone_files),
        "file_system": find_files(backbone_files),
        "torch_hub": torch_hub_record(backbone_files),
    }
    output["backbone_files"]["absent"] = (
        output["backbone_files"]["file_system"]["absent"] and output["backbone_files"]["torch_hub"]["absent"]
    )
    output["backbone_files"]["init_weights_control_failed_for_all"] = all(
        case.get("init_weights_control", {}).get("failed") is True for case in cases.values()
    )
    log("backbone files absent: %s" % output["backbone_files"]["absent"])
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.job, encoding="utf-8") as handle:
        job = json.load(handle)
    output = run(job)
    temporary = args.out + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=False, default=str)
    os.replace(temporary, args.out)
    log("wrote " + args.out)
    failed = [key for key, case in output["cases"].items() if case.get("result") != "pass"]
    if failed:
        log("failed cases: " + ", ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
