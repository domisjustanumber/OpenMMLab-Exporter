"""Container worker of the interim ViTPose exports (``vitpose-coco25`` and ``vitposepp-wholebody133``).

This file uses ASD-STE100 Simplified Technical English.

The host script ``notes/decisions/scripts/interim_vitpose_export.py`` starts this worker in the local
scratch image ``vitae-keycheck:scratch``. That image has Python 3.8, torch 1.9.0+cpu, torchvision
0.10.0+cpu, mmcv 1.3.9 (lite) and the ViTAE-Transformer/ViTPose clone at ``/vitae`` (commit
``c050ed2``, installed as mmpose 0.24.0). Keep this file compatible with Python 3.8: no ``X | Y`` types,
no ``match`` and no import of a host package. The container has no network and no GPU. The host mounts
the repository read-only at ``/repo``, the weights read-only at ``/weights``, the created configs
read-only at ``/cfg`` (``vitpose-coco25`` only) and the output folder at ``/out``.

The worker does these steps for one model (plan ``plans/pose-models-PLAN.md`` steps 5.4 to 5.6):

1. It reads the commit of the ViTAE clone and the list of tracked files with a change. The commit must
   be ``c050ed2``, and the list must be empty.
2. It checks the SHA-256 of the config, of its base config (created configs only) and of the
   checkpoint against the values that the host gives. It stops on a mismatch, before it loads a file.
3. It builds the model from the config with ``mmcv.Config.fromfile`` and
   ``mmpose.models.build_posenet``. It records the resolved values that the export and the sidecar
   rows use.
4. It loads the checkpoint with ``torch.load``. If the file has a top-level key ``state_dict``, the
   worker uses its value. It records the missing keys, the unexpected keys and the shape mismatches.
   Then it calls ``load_state_dict(strict=True)``.
5. It exports the backbone and the keypoint head, ``keypoint_head(backbone(x))``, with
   ``torch.onnx.export``, as easy_ViTPose ``export.py`` (``bb98603``) does: ``export_params=True``, the
   input ``input_0``, the output ``output_0``, the dynamic axis ``batch_size`` on axis 0 of both, and a
   dummy input of shape ``(1, 3, H, W)``. easy_ViTPose gives no opset. This worker uses the opset of
   ``--opset``.
6. Optional: it runs the same module on a probe batch from the host and saves the heatmaps. The host
   compares them with the ONNX output (the export error).

Outputs: the dynamic-batch ONNX file (``--out``) and a JSON record (``--record``). The record has no
host path and no host name.

usage (in the container)::

    python3 interim_vitpose_export_worker.py --config <config> --config-sha256 <hex>
        --checkpoint /weights/<file>.pth --checkpoint-sha256 <hex> --keypoints 25 --opset 11
        --out /out/<model_id>-<size>_dynamic_fp32.onnx --record /out/records/<name>.json
        [--base-config <config> --base-config-sha256 <hex>]
        [--probe-in /out/probe/probe_input.npy --probe-out /out/probe/<name>.npy]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

VITAE_ROOT = "/vitae"
VITAE_COMMIT = "c050ed29112da7704797cc1a65af0234b525010d"
INPUT_NAME = "input_0"
OUTPUT_NAME = "output_0"
BATCH_AXIS = "batch_size"
"""The names of easy_ViTPose ``export.py`` (``bb98603``, lines 44-45 and 50-51)."""


def log(message):
    """Write one progress line."""
    print("[worker] " + message, flush=True)


def sha256_file(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_hash(label, path, expected):
    """Return the SHA-256 of *path*. Stop when it is not *expected*."""
    actual = sha256_file(path)
    if expected and actual != expected.lower():
        raise SystemExit("{}: SHA-256 {} is not the expected {}".format(label, actual, expected))
    return actual


def git_lines(*args):
    """Return the output lines of a git command in the ViTAE clone."""
    result = subprocess.run(["git", "-C", VITAE_ROOT] + list(args), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True)
    if result.returncode != 0:
        raise SystemExit("git {} failed: {}".format(" ".join(args), result.stderr.strip()))
    return [line for line in result.stdout.splitlines() if line.strip()]


def vitae_state():
    """Return the commit of the clone and its tracked changes. Stop when they are not as expected."""
    commit = git_lines("rev-parse", "HEAD")[0].strip()
    changes = git_lines("status", "--porcelain", "--untracked-files=no")
    if commit != VITAE_COMMIT:
        raise SystemExit("the ViTAE clone is at {}, expected {}".format(commit, VITAE_COMMIT))
    if changes:
        raise SystemExit("the ViTAE clone has tracked changes: {}".format(changes))
    return {"root": VITAE_ROOT, "commit": commit, "tracked_changes": changes}


def versions():
    """Return the versions of the packages that the export uses."""
    import mmcv
    import mmpose
    import numpy
    import timm
    import torch
    import torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "mmcv": mmcv.__version__,
        "mmpose": mmpose.__version__,
        "numpy": numpy.__version__,
        "timm": timm.__version__,
        "torch_num_threads": torch.get_num_threads(),
    }


def plain(value):
    """Return *value* as plain JSON data (an mmcv ``ConfigDict`` becomes a dict)."""
    return json.loads(json.dumps(value, default=str))


def config_record(cfg, keypoints):
    """Return the resolved config values that the export and the sidecar rows use. Check them."""
    from mmpose.datasets import DatasetInfo

    model = cfg.model
    backbone = model.backbone
    head = model.keypoint_head
    problems = []
    if model.get("pretrained") is not None:
        problems.append("model.pretrained is {!r}, expected None".format(model.get("pretrained")))
    if int(head.out_channels) != keypoints:
        problems.append("keypoint_head.out_channels is {}, expected {}".format(head.out_channels, keypoints))
    image_size = list(cfg.data_cfg.image_size)
    heatmap_size = list(cfg.data_cfg.heatmap_size)
    if list(backbone.img_size) != [image_size[1], image_size[0]]:
        problems.append("backbone.img_size {} does not match data_cfg.image_size {} (w, h)".format(
            list(backbone.img_size), image_size))
    test = cfg.data.test
    pipeline = [dict(step) for step in test.pipeline]
    affine = [step for step in pipeline if step.get("type") == "TopDownAffine"]
    val = cfg.data.val
    val_affine = [dict(step) for step in val.pipeline if step.get("type") == "TopDownAffine"]
    info = DatasetInfo(test.dataset_info)
    if info.keypoint_num != keypoints:
        problems.append("data.test.dataset_info has {} points, expected {}".format(info.keypoint_num, keypoints))
    if int(test.data_cfg.num_joints) != keypoints or int(test.data_cfg.num_output_channels) != keypoints:
        problems.append("data.test.data_cfg has {} joints and {} channels, expected {}".format(
            test.data_cfg.num_joints, test.data_cfg.num_output_channels, keypoints))
    val_info = DatasetInfo(val.dataset_info)
    if val_info.keypoint_num != keypoints or int(val.data_cfg.num_joints) != keypoints:
        problems.append("data.val has {} points and {} joints, expected {}".format(
            val_info.keypoint_num, val.data_cfg.num_joints, keypoints))
    if problems:
        raise SystemExit("config check failed: " + "; ".join(problems))
    names = info.keypoint_id2name
    flip_pairs = [[names[left], names[right]] for left, right in info.flip_pairs]
    return {
        "model_type": model.type,
        "backbone": plain({key: backbone[key] for key in sorted(backbone)}),
        "keypoint_head": plain({key: head[key] for key in sorted(head) if key != "loss_keypoint"}),
        "test_cfg": plain(dict(model.test_cfg)),
        "data_cfg_image_size_wh": image_size,
        "data_cfg_heatmap_size_wh": heatmap_size,
        "test_pipeline": plain(pipeline),
        "test_affine_use_udp": [bool(step.get("use_udp", False)) for step in affine],
        "test_dataset_name": info.dataset_name,
        "test_keypoint_count": info.keypoint_num,
        "test_keypoint_names": [names[index] for index in range(info.keypoint_num)],
        "test_flip_pairs": flip_pairs,
        "test_data_cfg_num_joints": int(test.data_cfg.num_joints),
        "val_affine_use_udp": [bool(step.get("use_udp", False)) for step in val_affine],
        "val_dataset_name": val_info.dataset_name,
        "val_keypoint_count": val_info.keypoint_num,
        "val_pipeline_equals_test": plain([dict(step) for step in val.pipeline]) == plain(pipeline),
    }


def load_state(path):
    """Load the checkpoint. Return the state dict and a record of the file layout."""
    import torch

    blob = torch.load(path, map_location="cpu")
    wrapped = isinstance(blob, dict) and "state_dict" in blob
    state = blob["state_dict"] if wrapped else blob
    if not isinstance(state, dict):
        raise SystemExit("the checkpoint holds a {}, not a state dict".format(type(state).__name__))
    dtypes = {}
    for value in state.values():
        name = str(getattr(value, "dtype", type(value).__name__))
        dtypes[name] = dtypes.get(name, 0) + 1
    layout = {
        "wrapper": "state_dict" if wrapped else None,
        "top_level_keys": sorted(str(key) for key in blob.keys()) if wrapped else None,
        "tensor_count": len(state),
        "dtypes": dtypes,
    }
    return state, layout


def key_check(model, state):
    """Compare the state dict with the model. Then load it with ``strict=True``. Return the record."""
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    shapes = []
    for key in sorted(set(model_state) & set(state)):
        if tuple(state[key].shape) != tuple(model_state[key].shape):
            shapes.append([key, list(state[key].shape), list(model_state[key].shape)])
    record = {
        "model_keys": len(model_state),
        "checkpoint_keys": len(state),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shapes,
    }
    try:
        result = model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        record["strict_load"] = "failed: {}".format(str(error).splitlines()[0])
        raise SystemExit("load_state_dict(strict=True) failed: {}".format(error))
    record["strict_load"] = "ok"
    record["incompatible_keys"] = {"missing_keys": list(result.missing_keys),
                                   "unexpected_keys": list(result.unexpected_keys)}
    return record


def build_module(model):
    """Return the export module: the backbone and the keypoint head of the TopDown model."""
    import torch

    class BackboneHead(torch.nn.Module):
        """``keypoint_head(backbone(x))``, as the easy_ViTPose ``ViTPose`` module."""

        def __init__(self, backbone, keypoint_head):
            super(BackboneHead, self).__init__()
            self.backbone = backbone
            self.keypoint_head = keypoint_head

        def forward(self, x):
            return self.keypoint_head(self.backbone(x))

    return BackboneHead(model.backbone, model.keypoint_head).eval()


def export(module, out_path, height, width, opset):
    """Export *module* to *out_path* with a dynamic batch axis. Return the export settings."""
    import torch

    torch.manual_seed(0)
    dummy = torch.randn(1, 3, height, width)
    dynamic_axes = {INPUT_NAME: {0: BATCH_AXIS}, OUTPUT_NAME: {0: BATCH_AXIS}}
    temporary = out_path + ".tmp"
    started = time.time()
    try:
        torch.onnx.export(module, dummy, temporary, export_params=True, verbose=False, opset_version=opset,
                          input_names=[INPUT_NAME], output_names=[OUTPUT_NAME], dynamic_axes=dynamic_axes)
        os.replace(temporary, out_path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return {
        "function": "torch.onnx.export",
        "export_params": True,
        "verbose": False,
        "opset_version": opset,
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "dynamic_axes": dynamic_axes,
        "dummy_input": {"shape": [1, 3, height, width], "dtype": "float32", "values": "torch.randn, seed 0"},
        "other_arguments": "torch 1.9 defaults (do_constant_folding, keep_initializers_as_inputs, training)",
        "seconds": round(time.time() - started, 1),
    }


def probe(module, probe_in, probe_out):
    """Run *module* on the probe batch and save the heatmaps. Return a record."""
    import numpy
    import torch

    batch = numpy.load(probe_in)
    with torch.no_grad():
        heatmaps = module(torch.from_numpy(batch)).numpy()
    temporary = probe_out + ".tmp.npy"
    numpy.save(temporary, heatmaps)
    os.replace(temporary, probe_out)
    return {
        "input_sha256": sha256_file(probe_in),
        "input_shape": list(batch.shape),
        "output_shape": list(heatmaps.shape),
        "output_dtype": str(heatmaps.dtype),
        "output_sha256": sha256_file(probe_out),
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--base-config")
    parser.add_argument("--base-config-sha256")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--keypoints", type=int, required=True)
    parser.add_argument("--opset", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--probe-in")
    parser.add_argument("--probe-out")
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    started = time.time()
    record = {"worker": "notes/decisions/scripts/interim_vitpose_export_worker.py",
              "worker_sha256": sha256_file(os.path.abspath(__file__))}
    record["vitae"] = vitae_state()
    record["versions"] = versions()

    config = {"path": args.config, "sha256": check_hash("config", args.config, args.config_sha256)}
    if args.base_config:
        config["base_path"] = args.base_config
        config["base_sha256"] = check_hash("base config", args.base_config, args.base_config_sha256)
    record["config"] = config
    log("config {} ok".format(os.path.basename(args.config)))
    checkpoint = {"name": os.path.basename(args.checkpoint), "bytes": os.path.getsize(args.checkpoint)}
    checkpoint["sha256"] = check_hash("checkpoint", args.checkpoint, args.checkpoint_sha256)
    record["checkpoint"] = checkpoint
    log("checkpoint {} ok".format(checkpoint["name"]))

    import torch
    from mmcv import Config
    from mmpose.models import build_posenet

    cfg = Config.fromfile(args.config)
    record["resolved_config"] = config_record(cfg, args.keypoints)
    torch.manual_seed(0)
    model = build_posenet(cfg.model)
    model.eval()
    state, layout = load_state(args.checkpoint)
    checkpoint.update(layout)
    record["key_check"] = key_check(model, state)
    log("key check: model {model_keys} keys, checkpoint {checkpoint_keys} keys, strict load {strict_load}".format(
        **record["key_check"]))
    del state

    module = build_module(model)
    width, height = [int(value) for value in cfg.data_cfg.image_size]
    record["export"] = export(module, args.out, height, width, args.opset)
    record["export"]["out_name"] = os.path.basename(args.out)
    record["export"]["out_sha256"] = sha256_file(args.out)
    record["export"]["out_bytes"] = os.path.getsize(args.out)
    log("export {} sha256 {} in {} s".format(record["export"]["out_name"], record["export"]["out_sha256"],
                                             record["export"]["seconds"]))
    if args.probe_in and args.probe_out:
        record["probe"] = probe(module, args.probe_in, args.probe_out)
        log("probe {}".format(record["probe"]["output_shape"]))
    record["seconds"] = round(time.time() - started, 1)
    temporary = args.record + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temporary, args.record)
    log("record {}".format(os.path.basename(args.record)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
