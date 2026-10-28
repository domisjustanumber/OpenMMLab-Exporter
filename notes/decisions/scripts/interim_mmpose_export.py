"""Interim exports of the pose families ``rtmpose-halpe26`` and ``dwpose-wholebody133-ubody``.

This file uses ASD-STE100 Simplified Technical English.

Purpose. The user decided on 2026-10-25 to make interim exports of the planned pose families now. The
exports are only for the parity runs of the sidecar change proposals. The real exports come after
skellytracker merges the proposals. This script does not use ``export_all.py``. It does not write in
``exports/`` or ``build/``. It does not build, pull, tag or push an image. It does not call
``exporter.docker_runner.ensure_image`` or ``publish``: the published image does not hold the new weights.

Containers. Each container runs ``docker run --rm --pull never --network none --shm-size 2g`` in the
existing image ``domscott/openmmlab-exporter:df-dcab32049439``, without ``--gpus``. The repository is
read-only at ``/repo``. The weights folder (``--weights-dir``) is read-only at ``/weights``. The output root
(``--out``) is at ``/out``. This is the command of ``exporter.docker_runner.run_worker`` with a read-only
repository, a read-only weights mount, no network, no pull and no GPU. The image keeps its own weights in
``/data/pth``. The workers do not read them.

Inputs. The identities ``rtmpose/identity.py`` and ``dwpose/identity.py`` give the sizes, the configs in
``mmdeploy-convert/model_cfgs/``, the deploy configs and the checkpoint names. The weights folder must hold
the checkpoints with the names of the identities.

Subcommands. Run them from the repository root with ``uv run python``:

- ``keycheck``: the container worker ``interim_mmpose_keycheck_worker.py`` (plan step 2.2 (a) and (c)). It
  builds each model from its config and loads the state dict of the checkpoint. It gives the missing keys,
  the unexpected keys and the shape mismatches. It also looks for the backbone ``init_cfg`` files in the
  container, checks that the container has no network, and compares each pair and each config with the
  upstream mmpose v1.3.2 clone of the image. The result is ``<model_id>/keycheck.json``.
- ``export``: for each size, the RTMW export worker ``exporter/worker/export_fp32.py`` without a change,
  ``--runs`` times (default 2, plan step 2.2 (b)): mmdeploy ``tools/deploy.py`` with the deploy config of the
  identity and the onnxruntime backend base, dynamic batch, on the CPU. Run 1 writes
  ``<size id>_dynamic_fp32.onnx``. The script compares the SHA-256 of the graphs of all runs. Then the host
  fixes the batch with ``onnx_convert.batch.specialize_batch`` (batch 1), as ``rtmw/export.py`` does. The
  result is ``<size id>_b1_fp32.onnx``. The size id is ``<model_id>-<size>``, for example
  ``rtmpose-halpe26-m-384``. When the graphs of all runs are equal, the script deletes the graphs of the
  later runs and keeps their logs.
- ``manifest``: the host reads each file back with ``onnx`` and writes ``<model_id>/manifest.json``.
- ``all``: ``keycheck``, ``export`` and ``manifest`` for the selected families.

Configs. Each export uses the committed config without a change. The upstream config of Halpe26 ``m-384``
keeps the ``petrel`` (S3) backend in ``backend_args`` (config lines 110-116). The export does not read
``backend_args``: mmdeploy ``PoseDetection.create_input`` reads the image with ``mmcv.imread`` and gives an
array to the pipeline, so ``LoadImage`` does not use a file backend. The image has no ``petrel`` client and
the container has no network. The manifest records this fact for ``m-384``.

Outputs in ``--out``, one folder for each ``model_id``: the ONNX files, ``manifest.json``,
``keycheck.json`` and ``work/`` (the job file, the logs, ``env.json``
and ``pipeline.json`` of each run, and ``export.json`` of each size). The manifest and the logs have no
host path: the docker command is recorded with the placeholders ``<repo>``, ``<weights>`` and ``<out>``.

usage::

    uv run python notes/decisions/scripts/interim_mmpose_export.py all --weights-dir <folder> --out <folder>
    uv run python notes/decisions/scripts/interim_mmpose_export.py export --family rtmpose-halpe26
        --sizes t --runs 2 --weights-dir <folder> --out <folder>
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import onnx  # noqa: E402

from onnx_convert.batch import specialize_batch  # noqa: E402
from report_core.hashing import sha256_file  # noqa: E402

SCRIPTS = REPO / "notes" / "decisions" / "scripts"
KEYCHECK_WORKER = SCRIPTS / "interim_mmpose_keycheck_worker.py"
EXPORT_WORKER = REPO / "exporter" / "worker" / "export_fp32.py"
RECORDED_FILES = (
    "notes/decisions/scripts/interim_mmpose_export.py",
    "notes/decisions/scripts/interim_mmpose_keycheck_worker.py",
    "exporter/worker/export_fp32.py",
    "exporter/worker/collect_env.py",
    "onnx_convert/batch.py",
    "rtmpose/identity.py",
    "rtmpose/contract.py",
    "dwpose/identity.py",
    "dwpose/contract.py",
    "mmdeploy-convert/download_files.py",
)
"""The repository files that the run depends on. The manifest gives their SHA-256 and their git state."""

DEFAULT_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
MMPOSE_CLONE = "/root/workspace/mmpose"
FAMILIES: dict[str, dict[str, str]] = {
    "rtmpose-halpe26": {
        "identity": "rtmpose.identity",
        "contract": "rtmpose.contract",
        "upstream_dir": MMPOSE_CLONE + "/configs/body_2d_keypoint/rtmpose/body8/",
    },
    "dwpose-wholebody133-ubody": {
        "identity": "dwpose.identity",
        "contract": "dwpose.contract",
        "upstream_dir": MMPOSE_CLONE + "/configs/wholebody_2d_keypoint/rtmpose/ubody/",
    },
}
PETREL_FAMILY = "rtmpose-halpe26"
PETREL_SIZE = "m-384"
PETREL_NOTE = (
    "The committed config keeps the upstream petrel (S3) backend in backend_args (lines 110-116). The export "
    "does not read backend_args: mmdeploy PoseDetection.create_input reads the image with mmcv.imread and gives "
    "an array to the pipeline, so LoadImage does not use a file backend. The container has no petrel client and "
    "no network. The export needs no config change."
)
"""The note for Halpe26 ``m-384``, the only config of the two families with the ``petrel`` backend."""
DOCKER_PLACEHOLDER = (
    "docker run --rm --pull never --network none --shm-size 2g --entrypoint python3 "
    "-e TZ=UTC -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 "
    "-v <repo>:/repo:ro -v <weights>:/weights:ro -v <out>:/out <image> <worker> <arguments>"
)


def log(message: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Families, paths and configs
# ---------------------------------------------------------------------------


def identities(family: str) -> tuple[Any, ...]:
    return importlib.import_module(FAMILIES[family]["identity"]).IDENTITIES


def select(family: str, sizes: list[str] | None) -> list[Any]:
    chosen = [identity for identity in identities(family) if not sizes or identity.size_key in sizes]
    if sizes:
        unknown = sorted(set(sizes) - {identity.size_key for identity in chosen})
        if unknown:
            raise SystemExit(f"unknown sizes for {family}: {unknown}")
    return chosen


def repo_relative(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO).as_posix()


def in_repo(path: Path) -> str:
    return "/repo/" + repo_relative(path)


def in_out(out_root: Path, path: Path) -> str:
    return "/out/" + Path(path).resolve().relative_to(out_root.resolve()).as_posix()


def family_dir(out_root: Path, family: str) -> Path:
    return out_root / family


def work_dir(out_root: Path, identity: Any) -> Path:
    return family_dir(out_root, identity.family) / "work" / identity.model_id


def dynamic_name(identity: Any) -> str:
    return f"{identity.model_id}_dynamic_fp32.onnx"


def b1_name(identity: Any) -> str:
    return f"{identity.model_id}_b1_fp32.onnx"


def has_petrel_backend(identity: Any) -> bool:
    return identity.family == PETREL_FAMILY and identity.size_key == PETREL_SIZE


# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------


def image_record(image: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Id}} {{json .RepoDigests}} {{json .Created}}", image],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return {"ref": image, "id": None, "repo_digests": None, "note": "docker image inspect failed"}
    image_id, digests, created = result.stdout.strip().split(" ", 2)
    return {"ref": image, "id": json.loads(image_id), "repo_digests": json.loads(digests), "created": json.loads(created)}


def docker_command(image: str, weights_dir: Path, out_root: Path, worker: str, arguments: list[str]) -> list[str]:
    return [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--shm-size", "2g",
        "--entrypoint", "python3",
        "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/repo:ro",
        "-v", f"{weights_dir.resolve()}:/weights:ro",
        "-v", f"{out_root.resolve()}:/out",
        image,
        worker,
        *arguments,
    ]


def run_container(command: list[str], log_path: Path) -> dict[str, Any]:
    """Run one container. Write its output to *log_path*. Return the exit code, the time and the tail."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            lines.append(line.rstrip("\n"))
        code = process.wait()
    return {"exit_code": code, "seconds": round(time.perf_counter() - started, 1), "tail": lines[-40:]}


# ---------------------------------------------------------------------------
# keycheck
# ---------------------------------------------------------------------------


def keycheck(family: str, args: argparse.Namespace) -> None:
    out_root = Path(args.out)
    folder = family_dir(out_root, family)
    cases = []
    for identity in select(family, args.sizes):
        model_cfg = in_repo(identity.model_cfg_path)
        cases.append({
            "size_key": identity.size_key,
            "size_id": identity.model_id,
            "model_cfg": model_cfg,
            "committed_cfg": in_repo(identity.model_cfg_path),
            "upstream_cfg": FAMILIES[family]["upstream_dir"] + identity.model_cfg,
            "deploy_cfg": in_repo(identity.deploy_cfg_path),
            "weights": "/weights/" + identity.weights,
            "input_height": identity.input_height,
            "input_width": identity.input_width,
        })
    job = folder / "work" / "keycheck_job.json"
    write_json(job, {"family": family, "cases": cases})
    command = docker_command(
        args.image, Path(args.weights_dir), out_root, in_repo(KEYCHECK_WORKER),
        ["--job", in_out(out_root, job), "--out", in_out(out_root, folder / "keycheck.json")],
    )
    log(f"keycheck {family}: {len(cases)} sizes")
    result = run_container(command, folder / "work" / "keycheck.log")
    if result["exit_code"] != 0:
        raise SystemExit(f"keycheck {family} failed (exit {result['exit_code']}):\n" + "\n".join(result["tail"]))
    report = read_json(folder / "keycheck.json")
    for size_key, case in report["cases"].items():
        log(f"keycheck {family} {size_key}: {case.get('result')}")
    log(f"keycheck {family}: backbone files absent {report['backbone_files']['absent']}, "
        f"no network {report['network']['no_network']} ({result['seconds']} s)")


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def export_once(identity: Any, args: argparse.Namespace, model_cfg: str, run_folder: Path, onnx_path: Path) -> dict:
    out_root = Path(args.out)
    run_folder.mkdir(parents=True, exist_ok=True)
    onnx_path.unlink(missing_ok=True)
    arguments = [
        "--model-cfg", model_cfg,
        "--deploy-cfg", in_repo(identity.deploy_cfg_path),
        "--weights", "/weights/" + identity.weights,
        "--out", in_out(out_root, onnx_path),
        "--pipeline-out", in_out(out_root, run_folder / "pipeline.json"),
        "--env-out", in_out(out_root, run_folder / "env.json"),
        "--img-h", str(identity.input_height),
        "--img-w", str(identity.input_width),
    ]
    command = docker_command(args.image, Path(args.weights_dir), out_root, in_repo(EXPORT_WORKER), arguments)
    result = run_container(command, run_folder / "worker.log")
    record = {
        "model_cfg": model_cfg,
        "worker_arguments": arguments,
        "exit_code": result["exit_code"],
        "seconds": result["seconds"],
        "log": in_out(out_root, run_folder / "worker.log"),
    }
    if result["exit_code"] == 0 and onnx_path.is_file():
        record["file"] = in_out(out_root, onnx_path)
        record["sha256"] = sha256_file(onnx_path)
        record["bytes"] = onnx_path.stat().st_size
    else:
        record["tail"] = result["tail"]
    return record


def export(family: str, args: argparse.Namespace) -> None:
    out_root = Path(args.out)
    folder = family_dir(out_root, family)
    for identity in select(family, args.sizes):
        model_cfg = in_repo(identity.model_cfg_path)
        work = work_dir(out_root, identity)
        runs = []
        for run in range(1, args.runs + 1):
            run_folder = work / f"run{run}"
            onnx_path = folder / dynamic_name(identity) if run == 1 else run_folder / dynamic_name(identity)
            log(f"export {identity.model_id}: run {run} of {args.runs}")
            record = export_once(identity, args, model_cfg, run_folder, onnx_path)
            record["run"] = run
            runs.append(record)
            if "sha256" not in record:
                write_json(work / "export.json", {"size_id": identity.model_id, "runs": runs, "result": "failed"})
                raise SystemExit(f"export {identity.model_id} run {run} failed:\n" + "\n".join(record["tail"]))
            log(f"export {identity.model_id}: run {run} sha256 {record['sha256'][:16]} ({record['seconds']} s)")
        hashes = [record["sha256"] for record in runs]
        deterministic = len(set(hashes)) == 1
        if deterministic:
            for record in runs[1:]:
                path = out_root / record["file"].removeprefix("/out/")
                path.unlink(missing_ok=True)
                record["file_deleted"] = "equal to run 1; deleted after the comparison"
        dynamic = folder / dynamic_name(identity)
        b1 = folder / b1_name(identity)
        specialize_batch(dynamic, b1, 1)
        payload = {
            "size_id": identity.model_id,
            "runs": runs,
            "deterministic": deterministic,
            "dynamic_file": dynamic.name,
            "dynamic_sha256": hashes[0],
            "b1_file": b1.name,
            "b1_sha256": sha256_file(b1),
            "specialize_batch": {"tool": "onnx_convert.batch.specialize_batch", "batch_size": 1,
                                 "onnx": onnx.__version__},
            "result": "ok" if deterministic else "not deterministic",
        }
        write_json(work / "export.json", payload)
        log(f"export {identity.model_id}: deterministic {deterministic}, b1 sha256 {payload['b1_sha256'][:16]}")


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def git(*arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *arguments], capture_output=True, text=True)
    return result.stdout.rstrip() if result.returncode == 0 else ""


def repo_state() -> dict[str, Any]:
    status = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    files = {}
    modified = {line[3:] for line in status if not line.startswith("??")}
    for relative in RECORDED_FILES:
        path = REPO / relative
        tracked = bool(git("ls-files", relative))
        files[relative] = {
            "sha256": sha256_file(path) if path.is_file() else None,
            "git": "untracked" if not tracked else ("modified" if relative in modified else "committed"),
        }
    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "tracked_changes": [line[3:] for line in status if not line.startswith("??")],
        "files": files,
    }


def value_info(value: Any) -> dict[str, Any]:
    tensor_type = value.type.tensor_type
    shape = None
    if tensor_type.HasField("shape"):
        shape = [int(dim.dim_value) if dim.HasField("dim_value") else (dim.dim_param or None)
                 for dim in tensor_type.shape.dim]
    return {
        "name": value.name,
        "dtype": onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type).name,
        "onnx_elem_type": onnx.TensorProto.DataType.Name(tensor_type.elem_type),
        "shape": shape,
    }


def final_layer(model: onnx.ModelProto) -> dict[str, Any] | None:
    """Return the ``final_layer`` Conv of the SimCC head and its weight shape ``[K, C, kh, kw]``.

    The keypoint axis of the outputs is symbolic in these graphs (as in RTMW, decision 0019). The first
    dimension of this weight gives the keypoint count K.
    """
    dims = {initializer.name: list(initializer.dims) for initializer in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Conv" and node.name.endswith("final_layer/Conv") and len(node.input) > 1:
            shape = dims.get(node.input[1])
            if shape:
                return {"node": node.name, "weight": node.input[1], "weight_shape": shape, "keypoints": shape[0]}
    return None


def graph_facts(model: onnx.ModelProto, input_names: list[str]) -> dict[str, Any]:
    """Facts for the graph rows of the intakes (G8, G9): the nodes at the input and at the outputs."""
    nodes = list(model.graph.node)
    counts = Counter(node.op_type for node in nodes)
    consumers = [{"name": node.name, "op_type": node.op_type} for node in nodes
                 if any(name in node.input for name in input_names)]
    producers = {}
    for output in model.graph.output:
        for node in nodes:
            if output.name in node.output:
                producers[output.name] = {"name": node.name, "op_type": node.op_type}
    return {
        "node_count": len(nodes),
        "initializer_count": len(model.graph.initializer),
        "first_nodes": [{"name": node.name, "op_type": node.op_type} for node in nodes[:3]],
        "input_consumers": consumers,
        "sub_div_mul_on_input": [item for item in consumers if item["op_type"] in ("Sub", "Div", "Mul")],
        "output_producers": producers,
        "final_layer": final_layer(model),
        "non_max_suppression_nodes": counts.get("NonMaxSuppression", 0),
        "topk_nodes": counts.get("TopK", 0),
        "op_types": dict(sorted(counts.items())),
    }


def onnx_record(path: Path) -> dict[str, Any]:
    model = onnx.load(str(path))
    initializers = {initializer.name for initializer in model.graph.initializer}
    inputs = [value_info(value) for value in model.graph.input if value.name not in initializers]
    try:
        onnx.checker.check_model(model, full_check=True)
        checker = "ok"
    except Exception as error:  # onnx raises several error types
        checker = f"failed: {error}"
    return {
        "model": model,
        "opset": next((item.version for item in model.opset_import if item.domain in ("", "ai.onnx")), None),
        "opset_import": [{"domain": item.domain or "ai.onnx", "version": item.version} for item in model.opset_import],
        "ir_version": model.ir_version,
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": inputs,
        "outputs": [value_info(value) for value in model.graph.output],
        "onnx_checker_full": checker,
        "graph_facts": graph_facts(model, [item["name"] for item in inputs]),
    }


def checkpoint_record(identity: Any, weights_dir: Path, manifest: dict[str, str], prefix_rule: Any) -> dict:
    path = weights_dir / identity.weights
    sha256 = sha256_file(path)
    prefix = prefix_rule(identity.weights)
    return {
        "name": identity.weights,
        "sha256": sha256,
        "bytes": path.stat().st_size,
        "url": manifest.get(identity.weights),
        "in_download_manifest": identity.weights in manifest,
        "filename_hash_prefix": prefix,
        "prefix_matches": prefix is not None and sha256.startswith(prefix),
    }


def key_summary(case: dict[str, Any]) -> dict[str, Any]:
    export_load = case.get("export_path_load", {})
    return {
        "result": case.get("result"),
        "missing_keys": case.get("missing_keys"),
        "unexpected_keys": case.get("unexpected_keys"),
        "shape_mismatches": case.get("shape_mismatches"),
        "strict_load": case.get("strict_load"),
        "model_entries": case.get("state_dict", {}).get("model_entries"),
        "checkpoint_entries": case.get("state_dict", {}).get("checkpoint_entries"),
        "export_path_loader_mismatch_message": export_load.get("mismatch_message"),
        "export_path_tensors_not_equal": export_load.get("tensors_not_equal"),
        "upstream_pair_match": case.get("upstream_pair", {}).get("match"),
        "backbone_init_cfg_file": case.get("backbone_init_cfg", {}).get("file"),
        "source": "keycheck.json",
    }


def config_changes(case: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return [
        {"upstream_lines": item["upstream_lines"], "local_lines": item["local_lines"], "change": item["change"]}
        for item in case.get("config_text", {}).get(key, [])
    ]


def manifest(family: str, args: argparse.Namespace) -> None:
    from exporter import docker_runner

    out_root = Path(args.out)
    weights_dir = Path(args.weights_dir)
    folder = family_dir(out_root, family)
    contract = importlib.import_module(FAMILIES[family]["contract"])
    identity_module = importlib.import_module(FAMILIES[family]["identity"])
    keycheck_report = read_json(folder / "keycheck.json")
    download_manifest = docker_runner.manifest_checkpoints()
    image = image_record(args.image)
    environment: dict[str, Any] = {}
    files: list[dict[str, Any]] = []
    deviations = [
        "The export does not use export_all.py and the pipeline. It writes no report, no creation record, "
        "no fp16 file and no sidecar. The files are not in exports/ or build/.",
        "The weights come from a read-only mount at /weights, not from /data/pth of the image: the image "
        f"{args.image} does not hold the new weights. No image was built, pulled, tagged or pushed.",
        "The dynamic graph of the worker is kept next to the b1 file. The pipeline deletes it after "
        "specialize_batch (rtmw/export.py).",
        "Only batch 1 and fp32. These files do not verify the fp16 half of the intake rows G2 and G7 "
        "or the batch 2 and 3 values of G6. The real export must verify them.",
    ]
    for identity in select(family, args.sizes):
        work = work_dir(out_root, identity)
        export_record = read_json(work / "export.json")
        case = keycheck_report["cases"][identity.size_key]
        env_path = work / "run1" / "env.json"
        if env_path.is_file() and not environment:
            env = read_json(env_path)
            environment = {"python": env.get("python_version"), "packages": env.get("packages"), "gpu": env.get("gpu")}
        model_cfg = {"path": repo_relative(identity.model_cfg_path), "sha256": sha256_file(identity.model_cfg_path),
                     "upstream_url": identity.config_url,
                     "differs_from_upstream_clone": config_changes(case, "committed_vs_upstream")}
        if has_petrel_backend(identity):
            model_cfg["backend_args_note"] = PETREL_NOTE
        model_cfg_used = {"path": model_cfg["path"], "sha256": model_cfg["sha256"], "same_as_model_cfg": True}
        common = {
            "size_key": identity.size_key,
            "size_id": identity.model_id,
            "input_size_hw": [identity.input_height, identity.input_width],
            "precision": "fp32",
            "model_cfg": model_cfg,
            "model_cfg_used": model_cfg_used,
            "deploy_cfg": {"path": repo_relative(identity.deploy_cfg_path), "sha256": sha256_file(identity.deploy_cfg_path)},
            "checkpoint": checkpoint_record(identity, weights_dir, download_manifest, docker_runner.embedded_hash_prefix),
            "image": {"ref": image["ref"], "id": image["id"]},
            "key_check": key_summary(case),
        }
        runs = export_record["runs"]
        determinism = {
            "runs": len(runs),
            "graph_sha256": [run["sha256"] for run in runs],
            "equal": export_record["deterministic"],
            "seconds": [run["seconds"] for run in runs],
        }
        for kind in ("dynamic", "b1"):
            path = folder / (dynamic_name(identity) if kind == "dynamic" else b1_name(identity))
            record = onnx_record(path)
            model = record.pop("model")
            entry = {
                "file": path.name,
                "kind": kind,
                "batch": None if kind == "dynamic" else 1,
                "made_by": (
                    f"container: exporter/worker/export_fp32.py (mmdeploy tools/deploy.py, dynamic batch, cpu), "
                    f"run 1 of {len(runs)}"
                    if kind == "dynamic" else
                    f"host: onnx_convert.batch.specialize_batch(batch_size=1) of {dynamic_name(identity)}"
                ),
                "graph_sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                **common,
                **record,
                "determinism": determinism,
            }
            graph_keypoints = (entry["graph_facts"]["final_layer"] or {}).get("keypoints")
            entry["keypoint_count"] = {
                "identity": identity.keypoint_count,
                "graph_final_layer": graph_keypoints,
                "match": graph_keypoints == identity.keypoint_count,
            }
            if kind == "b1":
                entry["input_sha256"] = export_record["dynamic_sha256"]
                entry["contract_problems"] = contract.validate(model, identity, 1)
            else:
                entry["contract_problems"] = "not checked: the contract is for a static batch"
            files.append(entry)
            log(f"manifest {path.name}: opset {entry['opset']}, inputs {entry['inputs']}, "
                f"outputs {[(item['name'], item['shape']) for item in entry['outputs']]}")
    key_results = {case_key: case.get("result") for case_key, case in keycheck_report["cases"].items()}
    payload = {
        "manifest": "interim pose export (not a published artifact)",
        "model_id": family,
        "family_display_name": identity_module.FAMILY_DISPLAY_NAME,
        "purpose": "Only for the sidecar parity runs of the spec change proposals (user decision 2026-10-25). "
                   "The real exports come after skellytracker merges the proposals. Do not publish these files.",
        "created_utc": utc_now(),
        "plan": "plans/pose-models-PLAN.md step 2.2 (local working file)",
        "repo": repo_state(),
        "image": image,
        "checkout_image_ref": docker_runner.image_ref(),
        "container": {
            **environment,
            "torch": keycheck_report["packages"].get("torch"),
            "device": "cpu",
            "gpus": False,
            "network": "none",
            "docker_run": DOCKER_PLACEHOLDER,
        },
        "host": {"python": platform.python_version(), "onnx": onnx.__version__},
        "checks": {
            "key_check": key_results,
            "key_check_all_pass": all(value == "pass" for value in key_results.values()),
            "determinism_all_equal": all(entry["determinism"]["equal"] for entry in files),
            "backbone_files": keycheck_report["backbone_files"],
            "network": keycheck_report["network"],
            "upstream_pairs": keycheck_report["upstream_pairs"],
            "contract_b1_all_valid": all(not entry["contract_problems"] for entry in files if entry["kind"] == "b1"),
            "keypoint_count_all_match": all(entry["keypoint_count"]["match"] for entry in files),
            "all_exports_use_committed_config": all(
                entry["model_cfg_used"]["path"] == entry["model_cfg"]["path"] for entry in files),
        },
        "deviations": deviations,
        "files": files,
    }
    write_json(folder / "manifest.json", payload)
    log(f"manifest {family}: {len(files)} files, key check {key_results}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def families(args: argparse.Namespace) -> list[str]:
    return list(FAMILIES) if args.family == "all" else [args.family]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("keycheck", "export", "manifest", "all"))
    parser.add_argument("--family", default="all", choices=("all", *FAMILIES))
    parser.add_argument("--sizes", nargs="*", default=None, help="size keys; default: all sizes of the family")
    parser.add_argument("--runs", type=int, default=2, help="exports of each size for the determinism check")
    parser.add_argument("--weights-dir", required=True, help="folder with the checkpoints (mounted read-only)")
    parser.add_argument("--out", required=True, help="output root; one folder for each model_id")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be 1 or more")
    out_root = Path(args.out)
    if out_root.resolve().is_relative_to(REPO):
        raise SystemExit("--out must be outside the repository")
    out_root.mkdir(parents=True, exist_ok=True)
    if image_record(args.image)["id"] is None:
        raise SystemExit(f"the image {args.image} is not available locally. This script does not pull an image.")
    if args.command in ("keycheck", "all"):
        for family in families(args):
            keycheck(family, args)
    if args.command in ("export", "all"):
        for family in families(args):
            export(family, args)
    if args.command in ("manifest", "all"):
        for family in families(args):
            manifest(family, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
