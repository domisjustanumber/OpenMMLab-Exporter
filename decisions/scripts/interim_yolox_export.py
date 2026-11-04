"""Phase 0 probe of the YOLOX person family: container export checks before the adapter exists.

This file uses ASD-STE100 Simplified Technical English.

Purpose. ``plans/yolox-PLAN.md`` section 3.3 (approved by the user on 2026-10-28). The probe checks that
the mmpose HumanArt YOLOX configs load and export in the exporter image, and that the host NMS cut and
the batch fix work on the result. This script does not use ``export_all.py``. It does not write in
``exports/`` or ``build/``. It does not build, pull, tag or push an image. It does not call
``exporter.docker_runner.ensure_image`` or ``publish``: the published image does not hold the YOLOX
weights.

Containers. Each container runs ``docker run --rm --pull never --network none --shm-size 2g`` in the
existing image ``domscott/openmmlab-exporter:df-dcab32049439``, without ``--gpus``. The repository is
read-only at ``/repo``. The weights folder (``--weights-dir``) is read-only at ``/weights``. The folder of
this script is read-only at ``/scripts``. The output root (``--out``) is at ``/out``. The image keeps its
own weights in ``/data/pth``. The workers do not read them.

Inputs. The size table below gives the upstream config names and the checkpoints. The model configs are
the files of the mmpose clone of the image (``/root/workspace/mmpose/projects/rtmpose/yolox/humanart/``),
because the sibling ``_base_`` paths resolve only with the upstream names. The ``keycheck`` step compares
those files with the v1.3.2 copies (``--upstream-dir``). The deploy config is the repository file
``detection_onnxruntime_dynamic-640x640.py`` for all sizes. The worker sets ``input_shape`` from
``--img-h`` and ``--img-w``.

Subcommands. Run them from the repository root with ``uv run python``:

- ``keycheck``: the container worker ``interim_yolox_keycheck_worker.py``: the clone hashes, the config
  load, the ``init_cfg`` search, a strict state-dict load, the export-path load and the network check.
  The result is ``keycheck.json``.
- ``export``: for each size, the export worker ``exporter/worker/export_fp32.py`` without a change,
  ``--runs`` times (default 2): mmdeploy ``tools/deploy.py``, dynamic batch, CPU. The result is
  ``<size>/run<k>/mmdeploy.onnx`` with its logs, ``env.json`` and ``pipeline.json``.
- ``analyse``: on the host, for each size: the graph hashes of the runs, the opset, the op before the
  first ``TopK``, the unchanged ``onnx_convert.nms_cut.cut_nms``, a local copy of the planned class
  selection (``Gather`` of class 0 on axis 2), ``specialize_batch`` at 1, 2 and 3, a search for Reshape,
  Expand and Tile shape constants that start with 1, and one ONNX Runtime CPU run for each batch with
  different images in each row. The result is ``analysis.json``.
- ``all``: ``keycheck``, ``export`` and ``analyse``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3] if (Path(__file__).resolve().parents[3] / "export_all.py").exists() \
    else Path.cwd().resolve()
SCRIPTS = Path(__file__).resolve().parent
DEFAULT_IMAGE = "domscott/openmmlab-exporter:df-dcab32049439"
CLONE = "/root/workspace/mmpose/projects/rtmpose/yolox/humanart"
DEPLOY_CFG = "/repo/mmdeploy-convert/deploy_cfgs/detection_onnxruntime_dynamic-640x640.py"
NUM_HEAD_CLASSES = 80
SCORE_CLASS = 0

# size key: (upstream config name, checkpoint, input height, input width)
SIZES = {
    "n": ("yolox_nano_8xb8-300e_humanart.py", "yolox_nano_8xb8-300e_humanart-40f6f0d0.pth", 416, 416),
    "t": ("yolox_tiny_8xb8-300e_humanart.py", "yolox_tiny_8xb8-300e_humanart-6f3252f9.pth", 416, 416),
    "s": ("yolox_s_8xb8-300e_humanart.py", "yolox_s_8xb8-300e_humanart-3ef259a7.pth", 640, 640),
    "m": ("yolox_m_8xb8-300e_humanart.py", "yolox_m_8xb8-300e_humanart-c2c7a14a.pth", 640, 640),
    "l": ("yolox_l_8xb8-300e_humanart.py", "yolox_l_8xb8-300e_humanart-ce1d7a62.pth", 640, 640),
    "x": ("yolox_x_8xb8-300e_humanart.py", "yolox_x_8xb8-300e_humanart-a39d44ed.pth", 640, 640),
}
DEFAULT_SIZES = ("n", "t", "m")
BATCHES = (1, 2, 3)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def image_id(image: str) -> str | None:
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def docker_command(args: argparse.Namespace, worker: str, arguments: list[str]) -> list[str]:
    return [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--shm-size", "2g",
        "--entrypoint", "python3",
        "-e", "TZ=UTC", "-e", "PYTHONUNBUFFERED=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{REPO}:/repo:ro",
        "-v", f"{Path(args.weights_dir).resolve()}:/weights:ro",
        "-v", f"{SCRIPTS}:/scripts:ro",
        "-v", f"{Path(args.out).resolve()}:/out",
        args.image, worker, *arguments,
    ]


def run_container(command: list[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
    return {"exit_code": result.returncode, "seconds": round(time.perf_counter() - started, 1), "tail": tail}


def keycheck(args: argparse.Namespace) -> None:
    out = Path(args.out)
    cases = [{"size": size, "model_cfg": f"{CLONE}/{SIZES[size][0]}", "weights": f"/weights/{SIZES[size][1]}",
              "deploy_cfg": DEPLOY_CFG, "input_height": SIZES[size][2], "input_width": SIZES[size][3]}
             for size in args.sizes]
    write_json(out / "keycheck_job.json", {"cases": cases})
    command = docker_command(args, "/scripts/interim_yolox_keycheck_worker.py",
                             ["--job", "/out/keycheck_job.json", "--out", "/out/keycheck.json"])
    record = run_container(command, out / "logs" / "keycheck.log")
    print(f"keycheck: exit {record['exit_code']} in {record['seconds']} s")
    result = json.loads((out / "keycheck.json").read_text(encoding="utf-8"))
    upstream = {size: sha256(Path(args.upstream_dir) / f"yolox_{name}.py")
                for size, name in (("n", "nano"), ("t", "tiny"), ("s", "s"), ("m", "m"), ("l", "l"), ("x", "x"))}
    result["clone_compare"] = {
        size: {"clone": result["clone_sha256"].get(SIZES[size][0]), "upstream_v1.3.2": digest,
               "equal": result["clone_sha256"].get(SIZES[size][0]) == digest}
        for size, digest in upstream.items()
    }
    write_json(out / "keycheck.json", result)
    for size, case in result["cases"].items():
        print(f"  {size}: {case.get('result')} {case.get('error', '')}")
    print("  clone equal:", {size: value["equal"] for size, value in result["clone_compare"].items()})


def export(args: argparse.Namespace) -> None:
    out = Path(args.out)
    records: dict[str, Any] = {}
    for size in args.sizes:
        config, weights, height, width = SIZES[size]
        for run in range(1, args.runs + 1):
            folder = f"/out/{size}/run{run}"
            command = docker_command(args, "/repo/exporter/worker/export_fp32.py", [
                "--model-cfg", f"{CLONE}/{config}", "--deploy-cfg", DEPLOY_CFG, "--weights", f"/weights/{weights}",
                "--out", f"{folder}/mmdeploy.onnx", "--pipeline-out", f"{folder}/pipeline.json",
                "--env-out", f"{folder}/env.json", "--img-h", str(height), "--img-w", str(width),
            ])
            (out / size / f"run{run}").mkdir(parents=True, exist_ok=True)
            record = run_container(command, out / size / f"run{run}" / "export.log")
            records[f"{size}/run{run}"] = record
            print(f"export {size} run {run}: exit {record['exit_code']} in {record['seconds']} s")
            if record["exit_code"] != 0:
                print("\n".join(record["tail"]))
    write_json(out / "export_runs.json", records)


def select_class(cut_path: Path, dst: Path, score_class: int, head_classes: int) -> dict[str, Any]:
    """A local copy of the planned ``cut_nms(..., score_class=...)``: replace ``class_logits`` by a Gather."""
    import onnx
    from onnx import helper

    model = onnx.load(str(cut_path))
    graph = model.graph
    node = next(node for node in graph.node if list(node.output) == ["class_logits"])
    output = next(value for value in graph.output if value.name == "class_logits")
    dims = output.type.tensor_type.shape.dim
    classes = dims[2].dim_value
    if classes != head_classes:
        raise RuntimeError(f"head has {classes} classes, expected {head_classes}")
    batch = dims[0].dim_value if dims[0].HasField("dim_value") else dims[0].dim_param
    anchors = dims[1].dim_value
    graph.initializer.append(helper.make_tensor("score_class_index", onnx.TensorProto.INT64, [], [score_class]))
    graph.node.remove(node)
    graph.node.append(helper.make_node("Gather", [node.input[0], "score_class_index"], ["scores"], axis=2))
    graph.output.remove(output)
    graph.output.append(helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [batch, anchors]))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(dst))
    return {"boxes": [batch, anchors, 4], "scores": [batch, anchors], "head_classes": classes}


def shape_constants_starting_with_one(model) -> list[dict[str, Any]]:
    """Each Reshape, Expand or Tile shape input that is a constant and starts with the literal 1."""
    from onnx import numpy_helper

    constants = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attribute.t)
    found = []
    for node in model.graph.node:
        if node.op_type in ("Reshape", "Expand", "Tile") and len(node.input) > 1 and node.input[1] in constants:
            value = constants[node.input[1]].reshape(-1).tolist()
            if value and value[0] == 1:
                found.append({"op": node.op_type, "node": node.name, "shape": value})
    return found


def letterbox(path: Path, height: int, width: int):
    """The upstream test preprocess: keep-ratio resize, top-left paste on a 114 canvas, BGR, no mean or std."""
    import cv2
    import numpy as np

    image = cv2.imread(str(path))
    ratio = min(height / image.shape[0], width / image.shape[1])
    resized = cv2.resize(image, (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
                         interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas.transpose(2, 0, 1).astype(np.float32)


def analyse_size(args: argparse.Namespace, size: str) -> dict[str, Any]:
    import numpy as np
    import onnx
    import onnxruntime as ort

    sys.path.insert(0, str(REPO))
    from onnx_convert import nms_cut
    from onnx_convert.batch import specialize_batch

    out = Path(args.out) / size
    _config, _weights, height, width = SIZES[size]
    runs = sorted(out.glob("run*/mmdeploy.onnx"))
    record: dict[str, Any] = {"runs": {path.parent.name: sha256(path) for path in runs}}
    record["runs_equal"] = len(set(record["runs"].values())) == 1 and len(runs) == args.runs
    source = runs[0]
    model = onnx.load(str(source))
    record["opset"] = {entry.domain or "ai.onnx": entry.version for entry in model.opset_import}
    record["ir_version"] = model.ir_version
    record["input"] = [[d.dim_param or d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]]
    nodes = list(model.graph.node)
    producer = {name: node for node in nodes for name in node.output}
    topk = next(node for node in nodes if node.op_type == "TopK")
    chain, name = [], topk.input[0]
    for _ in range(3):
        node = producer.get(name)
        if node is None:
            break
        chain.append(node.op_type)
        name = node.input[0]
    record["before_first_topk"] = chain
    record["squeeze_before_topk"] = chain[:1] == ["Squeeze"]
    record["op_counts"] = {op: sum(1 for node in nodes if node.op_type == op)
                           for op in ("TopK", "NonMaxSuppression", "ReduceMax", "Squeeze", "Mul", "Sigmoid", "Exp")}

    cut = out / "cut.onnx"
    try:
        record["cut_unchanged"] = {"outputs": nms_cut.cut_nms(source, cut), "sha256": sha256(cut)}
    except nms_cut.NmsCutError as error:
        record["cut_unchanged"] = {"error": str(error)}
        return record
    selected = out / "cut_class0.onnx"
    record["cut_class0"] = select_class(cut, selected, SCORE_CLASS, NUM_HEAD_CLASSES)
    record["cut_class0"]["sha256"] = sha256(selected)

    ort.preload_dlls()  # D13
    images = [letterbox(path, height, width) for path in args.images]
    full = ort.InferenceSession(str(cut), providers=["CPUExecutionProvider"])
    reference: list[dict[str, np.ndarray]] = []
    stats = []
    batches: dict[str, Any] = {}
    for batch in BATCHES:
        fixed = out / f"b{batch}.onnx"
        specialize_batch(selected, fixed, batch)
        fixed_model = onnx.load(str(fixed))
        onnx.checker.check_model(fixed_model, full_check=True)
        session = ort.InferenceSession(str(fixed), providers=["CPUExecutionProvider"])
        rows = [images[index % len(images)] for index in range(batch)]
        boxes, scores = session.run(["boxes", "scores"], {"input": np.stack(rows)})
        entry: dict[str, Any] = {
            "declared": {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
                         for value in fixed_model.graph.output},
            "returned": {"boxes": list(boxes.shape), "scores": list(scores.shape)},
            "shape_constants_starting_with_1": shape_constants_starting_with_one(fixed_model),
        }
        entry["returned_ok"] = entry["returned"] == {"boxes": [batch, boxes.shape[1], 4], "scores": [batch, boxes.shape[1]]}
        if batch == 1:
            for image in images:
                b, s = session.run(["boxes", "scores"], {"input": image[None]})
                reference.append({"boxes": b[0], "scores": s[0]})
                logits = full.run(["class_logits"], {"input": image[None]})[0][0]
                top = logits.max(axis=1)
                keep = top >= 0.3
                stats.append({
                    "anchors_score0_ge_0.3": int((s[0] >= 0.3).sum()),
                    "anchors_max_ge_0.3": int(keep.sum()),
                    "anchors_max_ge_0.3_where_class0_not_top": int((logits[keep].argmax(axis=1) != 0).sum()),
                    "max_score0": float(s[0].max()),
                })
        entry["max_abs_diff_vs_b1"] = {
            "boxes": float(max(np.abs(boxes[row] - reference[row % len(images)]["boxes"]).max() for row in range(batch))),
            "scores": float(max(np.abs(scores[row] - reference[row % len(images)]["scores"]).max() for row in range(batch))),
        }
        batches[str(batch)] = entry
    record["batches"] = batches
    record["images"] = {path.name: stat for path, stat in zip(args.images, stats)}
    return record


def analyse(args: argparse.Namespace) -> None:
    result = {size: analyse_size(args, size) for size in args.sizes}
    write_json(Path(args.out) / "analysis.json", result)
    for size, record in result.items():
        print(f"{size}: runs_equal={record['runs_equal']} opset={record['opset']} chain={record['before_first_topk']} "
              f"cut={record['cut_unchanged']} class0={record.get('cut_class0')}")
        for batch, entry in record.get("batches", {}).items():
            print(f"  b{batch}: returned={entry['returned']} ok={entry['returned_ok']} diff={entry['max_abs_diff_vs_b1']} "
                  f"const1={entry['shape_constants_starting_with_1']}")
        print("  images:", record.get("images"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("keycheck", "export", "analyse", "all"))
    parser.add_argument("--sizes", nargs="*", default=list(DEFAULT_SIZES), choices=list(SIZES))
    parser.add_argument("--runs", type=int, default=2, help="exports of each size for the determinism check")
    parser.add_argument("--weights-dir", required=True, help="folder with the checkpoints (mounted read-only)")
    parser.add_argument("--upstream-dir", required=True, help="folder with the v1.3.2 configs yolox_<size>.py")
    parser.add_argument("--images", nargs="+", type=Path, required=True, help="images for the batch rows")
    parser.add_argument("--out", required=True, help="output root, outside the repository")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    args = parser.parse_args()
    out_root = Path(args.out).resolve()
    if out_root.is_relative_to(REPO):
        raise SystemExit("--out must be outside the repository")
    out_root.mkdir(parents=True, exist_ok=True)
    if args.command in ("keycheck", "export", "all") and image_id(args.image) is None:
        raise SystemExit(f"the image {args.image} is not available locally. This script does not pull an image.")
    if args.command in ("keycheck", "all"):
        keycheck(args)
    if args.command in ("export", "all"):
        export(args)
    if args.command in ("analyse", "all"):
        analyse(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
