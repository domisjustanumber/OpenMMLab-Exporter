"""Measure the RTMW raw score and visibility at every point for the persons of the wrist-gate study.

This script uses ASD-STE100 Simplified Technical English.

It crops each person of ``subset.json`` (``rtmw_wrist_gate_data.py``) from its GT box with its own
copy of the mmpose rotation-0 top-down affine (padding 1.25, aspect fix). It runs the ten static
batch-3 RTMW artifacts (five sizes, fp32 and fp16), one session at a time. Flip test is off. For
each person and each of the 133 points it keeps:

- ``score``: the smaller of the two raw SimCC peaks (no softmax).
- ``vis``: for each axis the softmax peak of ``(simcc * beta) * sigma``, then the smaller of the two,
  with ``beta`` 150.0 and the size's own config ``sigma``. The script computes it for all five sizes.

It also keeps the crop check: the body point error over the box long side (labelled points only).

Command::

    uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py \
        --subset <dir>/subset.json --coco-root <path>/_datasets/coco_data/coco_val2017 \
        --artifacts-dir <checkout>/exports/detectors/keypoint_detectors/rtmw \
        --provider tensorrt_rtx --cache-root <dir>/cache --out <dir>/rtmw

Options:

- ``--provider``: ``tensorrt_rtx`` or ``cuda``. The script refuses the CPU (AGENTS.md section 6).
- ``--persons parity``: only the ``parity_ann_ids`` of the subset (the provider parity gate).
- ``--limit N``: only the first N persons (smoke run).
- ``--models``: a comma list of tags such as ``m_fp32,x-384_fp16``. The default is all ten.
- ``--probe``: no measurement. For each model, check the node placement: a session with
  ``session.disable_cpu_ep_fallback = 1``, and an ONNX Runtime profile that gives the provider of
  each node. It also measures the cold and the warm session create time.

The artifacts: the new ids ``wholebody133/rtmw-wholebody133-<size>_b3_<precision>.onnx`` when they
exist, else the old ids ``wholebody/rtmw-wholebody-<size>_b3_<precision>.onnx`` (the same weights).

Outputs (in ``--out``): ``values_rtmw.npz`` (``ann_ids``, and for each tag ``<tag>|score``,
``<tag>|vis`` with shape ``[N, 133]`` and ``<tag>|err`` with shape ``[N, 17]``) and ``meta.json`` (the
model files and their SHA-256, the session fields, the provider evidence, the timings, the versions).
With ``--probe``: ``probe.json``.

Every session comes from ``onnx_runtime.session.create_session``, which calls
``ort.preload_dlls()`` first. The probe session is built the same way.

Decision entry: ``notes/decisions/<NNNN>-rtmw-wrist-gate.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onnx_runtime.providers import provider_options, resolve_provider, sanitize_provider_options  # noqa: E402
from onnx_runtime.session import create_session, preload_dlls  # noqa: E402
from pipeline.devices import loaded_libraries  # noqa: E402

SIZES = ("m", "l-256", "x-256", "l-384", "x-384")
PRECISIONS = ("fp32", "fp16")
BATCH = 3
BETA = 150.0
SPLIT_RATIO = 2.0
PADDING = 1.25
INPUT_HW = {256: (256, 192), 384: (384, 288)}
# The config sigma of each input height, (x, y) (rtmw-*-256x192.py:50, rtmw-*-384x288.py:51).
SIGMA = {256: (4.9, 5.66), 384: (6.0, 6.93)}
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def height(size: str) -> int:
    return 384 if size.endswith("384") else 256


def artifact(artifacts_dir: Path, size: str, precision: str) -> Path:
    for folder, family in (("wholebody133", "rtmw-wholebody133"), ("wholebody", "rtmw-wholebody")):
        path = artifacts_dir / folder / f"{family}-{size}_b{BATCH}_{precision}.onnx"
        if path.is_file():
            return path
    raise FileNotFoundError(f"no b{BATCH} {precision} artifact for {size} in {artifacts_dir}")


def warp_matrix(center: np.ndarray, scale: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    src_dir = np.array([0.0, scale[0] * -0.5])
    dst_dir = np.array([0.0, out_w * -0.5])
    src = np.zeros((3, 2), np.float32)
    dst = np.zeros((3, 2), np.float32)
    src[0] = center
    src[1] = center + src_dir
    dst[0] = [out_w * 0.5, out_h * 0.5]
    dst[1] = dst[0] + dst_dir

    def third(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = a - b
        return b + np.r_[-d[1], d[0]]

    src[2] = third(src[0], src[1])
    dst[2] = third(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def crop_box(box: list[float], out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = box
    center = np.array([x + w * 0.5, y + h * 0.5], np.float32)
    bw, bh = w * PADDING, h * PADDING
    aspect = out_w / out_h
    scale = np.array([bw, bw / aspect] if bw > bh * aspect else [bh * aspect, bh], np.float32)
    return center, scale


def make_crops(persons: list[dict], images_dir: Path, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the RGB uint8 crops [N, H, W, 3], the centers and the scales of one input size."""
    out_h, out_w = INPUT_HW[h]
    crops = np.zeros((len(persons), out_h, out_w, 3), np.uint8)
    centers = np.zeros((len(persons), 2), np.float32)
    scales = np.zeros((len(persons), 2), np.float32)
    image, name = None, None
    for i, person in enumerate(persons):
        if person["file_name"] != name:
            name = person["file_name"]
            image = cv2.imread(str(images_dir / name), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(images_dir / name)
        center, scale = crop_box(person["bbox"], out_w, out_h)
        warped = cv2.warpAffine(image, warp_matrix(center, scale, out_w, out_h), (out_w, out_h), flags=cv2.INTER_LINEAR)
        crops[i] = warped[..., ::-1]
        centers[i], scales[i] = center, scale
    return crops, centers, scales


def normalize(crops: np.ndarray) -> np.ndarray:
    return ((crops.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2).copy()


def softmax_peak(values: np.ndarray) -> np.ndarray:
    values = values - values.max(-1, keepdims=True)
    exp = np.exp(values)
    return (exp / exp.sum(-1, keepdims=True)).max(-1)


def visibility(sx: np.ndarray, sy: np.ndarray, sigma: tuple[float, float]) -> np.ndarray:
    sx = sx.astype(np.float64)
    sy = sy.astype(np.float64)
    return np.minimum(softmax_peak((sx * BETA) * sigma[0]), softmax_peak((sy * BETA) * sigma[1]))


def crop_error(sx: np.ndarray, sy: np.ndarray, centers: np.ndarray, scales: np.ndarray,
               persons: list[dict], out_w: int, out_h: int) -> np.ndarray:
    kp = np.stack([sx[:, :17].argmax(-1), sy[:, :17].argmax(-1)], -1) / SPLIT_RATIO
    kp = kp / np.array([out_w, out_h]) * scales[:, None] + centers[:, None] - 0.5 * scales[:, None]
    gt = np.array([p["keypoints"] for p in persons], np.float64).reshape(len(persons), 17, 3)
    long_side = np.array([max(p["bbox"][2], p["bbox"][3]) for p in persons])[:, None]
    err = np.linalg.norm(kp - gt[..., :2], axis=-1) / long_side
    err[gt[..., 2] == 0] = np.nan
    return err.astype(np.float32)


def ort_versions() -> dict[str, str]:
    import onnxruntime as ort

    versions = {"python": platform.python_version(), "onnxruntime": ort.__version__,
                "numpy": np.__version__, "opencv": cv2.__version__}
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as plugin

        versions["onnxruntime_ep_nv_tensorrt_rtx"] = getattr(plugin, "__version__", "unknown")
    except ImportError:
        pass
    return versions


def cuda_device() -> dict:
    from skellybench.probes import local

    devices = local.cuda_devices() or []
    return next((dict(d) for d in devices if int(d.get("cuda_index", -1)) == 0), {})


def measure_model(path: Path, h: int, args: argparse.Namespace, crops: np.ndarray, centers: np.ndarray,
                  scales: np.ndarray, persons: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
    out_h, out_w = INPUT_HW[h]
    bundle = create_session(path, provider=args.provider, batch_size=BATCH, cache_root=args.cache_root)
    libraries = loaded_libraries(args.provider)
    n = len(crops)
    sx_all = sy_all = None
    batch_ms = []
    for start in range(0, n, BATCH):
        idx = list(range(start, min(start + BATCH, n)))
        idx += [idx[-1]] * (BATCH - len(idx))
        x = normalize(crops[idx])
        t0 = time.perf_counter()
        sx, sy = bundle.session.run(None, {bundle.input_name: x})
        batch_ms.append((time.perf_counter() - t0) * 1000.0)
        if sx_all is None:
            sx_all = np.zeros((n, *sx.shape[1:]), np.float32)
            sy_all = np.zeros((n, *sy.shape[1:]), np.float32)
        keep = min(BATCH, n - start)
        sx_all[start:start + keep] = sx[:keep]
        sy_all[start:start + keep] = sy[:keep]
    values = {
        "score": np.minimum(sx_all.max(-1), sy_all.max(-1)).astype(np.float32),
        "vis": np.concatenate([visibility(sx_all[i:i + 256], sy_all[i:i + 256], SIGMA[h])
                               for i in range(0, n, 256)]).astype(np.float32),
        "err": crop_error(sx_all, sy_all, centers, scales, persons, out_w, out_h),
    }
    ms = np.array(batch_ms[1:] or batch_ms)
    meta = {
        "ep_name": bundle.ep_name,
        "providers": bundle.providers,
        "provider_options": sanitize_provider_options(bundle.provider_options),
        "create_ms": bundle.create_ms,
        "first_inference_ms": bundle.first_inference_ms,
        "library_path": bundle.library_path,
        "registration_name": bundle.registration_name,
        "loaded_libraries": libraries,
        "batches": len(batch_ms),
        "run_ms_median": float(np.median(ms)),
        "run_ms_mean": float(ms.mean()),
        "ms_per_crop_median": float(np.median(ms) / BATCH),
        "crop_err_median": float(np.nanmedian(values["err"])),
    }
    del bundle
    return values, meta


def probe_model(path: Path, h: int, args: argparse.Namespace) -> dict:
    """Placement probe: no CPU fallback, plus an ORT profile of the node providers."""
    import onnxruntime as ort

    preload_dlls(ort)
    result: dict = {}
    cold = create_session(path, provider=args.provider, batch_size=BATCH, cache_root=args.cache_root)
    result["create_ms_first"] = cold.create_ms
    del cold
    warm = create_session(path, provider=args.provider, batch_size=BATCH, cache_root=args.cache_root)
    result["create_ms_second"] = warm.create_ms
    del warm

    info = resolve_provider(args.provider, ort_module=ort)
    options = provider_options(args.provider, batch_size=BATCH, cache_root=args.cache_root)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.enable_profiling = True
    so.profile_file_prefix = str(args.out / f"profile_{path.stem}")
    ep_name = info.ep_name
    if args.provider == "tensorrt_rtx":
        devices = [d for d in ort.get_ep_devices() if str(getattr(d, "ep_name", None)) == ep_name]
        so.add_provider_for_devices(devices, options)
        providers = None
    else:
        providers = [(ep_name, options)]
    try:
        session = ort.InferenceSession(str(path), sess_options=so, providers=providers) if providers \
            else ort.InferenceSession(str(path), sess_options=so)
    except Exception as error:  # noqa: BLE001 - the probe records any creation failure
        result["no_cpu_fallback"] = {"created": False, "error": f"{type(error).__name__}: {error}"}
        return result
    result["no_cpu_fallback"] = {"created": True, "providers": list(session.get_providers())}
    x = np.zeros((BATCH, 3, *INPUT_HW[h]), np.float32)
    for _ in range(3):
        session.run(None, {session.get_inputs()[0].name: x})
    events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
    placement = Counter()
    for event in events:
        node_args = event.get("args", {})
        if event.get("cat") == "Node" and "provider" in node_args and event["name"].endswith("_kernel_time"):
            placement[(node_args["op_name"], node_args["provider"])] += 1
    result["profile_nodes"] = [{"op": op, "provider": prov, "events": n} for (op, prov), n in sorted(placement.items())]
    result["cpu_nodes"] = sorted({op for (op, prov) in placement if prov.startswith("CPU")})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--provider", choices=("tensorrt_rtx", "cuda"), required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--persons", choices=("all", "parity"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tags = [f"{s}_{p}" for s in SIZES for p in PRECISIONS]
    if args.models:
        wanted = args.models.split(",")
        unknown = sorted(set(wanted) - set(tags))
        if unknown:
            raise SystemExit(f"unknown model tags: {unknown}")
        tags = [t for t in tags if t in wanted]
    paths = {t: artifact(args.artifacts_dir, *t.split("_")) for t in tags}
    files = {t: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for t, p in paths.items()}

    if args.probe:
        probe = {"provider": args.provider, "versions": ort_versions(), "files": files, "models": {}}
        for tag, path in paths.items():
            probe["models"][tag] = probe_model(path, height(tag.split("_")[0]), args)
            print(tag, json.dumps({k: v for k, v in probe["models"][tag].items() if k != "profile_nodes"}), flush=True)
        (args.out / "probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
        return

    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    persons = subset["persons"]
    if args.persons == "parity":
        keep = set(subset["parity_ann_ids"])
        persons = [p for p in persons if p["ann_id"] in keep]
    if args.limit is not None:
        persons = persons[:args.limit]
    images_dir = args.coco_root / "coco" / "images" / "val2017"

    started = time.time()
    meta = {"provider": args.provider, "persons": len(persons), "subset_source_sha256": subset["source_sha256"],
            "batch": BATCH, "beta": BETA, "sigma": {str(k): v for k, v in SIGMA.items()}, "padding": PADDING,
            "versions": ort_versions(), "cuda_device_0": cuda_device(), "files": files, "models": {}}
    out: dict[str, np.ndarray] = {"ann_ids": np.array([p["ann_id"] for p in persons], np.int64)}
    for h in (256, 384):
        group = [t for t in tags if height(t.split("_")[0]) == h]
        if not group:
            continue
        t0 = time.time()
        crops, centers, scales = make_crops(persons, images_dir, h)
        print(f"crops {h}: {len(crops)} in {time.time() - t0:.0f}s", flush=True)
        for tag in group:
            t0 = time.time()
            values, model_meta = measure_model(paths[tag], h, args, crops, centers, scales, persons)
            model_meta["wall_s"] = time.time() - t0
            for key, array in values.items():
                out[f"{tag}|{key}"] = array
            meta["models"][tag] = model_meta
            print(tag, json.dumps({k: model_meta[k] for k in ("ep_name", "create_ms", "ms_per_crop_median",
                                                              "crop_err_median", "wall_s")}), flush=True)
        del crops
    meta["wall_s"] = time.time() - started
    np.savez_compressed(args.out / "values_rtmw.npz", **out)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("done", len(persons), "persons", f"{meta['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
