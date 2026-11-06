"""Compare the host decoder and normalizer of a base commit with the working tree (decision H1EF).

This script uses ASD-STE100 Simplified Technical English.

Purpose: the script shows that the new ``onnx_runtime`` code gives bit-identical results to the
code of a base commit for the decode and the normalization that the existing callers use. It
compares these items:

- ``onnx_runtime.preprocess.make_normalizer``: the modes ``imagenet_bgr``, ``imagenet_rgb`` and
  ``none`` with the color formats ``bgr`` and ``rgb``, the defaults, the host ImageNet names with an
  unknown color format, and the C-contiguous flag. The canvases are 320 x 320, 640 x 480, 1 x 7 and
  a 64 x 96 copy of a reversed view. It also compares ``preprocess_batch`` with ``imagenet_bgr`` and
  ``none``, and it makes sure that ``("bogus", "bgr")`` and ``("none", "xyz")`` stay errors.
- ``onnx_runtime.decode_nms.NmsDecoder`` with ``score_rank=2``: the rtmdet-person
  ``decode_params()`` at 320 (batch 3, 2100 anchors) and 640 (batch 2, 8400 anchors), and the
  yolox-person decode block (640, batch 2, 8400 anchors). Each block runs with the confidence
  thresholds 0.0, ``None`` and 0.3, the tie modes ``none``, ``fp16``, ``coarse`` and ``dup``, and the
  metas ``top_left``, ``center`` (both ``LetterboxMeta``) and ``tuple`` (6-tuple).
- ``pipeline.decoders.build_decoder`` with the rtmdet-person ``onnx_decode`` against the base
  ``NmsDecoder`` (batch 3, 8400 anchors, fp16 ties).

A check compares the dtype, the shape and the values with ``np.array_equal``. Each decoder check
compares the boxes, the scores and the class ids of each image.

The script also runs class scores ``[B, Q, C]`` (``score_rank=3``) with and without ties. No family
uses this layout. Decision H1EF changes its tie order on purpose. The script reports the images that
differ, but they do not cause a failure.

Inputs: the script makes all inputs from ``np.random.default_rng(20261106)``. It reads no files
other than the source of the base commit. It writes nothing to the repository. It writes the base
modules to a temporary folder and removes the folder at the end.

Method: the script reads ``decode_nms.py``, ``preprocess.py``, ``session.py`` and ``providers.py``
of ``onnx_runtime`` at ``--base`` with ``git show``. It writes them into the temporary package
``onnx_runtime_base`` with an empty ``__init__.py``. Then it imports the new modules from the
working tree.

Providers: the decoders run on ``cpu`` and on ``cuda``. The script calls ``ort.preload_dlls()``
first. When ``CUDAExecutionProvider`` is not available, the script reports CUDA as not run.

Exit status: 0 when all checks are equal. 1 when one or more checks differ.

Environment of the H1EF run: Windows, Python 3.14.2, NumPy 2.5.4, onnxruntime-gpu 1.31.0,
RTX 3070.

Usage: uv run python decisions/scripts/host_decoder_regression_check.py [--base 344fd8f]
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE_PACKAGE = "onnx_runtime_base"
BASE_FILES = ("decode_nms", "preprocess", "session", "providers")
SEED = 20261106


class Checks:
    """Count the checks for each group and keep the failures."""

    def __init__(self) -> None:
        self.count: Counter[str] = Counter()
        self.failures: list[str] = []

    def same(self, group, a, b, what):
        import numpy as np

        self.count[group] += 1
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            self.failures.append(f"{what}: dtype {a.dtype}/{b.dtype} shape {a.shape}/{b.shape}")

    def fail(self, group, what):
        self.count[group] += 1
        self.failures.append(what)


def write_base_package(base: str, folder: Path) -> str:
    """Write the base modules into ``folder/onnx_runtime_base``. Return the full commit SHA."""
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{base}^{{commit}}"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout.strip()
    package = folder / BASE_PACKAGE
    package.mkdir()
    (package / "__init__.py").write_text('"""Base copy of onnx_runtime for the regression check."""\n')
    for name in BASE_FILES:
        source = subprocess.run(
            ["git", "show", f"{sha}:onnx_runtime/{name}.py"], cwd=REPO, capture_output=True, check=True,
        ).stdout
        (package / f"{name}.py").write_bytes(source)
    return sha


def cuda_status() -> tuple[bool, str]:
    import onnxruntime as ort

    ort.preload_dlls()
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return True, "available"
    return False, f"CUDAExecutionProvider not in {available}"


def make_inputs(np, rng, batch, anchors, side, tie_mode):
    centres = rng.uniform(0, side, (batch, anchors, 2)).astype(np.float32)
    # Many small clusters, so that the NMS suppresses many boxes.
    half = anchors // 2
    centres[:, half:] = centres[:, : anchors - half] + rng.normal(0, 3, (batch, anchors - half, 2))
    wh = rng.uniform(4, side / 3, (batch, anchors, 2)).astype(np.float32)
    boxes = np.concatenate([centres - wh / 2, centres + wh / 2], -1).astype(np.float32)  # partly outside
    logits = rng.normal(-3, 2.5, (batch, anchors))
    scores = (1 / (1 + np.exp(-logits))).astype(np.float32)
    if tie_mode == "fp16":
        scores = scores.astype(np.float16).astype(np.float32)
    elif tie_mode == "coarse":
        scores = (np.round(scores * 50) / 50).astype(np.float32)
    elif tie_mode == "dup":  # exact duplicate boxes and scores
        boxes[:, 1::2] = boxes[:, 0::2]
        scores[:, 1::2] = scores[:, 0::2]
    return np.ascontiguousarray(boxes), np.ascontiguousarray(scores)


def metas_for(new_pp, rng, batch, side, kind):
    out = []
    for _ in range(batch):
        src_w, src_h = int(rng.integers(100, 2000)), int(rng.integers(100, 2000))
        scale = min(side / src_w, side / src_h)
        new_w, new_h = int(src_w * scale + 0.5), int(src_h * scale + 0.5)
        left, top = (0, 0) if kind != "center" else ((side - new_w) // 2, (side - new_h) // 2)
        values = (left, top, new_w, new_h, src_w, src_h)
        out.append(new_pp.LetterboxMeta(*values) if kind != "tuple" else values)
    return out


def compare_decoders(ctx, block, label, provider, side, anchors, batch=3):
    np, old_dn, new_dn, new_pp, rng, checks = ctx["np"], ctx["old_dn"], ctx["new_dn"], ctx["new_pp"], ctx["rng"], ctx["checks"]
    group = f"decoder {provider}"
    for conf in (0.0, None, 0.3):
        old = old_dn.NmsDecoder(block, score_rank=2, confidence_threshold=conf, provider=provider)
        new = new_dn.NmsDecoder(block, score_rank=2, confidence_threshold=conf, provider=provider)
        for tie_mode in ("none", "fp16", "coarse", "dup"):
            for kind in ("top_left", "center", "tuple"):
                boxes, scores = make_inputs(np, rng, batch, anchors, side, tie_mode)
                metas = metas_for(new_pp, rng, batch, side, kind)
                ro = old(boxes, scores, [tuple(m) for m in metas])
                rn = new(boxes, scores, metas)
                checks.same(group, len(ro), len(rn), f"{label} {provider} n")
                for i, (a, b) in enumerate(zip(ro, rn)):
                    for j, name in enumerate(("boxes", "scores", "classes")):
                        checks.same(group, a[j], b[j], f"{label} {provider} conf={conf} {tie_mode} {kind} img{i} {name}")


def compare_rank3(ctx, provider) -> list[str]:
    """Class scores [B, Q, C] with no class mapping. No caller uses them. Report the differences only."""
    np, old_dn, new_dn, new_pp, rng = ctx["np"], ctx["old_dn"], ctx["new_dn"], ctx["new_pp"], ctx["rng"]
    block = {"selection": "nms", "boxes_output": "boxes", "scores_output": "scores",
             "nms": {"iou_threshold": 0.5, "score_threshold": 0.05, "post_nms_top_k": 50},
             "confidence_threshold_default": 0.0}
    old = old_dn.NmsDecoder(block, score_rank=3, provider=provider)
    new = new_dn.NmsDecoder(block, score_rank=3, provider=provider)
    lines = []
    for tie in (False, True):
        boxes, _ = make_inputs(np, rng, 2, 400, 320, "none")
        scores = rng.uniform(0, 1, (2, 400, 4)).astype(np.float32)
        if tie:
            scores = (np.round(scores * 10) / 10).astype(np.float32)
        metas = metas_for(new_pp, rng, 2, 320, "tuple")
        for k, (a, b) in enumerate(zip(old(boxes, scores, metas), new(boxes, scores, metas))):
            equal = all(np.array_equal(x, y) and np.asarray(x).dtype == np.asarray(y).dtype for x, y in zip(a, b))
            if not equal:
                same_set = sorted(map(tuple, np.c_[a[0], a[1], a[2]].tolist())) == sorted(
                    map(tuple, np.c_[b[0], b[1], b[2]].tolist()))
                lines.append(f"tie={tie} img{k}: differs (same multiset: {same_set}, rows {len(a[1])}/{len(b[1])})")
    return lines


def compare_pipeline(ctx, provider):
    """pipeline.decoders.build_decoder with the rtmdet-person onnx_decode against the base NmsDecoder."""
    np, old_dn, new_pp, rng, checks = ctx["np"], ctx["old_dn"], ctx["new_pp"], ctx["rng"], ctx["checks"]
    from pipeline.decoders import build_decoder
    from rtmdet_person.model_report import decode_params

    group = f"pipeline {provider}"
    dec = build_decoder({"key": "nms_boxes_scores", "params": decode_params()}, provider=provider,
                        output_ranks={"boxes": 3, "scores": 2}, confidence_threshold=0.0)
    old = old_dn.NmsDecoder(decode_params(), score_rank=2, confidence_threshold=0.0, provider=provider)
    boxes, scores = make_inputs(np, rng, 3, 8400, 640, "fp16")
    metas = metas_for(new_pp, rng, 3, 640, "top_left")
    for i, (a, b) in enumerate(zip(old(boxes, scores, [tuple(m) for m in metas]),
                                   dec({"boxes": boxes, "scores": scores}, metas))):
        for j in range(3):
            checks.same(group, a[j], b[j], f"pipeline {provider} img{i} f{j}")


def compare_normalizer(ctx):
    np, old_pp, new_pp, rng, checks = ctx["np"], ctx["old_pp"], ctx["new_pp"], ctx["rng"], ctx["checks"]
    group = "normalizer"
    canvases = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((320, 320), (640, 480), (1, 7))]
    canvases.append(np.ascontiguousarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)[:, ::-1]))
    for mode in ("imagenet_bgr", "imagenet_rgb", "none"):
        for color in ("bgr", "rgb"):
            o, n = old_pp.make_normalizer(mode, color), new_pp.make_normalizer(mode, color)
            for k, c in enumerate(canvases):
                a, b = o(c), n(c)
                checks.same(group, a, b, f"normalizer {mode}/{color} canvas{k}")
                checks.same(group, a.flags["C_CONTIGUOUS"], b.flags["C_CONTIGUOUS"], f"normalizer {mode}/{color} contig")
    for k, c in enumerate(canvases):
        checks.same(group, old_pp.make_normalizer()(c), new_pp.make_normalizer()(c), f"normalizer default canvas{k}")
    # Unknown color formats with the host ImageNet names: the base code ignored them.
    for mode in ("imagenet_bgr", "imagenet_rgb"):
        checks.same(group, old_pp.make_normalizer(mode, "xyz")(canvases[0]),
                    new_pp.make_normalizer(mode, "xyz")(canvases[0]), f"normalizer {mode}/xyz")
    # preprocess_batch end to end.
    images = [rng.integers(0, 256, (int(rng.integers(50, 900)), int(rng.integers(50, 900)), 3), dtype=np.uint8)
              for _ in range(3)]
    for mode in ("imagenet_bgr", "none"):
        a = old_pp.preprocess_batch(images, (320, 320), normalization=mode)
        b = new_pp.preprocess_batch(images, (320, 320), normalization=mode)
        checks.same(group, a[0], b[0], f"preprocess_batch {mode} tensor")
        checks.same(group, np.asarray(a[1]), np.asarray(b[1]), f"preprocess_batch {mode} metas")
    # The errors of the base code stay errors.
    for args in (("bogus", "bgr"), ("none", "xyz")):
        for label, mod in (("base", old_pp), ("new", new_pp)):
            try:
                mod.make_normalizer(*args)
            except ValueError:
                checks.count[group] += 1
            else:
                checks.fail(group, f"{label} make_normalizer accepted {args}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="344fd8f",
                        help="commit of the base onnx_runtime code (default: 344fd8f)")
    args = parser.parse_args()

    sys.path.insert(0, str(REPO))
    with tempfile.TemporaryDirectory(prefix="host_decoder_regression_") as folder:
        sha = write_base_package(args.base, Path(folder))
        sys.path.insert(0, folder)

        import numpy as np
        import onnxruntime as ort

        old_dn = importlib.import_module(f"{BASE_PACKAGE}.decode_nms")
        old_pp = importlib.import_module(f"{BASE_PACKAGE}.preprocess")
        from onnx_runtime import decode_nms as new_dn
        from onnx_runtime import preprocess as new_pp
        from rtmdet_person.model_report import decode_params
        from yolox_person.sidecar import _decode_block

        for module in (new_dn, new_pp):
            if not Path(module.__file__).resolve().is_relative_to(REPO):
                raise SystemExit(f"{module.__name__} is not from the working tree: {module.__file__}")

        checks = Checks()
        ctx = {"np": np, "old_dn": old_dn, "old_pp": old_pp, "new_dn": new_dn, "new_pp": new_pp,
               "rng": np.random.default_rng(SEED), "checks": checks}
        cuda_ok, cuda_reason = cuda_status()
        rank3: dict[str, list[str]] = {}
        not_run: dict[str, str] = {}

        compare_normalizer(ctx)
        for provider in ("cpu", "cuda"):
            if provider == "cuda" and not cuda_ok:
                not_run[provider] = cuda_reason
                continue
            compare_decoders(ctx, decode_params(), "rtmdet320", provider, 320, 2100)
            compare_decoders(ctx, decode_params(), "rtmdet640", provider, 640, 8400, batch=2)
            compare_decoders(ctx, _decode_block(), "yolox640", provider, 640, 8400, batch=2)
            compare_pipeline(ctx, provider)
            rank3[provider] = compare_rank3(ctx, provider)

    print(f"base: {sha} (onnx_runtime/{', '.join(f + '.py' for f in BASE_FILES)})")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, onnxruntime {ort.__version__}")
    for group in sorted(checks.count):
        print(f"{group}: {checks.count[group]} checks")
    for provider, reason in not_run.items():
        print(f"decoder {provider}: not run ({reason})")
    for provider, lines in rank3.items():
        print(f"rank3 {provider} (expected tie-order change, not a failure): {len(lines)} image(s) differ")
        for line in lines:
            print(f"  {line}")
    print(f"checks: {sum(checks.count.values())}, failures: {len(checks.failures)}")
    for line in checks.failures[:40]:
        print("FAIL", line)
    return 1 if checks.failures else 0


if __name__ == "__main__":
    sys.exit(main())
