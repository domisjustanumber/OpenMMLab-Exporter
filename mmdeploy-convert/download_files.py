"""Fetch the model checkpoints this pipeline exports — the only network step.

The checkpoints are baked into the openmmlab-exporter image (see
``exporter/docker_runner.py``) because the upstream OpenMMLab download server may
not stay available, so the image — not this checkout — is the weights root. That
leaves this script exactly one job, run only by hand:

    python mmdeploy-convert/download_files.py            fetch whatever is missing
    python mmdeploy-convert/download_files.py --verify    report only; downloads nothing

Downloads are checked against the sha256 prefix OpenMMLab embeds in each
filename, so a truncated or substituted file is rejected rather than baked into
an image.

COCO val2017 is deliberately *not* handled here: it lives in the shared dataset
root outside this checkout (``../_datasets/coco_data/coco_val2017``) and is fetched by
Ultralytics-Exporter's ``yolo_coco_dataset.py``. A second downloader writing into
``mmdeploy-convert/data/coco/`` only produced a directory nothing read.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PTH_DIR = SCRIPT_DIR / "pth"

CHECKPOINTS = {
    "rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth",
    "rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth",
    "rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth",
    "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth",
    "rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth",
    "rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth",
    "rtmdet_x_p6_4xb8-300e_coco-bf32be58.pth": "https://github.com/orange0-jp/orange-weights/releases/download/v0.1.0rtmdet-p6/rtmdet_x_p6_4xb8-300e_coco-bf32be58.pth",
    "rtmdet_l_convnext_b_4xb32-100e_coco-d4731b3d.pth": "https://github.com/orange0-jp/orange-weights/releases/download/v0.1.0rtmdet-swin-convnext/rtmdet_l_convnext_b_4xb32-100e_coco-d4731b3d.pth",
    "rtmdet_l_swin_b_4xb32-100e_coco-0828ce5d.pth": "https://github.com/orange0-jp/orange-weights/releases/download/v0.1.0rtmdet-swin-convnext/rtmdet_l_swin_b_4xb32-100e_coco-0828ce5d.pth",
    "rtmdet_l_swin_b_p6_4xb16-100e_coco-a1486b6f.pth": "https://github.com/orange0-jp/orange-weights/releases/download/v0.1.0rtmdet-swin-convnext/rtmdet_l_swin_b_p6_4xb16-100e_coco-a1486b6f.pth",
    "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth",
    "cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-m_8xb256-rsb-a1-600e_in1k-ecb3bbd9.pth",
    "convnext-base_in21k-pre-3rdparty_in1k-384px_20221219-4570f792.pth": "https://download.openmmlab.com/mmclassification/v0/convnext/convnext-base_in21k-pre-3rdparty_in1k-384px_20221219-4570f792.pth",
    "swin_base_patch4_window12_384_22k.pth": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384_22k.pth",
    "rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
    "rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
    "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
    "rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth",
    "rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmpose-x_simcc-ucoco_pt-aic-coco_270e-256x192-05f5bcb7_20230822.pth",
    "rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmpose-x_simcc-ucoco_pt-aic-coco_270e-384x288-f5b50679_20230822.pth",
}


def report_progress(block_count, block_size, total_size):
    downloaded = block_count * block_size
    if total_size > 0:
        percent = min(100, int(downloaded / total_size * 100))
        bar = "#" * (percent // 2) + "." * (50 - percent // 2)
        sys.stdout.write(f"\r  [{bar}] {percent}%  ({downloaded // 1024**2} MB / {total_size // 1024**2} MB)")
        sys.stdout.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embedded_hash_prefix(name: str) -> str | None:
    """The sha256 prefix OpenMMLab embeds in a checkpoint filename.

    e.g. ``rtmdet_tiny_...-78e30dcc.pth``. Returns None for the few names that
    carry a date instead, where there is nothing to check the bytes against.
    Digits-only tokens are dates rather than hashes, so a hex letter is required.
    """
    for token in Path(name).stem.replace("-", "_").split("_"):
        if (
            len(token) == 8
            and all(char in "0123456789abcdef" for char in token)
            and any(char in "abcdef" for char in token)
        ):
            return token
    return None


def download_file(url: str, dest_path: Path, force: bool = False) -> bool:
    dest_path = Path(dest_path)
    if dest_path.exists() and not force:
        print(f"  SKIP (exists): {dest_path.name}")
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dest_path.name} ...")
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
        print()
    except Exception as exc:
        print(f"  FAILED: {exc}")
        return False

    expected = embedded_hash_prefix(dest_path.name)
    if expected is None:
        return True
    actual = sha256_file(dest_path)
    if actual.startswith(expected):
        print(f"  ok: sha256 {actual[:16]}... matches {expected} from the filename")
        return True
    print(f"  FAILED integrity: sha256 {actual} does not start with {expected}")
    dest_path.unlink(missing_ok=True)
    return False


def registry_weights() -> set[str]:
    """Every checkpoint the exporter registry loads, main weights and backbone inits."""
    sys.path.insert(0, str(REPO_ROOT))
    from exporter import models

    return {name for identity in models.ALL_MODELS for name in identity.all_weights}


def download_checkpoints(force: bool = False) -> bool:
    print(f"\n=== Checkpoints ({len(CHECKPOINTS)} files) ===")
    PTH_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, url in CHECKPOINTS.items():
        if download_file(url, PTH_DIR / name, force):
            ok += 1
    print(f"  done: {ok}/{len(CHECKPOINTS)} checkpoint(s) present")
    return ok == len(CHECKPOINTS)


def verify_checkpoints() -> bool:
    """Report the checkout, the registry and the baked image. Downloads nothing."""
    expected = registry_weights()
    local = {path.name: sha256_file(path) for path in sorted(PTH_DIR.glob("*.pth"))}
    print(f"checkout: {len(local)} checkpoint(s) in {PTH_DIR}")
    print(f"registry: {len(expected)} checkpoint(s) loaded by exporter/models.py")

    ok = True
    for label, names, fatal in (
        ("in the registry but missing from the checkout", sorted(expected - set(local)), True),
        ("in the registry but not fetchable by this script", sorted(expected - set(CHECKPOINTS)), True),
        ("in the checkout but loaded by no identity", sorted(set(local) - expected), False),
    ):
        if names:
            ok = ok and not fatal
            print(f"  {label}:")
            for name in names:
                print(f"    {name}")

    sys.path.insert(0, str(REPO_ROOT))
    try:
        from exporter import docker_runner
    except ImportError as exc:
        print(f"baked-image comparison skipped: {exc}")
        return ok

    if not docker_runner.image_exists():
        print(f"baked-image comparison skipped: no {docker_runner.models.DOCKER_IMAGE} image")
        return ok
    try:
        baked = dict(docker_runner.image_weights_index())
    except RuntimeError as exc:
        print(f"baked-image comparison skipped: {exc}")
        return ok

    drift = docker_runner.weights_drift(local, baked)
    if drift.is_clean:
        print("baked image agrees with the checkout on every checkpoint")
    if drift.only_in_host:
        print(f"  in the checkout but not baked ({len(drift.only_in_host)}); a rebuild adds them:")
        for name in sorted(drift.only_in_host):
            print(f"    {name}")
    for label, names in (
        ("baked but missing from the checkout", drift.only_in_image),
        ("bytes differ between checkout and image", drift.changed),
    ):
        if names:
            ok = False
            print(f"  {label}:")
            for name in sorted(names):
                print(f"    {name}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify the checkpoints this pipeline bakes into its image"
    )
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="report against the registry and the baked image; download nothing",
    )
    args = parser.parse_args()

    print("openmmlab-exporter - checkpoint downloader")
    print("=" * 50)

    if not args.verify and not download_checkpoints(args.force):
        print("\nsome checkpoints could not be fetched; see the failures above")
        return 1

    print("\n=== verification ===")
    if verify_checkpoints():
        print("\nok: rebuild the image to bake them (--rebuild-image)")
        return 0
    print("\nnot ok: resolve the items above before rebuilding")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
