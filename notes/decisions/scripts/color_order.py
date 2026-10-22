"""Print the resolved data_preprocessor channel order of every family config (runs in the container).

The script reads the identities of the family adapters (rtmdet_person, rtmw, rtmo) and resolves
each upstream model config with mmengine. The channel order that it prints must equal the
identity's ``channel_order`` (decision 0004). It marks a difference with MISMATCH.

usage (in the exporter image, repository at /repo): python3 /repo/notes/decisions/scripts/color_order.py
"""
import importlib
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

FAMILY_PACKAGES = ("rtmdet_person", "rtmw", "rtmo")


def load_identities(package: str):
    """Import ``<package>.identity`` without the package ``__init__`` (it needs host-only modules)."""
    stub = types.ModuleType(package)
    stub.__path__ = [str(REPO / package)]
    sys.modules[package] = stub
    return importlib.import_module(f"{package}.identity").IDENTITIES


def main() -> None:
    from mmengine import Config

    for package in FAMILY_PACKAGES:
        for identity in load_identities(package):
            cfg = Config.fromfile(str(identity.model_cfg_path), import_custom_modules=False)
            dp = cfg.model.data_preprocessor
            order = "rgb" if dp.get("bgr_to_rgb", False) else "bgr"
            flag = "" if order == identity.channel_order else "  MISMATCH"
            print(
                f"ORDER {identity.model_id:22s} bgr_to_rgb={dp.get('bgr_to_rgb', False)!s:5s} "
                f"mean={list(dp.mean)} std={list(dp.std)} order={order}{flag}",
                flush=True,
            )


if __name__ == "__main__":
    main()
