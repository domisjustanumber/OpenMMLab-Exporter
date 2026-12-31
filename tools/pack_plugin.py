"""Make the zip of the FreeMoCap plugin: each tracked file of `plugin/` at the top, and `LICENSE`.

    uv run python tools/pack_plugin.py <output folder>

It reads the last commit, not the working folder, so the same commit always gives the same bytes. The zip has no
compression, because the bytes of a compressed zip depend on the zlib version. It prints the path and the SHA-256.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def pack(folder: Path) -> Path:
    paths = _git("ls-tree", "-r", "-z", "--name-only", "HEAD", "plugin/", "LICENSE").decode().split("\0")
    files = {path.removeprefix("plugin/"): _git("show", f"HEAD:{path}") for path in paths if path}
    project = tomllib.loads(files["pyproject.toml"].decode())
    file = folder / f"{project['tool']['freemocap']['plugin']['name']}-plugin-{project['project']['version']}.zip"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(file, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name)  # the fixed date 1980-01-01
            info.create_system = 3  # the same on each system
            info.external_attr = 0o644 << 16
            archive.writestr(info, files[name])
    return file


if __name__ == "__main__":
    zip_file = pack(Path(sys.argv[1]))
    print(zip_file, hashlib.sha256(zip_file.read_bytes()).hexdigest())
