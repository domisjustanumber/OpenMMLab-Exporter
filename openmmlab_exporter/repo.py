"""The files of this repository: the hashes, the commits, the YAML and JSON form, and the pinned skellyspecs clone."""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
# The code that makes an output: the package, the networks that it shares with the plugin, and the Dockerfile of the export image.
CODE = ("openmmlab_exporter", "plugin/openmmlab_plugin", "docker")
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2) + "\n")


def replace_folder(new: Path, target: Path) -> None:
    """Put the complete folder ``new`` in the place of ``target``. When a file of ``target`` is open, ``target`` does not change."""
    old = target.with_name(target.name + ".old")
    if target.exists():
        shutil.rmtree(old, ignore_errors=True)
        target.rename(old)
    new.rename(target)
    shutil.rmtree(old, ignore_errors=True)


class Quoted(str):
    """A text that the YAML file has in double quotes."""


class _Dumper(yaml.SafeDumper):
    """Block style with no YAML alias. A text of two or more lines is a literal block."""

    def ignore_aliases(self, data) -> bool:
        return True


_Dumper.add_representer(Quoted, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style='"'))
_Dumper.add_representer(str, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="|" if "\n" in v else None))


def yaml_text(data: dict, width: int) -> str:
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=width)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def head(repo: Path = REPO) -> str:
    return _git(repo, "rev-parse", "HEAD")


def head_of_clean_code() -> str:
    """The HEAD commit, for a record that names the code that ran. The code must not differ from it."""
    if changed := _git(REPO, "status", "--porcelain", "--", *CODE):
        raise SystemExit(f"commit the code first, because the output names the commit of the code that runs:\n{changed}")
    return head()


@functools.cache
def specs() -> Path:
    """The skellyspecs clone. Its HEAD must be the commit of ``[tool.skellyspecs]`` in ``pyproject.toml``."""
    clone, pin = REPO / "temp/pins/skellyspecs", PYPROJECT["tool"]["skellyspecs"]["commit"]
    if (found := head(clone)) != pin:
        raise ValueError(f"{clone.relative_to(REPO).as_posix()} is at {found}, and pyproject.toml pins {pin}")
    return clone
