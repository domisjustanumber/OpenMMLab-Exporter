"""Write the pinned list of SPDX license ids and exception ids (``pipeline/spdx/spdx-ids.json``).

This module uses ASD-STE100 Simplified Technical English.

The input is ``json/licenses.json`` and ``json/exceptions.json`` of one release of
https://github.com/spdx/license-list-data. Download the two files of the release tag into an empty
folder. Then run::

    uv run python -I tools/spdx_ids.py --tag v3.29.0 --licenses <licenses.json> --exceptions <exceptions.json>

The tool checks that both files have the version of the tag and the same release date. It writes
only the ids, the deprecated ids, the release and the SHA-256 of each input file. It does not copy
the license texts. ``pipeline/spdx/README.md`` gives the release in use (ADR-EC75).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
OUTPUT = REPO / "pipeline" / "spdx" / "spdx-ids.json"
SOURCE = "https://github.com/spdx/license-list-data"


def _load(path: Path, list_key: str, id_key: str) -> tuple[str, str, list[str], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data[list_key]
    current = sorted(str(entry[id_key]) for entry in entries if not entry.get("isDeprecatedLicenseId"))
    deprecated = sorted(str(entry[id_key]) for entry in entries if entry.get("isDeprecatedLicenseId"))
    if not current:
        raise ValueError(f"{path.name}: no {id_key} values")
    return str(data["licenseListVersion"]), str(data["releaseDate"])[:10], current, deprecated


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(tag: str, licenses: Path, exceptions: Path) -> dict[str, Any]:
    """Return the document of ``spdx-ids.json``. Raise ``ValueError`` when the inputs disagree."""
    version, date, license_ids, deprecated_license_ids = _load(licenses, "licenses", "licenseId")
    exception_version, exception_date, exception_ids, deprecated_exception_ids = _load(
        exceptions, "exceptions", "licenseExceptionId")
    if (version, date) != (exception_version, exception_date):
        raise ValueError(f"the inputs are of two releases: {version} {date} and {exception_version} {exception_date}")
    if tag != f"v{version}":
        raise ValueError(f"the tag {tag} is not the version of the inputs ({version})")
    return {
        "source": SOURCE,
        "release_tag": tag,
        "license_list_version": version,
        "release_date": date,
        "files": {"json/licenses.json": _sha256(licenses), "json/exceptions.json": _sha256(exceptions)},
        "license_ids": license_ids,
        "deprecated_license_ids": deprecated_license_ids,
        "exception_ids": exception_ids,
        "deprecated_exception_ids": deprecated_exception_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True, help="the release tag, for example v3.29.0")
    parser.add_argument("--licenses", required=True, type=Path, help="json/licenses.json of the release")
    parser.add_argument("--exceptions", required=True, type=Path, help="json/exceptions.json of the release")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="the output file (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        document = build(args.tag, args.licenses, args.exceptions)
    except (OSError, KeyError, ValueError) as exc:
        print(f"spdx_ids: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"spdx_ids: wrote {len(document['license_ids'])} license ids and {len(document['exception_ids'])} "
          f"exception ids of {args.tag} ({document['release_date']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
