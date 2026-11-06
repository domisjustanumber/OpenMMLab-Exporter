"""`tools/spdx_ids.py` writes the pinned SPDX id list from the two release files (ADR-EC75)."""

import json
from pathlib import Path

import pytest
import spdx_ids

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write(folder: Path, *, version: str = "9.1.0", date: str = "2026-01-02T00:00:00Z",
           exception_version: str | None = None) -> tuple[Path, Path]:
    licenses = folder / "licenses.json"
    exceptions = folder / "exceptions.json"
    licenses.write_text(json.dumps({
        "licenseListVersion": version,
        "licenses": [
            {"licenseId": "MIT", "isDeprecatedLicenseId": False},
            {"licenseId": "Apache-2.0", "isDeprecatedLicenseId": False},
            {"licenseId": "GPL-2.0", "isDeprecatedLicenseId": True},
        ],
        "releaseDate": date,
    }), encoding="utf-8")
    exceptions.write_text(json.dumps({
        "licenseListVersion": exception_version or version,
        "exceptions": [
            {"licenseExceptionId": "Classpath-exception-2.0", "isDeprecatedLicenseId": False},
            {"licenseExceptionId": "Nokia-Qt-exception-1.1", "isDeprecatedLicenseId": True},
        ],
        "releaseDate": date,
    }), encoding="utf-8")
    return licenses, exceptions


def test_build_keeps_only_the_sorted_ids_and_the_release(tmp_path: Path) -> None:
    licenses, exceptions = _write(tmp_path)
    document = spdx_ids.build("v9.1.0", licenses, exceptions)
    assert document["release_tag"] == "v9.1.0"
    assert document["license_list_version"] == "9.1.0"
    assert document["release_date"] == "2026-01-02"
    assert document["license_ids"] == ["Apache-2.0", "MIT"]
    assert document["deprecated_license_ids"] == ["GPL-2.0"]
    assert document["exception_ids"] == ["Classpath-exception-2.0"]
    assert document["deprecated_exception_ids"] == ["Nokia-Qt-exception-1.1"]
    assert set(document["files"]) == {"json/licenses.json", "json/exceptions.json"}
    assert all(len(value) == 64 for value in document["files"].values())


def test_build_refuses_inputs_of_two_releases_or_another_tag(tmp_path: Path) -> None:
    licenses, exceptions = _write(tmp_path, exception_version="9.0.0")
    with pytest.raises(ValueError, match="two releases"):
        spdx_ids.build("v9.1.0", licenses, exceptions)
    licenses, exceptions = _write(tmp_path)
    with pytest.raises(ValueError, match="not the version"):
        spdx_ids.build("v9.2.0", licenses, exceptions)


def test_main_writes_the_file_with_lf_endings(tmp_path: Path) -> None:
    licenses, exceptions = _write(tmp_path)
    out = tmp_path / "out" / "spdx-ids.json"
    assert spdx_ids.main(["--tag", "v9.1.0", "--licenses", str(licenses), "--exceptions", str(exceptions),
                          "--out", str(out)]) == 0
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert json.loads(raw)["license_ids"] == ["Apache-2.0", "MIT"]
    assert spdx_ids.main(["--tag", "v1.0.0", "--licenses", str(licenses), "--exceptions", str(exceptions),
                          "--out", str(out)]) == 1


def test_the_tracked_list_is_release_v3_29_0() -> None:
    document = json.loads(spdx_ids.OUTPUT.read_text(encoding="utf-8"))
    assert spdx_ids.OUTPUT == REPO_ROOT / "pipeline" / "spdx" / "spdx-ids.json"
    assert (document["release_tag"], document["release_date"]) == ("v3.29.0", "2026-09-16")
    assert document["license_ids"] == sorted(document["license_ids"])
    assert {"Apache-2.0", "BSD-2-Clause", "CC-BY-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0"} <= set(
        document["license_ids"])
    assert not set(document["license_ids"]) & set(document["deprecated_license_ids"])
