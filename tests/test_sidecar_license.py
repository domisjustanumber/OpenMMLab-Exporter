"""The sidecar license check (skellytracker ADR-SE3Y rules V-common.license-1 to -7) and the SPDX parser.

This module uses ASD-STE100 Simplified Technical English (ADR-EC75).
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest

from pipeline.sidecar import SidecarError, build_family_sidecar, check_sidecar_license, discover_artifacts
from pipeline.spdx import SpdxExpressionError, license_list, parse_expression
from rtmw.license import LICENSE as RTMW_LICENSE
from tests._pipeline_fakes import FakeAdapter, Settings, fake_license, write_graph
from yolox_person.license import LICENSE as YOLOX_LICENSE


def _document() -> dict:
    return {"model_id": "fake-det", "role": ["object_detector"], "license": fake_license(), "input": {}}


def _block(document: dict) -> dict:
    return document["license"]


def _model(document: dict) -> dict:
    return document["license"]["model"]


def _first(document: dict) -> dict:
    return document["license"]["training_data"][0]


def _first_license(document: dict) -> dict:
    return _first(document)["license"]


def _set_unknown_training_data(document: dict, reason: object = "Checked 2026-11-06: no list.") -> None:
    _block(document)["training_data"] = "unknown"
    if reason is not None:
        _block(document)["training_data_unknown_reason"] = reason


# One broken document for each case of each rule. The message names the rule.
_LICENSE_BREAKS = {
    "no license": (lambda d: d.pop("license"), "V-common.license-1"),
    "license not a mapping": (lambda d: d.update(license="Apache-2.0"), "V-common.license-1"),
    "no model": (lambda d: _block(d).pop("model"), "V-common.license-1"),
    "no training_data": (lambda d: _block(d).pop("training_data"), "V-common.license-1"),
    "license key": (lambda d: _block(d).update(weights="Apache-2.0"), "V-common.license-1"),
    "reason with an array": (lambda d: _block(d).update(training_data_unknown_reason="x"), "V-common.license-1"),
    "model not a mapping": (lambda d: _block(d).update(model="Apache-2.0"), "V-common.license-2"),
    "license object key": (lambda d: _model(d).update(note="x"), "V-common.license-2"),
    "no id": (lambda d: _model(d).pop("id"), "V-common.license-2"),
    "empty id": (lambda d: _model(d).update(id=" "), "V-common.license-2"),
    "id not a string": (lambda d: _model(d).update(id=2), "V-common.license-2"),
    "empty url": (lambda d: _model(d).update(url=""), "V-common.license-2"),
    "not an expression": (lambda d: _model(d).update(id="Apache 2.0"), "V-common.license-3"),
    "id not on the list": (lambda d: _model(d).update(id="Apache-3.0"), "V-common.license-3"),
    "lower-case operator": (lambda d: _first_license(d).update(id="CC-BY-4.0 and LicenseRef-Fake-Images"),
                            "V-common.license-3"),
    "LicenseRef without url": (lambda d: _first_license(d).pop("url"), "V-common.license-3"),
    "unknown without reason": (lambda d: d["license"]["training_data"][1]["license"].pop("unknown_reason"),
                               "V-common.license-4"),
    "empty unknown reason": (lambda d: d["license"]["training_data"][1]["license"].update(unknown_reason=""),
                             "V-common.license-4"),
    "reason with a known id": (lambda d: _model(d).update(unknown_reason="x"), "V-common.license-4"),
    "unknown model": (lambda d: _block(d).update(model={"id": "unknown", "unknown_reason": "x"}),
                      "V-common.license-5"),
    "empty training_data": (lambda d: _block(d).update(training_data=[]), "V-common.license-6"),
    "training_data string": (lambda d: _block(d).update(training_data="none"), "V-common.license-6"),
    "unknown training_data without reason": (lambda d: _set_unknown_training_data(d, None), "V-common.license-6"),
    "unknown training_data empty reason": (lambda d: _set_unknown_training_data(d, " "), "V-common.license-6"),
    "dataset not a mapping": (lambda d: _block(d)["training_data"].append("COCO"), "V-common.license-7"),
    "dataset key": (lambda d: _first(d).update(notes="x"), "V-common.license-7"),
    "no name": (lambda d: _first(d).pop("name"), "V-common.license-7"),
    "empty name": (lambda d: _first(d).update(name=""), "V-common.license-7"),
    "no use": (lambda d: _first(d).pop("use"), "V-common.license-7"),
    "use value": (lambda d: _first(d).update(use="finetuning"), "V-common.license-7"),
    "no dataset license": (lambda d: _first(d).pop("license"), "V-common.license-7"),
    "empty dataset url": (lambda d: _first(d).update(url=""), "V-common.license-7"),
    "dataset license not an object": (lambda d: _first(d).update(license="MIT"), "V-common.license-2"),
}


def test_check_sidecar_license_accepts_the_fake_block() -> None:
    check_sidecar_license(_document())


def test_check_sidecar_license_accepts_unknown_training_data_with_a_reason() -> None:
    document = _document()
    _set_unknown_training_data(document)
    check_sidecar_license(document)


@pytest.mark.parametrize("name", sorted(_LICENSE_BREAKS))
def test_check_sidecar_license_refuses_each_broken_rule(name: str) -> None:
    document = _document()
    change, rule = _LICENSE_BREAKS[name]
    change(document)
    with pytest.raises(SidecarError, match=re.escape(f"({rule})")):
        check_sidecar_license(document)


def test_every_rule_has_a_failing_case() -> None:
    rules = {rule for _change, rule in _LICENSE_BREAKS.values()}
    assert rules == {f"V-common.license-{number}" for number in range(1, 8)}


@pytest.mark.parametrize("block", [YOLOX_LICENSE, RTMW_LICENSE], ids=["yolox-person", "rtmw-wholebody133"])
def test_the_family_blocks_pass_the_check(block: dict) -> None:
    check_sidecar_license({"license": copy.deepcopy(block)})


@pytest.mark.parametrize("block", [YOLOX_LICENSE, RTMW_LICENSE], ids=["yolox-person", "rtmw-wholebody133"])
def test_no_dataset_url_uses_a_host_that_its_reason_calls_dead(block: dict) -> None:
    # ADR-SE3Y item 2: the dataset url is a public page of the dataset.
    for dataset in block["training_data"]:
        reason = dataset["license"].get("unknown_reason", "")
        host = urlparse(dataset.get("url", "")).netloc
        if host:
            assert not re.search(rf"{re.escape(host)} (refuses|returns 404)", reason), dataset["name"]


def test_the_sub_jhmdb_url_is_the_mpi_is_page_that_its_reason_names() -> None:
    (dataset,) = [d for d in RTMW_LICENSE["training_data"] if d["name"] == "sub-JHMDB"]
    assert dataset["url"] == "https://is.mpg.de/code/jhmdb-joint-annotated-human-motion-data-base"
    assert dataset["url"].removeprefix("https://") in dataset["license"]["unknown_reason"]


def test_build_family_sidecar_refuses_a_writer_without_a_license_block(tmp_path: Path) -> None:
    adapter = FakeAdapter(Settings())
    family = adapter.family_dir(tmp_path)
    write_graph(family / "fake-det-nano_b3_fp32.onnx", 3)
    assert discover_artifacts(adapter, family, batch=3)
    original = adapter.sidecar

    def without_license(artifacts):
        document = original(artifacts)
        document.pop("license")
        return document

    adapter.sidecar = without_license
    with pytest.raises(SidecarError, match=re.escape("no license mapping (V-common.license-1)")):
        build_family_sidecar(adapter, tmp_path, batch_conversion=True)
    adapter.sidecar = original
    document, reason = build_family_sidecar(adapter, tmp_path, batch_conversion=True)
    assert reason is None and document["license"] == fake_license()


# --------------------------------------------------------------------------- the SPDX expression parser


@pytest.mark.parametrize(("text", "licenses", "refs", "exceptions"), [
    ("MIT", ("MIT",), (), ()),
    ("mit", ("MIT",), (), ()),  # ids match without regard to case
    ("Apache-2.0 OR MIT", ("Apache-2.0", "MIT"), (), ()),
    ("(MIT OR Apache-2.0) AND BSD-2-Clause", ("MIT", "Apache-2.0", "BSD-2-Clause"), (), ()),
    ("((MIT))", ("MIT",), (), ()),
    ("GPL-2.0-or-later WITH Classpath-exception-2.0", ("GPL-2.0-or-later",), (), ("Classpath-exception-2.0",)),
    ("GPL-2.0-only+", ("GPL-2.0-only",), (), ()),
    ("GPL-2.0", ("GPL-2.0",), (), ()),  # a deprecated id of the list
    ("CC-BY-4.0 AND LicenseRef-COCO-Images", ("CC-BY-4.0",), ("LicenseRef-COCO-Images",), ()),
    ("LicenseRef-300W-Research-Only", (), ("LicenseRef-300W-Research-Only",), ()),
    ("LicenseRef-a.b-1 OR(MIT)", ("MIT",), ("LicenseRef-a.b-1",), ()),
    ("LicenseRef-a WITH Classpath-exception-2.0", (), ("LicenseRef-a",), ("Classpath-exception-2.0",)),
])
def test_parse_expression_accepts_valid_expressions(text, licenses, refs, exceptions) -> None:
    expression = parse_expression(text)
    assert (expression.license_ids, expression.license_refs, expression.exception_ids) == (licenses, refs, exceptions)


@pytest.mark.parametrize(("text", "message"), [
    ("", "empty"),
    ("   ", "empty"),
    ("unknown", "not a license id"),
    ("Apache 2.0", "not a license id"),
    ("Foo-1.0", "not a license id"),
    ("MIT Apache-2.0", "unexpected 'Apache-2.0'"),
    ("MIT AND", "ends too early"),
    ("AND MIT", "unexpected 'AND'"),
    ("MIT OR OR MIT", "unexpected 'OR'"),
    ("(MIT", "ends too early"),
    ("MIT)", "unexpected ')'"),
    ("()", "unexpected ')'"),
    ("MIT and Apache-2.0", "unexpected 'and'"),
    ("MIT AND or", "must be upper case"),
    ("(MIT) WITH Classpath-exception-2.0", "WITH must follow a license id"),
    ("MIT WITH", "ends too early"),
    ("MIT WITH MIT", "not an exception id"),
    ("Classpath-exception-2.0", "not a license id"),
    ("LicenseRef-", "LicenseRef-<idstring>"),
    ("LicenseRef-a_b", "LicenseRef-<idstring>"),
    ("LicenseRef-a+", "LicenseRef-<idstring>"),
    ("DocumentRef-x:LicenseRef-y", "not a license id"),
    ("MIT++", "not a license id"),
])
def test_parse_expression_refuses_invalid_expressions(text: str, message: str) -> None:
    with pytest.raises(SpdxExpressionError, match=re.escape(message)):
        parse_expression(text)


def test_parse_expression_refuses_a_value_that_is_not_a_string() -> None:
    with pytest.raises(SpdxExpressionError, match="not a string"):
        parse_expression(None)  # type: ignore[arg-type]


def test_the_pinned_list_is_release_v3_29_0() -> None:
    lists = license_list()
    assert (lists.release_tag, lists.release_date) == ("v3.29.0", "2026-09-16")
    assert lists.licenses["apache-2.0"] == "Apache-2.0"
    assert lists.exceptions["classpath-exception-2.0"] == "Classpath-exception-2.0"
