"""Tests of the thin ``export_all.py`` CLI: arguments, exit codes and adapter loading."""

from __future__ import annotations

import sys
import types

import pytest

import export_all
from pipeline import ImageWeights


@pytest.mark.parametrize(
    "argv",
    [
        ["--rebuild-docker", "--no-docker-build"],
        ["--rebuild-docker", "--dry-run"],
        ["--rebuild-docker", "--render-reports"],
        ["--benchmark-only"],
        ["--batch", "0"],
        ["--limit", "0"],
        ["--benchmark-providers", "quantum"],
        ["--render-reports", "--benchmark-providers", "cpu"],
    ],
)
def test_invalid_arguments_exit_2_before_any_work(argv, tmp_path) -> None:
    assert export_all.main([*argv, "--exports-root", str(tmp_path / "exports")], adapters=[]) == 2
    assert not (tmp_path / "exports").exists()


def test_defaults_follow_d15_and_select_every_role() -> None:
    args = export_all.parse_args([])
    assert args.batch_sizes == [3]
    assert args.precisions == ["fp32", "fp16"]
    assert args.roles == ["detectors", "pose"]
    assert args.benchmark_providers == []
    assert export_all.parse_args(["--pose"]).roles == ["pose"]
    assert export_all.parse_args(["--fp16", "--benchmark-only", "--benchmark-providers", "cpu"]).precisions == ["fp16"]


def test_load_adapters_gives_the_weights_provider_and_skips_missing_packages(monkeypatch) -> None:
    class Adapter:
        family = "x"

        def __init__(self, image_weights=None) -> None:
            self.image_weights = image_weights

    module = types.ModuleType("fake_family")
    module.ADAPTER = Adapter()
    monkeypatch.setitem(sys.modules, "fake_family", module)
    monkeypatch.setitem(export_all.FAMILY_PACKAGES, "detectors", ("fake_family", "not_written_yet_family"))
    provider = ImageWeights()
    (adapter,) = export_all.load_adapters(["detectors"], image_weights=provider)
    assert adapter is not module.ADAPTER and adapter.image_weights is provider


def test_the_real_rtmdet_adapter_is_loaded_with_the_provider() -> None:
    provider = ImageWeights({"x.pth": "0" * 64})
    adapters = export_all.load_adapters(["detectors"], image_weights=provider)
    assert [adapter.family for adapter in adapters] == ["rtmdet-person"]
    assert adapters[0]._image_weights is provider
