"""Tests of the thin ``export_all.py`` CLI: arguments, exit codes and adapter loading."""

from __future__ import annotations

import sys
import tomllib
import types

import pytest

import export_all
from pipeline import ImageWeights
from tests._pipeline_fakes import FakeAdapter, Settings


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


def test_the_real_detector_adapters_are_loaded_with_the_provider() -> None:
    provider = ImageWeights({"x.pth": "0" * 64})
    adapters = export_all.load_adapters(["detectors"], image_weights=provider)
    assert [adapter.family for adapter in adapters] == ["rtmdet-person", "yolox-person"]
    assert all(adapter._image_weights is provider for adapter in adapters)


# --------------------------------------------------------------------------- model selection (extends D17)


def _sized(family: str, *sizes: str) -> FakeAdapter:
    return FakeAdapter(Settings(), family=family, accuracy=False, performance=False, sizes=sizes)


@pytest.fixture
def families() -> list[FakeAdapter]:
    """Like RTMO (m, l), like Halpe26 (two m and two l sizes) and like rtmdet-person (nano, medium)."""
    return [_sized("fam-a", "m", "l"), _sized("fam-b", "m-256", "l-256", "m-384", "l-384"),
            _sized("fam-c", "nano", "medium")]


def _picked(pairs) -> list[tuple[str, str]]:
    return [(adapter.family, identity.size_key) for adapter, identity in pairs]


def test_a_size_key_selects_that_size_and_each_suffixed_size(families) -> None:
    assert _picked(export_all.select_identities(families, ["m"])) == [
        ("fam-a", "m"), ("fam-b", "m-256"), ("fam-b", "m-384")]
    assert _picked(export_all.select_identities(families, ["l"])) == [
        ("fam-a", "l"), ("fam-b", "l-256"), ("fam-b", "l-384")]


def test_a_size_key_needs_a_hyphen_after_it(families) -> None:
    """``m`` does not select ``medium``: the next character must be ``-``."""
    assert ("fam-c", "medium") not in _picked(export_all.select_identities(families, ["m"]))
    assert export_all.size_key_selects("m", "m") and export_all.size_key_selects("m-256", "m")
    assert not export_all.size_key_selects("medium", "m")
    assert not export_all.size_key_selects("m-256", "m-2")
    assert not export_all.size_key_selects("m", "m-256")


def test_a_full_size_key_selects_only_that_size(families) -> None:
    assert _picked(export_all.select_identities(families, ["m-256"])) == [("fam-b", "m-256")]
    assert _picked(export_all.select_identities(families, ["medium"])) == [("fam-c", "medium")]


def test_selected_sizes_keep_the_family_and_size_order_without_duplicates(families) -> None:
    pairs = export_all.select_identities(families, ["l", "m", "m-384", "nano"])
    assert _picked(pairs) == [("fam-a", "m"), ("fam-a", "l"), ("fam-b", "m-256"), ("fam-b", "l-256"),
                              ("fam-b", "m-384"), ("fam-b", "l-384"), ("fam-c", "nano")]
    assert _picked(export_all.select_identities(families, [])) == _picked(pairs) + [("fam-c", "medium")]


def test_an_unknown_size_key_exits_2(families, tmp_path, capsys) -> None:
    argv = ["--sizes", "xl", "--exports-root", str(tmp_path / "exports")]
    assert export_all.main(argv, adapters=families) == 2
    assert "--sizes has an unknown size 'xl'" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unknown size '256'"):
        export_all.select_identities(families, ["256"])
    assert not (tmp_path / "exports").exists()


def test_models_selects_exact_size_ids(families) -> None:
    pairs = export_all.select_models(families, ["fam-b-m-384", "fam-a-l", "fam-a-l"])
    assert _picked(pairs) == [("fam-a", "l"), ("fam-b", "m-384")]


def test_models_accepts_wildcard_patterns(families) -> None:
    assert _picked(export_all.select_models(families, ["fam-b-*-384"])) == [("fam-b", "m-384"), ("fam-b", "l-384")]
    # A * also matches "-", so a pattern can span tokens: "*-m" and "*-m-*" select every m size.
    assert _picked(export_all.select_models(families, ["*-m", "*-m-*"])) == [
        ("fam-a", "m"), ("fam-b", "m-256"), ("fam-b", "m-384")]
    assert _picked(export_all.select_models(families, ["fam-?-l"])) == [("fam-a", "l")]
    assert _picked(export_all.select_models(families, ["*"])) == _picked(export_all.select_identities(families, []))


def test_models_is_case_sensitive_on_every_platform(families) -> None:
    for pattern in ("FAM-A-M", "fam-a-M", "Fam-*"):
        with pytest.raises(ValueError, match="no match"):
            export_all.select_models(families, [pattern])


def test_a_model_pattern_without_a_match_exits_2_and_lists_the_known_ids(families, tmp_path, capsys) -> None:
    argv = ["--models", "fam-a-m,fam-z-*", "--exports-root", str(tmp_path / "exports")]
    assert export_all.main(argv, adapters=families) == 2
    error = capsys.readouterr().err
    assert "--models has no match for 'fam-z-*'" in error
    assert "fam-a-l, fam-a-m, fam-b-l-256, fam-b-l-384, fam-b-m-256, fam-b-m-384, fam-c-medium, fam-c-nano" in error
    assert not (tmp_path / "exports").exists()


def test_models_with_sizes_exits_2(families, tmp_path) -> None:
    argv = ["--models", "fam-a-m", "--sizes", "m", "--exports-root", str(tmp_path / "exports")]
    assert export_all.main(argv, adapters=families) == 2
    assert not (tmp_path / "exports").exists()


@pytest.mark.parametrize("role_flag", ["--detectors", "--pose"])
def test_models_with_a_role_flag_exits_2(role_flag, families, tmp_path, capsys) -> None:
    argv = [role_flag, "--models", "fam-a-m", "--exports-root", str(tmp_path / "exports")]
    assert export_all.main(argv, adapters=families) == 2
    assert "--models does not take --detectors or --pose" in capsys.readouterr().err
    assert not (tmp_path / "exports").exists()


def test_models_finds_its_models_in_all_families() -> None:
    args = export_all.parse_args(["--models", "rtmdet-person-nano,rtmw-wholebody133-m"])
    assert args.roles == list(export_all.FAMILY_PACKAGES)
    pairs = export_all.select_models(export_all.load_adapters(args.roles), args.model_patterns)
    assert [str(identity.model_id) for _adapter, identity in pairs] == [
        "rtmdet-person-nano", "rtmw-wholebody133-m"]


def test_models_needs_no_role_flag() -> None:
    args = export_all.parse_args(["--models", "rtmpose-halpe26-m-256, rtmw-*"])
    assert args.roles == ["detectors", "pose"]
    assert args.model_patterns == ["rtmpose-halpe26-m-256", "rtmw-*"]
    assert args.size_tokens == []


# --------------------------------------------------------------------------- registered families


def test_the_detectors_role_has_the_two_detector_families() -> None:
    """Decision 0058 extends D17: ``--detectors`` also selects ``yolox-person``."""
    assert export_all.FAMILY_PACKAGES["detectors"] == ("rtmdet_person", "yolox_person")
    assert [adapter.family for adapter in export_all.load_adapters(["detectors"])] == [
        "rtmdet-person", "yolox-person"]


def test_the_pose_role_has_the_four_pose_families() -> None:
    assert export_all.FAMILY_PACKAGES["pose"] == ("rtmw", "rtmo", "rtmpose", "dwpose")
    assert [adapter.family for adapter in export_all.load_adapters(["pose"])] == [
        "rtmw-wholebody133", "rtmo-coco17-body7", "rtmpose-halpe26", "dwpose-wholebody133-ubody"]


def test_every_registered_package_is_boundary_checked_and_packaged() -> None:
    from tests import test_import_boundaries as boundaries

    registered = [package for packages in export_all.FAMILY_PACKAGES.values() for package in packages]
    assert sorted(registered) == sorted(boundaries.ADAPTER_PACKAGES)
    assert set(registered) <= boundaries.BANNED_IN_GENERIC
    project = tomllib.loads((export_all.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(registered) <= set(project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"])


def test_size_and_model_selection_on_the_registered_families() -> None:
    """``m`` and ``l`` select the suffixed sizes of every family, and never ``medium``."""
    adapters = export_all.load_adapters(list(export_all.FAMILY_PACKAGES))

    def ids(pairs) -> list[str]:
        return [identity.model_id for _adapter, identity in pairs]

    m_sizes = ids(export_all.select_identities(adapters, ["m"]))
    assert m_sizes == ["yolox-person-m", "rtmw-wholebody133-m", "rtmo-coco17-body7-m", "rtmpose-halpe26-m-256",
                       "rtmpose-halpe26-m-384", "dwpose-wholebody133-ubody-m"]
    assert ids(export_all.select_identities(adapters, ["l"])) == [
        "yolox-person-l", "rtmw-wholebody133-l-256", "rtmw-wholebody133-l-384", "rtmo-coco17-body7-l",
        "rtmpose-halpe26-l-256", "rtmpose-halpe26-l-384", "dwpose-wholebody133-ubody-l-256",
        "dwpose-wholebody133-ubody-l-384"]
    assert ids(export_all.select_identities(adapters, ["medium"])) == ["rtmdet-person-medium"]
    assert ids(export_all.select_identities(adapters, ["t"])) == [
        "yolox-person-t", "rtmo-coco17-body7-t", "rtmpose-halpe26-t", "dwpose-wholebody133-ubody-t"]
    # T17 for rtmdet-person is deferred (0057): ``n`` does not select ``nano``.
    assert ids(export_all.select_identities(adapters, ["n"])) == ["yolox-person-n"]
    assert ids(export_all.select_models(adapters, ["rtmpose-halpe26-m-256"])) == ["rtmpose-halpe26-m-256"]
    assert ids(export_all.select_models(adapters, ["*-m", "*-m-*"])) == m_sizes
    assert ids(export_all.select_models(adapters, ["dwpose-*"])) == [
        identity.model_id for identity in adapters[-1].identities()]


def test_the_yolox_models_at_three_batches_give_36_specs() -> None:
    """``--models "yolox-person-*" --batch 1,2,3``: 6 sizes x 3 batches x 2 precisions (fp16 implies fp32)."""
    args = export_all.parse_args(["--models", "yolox-person-*", "--batch", "1,2,3"])
    adapters = export_all.load_adapters(args.roles)
    pairs = export_all.select_models(adapters, args.model_patterns)
    assert [identity.model_id for _adapter, identity in pairs] == [
        f"yolox-person-{size}" for size in ("n", "t", "s", "m", "l", "x")]
    specs = export_all.build_matrix(pairs, args.batch_sizes, args.precisions)
    assert len(specs) == 36
    assert {(spec.identity.size_key, spec.batch, spec.precision) for spec in specs} == {
        (size, batch, precision)
        for size in ("n", "t", "s", "m", "l", "x") for batch in (1, 2, 3) for precision in ("fp32", "fp16")}
    assert {spec.adapter.family for spec in specs} == {"yolox-person"}


# --------------------------------------------------------------------------- --handover (plan item D5)


@pytest.fixture
def handover_calls(monkeypatch) -> list[tuple[list, dict]]:
    import pipeline.handover

    calls: list[tuple[list, dict]] = []

    def fake_run_handover(adapters, **kwargs):
        calls.append((list(adapters), kwargs))
        return 0

    monkeypatch.setattr(pipeline.handover, "run_handover", fake_run_handover)
    return calls


def test_handover_gives_the_families_of_the_selected_models(families, handover_calls, tmp_path) -> None:
    argv = ["--handover", str(tmp_path / "root"), "--models", "fam-b-m-*,fam-a-l", "--exports-root",
            str(tmp_path / "exports")]
    assert export_all.main(argv, adapters=families) == 0
    ((adapters, kwargs),) = handover_calls
    assert adapters == [families[0], families[1]]  # one entry for each family, in family order
    assert kwargs["handover_root"] == (tmp_path / "root").resolve()
    assert kwargs["exports_root"] == (tmp_path / "exports").resolve()
    assert not (tmp_path / "exports").exists()  # no export and no report


def test_handover_without_a_root_uses_the_default(families, handover_calls) -> None:
    assert export_all.parse_args(["--handover"]).handover_root is None
    assert export_all.parse_args([]).handover is None
    assert export_all.main(["--handover", "--models", "fam-c-*"], adapters=families) == 0
    ((adapters, kwargs),) = handover_calls
    assert adapters == [families[2]] and kwargs["handover_root"] is None and kwargs["coco_root"] is None


def test_handover_vectors_give_the_vector_files(families, handover_calls, tmp_path) -> None:
    path = tmp_path / "v.yaml"
    assert export_all.main(["--handover", "--models", "fam-c-*", "--handover-vectors", f"post.x={path}"],
                           adapters=families) == 0
    ((_adapters, kwargs),) = handover_calls
    assert kwargs["vector_files"] == {"post.x": path.resolve()}


@pytest.mark.parametrize("argv", [["--handover-vectors", "post.x=v.yaml"], ["--handover", "--handover-vectors", "post.x"]])
def test_handover_vectors_refuses_a_bad_use(argv, families, handover_calls) -> None:
    assert export_all.main(argv, adapters=families) == 2
    assert not handover_calls


@pytest.mark.parametrize("extra", [["--dry-run"], ["--render-reports"], ["--rebuild-docker"],
                                   ["--benchmark-providers", "cpu"],
                                   ["--benchmark-only", "--benchmark-providers", "cpu"]])
def test_handover_refuses_the_flags_of_other_modes(extra, families, handover_calls) -> None:
    assert export_all.main(["--handover", *extra], adapters=families) == 2
    assert not handover_calls


def test_handover_with_an_unknown_model_exits_2(families, handover_calls) -> None:
    assert export_all.main(["--handover", "--models", "no-such-model"], adapters=families) == 2
    assert not handover_calls
