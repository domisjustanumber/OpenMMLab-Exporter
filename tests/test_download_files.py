"""Tests for mmdeploy-convert/download_files.py (checkpoint fetch + verify)."""

import importlib.util
from pathlib import Path

import pytest

from exporter import models

SCRIPT = models.MMDEPLOY_DIR / "download_files.py"


@pytest.fixture(scope="module")
def downloader():
    spec = importlib.util.spec_from_file_location("download_files", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_list_matches_the_adapter_identities_exactly(downloader):
    """A weight an adapter loads but this script cannot fetch is unfixable offline."""
    assert set(downloader.CHECKPOINTS) == downloader.identity_weights()


def test_checkpoint_urls_are_https_and_end_with_their_filename(downloader):
    for name, url in downloader.CHECKPOINTS.items():
        assert url.startswith("https://"), name
        assert url.endswith(name), name


def test_retired_download_paths_are_gone(downloader):
    """COCO and the reference-ONNX zips went with the TensorRT pipeline."""
    for attribute in (
        "COCO_FILES",
        "REFERENCE_ONNX_ZIPS",
        "MANUAL_DOWNLOAD_INFO",
        "COCO_DIR",
        "PERSON_DET_DIR",
        "VAL2017_DIR",
        "extract_zip",
        "download_coco",
        "download_reference_onnx_zips",
    ):
        assert not hasattr(downloader, attribute), attribute
    source = SCRIPT.read_text(encoding="utf-8")
    assert "reference_onnx" not in source
    assert "REFERENCE_ONNX" not in source


def test_module_has_a_working_entry_point(downloader):
    """main() existing is not enough — it has to be called."""
    assert callable(downloader.main)
    assert '__name__ == "__main__"' in SCRIPT.read_text(encoding="utf-8")


def test_embedded_hash_prefix(downloader):
    assert (
        downloader.embedded_hash_prefix("rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth")
        == "05d8511e"
    )
    assert (
        downloader.embedded_hash_prefix(
            "rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth"
        )
        == "13a2546d"
    )
    # digits-only tokens are dates, and must not be mistaken for a hash
    assert (
        downloader.embedded_hash_prefix("rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth")
        is None
    )
    assert downloader.embedded_hash_prefix("plain.pth") is None


def test_identity_weights_without_embedded_hash_are_known(downloader):
    """Pin down which downloads cannot be integrity-checked by filename alone."""
    unchecked = sorted(
        name
        for name in downloader.identity_weights()
        if downloader.embedded_hash_prefix(name) is None
    )
    # The dated RTMW weights have no hash in their filenames.
    assert unchecked == [
        "rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
        "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
    ]


def test_download_rejects_bytes_that_do_not_match_the_filename(tmp_path, downloader, monkeypatch):
    name = "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth"
    dest = tmp_path / name

    def fake_urlretrieve(url, path, reporthook=None):
        Path(path).write_bytes(b"not the real checkpoint")

    monkeypatch.setattr(downloader.urllib.request, "urlretrieve", fake_urlretrieve)
    assert downloader.download_file("https://example.invalid/x", dest) is False
    # a rejected download must not be left behind, or the image would bake it
    assert not dest.exists()


def test_download_skips_existing_files_unless_forced(tmp_path, downloader, monkeypatch):
    dest = tmp_path / "already.pth"
    dest.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(
        downloader.urllib.request, "urlretrieve", lambda *args, **kwargs: calls.append(args)
    )
    assert downloader.download_file("https://example.invalid/x", dest) is True
    assert calls == []


def _no_image(monkeypatch):
    from exporter import docker_runner

    monkeypatch.setattr(docker_runner, "image_exists", lambda: False)


def test_verify_fails_when_identity_weights_are_missing(tmp_path, downloader, monkeypatch):
    monkeypatch.setattr(downloader, "PTH_DIR", tmp_path)
    _no_image(monkeypatch)
    assert downloader.verify_checkpoints() is False


def test_verify_fails_when_a_needed_weight_is_not_fetchable(tmp_path, downloader, monkeypatch):
    monkeypatch.setattr(downloader, "PTH_DIR", tmp_path)
    monkeypatch.setattr(downloader, "CHECKPOINTS", {})
    _no_image(monkeypatch)
    assert downloader.verify_checkpoints() is False


def test_verify_treats_unreferenced_local_files_as_non_fatal(tmp_path, downloader, monkeypatch):
    monkeypatch.setattr(downloader, "PTH_DIR", tmp_path)
    monkeypatch.setattr(downloader, "identity_weights", lambda: set())
    _no_image(monkeypatch)
    (tmp_path / "retired.pth").write_bytes(b"x")
    assert downloader.verify_checkpoints() is True


def test_verify_names_the_image_by_image_ref(tmp_path, downloader, monkeypatch, capsys):
    from exporter import docker_runner

    monkeypatch.setattr(downloader, "PTH_DIR", tmp_path)
    _no_image(monkeypatch)
    downloader.verify_checkpoints()
    assert docker_runner.image_ref() in capsys.readouterr().out


def test_docker_runner_reads_the_same_manifest(downloader):
    from exporter import docker_runner

    assert docker_runner.manifest_checkpoints() == downloader.CHECKPOINTS
