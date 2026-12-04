"""Offline tests for the downloaded dependencies (no network)."""

from digiscore import deps


def test_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DIGISCORE_HOME", str(tmp_path))
    assert deps.data_dir() == tmp_path
    assert deps.audiveris_binary() == tmp_path / "audiveris" / "bin" / "NoteLite"


def test_no_download_when_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("DIGISCORE_HOME", str(tmp_path))
    monkeypatch.setenv("DIGISCORE_NO_DOWNLOAD", "1")
    assert deps.ensure_audiveris() is None
    assert deps.ensure_tessdata() is None
    assert not deps.has_tessdata()


def test_existing_files_are_used(monkeypatch, tmp_path):
    monkeypatch.setenv("DIGISCORE_HOME", str(tmp_path))
    monkeypatch.setenv("DIGISCORE_NO_DOWNLOAD", "1")
    for lang in deps.TESSDATA_LANGS:
        (tmp_path / "tessdata").mkdir(exist_ok=True)
        (tmp_path / "tessdata" / f"{lang}.traineddata").write_bytes(b"x")
    assert deps.ensure_tessdata() == tmp_path / "tessdata"
