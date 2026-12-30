import urllib.request

import pytest

from photo_scanner import epson


def test_copied_folder_needs_no_download(tmp_path, monkeypatch):
    def refuse(*args: object, **options: object) -> None:
        raise OSError("no download")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(epson, "FOLDER", tmp_path / "epson")
    with pytest.raises(OSError, match="no download"):
        epson.install()
    (tmp_path / "epson").mkdir()
    epson.install()
