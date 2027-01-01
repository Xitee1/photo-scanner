import importlib
import io
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from lxml import etree

from photo_scanner import export, images, settings, sidecar
from photo_scanner.service import RequestError, Service

DATA = {"note": "Käfer & Oma", "taken": "1960/1965", "tags": ["Oma", "Album/Album 3"]}


def write(path, width: int, height: int, channels: int = 3, dpi=(1200, 1200)) -> None:
    ramp = np.linspace(0, 65535, width).astype(np.uint16)
    images.write(path, np.tile(ramp[None, :, None], (height, 1, channels)), dpi, "tiff")


def xmp_of(picture: bytes) -> etree._Element:
    begin = picture.index(b"<x:xmpmeta")
    return etree.fromstring(picture[begin : picture.index(b"</x:xmpmeta>") + len(b"</x:xmpmeta>")])


@pytest.mark.parametrize(
    ("size", "channels", "expected"),
    [((4000, 2000), 3, (3000, 1500)), ((1000, 3600), 1, (833, 3000)), ((800, 600), 3, (800, 600))],
)
def test_jpg(tmp_path, size, channels, expected):
    write(tmp_path / "a.tif", *size, channels)
    picture = export.jpg(tmp_path / "a.tif", DATA)
    pixels = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_UNCHANGED)
    assert (pixels.shape[1], pixels.shape[0]) == expected
    assert pixels.dtype == np.uint8
    middle = pixels[expected[1] // 2, expected[0] // 2]  # the tone curve stays as it is
    assert middle.mean() == pytest.approx(127.5, abs=2)
    root = xmp_of(picture)
    assert {root.findtext(f".//{tag}") for tag in sidecar.DATES} == {"1960-01-01T12:00:00"}
    assert b"K\xc3\xa4fer &amp; Oma" in picture
    assert b"Album/Album 3" in picture
    assert sidecar.SCAN.encode() not in picture


def test_scan_with_other_resolutions_gets_square_pixels(tmp_path):
    write(tmp_path / "a.tif", 1000, 300, dpi=(600, 300))
    picture = export.jpg(tmp_path / "a.tif", {})
    assert cv2.imdecode(np.frombuffer(picture, np.uint8), 1).shape[:2] == (600, 1000)


@pytest.fixture
def service(tmp_path, monkeypatch) -> Service:
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    web = importlib.import_module("photo_scanner.app")  # makes its folders at once
    service = Service(lambda event: None)
    monkeypatch.setattr(web, "service", service)
    for name in ("Käfer", "foto-0002", "foto-0003"):
        write(service.library.folder / f"{name}.tif", 60, 40)
    service.update_photo("Käfer", **DATA)
    return service


@pytest.fixture
def client(service) -> TestClient:
    web = importlib.import_module("photo_scanner.app")
    return TestClient(web.app)  # not started, so nothing looks for scanners


def test_downloads_one_photo(client):
    response = client.get("/api/download", params={"name": "Käfer"})
    assert response.headers["content-type"] == "image/jpeg"
    assert "filename*=UTF-8''K%C3%A4fer.jpg" in response.headers["content-disposition"]
    assert b"Album/Album 3" in response.content
    assert client.get("/api/download", params={"name": "missing"}).status_code == 404


def test_downloads_several_photos(client, service):
    folder = service.library.folder
    before = sorted(path.name for path in folder.iterdir())
    service._waiting.add("foto-0002")  # has a master, so it is not left out
    write(folder / "foto-0004-1.tif", 60, 40)
    with service._lock:  # like every change, the app still looks for unfinished ones
        service.library.write_sidecar("foto-0004", {"scans": [{"file": "foto-0004-1.tif"}]})
    names = ["Käfer", "foto-0002", "foto-0004"]
    archive = client.get("/api/download", params={"name": names})
    assert "filename*=UTF-8''photos.zip" in archive.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(archive.content)) as file:
        assert file.testzip() is None
        assert file.namelist() == ["Käfer.jpg", "foto-0002.jpg", "foto-0004.jpg"]
        assert cv2.imdecode(np.frombuffer(file.read("foto-0002.jpg"), np.uint8), 1).shape[1] == 60
    service._waiting.add("foto-0004")  # its first master is being calculated
    archive = client.get("/api/download", params={"name": names})
    with zipfile.ZipFile(io.BytesIO(archive.content)) as file:
        assert file.namelist() == ["Käfer.jpg", "foto-0002.jpg"]
    after = sorted(path.name for path in folder.iterdir() if not path.name.startswith("foto-0004"))
    assert after == before


def test_typed_date(client, service):
    assert client.get("/api/date", params={"text": "Juli 1965"}).json() == {"date": "1965-07"}
    assert client.get("/api/date", params={"text": " "}).json() == {"date": ""}
    refused = client.get("/api/date", params={"text": "1965-1960"})
    assert (refused.status_code, refused.json()["key"]) == (409, "invalid_date")
    with pytest.raises(RequestError):
        service.parse_date("abc")
