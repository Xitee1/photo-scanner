"""Pictures from a camera, from the upload to the master."""

import hashlib
import io
import struct
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import tifffile
from lxml import etree

from photo_scanner import camera, export, images, papers, raw
from photo_scanner.errors import RequestError
from tests import test_service as drawn
from tests.camera import FOCAL, MODEL, PX, SIZE, Camera, lay, raw_file, scene, sheet, table
from tests.conftest import draw_photo, soon
from tests.test_service import wait

app = drawn.app  # the fixture
LAMP = {"lamp": (1, 0.9, 0.75), "falloff": 0.4}
SECRETS = (b"2026:12:24", b"SECRET-SERIAL", b"SECRET LENS")
CAMERA_FIELDS = {"DateTime", "DateTimeOriginal", "Model", "BodySerialNumber", "LensModel"}
PRINT = draw_photo(150, 100, 4)


def exif(view: Camera) -> bytes:
    """What a camera writes into its files, also what nobody else has to know."""

    def ascii_(tag: int, text: str) -> tuple:
        return tag, 2, len(text) + 1, text.encode() + b"\0"

    def ratio(tag: int, *values: tuple[int, int]) -> tuple:
        return tag, 5, len(values), b"".join(struct.pack("<II", *value) for value in values)

    def table(entries: list[tuple], start: int) -> bytes:
        rows, more = b"", b""
        for tag, kind, number, value in sorted(entries):
            if len(value) > 4:
                place = start + 2 + 12 * len(entries) + 4 + len(more)
                more, value = more + value + b"\0" * (len(value) % 2), struct.pack("<I", place)
            rows += struct.pack("<HHI", tag, kind, number) + value.ljust(4, b"\0")
        return struct.pack("<H", len(entries)) + rows + bytes(4) + more

    density = round(view.focal / FOCAL * 25.4 * 1000), 1000
    details = [
        ascii_(0x9003, "2026:12:24 18:00:00"),
        ratio(0x920A, (FOCAL, 1)),
        ratio(0xA20E, density),
        (0xA210, 3, 1, struct.pack("<H", 2)),
        ascii_(0xA431, "SECRET-SERIAL"),
        ascii_(0xA434, "SECRET LENS"),
    ]
    place = [ascii_(1, "N"), ratio(2, (48, 1), (33, 1), (0, 1))]

    def main(details_at: int, place_at: int) -> bytes:
        entries = [
            ascii_(0x0110, MODEL),
            ascii_(0x0132, "2026:12:24 18:00:00"),
            (0x8769, 4, 1, struct.pack("<I", details_at)),
            (0x8825, 4, 1, struct.pack("<I", place_at)),
        ]
        return table(entries, 8)

    details_at = 8 + len(main(0, 0))
    place_at = details_at + len(table(details, details_at))
    tables = main(details_at, place_at) + table(details, details_at) + table(place, place_at)
    return b"II*\0" + struct.pack("<I", 8) + tables


def file_of(picture: np.ndarray, view: Camera, suffix: str = ".jpg") -> bytes:
    """A file like from a camera, with a date, a place and a serial number."""
    if suffix == ".jpg":
        pixels = images.to_bits(picture, 8)[..., ::-1]
        data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tobytes()
        content = b"Exif\0\0" + exif(view)
        return data[:2] + b"\xff\xe1" + struct.pack(">H", len(content) + 2) + content + data[2:]
    return cv2.imencode(suffix, picture[..., ::-1])[1].tobytes()


def upload(app, data: bytes, name: str = "IMG_1.JPG", kind="photo", place="", photo=None) -> str:
    target = app.check_import(kind, place, photo)
    arriving = app.imports.begin(name)
    try:
        arriving.write(data)
        digest = arriving.finish()
        return app.imports.take(arriving, digest, kind, place, target)
    finally:
        arriving.forget()


def ready(app) -> None:
    soon(lambda: app.imports._jobs.submit(lambda: None).result(), 60)
    wait(app)


def set_up(app, view: Camera) -> dict:
    white = scene("wood", (sheet(), 210, 150, 1), camera=view, **LAMP)
    arriving = app.imports.begin("sheet.jpg")
    try:
        arriving.write(file_of(white, view))
        arriving.finish()
        found = app.imports.measure(arriving)
    finally:
        arriving.forget()
    app.finish_camera()
    return found


def master(app, name: str = "foto-0001") -> np.ndarray:
    return images.read(app.library.folder / f"{name}.tif")


def check_xmp(packet: bytes) -> None:
    root = etree.fromstring(packet)
    for element in root.iter():
        for key in (element.tag, *element.attrib):
            name = etree.QName(key).localname
            assert name not in CAMERA_FIELDS and not name.startswith("GPS")
    assert not any(secret in packet for secret in SECRETS)


def test_a_picture_becomes_a_photo_and_its_file_stays_the_same(app):
    view = Camera(330, (8, 5), 4)
    data = file_of(scene("wood", (PRINT, 200, 150, 5), camera=view, **LAMP), view)
    original = raw._exif_of_jpeg(io.BytesIO(data))
    assert original and all(secret in original for secret in SECRETS)
    upload(app, data)
    ready(app)
    app.turn("foto-0001", 90)
    ready(app)
    (photo,) = app.photos_state()["photos"]
    folder = app.library.folder
    assert (folder / "foto-0001-1.jpg").read_bytes() == data
    # The picture without its border, which was 142 x 92 mm. Nobody knows how large it was.
    width, height = photo["master"]["size_mm"]
    assert height / width == pytest.approx(142 / 92, rel=0.01)
    assert photo["master"]["no_size"] and images.read_dpi(folder / "foto-0001.tif") is None
    assert not photo["check"] and photo["taken"] == ""
    # Compressed pixels can contain arbitrary byte sequences, including "GPS".
    with tifffile.TiffFile(folder / "foto-0001.tif") as file:
        for tag in file.pages[0].tags:
            assert tag.name not in CAMERA_FIELDS and tag.name not in {"ExifTag", "GPSTag"}
            if tag.name == "XMP":
                check_xmp(tag.value)
            elif isinstance(tag.value, str | bytes):
                value = tag.value.encode() if isinstance(tag.value, str) else tag.value
                assert not any(secret in value for secret in SECRETS)
    check_xmp((folder / "foto-0001.tif.xmp").read_bytes())
    download = dict(app.jpgs(["foto-0001"]))["foto-0001.jpg"]
    _, kinds, blocks = cv2.imdecodeWithMetadata(
        np.frombuffer(download, np.uint8), flags=cv2.IMREAD_REDUCED_GRAYSCALE_8
    )
    assert cv2.IMAGE_METADATA_EXIF not in kinds and cv2.IMAGE_METADATA_XMP in kinds
    for kind, block in zip(kinds, blocks, strict=True):
        if kind == cv2.IMAGE_METADATA_XMP:
            check_xmp(block.tobytes().removeprefix(export._XMP_HEADER))
    assert not any(app.imports._folder.iterdir()) and not any(app._shelf._folder.iterdir())


def test_the_white_sheet_tells_the_size_and_evens_out_the_light(app):
    view = Camera(420, (-15, 10), -5)
    found = set_up(app, view)
    assert found["dpi"] == pytest.approx(view.focal / view.distance * 25.4, rel=0.03)
    print_ = np.full_like(PRINT, 0.45)
    print_[400:700, 600:1000] = 0.15
    data = file_of(scene("wood", (print_, 220, 140, 5), camera=view, **LAMP), view)
    upload(app, data)
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert sorted(photo["master"]["size_mm"]) == pytest.approx([100, 150], abs=1.5)
    assert photo["scans"][0]["camera_setup"] == found["measured"]
    assert images.read_dpi(app.library.folder / "foto-0001.tif")[0] == photo["master"]["dpi"]
    linear = images.decode(master(app))
    height, width = linear.shape[:2]
    places = [(0.15, 0.2), (0.15, 0.8), (0.85, 0.2), (0.85, 0.8)]
    spots = [linear[int(y * height) :, int(x * width) :][:20, :20].mean((0, 1)) for y, x in places]
    assert np.ptp(spots, axis=0).max() / np.mean(spots) < 0.05  # it was 40 % at first
    assert np.ptp(np.mean(spots, axis=0)) / np.mean(spots) < 0.03  # and the lamp was yellow

    app.switch_camera(app.scanner_state()["cameras"][0]["id"], False)
    upload(app, file_of(scene("wood", (PRINT, 220, 140, 5), camera=view, **LAMP), view))
    ready(app)
    assert app.photos_state()["photos"][1]["master"]["no_size"]


def test_pictures_are_added_combined_separated_and_deleted_like_scans(app):
    view = Camera(330)
    first = file_of(scene("cardboard", (PRINT, 200, 150, 3), camera=view, **LAMP), view)
    tilted = Camera(360, (12, -6), 8)
    second = scene("cloth", (PRINT, 215, 140, -4), camera=tilted, seed=2, **LAMP)
    upload(app, first)
    ready(app)
    assert app.imports.known(hashlib.sha256(first).hexdigest(), "") == "foto-0001"
    upload(app, file_of(second, tilted, ".png"), "IMG_2.png", "scan", "", "foto-0001")
    upload(app, first, "IMG_1.JPG", "note", "", "foto-0001")
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert photo["master"]["combined_from"] == ["foto-0001-1.jpg", "foto-0001-2.png"]
    folder = app.library.folder
    assert (folder / "foto-0001-note-1.jpg").read_bytes() == first
    app.turn("foto-0001", 90, "foto-0001-note-1.jpg")
    note = app.photos_state()["photos"][0]["notes"][0]
    height, width = app.picture(folder / "foto-0001-note-1.jpg").shape[:2]
    assert height > width and note["turn"] == 90

    small = [draw_photo(90, 60, 3, seed=seed) for seed in (4, 5)]
    both = scene("black", (small[0], 145, 150, 2), (small[1], 270, 145, -3), camera=view, **LAMP)
    upload(app, file_of(both, view))
    ready(app)
    names = [photo["name"] for photo in app.photos_state()["photos"]]
    assert names == ["foto-0001", "foto-0002", "foto-0003"]
    assert app.photos_state()["last"] == names[1:]  # both can be chosen for the next note
    originals = [(folder / f"foto-000{n}-1.jpg").read_bytes() for n in (2, 3)]
    assert originals[0] == originals[1] == file_of(both, view)

    app.delete_raws(["foto-0002"], originals=["foto-0002"])
    app._tidying.submit(lambda: None).result(60)
    assert not (folder / "foto-0002-1.jpg").exists()
    app.undo(next(e["undo"] for e in reversed(app.events) if e["key"] == "raws_deleted"))
    assert (folder / "foto-0002-1.jpg").read_bytes() == originals[0]


def test_an_imported_photo_is_like_any_other(app):
    view = Camera(330)
    upload(app, file_of(scene("wood", (PRINT, 200, 150, 5), camera=view, **LAMP), view))
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert (photo["freshened"], photo["done"]) == (False, False)
    app.freshen(["foto-0001"], {"brightness": 20, "contrast": 0, "cast": 0})
    app.set_done(["foto-0001"], True)
    wait(app)
    (photo,) = app.photos_state()["photos"]
    assert (photo["freshened"], photo["done"]) == (True, True)
    saved = app.library.photo("foto-0001")
    (entry,) = app.library.read_sidecar(saved)["scans"]
    entry["size_mm"] = [150, 100]
    assert not app._small_scan(saved.scans[1], entry)  # it was never on the glass


def test_no_photo_on_a_page_is_missing(app, monkeypatch):
    """One for a passport beside a large one."""
    monkeypatch.setattr(app, "_ask_rebuild", lambda name: None)  # the masters do not matter here
    view = Camera(400)
    places = (PRINT, 160, 150, 2), (draw_photo(35, 45, 2, seed=4), 280, 130, -5)
    page = file_of(scene("cream", *places, camera=view, **LAMP), view)
    digest = hashlib.sha256(page).hexdigest()
    upload(app, page)
    ready(app)
    both = app.photos_state()["photos"]
    assert [(one["name"], one["check"]) for one in both] == [("foto-0001", []), ("foto-0002", [])]
    assert app.imports.known(digest, "") == "foto-0001"
    app.delete_photos(["foto-0002"])
    assert app.imports.known(digest, "") is None  # one of them would not come back otherwise
    id_ = upload(app, page, "again.jpg", "scan", "", "foto-0001")
    ready(app)
    assert app.imports.state()["made"][id_] == (1, 1)  # the other one is told


def test_what_may_be_another_photo_is_told(app):
    """An oval one has no straight edges, so nobody can be sure."""
    view = Camera(400)
    ground = lay(table("black", 420, 300), (PRINT, 160, 150, 2))
    cv2.ellipse(ground, (290 * PX, 150 * PX), (22 * PX, 28 * PX), 0, 0, 360, (0.8, 0.78, 0.7), -1)
    upload(app, file_of(view.take(ground, **LAMP), view))
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert photo["check"] == ["more"] and photo["raws"] == "more"
    width, height = photo["master"]["size_mm"]
    assert max(width, height) / min(width, height) == pytest.approx(142 / 92, rel=0.02)
    scan = photo["scans"][0]
    assert scan["size_mm"][0] > 1.4 * width  # the other one is seen in the scan
    app.separate(photo["name"], scan["file"], [0.72, 0, 0.72, 1], scan["version"])
    wait(app)
    assert len(app.photos_state()["photos"]) == 2


def test_what_is_not_clear_is_kept_and_marked(app):
    view = Camera(330)
    noise = np.random.default_rng(1).random((SIZE[1] // 90, SIZE[0] // 90, 3)).astype(np.float32)
    picture = (cv2.resize(noise, SIZE) * 65535).clip(0, 65535).astype(np.uint16)
    upload(app, file_of(picture, view))
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert photo["check"] == ["crop"]
    assert min(master(app).shape[:2]) > 0.9 * SIZE[1]
    with pytest.raises(RequestError, match="no_picture"):
        upload(app, b"%PDF-1.7 not a picture", "IMG_3.JPG")
    with pytest.raises(RequestError, match="no_picture"):
        upload(app, b"anything", "film.mov")


@pytest.mark.parametrize("damaged", ["picture", "both", "record"])
def test_a_damaged_shelf_never_takes_the_file_of_a_camera_along(app, monkeypatch, damaged):
    """The upload is gone already, and the drive is missing. Then this is the only one here."""
    monkeypatch.setattr(app, "_find_place", Mock(side_effect=OSError("the drive is gone")))
    view = Camera(330)
    data = file_of(scene("wood", (PRINT, 200, 150, 5), camera=view, **LAMP), view)
    upload(app, data)
    soon(lambda: app.imports._jobs.submit(lambda: None).result(), 60)
    shelf = app._shelf._folder
    (picture,), (record,), (original,) = (shelf.glob(f"*.{end}") for end in ("npy", "json", "jpg"))
    assert not any(app.imports._folder.iterdir())
    before = np.load(picture)
    if damaged != "record":
        picture.write_bytes(picture.read_bytes()[:1000])
    if damaged == "both":
        original.write_bytes(data[:300])  # nothing can be made of it any more
    if damaged == "record":
        record.write_text("{")
    scans = list(app._shelf.scans(str(app.library.folder)))
    if damaged == "picture":
        assert np.array_equal(scans[0].image, before) and original.read_bytes() == data
        assert not app._shelf.broken
    else:
        assert not scans and app._shelf.broken
        aside = (shelf / "broken" / original.name).read_bytes()
        assert aside == (data if damaged == "record" else data[:300])


def test_a_raw_file_is_developed_without_any_improvement(app):
    """Half of the light is half of the value, whatever else is in the picture."""
    view = Camera(330)
    linear = images.decode(scene("wood", (PRINT, 200, 150, 5), camera=view, **LAMP))
    linear[:200, :200], linear[:200, 200:400] = 0.4, 0.2
    data = raw_file(linear)
    path = app.library.folder / "a.cr2"
    path.write_bytes(data)
    developed = raw.develop(path)[:, :, :] / 65535
    path.unlink()
    assert developed.shape == linear.shape
    assert developed[50:150, 50:150].mean((0, 1)) == pytest.approx([0.4] * 3, rel=0.02)
    assert developed[50:150, 250:350].mean((0, 1)) == pytest.approx([0.2] * 3, rel=0.02)
    assert np.abs(developed - linear)[300:-300, 300:-300].mean() < 0.01
    upload(app, data, "IMG_1.CR2")
    ready(app)
    (photo,) = app.photos_state()["photos"]
    assert photo["scans"][0]["file"] == "foto-0001-1.cr2" and photo["master"]["depth"] == 16
    assert (app.library.folder / "foto-0001-1.cr2").read_bytes() == data


def test_a_doubtful_outline_never_wins_over_a_clear_one():
    """Seen with a real photo on white paper, one edge was found in two places."""
    clear = np.array([[179, 50], [1307, 60], [1302, 859], [176, 849]], float)
    doubtful = np.array([[182, 50], [1307, 60], [1302, 859], [136, 848]], float)
    found = [papers.Paper(doubtful, 0.48), papers.Paper(clear, 1.0)]
    (chosen,) = papers._chosen(np.full((933, 1400, 3), 80, np.float32), found)
    assert chosen.corners is clear


def test_the_light_survives_the_sidecar():
    values = np.random.default_rng(1).uniform(0.4, 1.2, (5, 7, 3)).astype(np.float32)
    light = camera.unpacked(camera.packed(camera.LightField(values, 8.0)))
    assert np.allclose(light.values, values, atol=1e-4) and light.step == 8
