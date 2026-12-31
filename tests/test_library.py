import cv2
import numpy as np
import pytest
import tifffile

from photo_scanner import images, settings
from photo_scanner.library import Library
from photo_scanner.service import Service
from photo_scanner.settings import Settings


@pytest.fixture
def library(tmp_path) -> Library:
    library = Library(tmp_path / "photos", ".tif")
    library.usual.use()
    return library


def touch(library: Library, *names: str) -> None:
    for name in names:
        (library.folder / name).write_text("")


def test_groups_files_by_photo(library):
    touch(library, "foto-0001.tif", "foto-0001-1.tif", "foto-0001-12.tif")
    touch(library, "foto-0001-note-1.tif", "foto-0001.tif.xmp", "foto-0002.tif", ".hidden.tif")
    photos = library.photos()
    assert list(photos) == ["foto-0001", "foto-0002"]
    photo = photos["foto-0001"]
    assert photo.master.name == "foto-0001.tif"
    assert list(photo.scans) == [1, 12]
    assert list(photo.notes) == [1]
    assert len(photo.files) == 5


def test_numbers_in_names_are_not_scans(library):
    touch(library, "summer-12.jpg", "foto-123.tif", "foto-123-1.tif")
    assert list(library.photos()) == ["foto-123", "summer-12"]


def test_scan_without_master_belongs_to_its_sidecar(library):
    touch(library, "foto-0003.tif.xmp", "foto-0003-1.tif")
    assert list(library.photos()["foto-0003"].scans) == [1]


def test_next_name_counts_on(library):
    assert library.next_name("foto", 4) == "foto-0001"
    touch(library, "foto-0007-1.tif", "foto-0007.tif.xmp", "other-0040.tif")
    assert library.next_name("foto", 4) == "foto-0008"


def test_rename_keeps_all_files_together(library):
    touch(library, "foto-0001.tif", "foto-0001-1.tif", "foto-0001-note-1.tif")
    library.write_sidecar("foto-0001", {"note": "Oma"})
    with library.changes.begin() as change:
        library.rename(change, [(library.photo("foto-0001"), "Käfer 1965", {"note": "Opa"})])
    assert library.read_sidecar(library.photo("Käfer 1965")) == {"note": "Opa"}
    assert sorted(path.name for path in library.folder.iterdir()) == [
        ".photo-scanner",
        ".trash",  # the earlier version of the sidecar
        "Käfer 1965-1.tif",
        "Käfer 1965-note-1.tif",
        "Käfer 1965.tif",
        "Käfer 1965.tif.xmp",
    ]


@pytest.mark.parametrize(
    ("file_format", "suffix"), [("tiff", ".tif"), ("tiff-zlib", ".tif"), ("png", ".png")]
)
@pytest.mark.parametrize("channels", [1, 3])
def test_files_are_lossless(tmp_path, file_format, suffix, channels):
    image = np.random.default_rng(0).integers(0, 65535, (70, 90, channels), np.uint16)
    path = tmp_path / f"image{suffix}"
    images.write(path, image, (2400, 1200), file_format)
    assert np.array_equal(images.read(path), image)
    assert images.read_dpi(path) == pytest.approx((2400, 1200), rel=1e-3)


@pytest.mark.parametrize("suffix", [".tif", ".png", ".jpg"])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("bits", [8, 16])
def test_knows_the_shape_from_the_beginning_of_a_file(tmp_path, suffix, channels, bits):
    """Whole files would take long over the network."""
    if suffix == ".jpg" and (bits, channels) not in ((8, 1), (8, 3)):
        return
    image = np.zeros((700, 900, channels), np.uint8 if bits == 8 else np.uint16)
    image[::7] = 99
    path = tmp_path / f"image{suffix}"
    if suffix == ".tif":
        tifffile.imwrite(path, image, photometric="rgb" if channels > 1 else "minisblack")
    else:
        cv2.imwrite(str(path), image)
    if suffix == ".jpg":  # cameras put much before the size
        data = path.read_bytes()
        path.write_bytes(data[:2] + b"\xff\xe1" + (60002).to_bytes(2) + bytes(60000) + data[2:])
    shape = images.read(path).shape
    if suffix != ".tif":
        path.write_bytes(path.read_bytes()[: 100 if suffix == ".png" else 60700])
    known = images.read_shape(path)
    known = known if len(known) == 4 else (*known[:2], 1, known[2])  # a gray TIFF
    assert (*known[:2], min(known[2], 3), known[3]) == (*shape, bits // 8)


def test_saves_directly_in_the_mounted_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / ".config")
    (tmp_path / "below").mkdir()
    for name in ("a.tif", "below/b.tif"):
        images.write(tmp_path / name, np.zeros((9, 9, 3), np.uint8), None, "tiff")
    app = Service(lambda event: None)
    assert app.library.folder == tmp_path
    assert list(app.library.photos()) == ["a"]
    app.delete_photos(["a"])
    assert not app.library.photos() and list((tmp_path / ".trash").glob("*/a.tif"))
    assert list(app.library.photos("below")) == ["below/b"]
    app.update_settings(Settings(folder="below"))  # this place only changes in the file
    assert app.library.folder == Service(lambda event: None).library.folder == tmp_path
    (tmp_path / ".config" / "settings.yaml").write_text("folder: below\n")
    assert Service(lambda event: None).library.folder == tmp_path / "below"
