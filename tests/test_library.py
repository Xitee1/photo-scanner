import numpy as np
import pytest

from photo_scanner import images
from photo_scanner.library import Library


@pytest.fixture
def library(tmp_path) -> Library:
    return Library(tmp_path / "photos", ".tif")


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
    touch(library, "foto-0001.tif.xmp")
    library.rename(library.photos()["foto-0001"], "Käfer 1965")
    assert sorted(path.name for path in library.folder.iterdir()) == [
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
