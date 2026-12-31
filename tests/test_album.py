"""What the app knows about a folder without asking for every file again and again."""

import os
from pathlib import Path

import pytest

from photo_scanner import library as module
from photo_scanner import sidecar
from photo_scanner.library import Library
from tests.test_library import touch


@pytest.fixture
def library(tmp_path) -> Library:
    library = Library(tmp_path / "photos", ".tif")
    library.usual.use()
    return library


@pytest.fixture
def asked(monkeypatch) -> list[str]:
    """The files whose times or contents are read."""
    names = []
    for name in ("_info", "_read"):
        real = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda path, real=real: (names.append(path.name), real(path))[1]
        )
    return names


def write(library: Library, name: str, **data: object) -> Path:
    path = library.folder / f"{name}.tif.xmp"
    sidecar.write(path, data)
    os.utime(path, (1000, 1000))
    return path


def test_knows_everything_after_one_look(library, asked):
    touch(library, "a.tif", "a-1.tif", "b.tif", "notes.txt")
    write(library, "a", note="Oma")
    (library.folder / "Album").mkdir()
    (library.folder / "link.tif").symlink_to(library.folder / "a.tif")
    album = library.look("")
    assert (album.is_there, album.is_empty, album.folders) == (True, False, ["Album"])
    assert list(library.photos_of("", album)) == ["a", "b"] == list(library.photos())
    assert album.sidecars["a.tif.xmp"]["note"] == "Oma"
    assert album.files["a.tif.xmp"][1] == 1000 * 10**9
    assert sorted(asked) == ["a-1.tif", "a.tif", "a.tif.xmp", "a.tif.xmp", "b.tif"]
    asked.clear()
    assert library.look("") is album and not asked


def test_only_looks_at_what_the_app_has_changed(library, asked):
    touch(library, "a.tif", "b.tif")
    for name in ("a", "b"):
        write(library, name)
    library.look("")
    asked.clear()
    version = library.version
    library.write_sidecar("a", {"note": "Opa"})
    assert library.version > version
    asked.clear()
    assert library.look("").sidecars["a.tif.xmp"]["note"] == "Opa"
    assert asked == ["a.tif.xmp", "a.tif.xmp"]
    for name in ("tif", "tif.xmp"):
        path = library.folder / f"b.{name}"
        library.changed(path, path.rename(library.folder / f"c.{name}"))
    assert list(library.photos_of("", library.look(""))) == ["a", "c"]
    library.make_folder("", "Album")
    assert library.look("").folders == ["Album"]


def test_finds_changes_of_others(library, asked, monkeypatch):
    touch(library, "a.tif", "b.tif")
    path = write(library, "a", note="Oma")
    write(library, "b")
    library.look("")
    write(library, "a", note="Ulla")
    os.utime(path, (2000, 2000))
    assert library.look("").sidecars["a.tif.xmp"]["note"] == "Oma"  # nobody has told it
    asked.clear()
    assert library.look("", fresh=True).sidecars["a.tif.xmp"]["note"] == "Ulla"
    assert asked.count("a.tif.xmp") == 2 and asked.count("b.tif.xmp") == 1  # it is the same file
    path.write_text("<x:xmp")
    library.look_again(path)  # the watcher has told it
    assert library.look("").sidecars["a.tif.xmp"] is None
    (library.folder / "b.tif").unlink()
    monkeypatch.setattr(module, "KEPT_SECONDS", 0)
    assert list(library.photos_of("", library.look(""))) == ["a"]


def test_young_files_are_read_again(library):
    """The time of a file may stay the same if it changes twice at once."""
    touch(library, "a.tif")
    path = library.folder / "a.tif.xmp"
    sidecar.write(path, {"note": "Oma"})
    info = path.stat()
    library.look("")
    sidecar.write(path, {"note": "Eva"})
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert path.stat().st_size == info.st_size
    assert library.look("", fresh=True).sidecars["a.tif.xmp"]["note"] == "Eva"


def test_a_change_during_a_look_is_seen_by_the_next_one(library, monkeypatch):
    touch(library, "a.tif")
    path = write(library, "a", note="Oma")
    real = module._read

    def read(path: Path) -> dict:
        data = real(path)
        monkeypatch.setattr(module, "_read", real)
        library.write_sidecar("a", {"note": "Opa"})
        return data

    monkeypatch.setattr(module, "_read", read)
    version = library.version
    assert library.look("").sidecars[path.name]["note"] == "Oma"
    assert library.version != version  # whoever has asked knows that this was too early
    assert library.look("").sidecars[path.name]["note"] == "Opa"


def test_forgets_everything_after_a_failure(library, asked, monkeypatch):
    touch(library, "a.tif", "b.tif")
    library.look("")
    library.changed(library.folder / "a.tif")
    with monkeypatch.context() as patch:
        patch.setattr(library, "_list", lambda folder: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            library.look("")
    asked.clear()
    library.look("")
    assert sorted(asked) == ["a.tif", "b.tif"]


def test_a_folder_that_is_gone(library):
    album = library.look("Album")
    assert not album.is_there and not library.photos_of("Album", album)
    library.make_folder("", "Album")
    album = library.look("Album")
    assert album.is_there and album.is_empty
    (library.folder / "Album" / ".hidden").touch()
    assert not library.look("Album", fresh=True).is_empty


def test_reads_only_new_sidecars_if_anything_may_have_changed(library, asked):
    touch(library, "a.tif", "b.tif")
    for name in ("a", "b"):
        write(library, name)
    library.look("")
    asked.clear()
    version = library.version
    library.look_again()
    library.look("")
    assert sorted(asked) == ["a.tif", "a.tif.xmp", "b.tif", "b.tif.xmp"]  # only their times
    assert library.version == version  # nobody has to begin again


def test_a_change_does_not_forget_the_other_files(library, asked):
    touch(library, "a.tif", "a-1.tif", "b.tif", "c.tif")
    library.look("")
    for name in ("a", "a-1"):
        path = library.folder / f"{name}.tif"
        library.changed(path, path.rename(library.folder / f"x{name}.tif"))
    asked.clear()
    assert list(library.photos_of("", library.look(""))) == ["b", "c", "xa"]
    assert sorted(asked) == ["xa-1.tif", "xa.tif"]


def test_finds_a_photo_like_all_of_them(library):
    """Only with the files whose names begin like that of the photo."""
    names = ["foto", "foto-1", "foto-12", "foto-12-1", "foto-note-1", "foto-0012", "foto-0012-2"]
    names += ["a-3", "a-3-1", "b", "b-1-1", "foto2", "Foto"]
    touch(library, *(f"{name}.tif" for name in names), "a.tif.xmp")
    write(library, "empty", master={"empty": True})
    library.unsaved[library.folder / "new-1.tif"] = "new"
    photos = library.photos()
    assert {"foto", "empty", "new"} <= photos.keys()
    for name in [*names, "a", "empty", "new", "new-1", "nobody"]:
        assert library.find(name) == photos.get(name), name
