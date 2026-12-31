import os
import threading
import time

import cv2
import numpy as np
import pytest

from photo_scanner import images, previews
from photo_scanner.previews import LARGE, SMALL, Previews


@pytest.fixture
def reader(monkeypatch) -> list[str]:
    """Reading takes long. Returns the names of the files in the order in which they are read."""
    names, now = [], []

    def read(path) -> np.ndarray:
        names.append(path.name)
        now.append(1)
        assert len(now) <= 2
        time.sleep(0.15)
        now.pop()
        if path.name == "broken.tif":
            raise ValueError("broken")
        return np.full((3000, 4000, 3), 200, np.uint8)

    monkeypatch.setattr(images, "read", read)
    monkeypatch.setattr(images, "read_dpi", lambda path: None)
    return names


@pytest.fixture
def files(tmp_path) -> dict:
    paths = [tmp_path / f"{name}.tif" for name in ("a", "b", "c", "d", "broken")]
    for path in paths:
        path.write_bytes(b"content")
    return {path.stem: path for path in paths}


class Waiting(Previews):
    def __init__(self, folder) -> None:
        self.ready = threading.Semaphore(0)
        super().__init__(folder / "previews", lambda name: self.ready.release())

    def wait(self, count: int = 1) -> None:
        for _ in range(count):
            assert self.ready.acquire(timeout=5)


def test_reads_a_file_once_and_keeps_it(files, reader, tmp_path):
    first = Waiting(tmp_path)
    first.start()
    assert first.get(files["a"], SMALL) is None
    assert first.get(files["a"], LARGE) is None
    first.wait()
    for size in (SMALL, LARGE):
        data = np.frombuffer(first.get(files["a"], size), np.uint8)
        assert max(cv2.imdecode(data, cv2.IMREAD_COLOR).shape) == size
    assert Waiting(tmp_path).get(files["a"], LARGE)  # after a restart
    renamed = files["a"].with_name("e.tif")
    files["a"].rename(renamed)
    first.moved(files["a"], renamed)
    assert first.get(renamed, SMALL)
    assert reader == ["a.tif"]
    os.utime(renamed, (1, 1))  # changed by another program
    assert first.get(renamed, SMALL) is None
    first.wait()
    assert reader == ["a.tif", "e.tif"]


def test_selected_picture_comes_first(files, reader, tmp_path):
    app = Waiting(tmp_path)
    for name in ("a", "b", "c"):
        app.get(files[name], SMALL)
    app.get(files["a"], LARGE)
    app.start()
    app.wait(3)
    assert set(reader[:2]) == {"a.tif", "c.tif"}  # selected, and the one that was asked for last
    assert reader[2] == "b.tif"


def test_file_that_cannot_be_read(files, reader, tmp_path):
    app = Waiting(tmp_path)
    app.start()
    assert app.get(files["broken"], LARGE) is None
    app.wait()
    assert app.get(files["broken"], LARGE)
    assert reader == ["broken.tif"]


def test_forgets_what_was_not_used_for_long(files, tmp_path, monkeypatch):
    app = Waiting(tmp_path)
    picture = np.random.default_rng(0).integers(0, 255, (600, 800, 3), np.uint8)
    folder = tmp_path / "previews"

    def add(name: str) -> None:
        app.add(files[name], files[name].stat(), app.make(picture, None))

    add("a")
    size = sum(file.stat().st_size for file in folder.iterdir())
    monkeypatch.setattr(previews, "LIMIT", int(2.5 * size))
    add("b")
    for file in folder.iterdir():
        os.utime(file, (1000, 1000))
    assert app.get(files["a"], SMALL) and app.get(files["a"], LARGE)
    add("c")
    assert app.get(files["a"], LARGE) and app.get(files["c"], LARGE)
    assert app.get(files["b"], LARGE) is None
