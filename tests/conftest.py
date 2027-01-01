"""Draws photos and puts them on the glass, so the tests need no scanner."""

import os
import queue
import re
import shutil
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from photo_scanner import copies, images, service, workers
from photo_scanner.images import MM_PER_INCH
from photo_scanner.processing import Scan

CHROMIUM = shutil.which("chromium") or shutil.which("google-chrome")
DPI = 300
LID = (0.942, 0.950, 0.944)
PAPER = (0.93, 0.90, 0.83)
WHITE_PAPER = (0.945, 0.93, 0.89)
WHITE_PAGE = (0.93, 0.92, 0.90)  # of an album

workers.be_modest()


def _group_for(item: pytest.Item) -> str:
    """About 650 seconds of work per group in the GitHub run of 19a2649."""
    file = item.path.stem
    if file == "test_service" and item.name < "test_t":
        return "1"
    if file in {"test_browser", "test_safety", "test_shown"}:
        return "2"
    if file in {"test_doubts", "test_folders", "test_power", "test_processing", "test_usual"}:
        return "3"
    return "4"  # the rest of test_service and all new files


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if group := os.environ.get("TEST_GROUP"):
        selected, others = [], []
        for item in items:
            (selected if _group_for(item) == group else others).append(item)
        config.hook.pytest_deselected(items=others)
        items[:] = selected


def only_if(is_possible: object, reason: str) -> pytest.MarkDecorator:
    """Skips a test that is not possible here. With ALL_TESTS=1 it fails instead."""
    return pytest.mark.skipif(not is_possible and not os.environ.get("ALL_TESTS"), reason=reason)


@pytest.fixture(autouse=True)
def has_room_for_copies() -> Iterator[None]:
    """However full the disk of this computer is. Not with ``monkeypatch``, it would end after
    ``tmp_path`` then, and what a test has replaced would still be there while this is removed."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(copies, "FREE", 0)
        yield


def draw_photo(
    width: float = 100, height: float = 70, border: float = 4, *, seed: int = 1, moved: float = 0
) -> np.ndarray:
    """A print with a cream border, display values from 0 to 1.

    ``seed`` changes the whole picture, ``moved`` only the place of the objects in it, in mm.
    """
    px = DPI / MM_PER_INCH
    w, h = round(width * px), round(height * px)
    random = np.random.default_rng(seed)
    shift = round(moved * px)
    noise = cv2.resize(random.random((h // 12, w // 12)).astype(np.float32), (w, h))
    fine = cv2.resize(random.random((h // 3, w // 3)).astype(np.float32), (w, h))
    picture = 0.12 + 0.35 * noise + 0.15 * fine
    cv2.rectangle(picture, (w // 5 + shift, h // 2), (w // 2 + shift, h * 4 // 5), 0.7, cv2.FILLED)
    cv2.circle(picture, (w * 3 // 4 - shift, h // 3), h // 8, 0.05, cv2.FILLED)
    text = np.zeros((h, w), np.uint8)
    cv2.putText(text, "PHOTO 700", (w // 4 + shift, h * 7 // 10), 0, 2.5, 255, 8)
    picture[text > 127] = 0.1
    photo = np.repeat(picture[..., None], 3, axis=2) * (1.0, 0.97, 0.9)
    edge = round(border * px)
    if edge:
        framed = np.full_like(photo, PAPER)
        framed[edge:-edge, edge:-edge] = photo[edge:-edge, edge:-edge]
        photo = framed
    return photo.astype(np.float32)


def draw_uneven(left: float, top: float, right: float, bottom: float, *, what: str = ""):
    """A print of 100 x 80 mm whose borders in mm are not the same.

    ``what`` puts "writing" on the bottom one, or a "bright" part into the picture above it.
    """
    px = DPI / MM_PER_INCH
    picture = draw_photo(100 - left - right, 80 - top - bottom, 0)
    if what == "bright":
        width = picture.shape[1]
        picture[picture.shape[0] // 2 :, width // 3 : width * 2 // 3] = 0.985 * np.float32(PAPER)
    photo = np.full((round(80 * px), round(100 * px), 3), PAPER, np.float32)
    y, x = round(top * px), round(left * px)
    photo[y : y + picture.shape[0], x : x + picture.shape[1]] = picture
    if what == "writing":
        place = round(25 * px), round((80 - bottom / 3) * px)
        text = np.zeros(photo.shape[:2], np.uint8)
        cv2.putText(text, "Oma 1957", place, 0, 2, 255, 5)
        photo[text > 127] = 0.3, 0.3, 0.5
    return photo


def draw_snow(border: float = 0, paper: tuple = WHITE_PAPER) -> np.ndarray:
    """A print whose lower half is as white as its paper, with a slope."""
    photo = draw_photo(border=0)
    height, width = photo.shape[:2]
    slope = height // 2 + np.arange(width) // 10
    photo[np.arange(height)[:, None] > slope] = paper
    if edge := round(border * DPI / MM_PER_INCH):
        framed = np.full_like(photo, paper)
        framed[edge:-edge, edge:-edge] = photo[edge:-edge, edge:-edge]
        photo = framed
    return photo


def place(
    photo: np.ndarray,
    angle: float,
    margin: float = 5,
    seed: int = 0,
    lid: tuple = LID,
    shadow: float = 0.45,
) -> Scan:
    """Scan of a photo that lies on the glass rotated clockwise by ``angle`` degrees.

    Without ``shadow`` it is glued to a page with the colour ``lid``.
    """
    px = DPI / MM_PER_INCH
    h, w = photo.shape[:2]
    a = np.radians(angle)
    out_w = round(abs(w * np.cos(a)) + abs(h * np.sin(a)) + 2 * margin * px)
    out_h = round(abs(w * np.sin(a)) + abs(h * np.cos(a)) + 2 * margin * px)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1)
    matrix[:, 2] += (out_w - w) / 2, (out_h - h) / 2
    glass = np.full((out_h, out_w, 3), lid, np.float32)
    cover = cv2.warpAffine(np.ones((h, w), np.float32), matrix, (out_w, out_h))
    below = np.roll(cv2.GaussianBlur(cover, (0, 0), 0.6 * px), round(0.8 * px), axis=0)
    glass *= 1 - shadow * below[..., None]
    turned = cv2.warpAffine(photo, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)
    glass = glass * (1 - cover[..., None]) + turned * cover[..., None]
    glass += np.random.default_rng(seed).normal(0, 0.004, glass.shape)
    samples = (np.clip(glass, 0, 1) * 65535).astype(np.uint16)
    return Scan(samples, (DPI, DPI), 40, 40)


def lay_out(*photos: tuple, dpi: int = 100) -> np.ndarray:
    """The whole glass with photos, each with its middle in mm and its clockwise angle."""
    px = dpi / MM_PER_INCH
    size = round(216 * px), round(297 * px)
    glass = np.full((*size[::-1], 3), LID, np.float32)
    for photo, x, y, angle in photos:
        scale = dpi / DPI
        photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = photo.shape[:2]
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -angle, 1)
        matrix[:, 2] += x * px - (w - 1) / 2, y * px - (h - 1) / 2
        cover = cv2.warpAffine(np.ones((h, w), np.float32), matrix, size)
        below = cv2.warpAffine(cover, np.float64([[1, 0, 0.3 * px], [0, 1, 0.8 * px]]), size)
        glass *= 1 - 0.25 * cv2.GaussianBlur(below, (0, 0), 0.5 * px)[..., None]
        turned = cv2.warpAffine(photo, matrix, size)
        glass = glass * (1 - cover[..., None]) + turned * cover[..., None]
    glass += np.random.default_rng(5).normal(0, 0.004, glass.shape)
    return np.clip(glass, 0, 1).astype(np.float32)


def until(is_done: Callable[[], object], state: Callable[[], object] = str, seconds=60) -> None:
    """Wait for something, but not forever. ``state`` tells what was there instead."""
    end = time.monotonic() + seconds
    while not is_done():
        assert time.monotonic() < end, f"not within {seconds} s: {state()}"
        time.sleep(0.01)


def free_port() -> int:
    """Others may use the port of the app, for example a test that runs beside this one."""
    with socket.socket() as one:
        one.bind(("127.0.0.1", 0))
        return one.getsockname()[1]


def soon(call: Callable[[], object], seconds: float = 30) -> object:
    """The result of something that would wait forever if nothing came."""
    results: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: results.put(call()), daemon=True).start()
    try:
        return results.get(timeout=seconds)
    except queue.Empty:
        raise AssertionError(f"nothing came within {seconds} s") from None


def all_files(folder: Path) -> dict[str, bytes]:
    """The files in a folder, without the id that a photo keeps after a deletion was undone."""
    files = {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}
    return {name: re.sub(rb"\s*<scan:Id>\w+</scan:Id>", b"", data) for name, data in files.items()}


@pytest.fixture(scope="session")
def browser():
    """There can only be one, whichever files use it."""
    with sync_playwright() as playwright:
        # In a container it runs as root, and the shared memory is small there.
        options = ["--no-sandbox", "--disable-dev-shm-usage"]
        browser = playwright.chromium.launch(executable_path=CHROMIUM, args=options)
        yield browser
        browser.close()


@pytest.fixture
def photo() -> np.ndarray:
    return draw_photo()


@pytest.fixture
def carriage_home(monkeypatch):
    """Keep the drawn scanner on its way back until the test lets it arrive."""
    home = threading.Event()

    def return_to_start(seconds: float) -> None:
        assert home.wait(60)

    clock = Mock(wraps=time)
    clock.sleep.side_effect = return_to_start
    monkeypatch.setattr(service, "time", clock)
    yield home
    home.set()


def display(master: np.ndarray) -> np.ndarray:
    return images.to_float(master)
