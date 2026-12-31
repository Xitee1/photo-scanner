"""Nothing may ask the scanner between the first scan and the moment when the carriage is home."""

import json
import sys
import time
from dataclasses import asdict

import numpy as np
import pytest

from photo_scanner import backends, orientation, scanner, settings, usb
from photo_scanner.capabilities import Capabilities
from photo_scanner.service import Request, Service
from tests.conftest import draw_photo, place

ABILITIES = Capabilities(210, 297, [75, 150], [], 75, ["color"], [8], ["scan"], False)
HOME = 0.7  # seconds until the carriage is home

# A process with a driver that writes down the time of every call
DRIVER = """
import json, pathlib, sys, time
from types import SimpleNamespace
import cv2, numpy as np
from photo_scanner import scanner_process
from photo_scanner.capabilities import Capabilities
from photo_scanner.sane import SaneError, Stopped
folder = pathlib.Path(sys.argv[0]).parent
glass = np.load(folder / "glass.npy")

def note(what):
    with (folder / "calls").open("a") as file:
        file.write(f"{time.time()} {what}\\n")

class Device:
    def parameters(self):
        return SimpleNamespace(pixels_per_line=self.part.shape[1], lines=self.part.shape[0])
    def scan(self, path, on_start, on_progress, should_stop):
        note("start")
        on_start(self.part.shape[1], self.part.shape[0], 3, 8)
        with open(path, "wb", buffering=0) as file:
            for lines in np.array_split(self.part, 8):
                time.sleep(0.03)
                if should_stop():
                    note("end")
                    raise Stopped("stopped")
                file.write(lines.tobytes())
                on_progress()
                if (folder / "fails").exists() and len(self.part) < 800:
                    note("end")
                    raise SaneError("Invalid argument")
        note("end")
    def close(self):
        pass

class Flatbed:
    def __init__(self, name):
        self.device, self.capabilities = Device(), Capabilities(**json.loads('CAPABILITIES'))
    def prepare(self, area, dpi, color, depth):
        note("prepare")
        left, top, width, height = area
        px = 300 / 25.4
        rows = slice(round(top * px), round((top + height) * px))
        part = glass[rows, round(left * px):round((left + width) * px)]
        size = round(width * dpi[0] / 25.4), round(height * dpi[1] / 25.4)
        self.device.part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
    def pressed(self):
        note("pressed")
        return set()

def find_devices():
    note("search")
    return [{"name": "fake:libusb:001:004", "vendor": "Acme", "model": "Scan", "type": ""}]

scanner_process.Flatbed, scanner_process.find_devices = Flatbed, find_devices
scanner_process.main()
"""


@pytest.fixture
def app(tmp_path, monkeypatch):
    glass = np.full((round(297 / 25.4 * 300), round(210 / 25.4 * 300), 3), 225, np.uint8)
    for seed, top in ((0, 200), (1, 1900)):  # below each other, this takes two passes
        photo = (place(draw_photo(60, 45, seed=seed), 1).image // 257).astype(np.uint8)
        glass[top : top + len(photo), 500 : 500 + photo.shape[1]] = photo
    np.save(tmp_path / "glass.npy", glass)
    script = tmp_path / "driver.py"
    script.write_text(DRIVER.replace("CAPABILITIES", json.dumps(asdict(ABILITIES))))
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(orientation, "detect", lambda image: (0, 1.0))
    monkeypatch.setattr(scanner, "_PROCESS", [sys.executable, str(script)])
    monkeypatch.setattr(scanner, "USB_SECONDS", 0.05)
    monkeypatch.setattr(scanner, "RETRY_SECONDS", 0.1)
    monkeypatch.setitem(backends.BACKENDS, "fake", backends.Backend(return_seconds=HOME))
    ports = {"001:004": "1234:5678"}
    monkeypatch.setattr(usb, "devices", lambda: dict(ports))
    app = Service(lambda event: None)
    app.ports, app.folder = ports, tmp_path
    app.start()
    end = time.monotonic() + 20
    while not app.scanner.connected:
        assert time.monotonic() < end
        time.sleep(0.01)
    yield app
    app.close()


@pytest.mark.parametrize("ends", ["well", "stopped", "failed"])
def test_nothing_asks_the_scanner(app, ends):
    if ends == "failed":
        (app.folder / "fails").touch()
    app.scanner.set_app_is_open(True)
    time.sleep(0.3)
    app.request(Request("photo"))
    while app.scanner_state()["phase"] != "scanning":
        time.sleep(0.01)
    app.ports["001:005"] = "1234:0000"  # another device, this leads to a search
    app.scanner.set_app_is_open(False)  # and this changes how often the buttons are asked
    if ends == "stopped":
        time.sleep(0.1)
        app.stop()
    while app.scanner_state()["phase"] != "idle":
        time.sleep(0.01)
    time.sleep(1)
    calls = [line.split() for line in (app.folder / "calls").read_text().splitlines()]
    times = [(float(moment), what) for moment, what in calls]
    begin = next(moment for moment, what in times if what == "prepare")
    last = max(moment for moment, what in times if what == "end")
    asked = [moment for moment, what in times if what in ("pressed", "search")]
    assert [moment for moment in asked if moment < begin]
    assert not [moment for moment in asked if begin <= moment < last + HOME]
    later = [what for moment, what in times if moment >= last + HOME]
    assert "pressed" in later and "search" in later
    passes = sum(what == "start" for _, what in times)
    assert passes == {"well": 3, "stopped": 2, "failed": 2}[ends]
