"""The scanner may hang if something is asked or prepared before the carriage is home.

Nothing asks it from the first scan until the carriage is back from the last one, and every scan
waits for the carriage of the one before.
"""

import json
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import pytest

from photo_scanner import backends, orientation, scanner, settings, times, usb
from photo_scanner.capabilities import Capabilities
from photo_scanner.service import Request, Service
from tests.conftest import draw_photo, place, until

ABILITIES = Capabilities(210, 297, [75, 150], [], 75, ["color"], [8], ["scan"], False)
HOME = 0.7  # seconds until the carriage is home

# A process with a driver that writes down the time of every call
DRIVER = """
import json, os, pathlib, sys, time
from types import SimpleNamespace
import cv2, numpy as np
from photo_scanner import backends, scanner_process
from photo_scanner.capabilities import Capabilities
from photo_scanner.sane import RGB, SaneError, Stopped
folder = pathlib.Path(sys.argv[0]).parent
glass = np.load(folder / "glass.npy")
v330 = (folder / "v330").exists()
reopening = "--reopen" in sys.argv

def note(what):
    with (folder / "calls").open("a") as file:
        file.write(f"{time.time()} {what}\\n")

class Device:
    def parameters(self):
        return SimpleNamespace(pixels_per_line=self.part.shape[1], lines=len(self.part),
                               format=RGB, depth=8)
    def scan(self, path, on_start, on_progress, should_stop):
        note("start")
        if v330 and not self.preview:
            note("main")
            if not reopening or (folder / "twice").exists():
                os.write(2, b"V330 recovery: reply received after 512 zero bytes\\n"
                            b"V330 table: 115392 bytes, no reply\\n")
                note("timeout")
                raise SaneError("Invalid argument", 4)
        if (folder / "hangs").exists():
            time.sleep(600)
        while (folder / "pauses").exists():
            time.sleep(0.1)
        if (folder / "cover").exists():
            raise SaneError("Scanner cover is open", 8)
        if (folder / "timeout").exists():
            raise SaneError("Invalid argument", 4)
        on_start(self.part.shape[1], self.part.shape[0], 3, 8)
        written = self.part[:-9] if (folder / "short").exists() else self.part
        with open(path, "wb", buffering=0) as file:
            for lines in np.array_split(written, 8):
                time.sleep(0.03)
                if should_stop():
                    note("end")
                    raise Stopped("stopped")
                file.write(lines.tobytes())
                on_progress()
                if (folder / "fails").exists() and not self.preview:
                    note("end")
                    raise SaneError("Invalid argument", 4)
        note("end")
        return len(self.part)
    def close(self):
        pass

class Flatbed:
    def __init__(self, name):
        if reopening:
            note("reopen")
            if (folder / "unavailable").exists():
                raise SaneError("Invalid argument", 4)
        self.device, self.capabilities = Device(), Capabilities(**json.loads('CAPABILITIES'))
    def prepare(self, area, dpi, color, depth):
        note("prepare")
        left, top, width, height = area
        self.device.preview = dpi[0] == self.capabilities.preview_dpi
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
    if v330:
        return [{"name": "epkowa:interpreter:001:004", "vendor": "Epson", "model": "V330",
                 "type": "flatbed"}]
    if (folder / "off").exists():
        return []
    return [{"name": "fake:libusb:001:004", "vendor": "Acme", "model": "Scan", "type": ""}]

wait_until = scanner_process._wait_until

def wait_for_carriage(moment, should_stop):
    if moment and ((folder / "far").exists() or (reopening and (folder / "stop").exists())):
        note("waits")
        moment += 600
    wait_until(moment, should_stop)

scanner_process._wait_until = wait_for_carriage
backends.BACKENDS["epkowa" if v330 else "fake"] = backends.Backend(return_seconds=HOME)
scanner_process.Flatbed, scanner_process.find_devices = Flatbed, find_devices
scanner_process.main()
"""


@pytest.fixture
def app(tmp_path, monkeypatch, request):
    glass = np.full((round(297 / 25.4 * 300), round(210 / 25.4 * 300), 3), 225, np.uint8)
    places = [(500, 200), (500, 1900)]  # a large gap between the photos
    abilities = ABILITIES
    v330 = getattr(request, "param", None) == "v330"
    if v330:
        places.append((1500, 1900))  # next to the second photo
        abilities = replace(ABILITIES, dpi_x=[75, 2400], dpi_y=[75, 150])
    for seed, (left, top) in enumerate(places):
        photo = (place(draw_photo(60, 45, seed=seed), 1).image // 257).astype(np.uint8)
        glass[top : top + len(photo), left : left + photo.shape[1]] = photo
    np.save(tmp_path / "glass.npy", glass)
    script = tmp_path / "driver.py"
    script.write_text(
        DRIVER.replace("CAPABILITIES", json.dumps(asdict(abilities))).replace("HOME", str(HOME))
    )
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(orientation, "detect", lambda image: (0, 1.0))
    monkeypatch.setattr(scanner, "_PROCESS", [sys.executable, str(script)])
    monkeypatch.setattr(scanner, "USB_SECONDS", 0.05)
    monkeypatch.setattr(scanner, "RETRY_SECONDS", 0.1)
    monkeypatch.setitem(backends.BACKENDS, "fake", backends.Backend(return_seconds=HOME))
    ports = {"001:004": "1234:5678"}
    if v330:
        (tmp_path / "v330").touch()
        ports["001:004"] = "04b8:0142"
        monkeypatch.setattr(usb, "drain", lambda address, endpoint: 0)
        monkeypatch.setitem(
            backends.BACKENDS,
            "epkowa",
            backends.Backend(return_seconds=HOME, usb_ids=("04b8:0142",), drain_endpoint=0x81),
        )
    monkeypatch.setattr(usb, "devices", lambda: dict(ports))
    app = Service(lambda event: None)
    app.ports, app.folder = ports, tmp_path
    app.use_library()
    app.start()
    end = time.monotonic() + 20
    while not app.scanner.connected:
        assert time.monotonic() < end
        time.sleep(0.01)
    yield app
    until(lambda: not app.is_working)
    app.close()


def driver_calls(app: Service) -> list[tuple[float, str]]:
    calls = [line.split() for line in (app.folder / "calls").read_text().splitlines()]
    return [(float(moment), what) for moment, what in calls]


@pytest.mark.parametrize("app", ["v330"], indirect=True)
@pytest.mark.parametrize("result", ["ok", "twice", "stop", "unavailable"])
def test_the_whole_main_scan_is_repeated_without_another_preview(app, result, monkeypatch):
    monkeypatch.setattr(app, "_ask_rebuild", lambda name: None)  # keep just the scans
    (app.folder / result).touch()
    events = []
    app.emit = events.append
    app.request(Request("photo"))
    if result == "stop":
        until(lambda: any(what == "waits" for _, what in driver_calls(app)))
        app.stop()
    until(lambda: app.scanner_state()["phase"] == "idle" and not app.is_working)
    calls = driver_calls(app)
    steps = [what for _, what in calls]
    assert steps.count("search") == 1
    assert steps.count("reopen") == 1
    assert steps.count("timeout") == (2 if result == "twice" else 1)
    assert steps.count("start") == 1 + steps.count("main")
    assert steps.count("main") == (2 if result in ("ok", "twice") else 1)
    if result in ("ok", "twice"):
        reopened = steps.index("reopen")
        repeat = steps.index("prepare", reopened)
        assert calls[repeat][0] >= calls[reopened][0] + HOME
        assert "pressed" not in steps[steps.index("timeout") : repeat]
    photos = app.photos_state()["photos"]
    assert len(photos) == (3 if result == "ok" else 0)
    assert all(len(photo["scans"]) == 1 for photo in photos)
    if result == "unavailable":
        assert app.scanner.is_stuck
    else:
        errors = [item["key"] for item in app.scanner_state()["troubles"]]
        assert errors == (["scan_failed"] if result == "twice" else [])
    if result == "stop":
        assert any(e.get("key") == "stopped" for e in events)


@pytest.mark.parametrize("ends", ["well", "stopped", "failed"])
def test_nothing_asks_the_scanner(app, ends):
    if ends == "failed":
        (app.folder / "fails").touch()
    app.scanner.set_app_is_open(True)
    time.sleep(0.3)
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["phase"] == "scanning", app.scanner_state)
    app.ports["001:005"] = "1234:0000"  # another device, this leads to a search
    app.scanner.set_app_is_open(False)  # and this changes how often the buttons are asked
    if ends == "stopped":
        until(lambda: sum(what == "start" for _, what in driver_calls(app)) == 2)
        app.stop()
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    last = max(moment for moment, what in driver_calls(app) if what == "end")

    def later() -> set[str]:
        return {what for moment, what in driver_calls(app) if moment >= last + HOME}

    until(lambda: {"pressed", "search"} <= later(), later)
    times = driver_calls(app)
    begin = next(moment for moment, what in times if what == "prepare")
    asked = [moment for moment, what in times if what in ("pressed", "search")]
    assert [moment for moment in asked if moment < begin]
    assert not [moment for moment in asked if begin <= moment < last + HOME]
    assert sum(what == "start" for _, what in times) == 2  # preview and main scan


def hang(app: Service, monkeypatch) -> list[dict]:
    """The driver does not come back, and the user stops the scan."""
    monkeypatch.setattr(scanner, "STOP_SECONDS", 0.5)
    (app.folder / "hangs").touch()
    events = []
    app.emit = events.append
    app.request(Request("photo"))
    until(lambda: "start" in [what for _, what in driver_calls(app)])
    app.stop()
    return events


def test_a_scanner_that_does_not_stop(app, monkeypatch):
    """Ending its process could make it hang for good, so the user is asked to switch it off."""
    events = hang(app, monkeypatch)
    process = app.scanner._process
    until(lambda: app.scanner_state()["stuck"])
    time.sleep(0.5)
    assert process.poll() is None and app.scanner_state()["phase"] != "idle"
    assert any(event.get("stuck") for event in events)
    (app.folder / "hangs").unlink()
    del app.ports["001:004"]  # it is switched off
    until(lambda: app.scanner_state()["phase"] == "idle")
    assert [event["key"] for event in events if event["type"] == "message"] == ["stopped"]
    until(lambda: not app.scanner.connected)
    app.ports["001:004"] = "1234:5678"
    until(lambda: app.scanner.is_ready)
    assert not app.scanner_state()["stuck"]
    app.request(Request("photo"))
    until(lambda: app.photos_state()["photos"])


def test_tells_that_a_scanner_sends_nothing(app, monkeypatch):
    """Nobody has stopped the scan, and nothing is ended. If lines come after all, it goes on."""
    app.request(Request("photo"))  # now the app knows how long this scanner takes
    until(lambda: app.scanner_state()["phase"] == "idle" and app.photos_state()["photos"])
    monkeypatch.setattr(times, "SPARE_SECONDS", 0.5)
    monkeypatch.setattr(app, "_find_scanned", lambda request, seen: ({}, {}))  # same glass again
    (app.folder / "pauses").touch()
    process = app.scanner._process
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["stuck"])
    time.sleep(0.5)
    assert process.poll() is None and app.scanner_state()["phase"] == "searching"
    assert app.scanner.connected
    (app.folder / "pauses").unlink()
    until(lambda: not app.scanner_state()["stuck"])
    until(lambda: app.scanner_state()["phase"] == "idle")
    assert not app.scanner_state()["troubles"]


def test_a_late_answer_to_a_stop(app, monkeypatch):
    hang(app, monkeypatch)
    until(lambda: app.scanner_state()["stuck"])
    app.scanner._events.put({"event": "stopped"})
    until(lambda: app.scanner_state()["phase"] == "idle")
    assert not app.scanner_state()["stuck"]


@pytest.mark.parametrize("failure", ["timeout", "cover"])
def test_only_a_timeout_releases_the_scanner(app, monkeypatch, failure):
    process = app.scanner._process
    monkeypatch.setattr(times.Times, "silence", lambda *args: 0.1)
    (app.folder / "pauses").touch()
    (app.folder / failure).touch()
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["stuck"])
    (app.folder / "pauses").unlink()
    until(lambda: app.scanner_state()["phase"] == "idle")
    if failure == "cover":
        assert process.poll() is None and not app.scanner_state()["stuck"]
        assert [item["key"] for item in app.scanner_state()["troubles"]] == ["cover_open"]
        return
    assert process.poll() is not None and not app.scanner.connected
    assert app.scanner_state()["stuck"] and not app.scanner_state()["troubles"]
    assert [what for _, what in driver_calls(app)].count("search") == 1
    (app.folder / "off").touch()
    del app.ports["001:004"]
    until(lambda: not app.scanner._blocked)
    assert app.scanner_state()["stuck"]
    (app.folder / "timeout").unlink()
    (app.folder / "off").unlink()
    app.ports["001:004"] = "1234:5678"
    until(lambda: app.scanner.is_ready)
    assert not app.scanner_state()["stuck"]


def test_a_network_scanner_that_does_not_stop(app, monkeypatch):
    """Nothing can happen to it, so its process is ended."""
    monkeypatch.setattr(usb, "address", lambda name: None)
    events = hang(app, monkeypatch)
    (app.folder / "hangs").unlink()
    until(lambda: app.scanner_state()["phase"] == "idle")
    assert [event["key"] for event in events if event["type"] == "message"] == ["stopped"]
    until(lambda: app.scanner.is_ready)


def test_a_scan_with_missing_lines_is_not_used(app):
    """A full disk may leave a file that is only a bit too short."""
    (app.folder / "short").touch()
    app.request(Request("photo"))
    end = time.monotonic() + 30
    while app.scanner_state()["phase"] != "idle":
        assert time.monotonic() < end
        time.sleep(0.01)
    assert [trouble["key"] for trouble in app.scanner_state()["troubles"]] == ["scan_failed"]
    assert app.photos_state()["photos"] == []


def test_every_scan_waits_for_the_carriage(app, monkeypatch):
    monkeypatch.setattr(app, "_find_scanned", lambda request, seen: ({}, {}))  # same glass again
    for _ in range(2):
        app.request(Request("photo"))
        until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    order = [call for call in driver_calls(app) if call[1] in ("prepare", "start", "end")]
    assert [what for _, what in order] == ["prepare", "start", "end"] * 4
    ends = [moment for moment, what in order if what == "end"]
    prepared = [moment for moment, what in order if what == "prepare"]
    for end, next_one in zip(ends, prepared[1:], strict=False):
        assert next_one >= end + HOME


def test_stop_does_not_wait_for_the_carriage(app):
    (app.folder / "far").touch()  # it takes longer than this test has time
    app.request(Request("photo"))
    until(lambda: "waits" in [what for _, what in driver_calls(app)])  # before the first photo
    assert app.scanner_state()["phase"] == "scanning"
    app.stop()
    until(lambda: app.scanner_state()["phase"] != "scanning", app.scanner_state)
    assert sum(what == "prepare" for _, what in driver_calls(app)) == 1
