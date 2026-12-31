import json
import os
import queue
import subprocess
import sys
import threading
import time
from io import StringIO
from types import SimpleNamespace

import pytest

from photo_scanner import backends, network, scanner, scanner_process, usb
from photo_scanner.capabilities import Capabilities
from photo_scanner.network import NetworkScanner
from photo_scanner.sane import RGB
from photo_scanner.scanner import Area, Scanner, ScannerError, _with_ids
from photo_scanner.settings import Quality, ScannerSettings
from photo_scanner.times import Times

KNOWN = Capabilities(
    210, 297, [300, 600, 1200], [300, 600], 75, ["gray"], [8], ["scan", "a", "b", "c"], False
)


def device(name: str, model: str = "Scan 1", kind: str = "flatbed scanner") -> dict[str, str]:
    return {"name": name, "vendor": "Acme", "model": model, "type": kind}


def test_ids_do_not_depend_on_the_usb_port():
    ids = [_with_ids([device(f"genesys:libusb:001:00{n}")], [])[0].id for n in (4, 9)]
    assert ids == ["genesys-acme-scan-1"] * 2


def test_same_model_twice():
    first = _with_ids([device("genesys:libusb:001:004")], [])
    both = _with_ids([device("genesys:libusb:001:004"), device("genesys:libusb:001:005")], first)
    assert [found.id for found in both] == ["genesys-acme-scan-1", "genesys-acme-scan-1-2"]
    assert [found.label for found in both] == ["Acme Scan 1", "2. Acme Scan 1"]


def test_only_devices_with_a_flatbed():
    kinds = ["sheetfed scanner", "film scanner", "webcam", "multi-function peripheral", "scanner"]
    devices = [device(f"a:{kind}", kind, kind) for kind in kinds]
    assert [found.name for found in _with_ids(devices, [])] == [f"a:{kind}" for kind in kinds[3:]]


def test_waits_until_the_scanner_answers():
    assert not _with_ids([device("epkowa:interpreter:001:007", "(unknown model)")], [])


def test_falls_back_to_the_closest():
    saved = ScannerSettings(buttons={"a": "replace"})
    used = saved.within(KNOWN)
    assert used.photo == Quality(dpi_x=1200, dpi_y=600, color="gray", depth=8)
    assert used.buttons == {"scan": "auto", "a": "replace", "b": "note", "c": "none"}
    assert saved.photo == Quality(dpi_x=2400, dpi_y=1200, depth=16)


def test_areas_with_streaks():
    def marked(value: object) -> object:
        return ScannerSettings.model_validate({"streaks": value}).streaks

    assert marked([[200, 210], [0, 6], [5, 13], [13, 21]]) == [(0, 21), (200, 210)]
    assert marked([]) == []
    assert marked(None) is None
    assert marked([6, 13]) is None  # from a version with a single area


def test_one_resolution_for_both_directions():
    known = Capabilities(210, 297, [300, 1200, 2400], [], 75, ["color"], [8, 16], [], False)
    assert Quality(dpi_x=2400, dpi_y=1200, depth=16).within(known).dpi_x == 1200
    assert Quality(dpi_x=2400, dpi_y=2400, depth=16).within(known).dpi_y == 2400


def test_learns_how_long_a_scan_takes(tmp_path):
    times = Times(tmp_path / "times.yaml", {300: (10, 0.01)})
    assert times.scan((300, 300), 25.4) == pytest.approx(13)
    assert times.scan((600, 600), 25.4) is None
    times.learn((600, 600), [(5.0, 100), (15.0, 1100)])
    times.learn((300, 300), [(8.0, 0), (14.0, 300)])
    again = Times(tmp_path / "times.yaml", {300: (10, 0.01)})
    assert again.scan((600, 600), 25.4) == pytest.approx(4 + 6)
    assert again.scan((300, 300), 25.4) == pytest.approx(9 + 4.5)


def test_scan_that_arrives_at_once(tmp_path):
    times = Times(tmp_path / "times.yaml", {})
    times.learn((300, 300), [(7.0, 900)])
    assert times.scan((300, 300), 50) == pytest.approx(7)


@pytest.mark.parametrize("lines", [14039, -1])
def test_checks_space_for_the_raw_file_before_starting(tmp_path, monkeypatch, lines):
    info = SimpleNamespace(pixels_per_line=20392, lines=lines, format=RGB, depth=16)
    device = SimpleNamespace(parameters=lambda: info, scan=lambda *args: pytest.fail("started"))
    flatbed = SimpleNamespace(prepare=lambda *args: None, device=device)
    command = {
        "area": (0, 0, 215.9, 297.15),
        "dpi": (2400, 1200),
        "color": "color",
        "depth": 16,
        "path": str(tmp_path / "scan.raw"),
    }

    def space(folder):
        assert folder == tmp_path
        return SimpleNamespace(free=20392 * 14039 * 6 - 1)

    monkeypatch.setattr(scanner_process.shutil, "disk_usage", space)
    events = []
    scanner_process._scan(
        flatbed, command, lambda event, **data: events.append((event, data)), lambda: False, None
    )
    assert events[-1][0] == "failed"
    assert "not enough temporary disk space" in events[-1][1]["message"]


def test_how_long_a_scanner_may_send_nothing(tmp_path):
    times = Times(tmp_path / "times.yaml", backends.BACKENDS["epkowa"].times)
    small, whole = 80 / 297, 1
    assert 26 + 30 <= times.silence((2400, 1200), small) < 100  # the first line takes 26 s
    assert times.silence((600, 600), small) is None  # nobody knows this scanner yet
    times.learn((600, 600), [(20.0, 900)])  # a small photo that came as a whole
    assert times.silence((600, 600), whole) > 20 * whole / small


def test_usb_address():
    assert usb.address("epkowa:interpreter:001:007") == "001:007"
    assert usb.address("net:host:genesys:libusb:001:007") is None
    assert usb.address("airscan:e0:Printer") is None


def test_driver_only_for_the_scanner_that_needs_it(monkeypatch):
    installed = []
    entry = backends.Backend(usb_ids=("04b8:0142",), install=lambda: installed.append(1))
    monkeypatch.setattr(backends, "BACKENDS", {"epkowa": entry})
    backends.install_drivers(["04a9:1909"])
    assert not installed
    backends.install_drivers(["04a9:1909", "04b8:0142"])
    assert installed


PROCESS = """
import json, sys
if "broken" in sys.argv[1]:
    print(json.dumps({"event": "unavailable", "message": "no flatbed"}))
else:
    print(json.dumps({"event": "ready", "capabilities": json.loads(sys.argv[2])}), flush=True)
    sys.stdin.read()
"""


class Ports:
    """USB ports with scanners that only say that they are ready."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.closed = False

    def devices(self) -> dict[str, str]:
        if self.closed:
            sys.exit()  # ends the thread
        return {usb.address(name): "1234:5678" for name in self.names}

    def search(self, known: list) -> list:
        return _with_ids([device(name, name.split(":")[0]) for name in self.names], known)


@pytest.fixture
def ports(tmp_path, monkeypatch):
    ports = Ports()
    script = tmp_path / "process.py"
    script.write_text(PROCESS.replace("sys.argv[2]", repr(json.dumps(vars(KNOWN)))))
    monkeypatch.setattr(scanner, "_PROCESS", [sys.executable, str(script)])
    monkeypatch.setattr(scanner, "USB_SECONDS", 0.05)
    monkeypatch.setattr(scanner, "RETRY_SECONDS", 0.1)
    monkeypatch.setattr(usb, "devices", ports.devices)
    monkeypatch.setattr(Scanner, "_search", lambda self, known: ports.search(known))
    ports.scanner = Scanner(lambda name: None, lambda *args: None, lambda: None)
    ports.scanner.start()
    yield ports
    ports.closed = True
    if ports.scanner.connected:
        ports.scanner.restart()
    time.sleep(0.3)


def wait_for(ports: Ports, used: str | None, count: int) -> None:
    """Wait until a scanner is in use and as many as given are known."""
    end = time.monotonic() + 5
    while time.monotonic() < end:
        now = ports.scanner
        name = now.current.name if now.connected else None
        if name == used and len(now.found) == count:
            return
        time.sleep(0.01)
    raise AssertionError((name, now.found))


ends_threads = pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")


@ends_threads
def test_plugging_in_and_unplugging(ports):
    wait_for(ports, None, 0)
    ports.names = ["one:libusb:001:004"]
    wait_for(ports, "one:libusb:001:004", 1)
    process = ports.scanner._process
    ports.names = ["one:libusb:001:004", "two:libusb:001:005"]
    wait_for(ports, "one:libusb:001:004", 2)
    ports.names = ["one:libusb:001:004"]
    wait_for(ports, "one:libusb:001:004", 1)
    assert ports.scanner._process is process  # another device does not interrupt it
    ports.names = []
    wait_for(ports, None, 0)
    ports.names = ["one:libusb:001:006"]
    wait_for(ports, "one:libusb:001:006", 1)


@ends_threads
def test_uses_the_chosen_scanner(ports):
    ports.names = ["one:libusb:001:004", "two:libusb:001:005"]
    wait_for(ports, "one:libusb:001:004", 2)
    ports.scanner.wanted = "two-acme-two"
    ports.scanner.restart()
    wait_for(ports, "two:libusb:001:005", 2)
    ports.names = ["one:libusb:001:004"]
    wait_for(ports, "one:libusb:001:004", 1)


@ends_threads
def test_goes_on_after_a_failure_of_the_app(ports, caplog):
    """For example a full disk when the settings of a new scanner are saved."""
    calls = []

    def fail_once(*args: object) -> None:
        calls.append(args)
        if len(calls) == 1:
            raise OSError("No space left on device")

    ports.scanner._on_scanner = fail_once
    ports.names = ["one:libusb:001:004"]
    wait_until(lambda: calls)
    wait_for(ports, "one:libusb:001:004", 1)
    assert len(calls) == 2 and "cannot use" in caplog.text


@ends_threads
def test_skips_a_scanner_that_cannot_be_used(ports):
    ports.names = ["broken:libusb:001:004", "two:libusb:001:005"]
    wait_for(ports, "two:libusb:001:005", 1)


@ends_threads
def test_network_scanner_next_to_a_local_one(ports, monkeypatch):
    """It is off, comes, goes and comes back, and never gets in the way of the other one."""
    checking, reply, awake = threading.Event(), threading.Event(), threading.Event()

    def answers(far: NetworkScanner) -> bool:
        checking.set()
        assert reply.wait(30)
        return awake.is_set()

    monkeypatch.setattr(network, "answers", answers)
    monkeypatch.setattr(scanner, "NETWORK_SECONDS", 0.05)
    app = ports.scanner
    app.app_is_open = True
    far = NetworkScanner(label="Far", protocol="escl", url="http://far/eSCL")
    name = "airscan:escl:airscan-far-far:http://far/eSCL"
    app.set_network([far])
    try:
        assert checking.wait(30)
        wait_for(ports, None, 1)
        ports.names = ["one:libusb:001:004"]
        wait_for(ports, "one:libusb:001:004", 2)  # even while the other one has not answered
        assert not app.answers(app.found[1])
    finally:
        reply.set()

    app.wanted = far.id
    app.follow_choice()
    wait_for(ports, None, 2)
    assert app.target.name == name  # the app waits for it
    assert not app.is_ready
    awake.set()
    wait_for(ports, name, 2)
    assert app.is_ready
    awake.clear()
    wait_for(ports, None, 2)
    app.wanted = "one-acme-one"
    app.follow_choice()
    wait_for(ports, "one:libusb:001:004", 2)
    awake.set()
    wait_until(lambda: app.answers(app.found[1]))
    assert app.current.name == "one:libusb:001:004"  # nobody has asked for the other one

    app.wanted = far.id
    app.follow_choice()
    wait_for(ports, name, 2)
    app.set_network([])
    wait_for(ports, "one:libusb:001:004", 1)


def test_counts_the_missed_looks_of_every_scanner(monkeypatch):
    """Another scanner in the network that answers says nothing about the one that scans."""
    monkeypatch.setattr(network, "is_gone", lambda far: True)
    monkeypatch.setattr(network, "answers", lambda far: True)
    app, killed = Scanner(lambda name: None, lambda *args: None, lambda: None), []
    app._process = SimpleNamespace(kill=lambda: killed.append(1))
    app.set_network(
        [NetworkScanner(label=n, protocol="escl", url=f"http://{n}/eSCL") for n in ("a", "b")]
    )
    app.connected, (app.current, other) = True, app.found
    with app._lock:
        for _ in range(scanner.MISSED_LOOKS):
            assert not killed
            app._look_at(app.current)
            app._look_at(other)
    assert killed


def test_looks_less_often_at_the_buttons_without_a_window(monkeypatch):
    """The process follows the interval, the app chooses it."""
    intervals, looks = [], []

    class Commands(queue.Queue):
        def get(self, *, timeout):
            intervals.append(timeout)
            return super().get(timeout=timeout)

    def pressed() -> set[str]:
        if intervals:  # the first call clears a button pressed before the start
            looks.append(intervals[-1])
        return set()

    queues = SimpleNamespace(Queue=Commands, Empty=queue.Empty)
    monkeypatch.setattr(scanner_process, "queue", queues)
    device = SimpleNamespace(close=lambda: None)
    flatbed = SimpleNamespace(capabilities=KNOWN, device=device, pressed=pressed)
    read, write = os.pipe()
    monkeypatch.setattr(scanner_process, "Flatbed", lambda name: flatbed)
    monkeypatch.setattr(sys, "stdin", os.fdopen(read))
    serving = threading.Thread(target=scanner_process._serve, args=("any", lambda *a, **k: None))
    serving.start()

    app = Scanner(lambda name: None, lambda *args: None, lambda: None)
    app._process = SimpleNamespace(stdin=os.fdopen(write, "w"))
    app.connected = True

    try:
        assert 0 < scanner.BUTTON_SECONDS < scanner.UNUSED_BUTTON_SECONDS
        wait_until(lambda: looks and looks[-1] == scanner.UNUSED_BUTTON_SECONDS)
        app.set_app_is_open(True)
        wait_until(lambda: looks[-1] == scanner.BUTTON_SECONDS)
        app.set_app_is_open(False)
        wait_until(lambda: looks[-1] == scanner.UNUSED_BUTTON_SECONDS)
    finally:
        app._process.stdin.close()
        serving.join(10)
    assert not serving.is_alive()


# Behaves like the process of a scanner. Every step is written to a file.
STEPS = """
import json, os, pathlib, sys, time
folder = pathlib.Path(sys.argv[0]).parent
def note(text):
    with (folder / "steps").open("a") as file: file.write(text + "\\n")
stuck = (folder / "stuck").exists()
skip = os.environ.get("SCANNER_SKIP_USB", "").split(",")
if len(sys.argv) == 1:
    note("search others" if "001:007" in skip else "search")
    if stuck and "search" in (folder / "stuck").read_text(): time.sleep(60)
    if (folder / "slow").exists(): time.sleep(0.8)
    device = {"name": "epkowa:interpreter:001:007", "vendor": "Acme", "model": "Scan", "type": ""}
    devices = [] if "001:007" in skip or (folder / "off").exists() else [device]
    if (folder / "other").exists():
        devices.append(dict(device, name="two:libusb:001:008", model="Other"))
    print(json.dumps({"event": "devices", "devices": devices}))
    note("search done")
else:
    epson = sys.argv[1].startswith("epkowa:")
    note("open" if epson else "open other")
    if stuck and epson: time.sleep(60)
    print(json.dumps({"event": "ready", "capabilities": CAPABILITIES}), flush=True)
    for line in sys.stdin:
        command = json.loads(line)
        if command["command"] != "scan": continue
        print(json.dumps({"event": "prepared", "width": 1, "lines": 1}), flush=True)
        if (folder / "timeout").exists():
            (folder / "stuck").write_text("open")
            print(json.dumps({"event": "failed", "message": "Invalid argument",
                              "may_be_timeout": True}), flush=True)
        else:
            pathlib.Path(command["path"]).write_bytes(b"x")
            print(json.dumps({"event":"started","depth":8,"channels":1,"width":1,"height":1}))
            print(json.dumps({"event":"finished","lines":1}), flush=True)
    time.sleep(0.3)
    if (folder / "endless").exists(): time.sleep(60)
    note("closed")
"""


@pytest.fixture
def steps(tmp_path, monkeypatch):
    """The app with a process that notes what it does, and a scanner that can be stuck."""
    script = tmp_path / "process.py"
    script.write_text(STEPS.replace("CAPABILITIES", f"json.loads({json.dumps(vars(KNOWN))!r})"))
    monkeypatch.setattr(scanner, "_PROCESS", [sys.executable, str(script)])
    monkeypatch.setattr(scanner, "ANSWER_SECONDS", 1.0)
    monkeypatch.setattr(scanner, "RETRY_SECONDS", 0.1)
    monkeypatch.setattr(usb, "devices", lambda: {"001:007": "04b8:0142", "001:002": "1234:5678"})
    monkeypatch.setattr(backends, "install_drivers", lambda usb_ids: None)
    app = Scanner(lambda name: None, lambda *args: None, lambda: None)

    def read() -> list[str]:
        path = tmp_path / "steps"
        return path.read_text().splitlines() if path.exists() else []

    yield SimpleNamespace(app=app, folder=tmp_path, read=read)
    app._is_closing = True  # otherwise its thread goes on in the next tests
    for process in app._processes:
        process.kill()


def wait_until(condition) -> None:
    end = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_ends_after_the_scanner_is_closed(steps):
    steps.app.start()
    wait_until(lambda: steps.app.connected)
    steps.app.close()
    assert steps.read() == ["search", "search done", "open", "closed"]
    time.sleep(0.5)
    assert len(steps.read()) == 4  # nothing is started any more


def test_ends_after_a_search_is_done(steps):
    (steps.folder / "slow").touch()
    steps.app.start()
    wait_until(steps.read)
    steps.app.close()
    assert steps.read() == ["search", "search done"]


def test_does_not_wait_forever_at_the_end(monkeypatch, caplog):
    app = Scanner(lambda name: None, lambda *args: None, lambda: None)
    commands, waits = StringIO(), []

    def stuck(timeout=None):
        waits.append(timeout)
        raise subprocess.TimeoutExpired("scanner", timeout)

    # Closing the input uses up one second of the time left for the process.
    clock = SimpleNamespace(monotonic=lambda: 1 if commands.closed else 0)
    monkeypatch.setattr(scanner, "time", clock)
    app._processes = [SimpleNamespace(stdin=commands, wait=stuck)]
    app.close()
    assert commands.closed and waits == [scanner.ENDING_SECONDS - 1]
    assert "not closed in time" in caplog.text


@pytest.mark.parametrize("where", ["search", "open"])
def test_frees_a_stuck_scanner(steps, monkeypatch, where):
    freed = []

    def drain(address: str, endpoint: int) -> int:
        assert all(process.poll() is not None for process in steps.app._processes)
        freed.append((address, endpoint))
        (steps.folder / "stuck").unlink()
        return 0

    monkeypatch.setattr(usb, "drain", drain)
    (steps.folder / "stuck").write_text(where)
    steps.app.start()
    wait_until(lambda: steps.app.connected)
    assert freed == [("001:007", 0x81)]
    steps.app.close()


def test_tries_only_once_to_free_a_scanner(steps, monkeypatch):
    freed = []
    monkeypatch.setattr(usb, "drain", lambda *args: freed.append(args) or 0)
    (steps.folder / "stuck").write_text("search")
    steps.app.start()
    wait_until(lambda: steps.read().count("search") >= 3)
    assert len(freed) == 1


@pytest.mark.parametrize("recovers", [False, True])
def test_releases_a_scanner_after_a_timeout(steps, monkeypatch, recovers):
    app, folder = steps.app, steps.folder
    ports = {"001:007": "04b8:0142"}
    freed = []

    def drain(address, endpoint):
        freed.append((address, endpoint, process.poll()))
        if recovers:
            (folder / "stuck").unlink()
        return 0

    def scan():
        return app.scan(Area(0, 0, 1, 1), (300, 300), "gray", 8, on_progress=lambda *a: None)

    monkeypatch.setattr(usb, "devices", lambda: ports.copy())
    monkeypatch.setattr(usb, "drain", drain)
    monkeypatch.setattr(scanner, "USB_SECONDS", 0.05)
    monkeypatch.setattr(scanner, "USB_TIMEOUT", 0)
    monkeypatch.setattr(scanner, "CLOSING_SECONDS", 0.5)
    (folder / "timeout").touch()
    if not recovers:
        (folder / "endless").touch()  # even closing the device hangs
    app.start()
    wait_until(lambda: app.is_ready)
    process = app._process
    app.wanted = app.current.id
    with pytest.raises(ScannerError, match="Invalid argument"):
        scan()
    app.scans_ended()
    (folder / "timeout").unlink()
    wait_until(lambda: steps.read().count("open") == 2)
    assert freed == [("001:007", 0x81, 0 if recovers else -9)]
    if not recovers:
        (folder / "endless").unlink()
        wait_until(lambda: not app.found and not app.connected)
        assert app.is_stuck and app._process.poll() is not None
        time.sleep(0.4)  # several retry intervals
        assert steps.read().count("search") == 1
        (folder / "other").touch()
        ports["001:008"] = "1234:5678"
        wait_until(lambda: app.is_ready)
        assert app.current.name == "two:libusb:001:008"
        assert scan().item() == ord("x")
        app.scans_ended()
        assert "search others" in steps.read() and steps.read().count("search") == 1
        assert steps.read().count("open") == 2 and len(freed) == 1
        (folder / "off").touch()
        del ports["001:007"]
        wait_until(lambda: not app._blocked)
        (folder / "stuck").unlink()
        (folder / "off").unlink()
        ports["001:007"] = "04b8:0142"
        wait_until(lambda: len(app.found) == 2)
        app.follow_choice()
    wait_until(lambda: app.is_ready)
    assert not app.is_stuck and app.current.name == "epkowa:interpreter:001:007"
    assert scan().item() == ord("x")
    app.close()


class FakePort:
    """Answers the requests of ``drain`` like usbfs."""

    def __init__(self, monkeypatch, tmp_path, *answers: int) -> None:
        self.calls: list[object] = []
        self.answers = list(answers)
        (tmp_path / "001").mkdir()
        (tmp_path / "001" / "007").touch()
        monkeypatch.setattr(usb, "PORTS", tmp_path)
        monkeypatch.setattr(usb, "ioctl", self.ioctl)

    def ioctl(self, port: int, request: int, data: object) -> int:
        # The numbers of linux/usbdevice_fs.h on x86-64
        name = {0x8004550F: "claim", 0x80045510: "release", 0xC0185502: "read"}[request]
        self.calls.append(name)
        if name == "claim" and self.answers == [-1]:
            raise OSError(16, "busy")
        if name == "read":
            assert (data.endpoint, data.timeout) == (0x81, 400)
            if not self.answers:
                raise TimeoutError(110, "timed out")
            return self.answers.pop(0)
        return 0


def test_drain_reads_until_the_device_is_silent(monkeypatch, tmp_path):
    port = FakePort(monkeypatch, tmp_path, 512, 20)
    assert usb.drain("001:007", 0x81) == 532
    assert port.calls == ["claim", "read", "read", "read", "release"]


def test_drain_leaves_a_device_in_use_alone(monkeypatch, tmp_path):
    port = FakePort(monkeypatch, tmp_path, -1)
    with pytest.raises(OSError, match="busy"):
        usb.drain("001:007", 0x81)
    assert port.calls == ["claim"]
    assert backends.free_stuck_scanners({"001:007": "04b8:0142"})  # only a warning
    assert not backends.free_stuck_scanners({"001:007": "1234:5678"})


def test_says_that_a_scanner_is_stuck(steps, monkeypatch):
    """It is still connected, but does not answer. When it was switched off and on, it goes on."""
    ports = {"001:007": "04b8:0142"}
    monkeypatch.setattr(usb, "devices", lambda: dict(ports))
    monkeypatch.setattr(usb, "drain", lambda *args: 0)
    monkeypatch.setattr(scanner, "USB_SECONDS", 0.05)
    steps.app.start()
    wait_until(lambda: steps.app.connected)
    assert not steps.app.is_stuck
    (steps.folder / "stuck").write_text("search")
    steps.app._process.kill()
    wait_until(lambda: steps.app.is_stuck)
    time.sleep(1.5)
    assert steps.app.is_stuck and not steps.app.connected
    del ports["001:007"]
    wait_until(lambda: not steps.app.is_stuck)
    (steps.folder / "stuck").unlink()
    ports["001:007"] = "04b8:0142"
    wait_until(lambda: steps.app.connected)
    assert not steps.app.is_stuck
    steps.app.close()
