"""The app must not ask for any address outside, apart from the few that are meant to be.

This also shows if a package begins to report its use after an update. strace writes down what the
app and all processes that it starts ask for. Without a way out, nothing can really be sent.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from ipaddress import ip_address
from pathlib import Path

import pytest
from websockets.sync.client import connect

from photo_scanner import epson, images
from tests.camera import Camera, raw_file, scene
from tests.conftest import draw_photo, free_port, only_if

WEB = Path(epson.__file__).parent / "web"
SCANNER = "192.0.2.10"  # an address that belongs to nobody
WANTED = {
    "download2.ebz.epson.net",  # Epson's plugin, for the scanners that need it
    "224.0.0.251",  # the search for network scanners with mDNS
    "239.255.255.250",  # and with WSD, if there is a network
    SCANNER,  # a scanner that somebody has added
}
SECONDS = 40  # that the app runs, because packages wait and report several things at once

# Loads everything that is installed, not only what the app needs in this test.
LOAD_ALL = """
import contextlib, importlib, pkgutil
from importlib.metadata import packages_distributions
import photo_scanner
for name in packages_distributions():
    with contextlib.suppress(ImportError):
        importlib.import_module(name)
for module in pkgutil.iter_modules(photo_scanner.__path__, "photo_scanner."):
    importlib.import_module(module.name)
"""
RUN_APP = "from photo_scanner import app; app.health.PORT = {port}; app.main()"
USE_WANTED = f"""
import contextlib, time
from photo_scanner import epson, network
from photo_scanner.discovery import Search
search = Search(print)
time.sleep(3)
search.close()
assert not network.identify("{SCANNER}")
with contextlib.suppress(OSError):
    epson.install()
"""


def has_way_out() -> bool:
    lines = Path("/proc/net/route").read_text().splitlines()[1:]
    return any(line.split()[1] == "00000000" for line in lines)


@pytest.fixture
def start(tmp_path):
    """Starts Python code under strace."""
    assert not has_way_out(), "run this in a container without a network"
    processes = []

    def start(code: str) -> subprocess.Popen:
        calls = "trace=connect,sendto,sendmsg,sendmmsg"
        command = ["strace", "-f", "-xx", "-yy", "-s", "300", "-e", calls, "-o", tmp_path / "trace"]
        folders = {"CONFIG_DIR": tmp_path / "config", "PHOTOS_DIR": tmp_path / "photos"}
        test_scanner = Path(__file__).parent.parent / "docker" / "test-scanner"
        processes.append(
            subprocess.Popen(
                [*command, sys.executable, "-c", code],
                env={**os.environ, **folders, "SANE_CONFIG_DIR": test_scanner, "LOCALDOMAIN": ""},
                start_new_session=True,
            )
        )
        return processes[-1]

    yield start
    for process in processes:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)


def asked_for(trace: str) -> set[str]:
    """All names and addresses that are not on this computer."""
    found = set()
    for line in trace.splitlines():
        for number in re.findall(r'inet_(?:addr|pton)\((?:AF_INET6, )?"([^"]+)"', line):
            address = bytes.fromhex(number.replace("\\x", "")).decode()
            if not ip_address(address).is_loopback:
                found.add(address)
        if ":53]>" in line:  # a question for a name server
            for text in re.findall(r'"((?:\\x..){13,})"', line):
                question = bytes.fromhex(text.replace("\\x", ""))[12:]
                labels = []
                while question[0]:
                    labels.append(question[1 : question[0] + 1].decode())
                    question = question[question[0] + 1 :]
                found.add(".".join(labels))
    return found


def api(port: int, method: str, path: str, body: object = None) -> bytes:
    data = json.dumps(body).encode()
    kind = {"Content-Type": "application/json"}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data, kind, method=method)
    with urllib.request.urlopen(request) as answer:
        return answer.read()


def use_app(port: int) -> None:
    """Scan a photo and a note, freshen the photo up, download it and import a raw file."""
    end = time.monotonic() + 60
    while True:
        try:
            events = connect(f"ws://127.0.0.1:{port}/api/events", max_size=None)
            break
        except OSError:
            assert time.monotonic() < end
            time.sleep(0.1)
    api(port, "PUT", "api/folder/usual")  # the empty one is right
    state = {}

    def wait(is_done) -> None:
        while not is_done():
            event = json.loads(events.recv(60))
            state[event["type"]] = event

    def is_idle() -> bool:
        photos = state["photos"]["photos"]
        files = [file for photo in photos for file in (*photo["scans"], *photo["notes"])]
        is_busy = any(photo["busy"] for photo in photos) or any(file["saving"] for file in files)
        return state["scanner"]["phase"] == "idle" and not is_busy

    with events:
        wait(lambda: len(state) >= 3 and state["scanner"]["connected"])
        quality = {"dpi_x": 100, "dpi_y": 100, "color": "color", "depth": 8}
        api(port, "PUT", "api/scanner/settings", {"photo": quality, "note": quality})
        api(port, "POST", "api/scans", {"kind": "photo"})
        wait(lambda: state["scanner"]["question"])  # the picture of this scanner fills the glass
        api(port, "POST", "api/scans/anyway", {"question": state["scanner"]["question"]["id"]})
        wait(lambda: state["photos"]["photos"] and is_idle())
        api(port, "POST", "api/scans", {"kind": "note", "photo": "foto-0001"})
        wait(lambda: state["photos"]["photos"][0]["notes"] and is_idle())
        look = {"brightness": 10, "contrast": 10, "cast": 10}
        ids = {photo["name"]: photo["scans_id"] for photo in state["photos"]["photos"]}
        api(port, "PUT", "api/photos/freshen", {"photos": ids, "look": look})
        wait(lambda: "freshen" in state["photos"]["photos"][0]["master"] and is_idle())
        assert api(port, "GET", "api/download?name=foto-0001").startswith(b"\xff\xd8")
        view = Camera(330, size=(900, 600))
        picture = scene("wood", (draw_photo(150, 100), 210, 150, 3), camera=view)
        send = f"http://127.0.0.1:{port}/api/imports?name=IMG_1.CR2&folder="
        with urllib.request.urlopen(send, raw_file(images.decode(picture))) as answer:
            assert "id" in json.loads(answer.read())
        wait(lambda: len(state["photos"]["photos"]) == 2 and is_idle())


without_network = only_if(
    shutil.which("strace") and not has_way_out(), "needs strace and a container without a network"
)


@without_network
def test_app_asks_for_nothing_outside(start, tmp_path):
    begin, port = time.monotonic(), free_port()
    process = start(LOAD_ALL + RUN_APP.format(port=port))
    use_app(port)
    time.sleep(max(0, SECONDS - (time.monotonic() - begin)))
    os.killpg(process.pid, signal.SIGTERM)  # a report may also be sent at the end
    process.wait(20)
    assert asked_for((tmp_path / "trace").read_text()) == set()


@without_network
def test_wanted_addresses(start, tmp_path):
    """Shows as well that the test above would see something."""
    assert start(USE_WANTED).wait(60) == 0
    asked = asked_for((tmp_path / "trace").read_text())
    assert asked <= WANTED
    assert WANTED - asked <= {"239.255.255.250"}


def test_page_loads_nothing_from_outside():
    texts = [path.read_text() for path in WEB.rglob("*") if path.is_file()]
    addresses = {address for text in texts for address in re.findall(r"\w+://[^\s\"'`)]+", text)}
    assert addresses == {"http://www.w3.org/2000/svg"}  # only a name, nobody loads it
