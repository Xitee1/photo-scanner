"""Use the scanner process with a flatbed that writes the same messages as epkowa."""

import json
import re
import subprocess
import sys
from dataclasses import asdict

import pytest

from tests.test_scanner import KNOWN

DRIVER = r"""
import json, logging, os, sys, time
from types import SimpleNamespace
from photo_scanner import scanner_process
from photo_scanner.backends import Backend
from photo_scanner.capabilities import Capabilities
from photo_scanner.sane import RGB, SaneError, Stopped

class Flatbed:
    def __init__(self, name):
        self.capabilities = Capabilities(**json.loads('CAPABILITIES'))
        self.device = self
        logging.info("levels %s %s", os.getenv("SANE_DEBUG_EPKOWA"),
                     os.getenv("SANE_DEBUG_SANEI_USB"))
        os.write(2, b"epkowa.c:101: [epkowa]{C} opening the device\n")

    def pressed(self): return set()
    def close(self): pass
    def prepare(self, area, dpi, color, depth): pass
    def parameters(self):
        return SimpleNamespace(pixels_per_line=18464, lines=13929, format=RGB, depth=16)

    def scan(self, path, on_start, on_progress, should_stop):
        logging.info("sane_start begins")
        os.write(2, (
            f"device.c:242: [epkowa]{{I}} SANE_START: Scan offset (x, y): ({path}, 0)\n"
            "device.c:244: [epkowa]{I} SANE_START: Scan size (w, h): (18464, 13929)\n"
            "device.c:257: [epkowa]{I} SANE_START: Line counter: 4\n"
            "channel.c:181: [epkowa]{C} channel_send (2)\n"
            "[epkowa](x) 00000000:  1c 47\n"
            "epkowa.c:5150: [epkowa]{C} read_image_info_block\n"
            "channel.c:242: [epkowa]{C} channel_recv_all_retry (14)\n"
            "[sanei_usb] sanei_usb_read_bulk: trying to read 14 bytes\n"
            "[sanei_usb] 000 raw USB bytes\n"
        ).encode())
        if path == "timeout":
            os.write(2, b"V330 recovery: reply received after 512 zero bytes\n"
                        b"V330 table: 115392 bytes, no reply\n")
            os.write(2, b"[sanei_usb] sanei_usb_read_bulk: read failed: Operation timed out\n")
            raise SaneError("Invalid argument", 4)
        os.write(2, b"V330 table: 124128 bytes, reply received\n")
        if path == "buffered":
            os.write(2, b"epkowa.c:5411: [epkowa]{C} fetch_image_data\n")
        else:
            on_start(18464, 13929, 3, 16)
        logging.info("the first line has arrived")
        if path == "full":
            # About 1.72 GB in 16 KiB USB transfers, plus the lines for each image block.
            packet = (
                b"[sanei_usb] sanei_usb_read_bulk: trying to read 16384 bytes\n"
                b"[sanei_usb] sanei_usb_read_bulk: wanted 16384 bytes, got 16384 bytes\n"
            ) * 15 + b"epkowa.c:5583: [epkowa]{I} read image block\n" * 5
            start = time.monotonic()
            sent = 0
            while sent < 7000:
                try:
                    assert os.write(2, packet) == len(packet)
                    sent += 1
                except BlockingIOError:
                    time.sleep(0)
            logging.info("read %d lines in %.3f s", 35 * sent, time.monotonic() - start)
        if path == "disk": raise OSError("disk full")
        if path == "stop": raise Stopped("stop")
        if path == "ok": return 1
        time.sleep(0.02)
        os.write(1, b"[epkowa](i) 00000000:  private pixels\n")
        os.write(2, b"channel.c:181: [epkowa]{C} channel_send (2)\n"
                    b"[epkowa](x) 00000000:  short private tail\n"
                    b"[sanei_usb] sanei_usb_read_bulk: wanted 2 bytes, got 2 bytes\n"
                    b"[sanei_usb] sanei_usb_read_bulk: wanted 2 bytes, got 2 bytes private\n"
                    b"epkowa.c:5583: [epkowa]{I} private status\n")
        raise SaneError("I/O error", 9)

scanner_process.Flatbed = Flatbed
scanner_process.special = lambda name: Backend()
scanner_process.main()
"""


@pytest.fixture
def driver(tmp_path, monkeypatch, request):
    for key in ("SANE_DEBUG_EPKOWA", "SANE_DEBUG_SANEI_USB"):
        monkeypatch.delenv(key, raising=False)
    if getattr(request, "param", False):
        monkeypatch.setenv("SANE_DEBUG_EPKOWA", "IMG")
        monkeypatch.setenv("SANE_DEBUG_SANEI_USB", "11")
    script = tmp_path / "driver.py"
    script.write_text(DRIVER.replace("CAPABILITIES", json.dumps(asdict(KNOWN))))
    output = tmp_path / "log"
    with (
        output.open("w") as stream,
        output.open() as messages,
        subprocess.Popen(
            [sys.executable, str(script), "epkowa:interpreter:001:007"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stream,
            text=True,
        ) as process,
    ):
        assert json.loads(process.stdout.readline())["event"] == "ready"
        levels = "IMG 11" if getattr(request, "param", False) else "HEX 5"
        initial = messages.read()
        assert f"levels {levels}" in initial and "[epkowa]" not in initial

        def scan(path):
            command = {
                "command": "scan",
                "area": [],
                "dpi": [],
                "color": "color",
                "depth": 16,
                "path": path,
            }
            process.stdin.write(json.dumps(command) + "\n")
            process.stdin.flush()
            while json.loads(process.stdout.readline())["event"] in ("prepared", "started"):
                pass
            return messages.read()

        yield scan
        process.stdin.close()
        process.wait(5)


def test_log_only_for_the_failed_scan(driver):
    for path in ("ok", "stop", "disk"):
        output = driver(path)
        assert "sane_start begins" in output and "the first line has arrived" in output
        assert "[epkowa]" not in output and "[sanei_usb]" not in output
    output = driver("timeout")
    assert output.count("V330 table: 115392 bytes, no reply") == 1
    assert "V330 recovery: reply received after 512 zero bytes" in output
    assert output.count("scanner driver before the failure") == 1
    assert output.count("Scan offset") == 1 and "(timeout, 0)" in output
    assert "Scan size" in output and "Line counter" in output and "1c 47" in output
    assert "channel_recv_all_retry (14)" in output and "Operation timed out" in output
    assert "opening the device" not in output and "raw USB bytes" not in output
    for line in output.splitlines():
        assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[.,]\d{3} ", line)


def test_table_is_logged_for_a_good_scan(driver):
    # The log reader runs in a thread. The failed scan waits for it to catch up.
    output = driver("ok") + driver("timeout")
    assert output.count("V330 table: 124128 bytes, reply received") == 1


@pytest.mark.parametrize("driver", [True], indirect=True)
@pytest.mark.parametrize("path", ["buffered", "full"])
def test_image_transfer_only_keeps_sizes(driver, path):
    output = driver(path)
    assert output.count("1c 47") == 1 and "Scan offset" in output
    assert "wanted 2 bytes, got 2 bytes" in output
    assert "private" not in output and "raw USB bytes" not in output
    assert output.count("sanei_usb_read_bulk") <= 129
    if path == "full":
        print(next(line for line in output.splitlines() if "245000 lines" in line))
