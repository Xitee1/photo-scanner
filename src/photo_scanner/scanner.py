"""Finds the scanners, talks to the process of the one in use and restarts it when needed."""

import contextlib
import json
import logging
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photo_scanner import backends, usb
from photo_scanner.capabilities import Capabilities
from photo_scanner.images import MM_PER_INCH
from photo_scanner.sane import backend_of

log = logging.getLogger(__name__)

# Seconds between two looks at the buttons. Many scanners do not remember a press, so a short one is
# easily missed, but looking often costs power.
BUTTON_SECONDS = 0.01
UNUSED_BUTTON_SECONDS = 0.1  # while no browser window is open
USB_SECONDS = 1  # between two looks at the USB ports
RETRY_SECONDS = 3
# After this time without a new USB device, the search for a scanner takes longer breaks.
SETTLING_SECONDS = 30
BREAK_SECONDS = 30
# For a search or for opening a scanner. Loading the firmware after switching on takes about 20.
ANSWER_SECONDS = 40
CLOSING_SECONDS = 5
# When the app ends. Docker kills everything after 10 seconds.
ENDING_SECONDS = 6
# Types that SANE names, but that have no flatbed
_OTHER_TYPES = re.compile(r"camera|webcam|film|slide|sheetfed|handheld|frame grabber", re.I)
_PROCESS = [sys.executable, "-m", "photo_scanner.scanner_process"]


class ScannerError(RuntimeError):
    """The scan failed or the scanner is not connected."""


class ScanStopped(ScannerError):
    """The user has stopped the scan."""


@dataclass(frozen=True)
class Area:
    """A rectangle on the glass in millimetres."""

    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    def grown(self, margin: float, glass: "Area") -> "Area":
        left, top = max(0.0, self.left - margin), max(0.0, self.top - margin)
        return Area(
            left,
            top,
            min(glass.right, self.right + margin) - left,
            min(glass.bottom, self.bottom + margin) - top,
        )


@dataclass(frozen=True)
class Found:
    """A scanner that is connected."""

    id: str  # stays the same when the scanner is plugged in again, unlike the name
    label: str
    name: str  # for SANE


def _with_ids(devices: list[dict[str, str]], known: list[Found]) -> list[Found]:
    """Give every new device an id and a label of its own and add it to the known ones."""
    found = list(known)
    for device in devices:
        name, model = device["name"], device["model"]
        if name in [other.name for other in found] or _OTHER_TYPES.search(device["type"]):
            continue
        if model == backends.special(name).silent_model:
            continue
        label = f"{device['vendor']} {model}".strip()
        first_id = re.sub(r"[^a-z0-9]+", "-", f"{backend_of(name)} {label}".lower()).strip("-")
        found_id, number = first_id, 1
        while found_id in [other.id for other in found]:
            number += 1
            found_id = f"{first_id}-{number}"
        found.append(Found(found_id, label if number == 1 else f"{label} {number}", name))
    return found


class Scanner:
    def __init__(
        self,
        on_button: Callable[[str], None],
        on_scanner: Callable[[Found, Capabilities], None],
        on_change: Callable[[], None],
    ) -> None:
        self.connected = False
        self.has_driver = True
        self.found: list[Found] = []
        self.current: Found | None = None  # the one in use, or the last one
        self.capabilities: Capabilities | None = None  # of the current one
        self.wanted: str | None = None  # id of the scanner to use if there are several
        self.app_is_open = False  # in a browser
        self._on_button = on_button
        self._on_scanner = on_scanner
        self._on_change = on_change
        self._events: queue.Queue[dict] = queue.Queue()
        self._process: subprocess.Popen[str] | None = None  # of the scanner in use
        self._processes: list[subprocess.Popen[str]] = []  # all that may talk to a scanner
        self._starting = threading.Lock()
        self._is_closing = False
        self._is_silent = False  # a scanner has not answered in time
        self._was_freed = False  # tried since a scanner was last in use
        self._lock = threading.Lock()
        self._sending = threading.Lock()
        self._wake = threading.Event()
        self._usb_changed = time.monotonic()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="scanner").start()
        threading.Thread(target=self._watch_usb, daemon=True, name="usb").start()

    def close(self) -> None:
        """End everything that talks to a scanner, without cutting off a query.

        A scanner may not answer any more after that. A running scan is stopped, but if this takes
        too long, it is left to its fate.
        """
        end = time.monotonic() + ENDING_SECONDS
        with self._starting:
            self._is_closing = True
        self._wake.set()
        for process in self._processes:
            if process.stdin:
                with self._sending, contextlib.suppress(OSError):
                    process.stdin.close()  # stops a scan and closes the scanner
        try:
            for process in self._processes:
                process.wait(max(0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            log.warning("the scanner was not closed in time")
        else:
            log.info("all scanners closed")

    def _start_process(self, *arguments: str, stdin: int) -> subprocess.Popen[str] | None:
        """None if the app is about to end."""
        with self._starting:
            if self._is_closing:
                return None
            process = subprocess.Popen(
                [*_PROCESS, *arguments],
                stdin=stdin,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,  # Ctrl+C is only for the app
            )
            running = [other for other in self._processes if other.poll() is None]
            self._processes = [*running, process]
            return process

    # --- Finding the scanner -----------------------------------------------------------

    def _run(self) -> None:
        while not self._is_closing:
            self._wake.clear()
            self._is_silent = False
            self._get_drivers()
            self.found = self._search([])
            if self._free_silent():
                continue
            for found in sorted(self.found, key=lambda found: found.id != self.wanted):
                if self._use(found):
                    break
                self.found.remove(found)
                if self._free_silent():
                    self._wake.set()  # search again
                    break
            else:
                self._on_change()  # nothing is left in the list
            self._wake.wait(self._pause())

    def _free_silent(self) -> bool:
        """Try once to get a scanner back that has not answered. True if it is worth a search."""
        if not self._is_silent or self._was_freed or self._is_closing:
            return False
        self._was_freed = True
        return backends.free_stuck_scanners(usb.devices())

    def _pause(self) -> float:
        settled = time.monotonic() - self._usb_changed > SETTLING_SECONDS
        lost = bool(self.found)  # a scanner was in use until now
        return RETRY_SECONDS if self.has_driver and (lost or not settled) else BREAK_SECONDS

    def _get_drivers(self) -> None:
        had_driver = self.has_driver
        try:
            backends.install_drivers(usb.devices().values())
        except (OSError, subprocess.SubprocessError) as error:
            log.warning("cannot get the driver of the scanner: %s", error)
            self.has_driver = False
        else:
            self.has_driver = True
        if had_driver != self.has_driver:
            self._on_change()

    def _search(self, known: list[Found]) -> list[Found]:
        """Look for scanners in a process of its own, because some drivers open them for that."""
        process = self._start_process(stdin=subprocess.DEVNULL)
        if not process:
            return known
        try:
            output, _ = process.communicate(timeout=ANSWER_SECONDS)
            devices = json.loads(output)["devices"]
        except subprocess.TimeoutExpired:
            log.warning("the search for scanners took too long")
            self._is_silent = True
            process.kill()
            process.communicate()
            return known
        except (ValueError, KeyError) as error:
            log.warning("the search for scanners failed: %r", error)
            return known
        return _with_ids(devices, known)

    def _watch_usb(self) -> None:
        before = usb.devices()
        while True:
            time.sleep(USB_SECONDS)
            now = usb.devices()
            if now == before:
                continue
            removed, added = before.keys() - now.keys(), now.keys() - before.keys()
            before = now
            self._usb_changed = time.monotonic()
            self._was_freed = False
            if not self.connected:
                self._wake.set()
            elif removed and usb.address(self.current.name) in (None, *removed):
                self.restart()
            else:
                self._update_list(added, now)

    def _update_list(self, added: set[str], connected: dict[str, str]) -> None:
        """Follow which other scanners there are while one is in use."""
        addresses = {found: usb.address(found.name) for found in self.found}
        known = [found for found in self.found if addresses[found] in (None, *connected)]
        if added:
            time.sleep(RETRY_SECONDS)  # until the new device is ready
            self._get_drivers()
            with self._lock:  # not during a scan
                known = self._search(known)
        if self.connected and known != self.found:
            self.found = known
            self._on_change()

    # --- The scanner in use ------------------------------------------------------------

    def _use(self, found: Found) -> bool:
        """Work with a scanner until it is gone. False if it cannot be used."""
        used = False
        process = self._start_process(found.name, stdin=subprocess.PIPE)
        if not process:
            return False
        self._process = process

        def give_up() -> None:
            log.warning("%s does not answer", found.label)
            self._is_silent = True
            process.kill()

        limit = threading.Timer(ANSWER_SECONDS, give_up)
        limit.daemon = True
        limit.start()
        for line in process.stdout:
            event = json.loads(line)
            match event["event"]:
                case "ready":
                    limit.cancel()
                    used = True
                    self._was_freed = False
                    self.current = found
                    self.capabilities = Capabilities(**event["capabilities"])
                    self._on_scanner(found, self.capabilities)
                    self._watch_buttons()
                    self._set_connected(True)
                case "button":
                    log.info("button %s pressed", event["name"])
                    self._on_button(event["name"])
                case "unavailable":
                    log.log(
                        logging.DEBUG if used else logging.INFO,
                        "%s unavailable: %s",
                        found.label,
                        event["message"],
                    )
                case _:
                    self._events.put(event)
        process.wait()
        limit.cancel()
        self._set_connected(False)
        self._events.put({"event": "failed", "message": "scanner disconnected"})
        return used

    def _set_connected(self, connected: bool) -> None:
        if connected != self.connected:
            self.connected = connected
            log.info(
                "scanner %s: %s", "connected" if connected else "disconnected", self.current.label
            )
            self._on_change()

    def restart(self) -> None:
        """Let go of the scanner and look for scanners again, the wanted one comes first."""
        process = self._process
        with self._sending:
            process.stdin.close()
        try:
            process.wait(CLOSING_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
        self._wake.set()

    def _send(self, command: str, **details: object) -> None:
        with self._sending:
            try:
                self._process.stdin.write(json.dumps({"command": command, **details}) + "\n")
                self._process.stdin.flush()
            except (OSError, ValueError) as error:  # the process has just ended
                raise ScannerError("scanner disconnected") from error

    def set_app_is_open(self, is_open: bool) -> None:
        if is_open != self.app_is_open:
            self.app_is_open = is_open
            if self.connected:
                self._watch_buttons()

    def _watch_buttons(self) -> None:
        interval = BUTTON_SECONDS if self.app_is_open else UNUSED_BUTTON_SECONDS
        with contextlib.suppress(ScannerError):
            self._send("watch_buttons", interval=interval)

    def stop(self) -> None:
        """Stop the running scan as soon as the driver allows it."""
        if self.connected:
            with contextlib.suppress(ScannerError):
                self._send("stop")

    def scan(
        self,
        area: Area,
        dpi: tuple[int, int],
        color: str,
        depth: int,
        *,
        on_progress: Callable[[np.ndarray, int], None],
    ) -> np.ndarray:
        """Scan ``area`` and return the samples as (height, width, channels).

        ``on_progress`` gets the lines that have arrived and the number of all lines.
        """
        with self._lock:
            if not self.connected:
                raise ScannerError("scanner not connected")
            while not self._events.empty():
                self._events.get_nowait()
            with tempfile.TemporaryDirectory(prefix="photo-scanner-") as folder:
                path = Path(folder) / "scan.raw"
                self._send(
                    "scan",
                    path=str(path),
                    area=[area.left, area.top, area.width, area.height],
                    dpi=dpi,
                    color=color,
                    depth=depth,
                )
                while True:
                    event = self._events.get()
                    match event["event"]:
                        case "started":
                            kind = np.dtype(f"uint{event['depth']}")
                            line = event["width"], event["channels"]
                            size = kind.itemsize * line[0] * line[1]
                            expected = round(area.height / MM_PER_INCH * dpi[1])
                            height = event["height"] or expected
                        case "progress":
                            if lines := path.stat().st_size // size:
                                samples = np.memmap(path, kind, "r", shape=(lines, *line))
                                on_progress(samples, max(height, lines))
                        case "stopped":
                            raise ScanStopped("stopped")
                        case "failed":
                            raise ScannerError(event["message"])
                        case "finished":
                            samples = np.fromfile(path, kind).reshape(-1, *line)
                            on_progress(samples, len(samples))
                            return samples
