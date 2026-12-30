"""Talks to the scanner process and restarts it when the scanner goes away."""

import json
import logging
import math
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BED_WIDTH = 215.9
BED_HEIGHT = 297.18
RESOLUTIONS = (300, 600, 1200, 2400, 4800)
RETRY_SECONDS = 3
DRIVER_RETRY_SECONDS = 30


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

    def grown(self, margin: float) -> "Area":
        left, top = max(0.0, self.left - margin), max(0.0, self.top - margin)
        return Area(
            left,
            top,
            min(BED_WIDTH, self.right + margin) - left,
            min(BED_HEIGHT, self.bottom + margin) - top,
        )


FULL_BED = Area(0, 0, BED_WIDTH, BED_HEIGHT)


class Scanner:
    def __init__(
        self,
        on_button: Callable[[int], None],
        on_connection: Callable[[bool], None],
        install_driver: Callable[[], None],
    ) -> None:
        self.connected = False
        self.has_driver = True
        self._on_button = on_button
        self._on_connection = on_connection
        self._install_driver = install_driver
        self._events: queue.Queue[dict] = queue.Queue()
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._sending = threading.Lock()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="scanner").start()

    def _set_connected(self, connected: bool) -> None:
        if connected != self.connected:
            self.connected = connected
            self._on_connection(connected)

    def _get_driver(self) -> None:
        while True:
            try:
                self._install_driver()
            except (OSError, subprocess.SubprocessError) as error:
                log.warning("cannot get the scanner plugin from Epson: %s", error)
                self.has_driver = False
                self._on_connection(False)
                time.sleep(DRIVER_RETRY_SECONDS)
            else:
                self.has_driver = True
                return

    def _run(self) -> None:
        self._get_driver()
        while True:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "photo_scanner.scanner_process"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            for line in self._process.stdout:
                event = json.loads(line)
                match event["event"]:
                    case "ready":
                        self._set_connected(True)
                    case "button":
                        log.info("button %d pressed", event["number"])
                        self._on_button(event["number"])
                    case "unavailable":
                        log.debug("scanner unavailable: %s", event["message"])
                    case _:
                        self._events.put(event)
            self._process.wait()
            self._set_connected(False)
            self._events.put({"event": "failed", "message": "scanner disconnected"})
            time.sleep(RETRY_SECONDS)

    def _send(self, command: str, **details: object) -> None:
        with self._sending:
            self._process.stdin.write(json.dumps({"command": command, **details}) + "\n")
            self._process.stdin.flush()

    def stop(self) -> None:
        """Stop the running scan as soon as the driver allows it."""
        if self.connected:
            self._send("stop")

    def scan(
        self,
        area: Area,
        dpi_x: int,
        dpi_y: int,
        *,
        gray: bool = False,
        on_progress: Callable[[np.ndarray, int], None],
    ) -> np.ndarray:
        """Scan ``area`` and return linear samples as (height, width, channels).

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
                    dpi_x=dpi_x,
                    dpi_y=dpi_y,
                    depth=16,
                    gray=gray,
                )
                while True:
                    event = self._events.get()
                    match event["event"]:
                        case "started":
                            height, *line = (event[k] for k in ("height", "width", "channels"))
                        case "progress":
                            if lines := path.stat().st_size // (2 * math.prod(line)):
                                samples = np.memmap(path, np.uint16, "r", shape=(lines, *line))
                                on_progress(samples, height)
                        case "stopped":
                            raise ScanStopped("stopped")
                        case "failed":
                            raise ScannerError(event["message"])
                        case "finished":
                            samples = np.fromfile(path, np.uint16).reshape(height, *line)
                            on_progress(samples, height)
                            return samples
