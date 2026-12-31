"""Child process that talks to SANE.

Drivers run in here. If one crashes, only this process is gone and the app starts a new one.
Without arguments it lists all devices. With the name of a device it opens the scanner, takes
commands as JSON lines from stdin and sends events to stdout.
"""

import json
import logging
import math
import os
import queue
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from photo_scanner.backends import special
from photo_scanner.driver_log import DriverLog
from photo_scanner.flatbed import Flatbed
from photo_scanner.images import MM_PER_INCH
from photo_scanner.sane import GRAY, SaneError, Stopped, backend_of, find_devices
from photo_scanner.settings import start_log

log = logging.getLogger(__name__)


def main() -> None:
    # A driver may print to stdout, so keep the real one for events only.
    events = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    # Keep the app's own log on the original stderr when redirecting the native driver.
    start_log(os.fdopen(os.dup(2), "w", buffering=1))
    driver = None
    if len(sys.argv) > 1 and backend_of(sys.argv[1]) == "epkowa":
        os.environ.setdefault("SANE_DEBUG_EPKOWA", "HEX")
        os.environ.setdefault("SANE_DEBUG_SANEI_USB", "5")
        driver = DriverLog()

    def send(event: str, **data: object) -> None:
        events.write(json.dumps({"event": event, **data}) + "\n")

    try:
        if len(sys.argv) == 1:
            send("devices", devices=find_devices())
        else:
            _serve(sys.argv[1], send, driver, reopening="--reopen" in sys.argv[2:])
    except SaneError as error:
        send("unavailable", message=str(error))
    os._exit(0)


def _serve(
    name: str,
    send: Callable[..., None],
    driver: DriverLog | None = None,
    *,
    reopening: bool = False,
) -> None:
    """Follow commands until stdin is closed."""
    commands: queue.Queue[dict | None] = queue.Queue()
    stop = threading.Event()
    interval = 0.1  # between two looks at the buttons in seconds

    def read_commands() -> None:
        nonlocal interval
        for line in sys.stdin:
            command = json.loads(line)
            if command["command"] == "stop":
                stop.set()
            elif command["command"] == "watch_buttons":
                interval = command["interval"]
            else:
                if command["command"] == "scan":
                    stop.clear()
                commands.put(command)
        stop.set()
        commands.put(None)

    threading.Thread(target=read_commands, daemon=True).start()

    flatbed = Flatbed(name)
    buttons = flatbed.capabilities.buttons
    if buttons and not reopening:
        flatbed.pressed()  # forget a button pressed before the start
    send("ready", capabilities=asdict(flatbed.capabilities))
    before: set[str] = set()
    # From the first scan until the app says that the carriage is home, nothing is asked. A scanner
    # may hang if it gets a question while it is not ready for one.
    is_listening = not reopening
    return_seconds = special(name).return_seconds
    home_at = time.monotonic() + return_seconds if reopening else 0.0

    while True:
        try:
            command = commands.get(timeout=interval if buttons and is_listening else None)
        except queue.Empty:
            pressed = flatbed.pressed()
            for button in pressed - before:  # only once while it is held down
                send("button", name=button)
            before = pressed
            continue
        if command is None:
            flatbed.device.close()
            return
        if command["command"] == "listen":
            is_listening, before = True, set()
            continue
        is_listening = False
        try:
            # Preparing a scan already sends commands, the scanner may hang if it still moves.
            _wait_until(home_at, stop.is_set)
            try:
                _scan(flatbed, command, send, stop.is_set, driver)
            finally:
                home_at = time.monotonic() + return_seconds
        except Stopped:
            send("stopped")
        except SaneError as error:
            table_timeout = driver is not None and driver.failed()
            send(
                "failed",
                message=str(error),
                may_be_timeout=error.may_be_timeout,
                table_timeout=table_timeout,
            )
        except OSError as error:  # for example a full disk
            send("failed", message=error.strerror or str(error))


def _wait_until(moment: float, should_stop: Callable[[], bool]) -> None:
    if (seconds := moment - time.monotonic()) > 0:
        log.info("waiting %.1f s for the carriage", seconds)
    while time.monotonic() < moment:
        if should_stop():
            raise Stopped("stopped")
        time.sleep(0.1)


def _scan(
    flatbed: Flatbed,
    command: dict,
    send: Callable[..., None],
    should_stop: Callable[[], bool],
    driver: DriverLog | None,
) -> None:
    if driver:
        driver.begin()
    flatbed.prepare(command["area"], command["dpi"], command["color"], command["depth"])
    info = flatbed.device.parameters()
    send("prepared", width=info.pixels_per_line, lines=info.lines)
    # Some backends only know the height once the last line has arrived.
    rows = info.lines
    if rows <= 0:
        rows = math.ceil(command["area"][3] * command["dpi"][1] / MM_PER_INCH)
    channels = 1 if info.format == GRAY else 3
    needed = info.pixels_per_line * rows * channels * (info.depth // 8)
    if shutil.disk_usage(Path(command["path"]).parent).free < needed:
        send("failed", message=f"not enough temporary disk space for {needed} bytes")
        return
    last = 0.0

    def started(width: int, height: int | None, channels: int, depth: int) -> None:
        if driver:
            driver.image()
        send("started", width=width, height=height, channels=channels, depth=depth)

    def progress() -> None:
        nonlocal last
        if time.monotonic() - last > 0.2:
            last = time.monotonic()
            send("progress")

    lines = flatbed.device.scan(command["path"], started, progress, should_stop)
    send("finished", lines=lines)


if __name__ == "__main__":
    main()
