"""Child process that owns the scanner.

Epson's closed plugin runs in here. If it crashes, only this process is gone and the
app starts a new one. Commands arrive as JSON lines on stdin, events leave on stdout.
"""

import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable

from photo_scanner.sane import Device, SaneError, Stopped

BUTTON_INTERVAL = 0.01  # the scanner does not remember a press, so a short one is easily missed


def main() -> None:
    # The driver may print to stdout, so keep the real one for events only.
    events = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    def send(event: str, **data: object) -> None:
        events.write(json.dumps({"event": event, **data}) + "\n")

    commands: queue.Queue[dict | None] = queue.Queue()
    stop = threading.Event()

    def read_commands() -> None:
        for line in sys.stdin:
            command = json.loads(line)
            if command["command"] == "stop":
                stop.set()
            else:
                stop.clear()
                commands.put(command)
        commands.put(None)

    threading.Thread(target=read_commands, daemon=True).start()

    try:
        device = Device("epkowa")
        device.get_int("monitor-button")  # forget a button pressed before the start
    except SaneError as error:
        send("unavailable", message=str(error))
        sys.exit(1)
    send("ready")
    pressed = 0

    while True:
        try:
            command = commands.get(timeout=BUTTON_INTERVAL)
        except queue.Empty:
            try:
                button = device.get_int("monitor-button")
                if button and button != pressed:  # only once while it is held down
                    send("button", number=button)
                pressed = button
            except SaneError as error:
                send("unavailable", message=str(error))
                os._exit(1)
            continue
        if command is None:
            os._exit(0)
        try:
            _scan(device, command, send, stop.is_set)
        except Stopped:
            send("stopped")
        except SaneError as error:
            send("failed", message=str(error))


def _scan(
    device: Device,
    command: dict,
    send: Callable[..., None],
    should_stop: Callable[[], bool],
) -> None:
    device.set("mode", "Gray" if command["gray"] else "Color")
    device.set("depth", command["depth"])
    device.set("gamma-correction", "User defined (Gamma=1.0)")
    if device.is_active("cct-1"):  # no colour matrix, keep the values of the sensor
        for index in range(9):
            device.set(f"cct-{index + 1}", 1 if index in (0, 4, 8) else 0)
    device.set("resolution", command["dpi_x"])
    if command["dpi_x"] != command["dpi_y"]:
        device.set("x-resolution", command["dpi_x"])
        device.set("y-resolution", command["dpi_y"])
    left, top, width, height = command["area"]
    device.set("tl-x", 0)
    device.set("tl-y", 0)
    device.set("br-x", left + width)
    device.set("br-y", top + height)
    device.set("tl-x", left)
    device.set("tl-y", top)

    size: dict[str, int] = {}
    last = 0.0

    def started(width: int, height: int, channels: int) -> None:
        size.update(width=width, height=height, channels=channels)
        send("started", **size)

    def progress() -> None:
        nonlocal last
        if time.monotonic() - last > 0.2:
            last = time.monotonic()
            send("progress")

    device.scan(command["path"], started, progress, should_stop)
    send("finished", **size)


if __name__ == "__main__":
    main()
