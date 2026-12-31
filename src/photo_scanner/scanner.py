"""Finds the scanners, talks to the process of the one in use and restarts it when needed."""

import contextlib
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photo_scanner import backends, network, usb
from photo_scanner.capabilities import Capabilities
from photo_scanner.images import MM_PER_INCH
from photo_scanner.network import NetworkScanner, slug
from photo_scanner.sane import backend_of
from photo_scanner.workers import start_lasting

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
NETWORK_SECONDS = 10  # between two looks at the added network scanners while a window is open
# Looks in a row that a network scanner may miss during a scan before the scan is given up
MISSED_LOOKS = 3
# After that the user is told that the scanner does not stop. A driver may be busy for that long.
STOP_SECONDS = 30
USB_TIMEOUT = 30  # epkowa may fail before the learned time without a line has run out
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


@dataclass(frozen=True)
class Found:
    """A scanner that is connected, or one that was added from the network."""

    id: str  # stays the same when the scanner is plugged in again, unlike the name
    label: str
    name: str  # for SANE
    network: NetworkScanner | None = None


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
        first_id = slug(f"{backend_of(name)} {label}")
        found_id, number = first_id, 1
        while found_id in [other.id for other in found]:
            number += 1
            found_id = f"{first_id}-{number}"
        found.append(Found(found_id, label if number == 1 else f"{number}. {label}", name))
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
        self.current: Found | None = None  # the one in use, or the last one
        self.capabilities: Capabilities | None = None  # of the current one
        self.wanted: str | None = None  # id of the scanner to use if there are several
        self.app_is_open = False  # in a browser
        self._on_button = on_button
        self._on_scanner = on_scanner
        self._on_change = on_change
        self._local: list[Found] = []  # that SANE finds, all but the network scanners
        self._network: list[Found] = []
        self._awake: set[str] = set()  # ids of the network scanners that answer
        self._missed: Counter[str] = Counter()  # looks at a network scanner during a scan
        self._stopped_at: float | None = None  # when the running scan was told to stop
        self._must_search = True
        self.has_searched = False  # at least once since the start
        self._opening: Found | None = None
        self._gave_way = False  # opening was cut off for something more important
        self._is_switching = False
        self._is_home = threading.Event()  # no scan is running and the carriage does not move
        self._is_home.set()
        self._was_silent = False  # a scanner was listed that does not answer
        self.is_stuck = False  # a scanner is connected, but does not answer any more
        self._events: queue.Queue[dict] = queue.Queue()
        self._process: subprocess.Popen[str] | None = None  # of the scanner in use
        self._processes: list[subprocess.Popen[str]] = []  # all that may talk to a scanner
        self._starting = threading.Lock()
        self._is_closing = False
        self._is_silent = False  # a scanner has not answered in time
        self._was_freed = False  # tried since a scanner was last in use
        self._blocked: set[str] = set()  # USB addresses left alone until unplugged
        self._waiting_for_return = False  # keep the warning through the power cycle
        self._reopening = False  # replacing the V330 process during a pass
        self.retry_started: float | None = None  # exclude the failed start from the time estimate
        self._lock = threading.Lock()
        self._sending = threading.Lock()
        self._wake = threading.Event()
        self._look = threading.Event()  # at the network scanners
        self._usb_changed = time.monotonic()

    def start(self) -> None:
        start_lasting("scanner", self._run)
        start_lasting("usb", self._watch_usb)
        start_lasting("network", self._watch_network)

    def close(self) -> None:
        """End everything that talks to a scanner, without cutting off a query.

        A scanner may not answer any more after that. A running scan is stopped, but if this takes
        too long, it is left to its fate.
        """
        end = time.monotonic() + ENDING_SECONDS
        with self._starting:
            self._is_closing = True
        self._wake.set()
        self._look.set()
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
            env = os.environ.copy()
            skip = self._blocked.copy()
            if arguments:  # an explicit reopen after draining is the one exception
                skip.discard(usb.address(arguments[0]))
            env["SCANNER_SKIP_USB"] = ",".join(sorted(skip))
            process = subprocess.Popen(
                [*_PROCESS, *arguments],
                env=env,
                stdin=stdin,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,  # Ctrl+C is only for the app
            )
            running = [other for other in self._processes if other.poll() is None]
            self._processes = [*running, process]
            return process

    # --- Which scanner to use ----------------------------------------------------------

    @property
    def found(self) -> list[Found]:
        return [*self._local, *self._network]

    def answers(self, found: Found) -> bool:
        return not found.network or found.id in self._awake

    @property
    def _chosen(self) -> Found | None:
        return next((found for found in self.found if found.id == self.wanted), None)

    @property
    def target(self) -> Found | None:
        """The scanner that is in use, or will be as soon as it answers."""
        if self._chosen or self.connected:
            return self._chosen or self.current
        return self._next() or next(iter(self.found), None)

    @property
    def is_ready(self) -> bool:
        chosen = self._chosen
        return self.connected and (not chosen or chosen.id == self.current.id)

    def _next(self) -> Found | None:
        """A chosen scanner is waited for. Without a choice, the first that answers is used."""
        candidates = [self._chosen] if self._chosen else self.found
        return next((found for found in candidates if self.answers(found)), None)

    def follow_choice(self) -> None:
        """Change to the wanted scanner. Not during a scan."""
        if self.is_ready:
            return
        if self.connected:
            self._is_switching = True
            self.restart()
        else:
            self._give_way()
            self._look.set()
            self._wake.set()

    def set_network(self, scanners: list[NetworkScanner]) -> None:
        """Know these network scanners from now on. Not during a scan with one that is gone."""
        self._network = [Found(new.id, new.label, new.sane_name, new) for new in scanners]
        self._awake &= {found.id for found in self._network}
        if self.connected and self.current.network and self.current not in self._network:
            self.restart()
        self._look.set()
        self._wake.set()

    # --- Finding the scanner -----------------------------------------------------------

    def _run(self) -> None:
        while not self._is_closing:
            self._wake.clear()
            if self._must_search:
                self._must_search = self._is_silent = False
                self._get_drivers()
                self._local = self._search([])
                if self._free_silent():
                    self._must_search = True
                    continue
                if not self.has_searched:
                    self.has_searched = True
                    self._on_change()
            self.is_stuck = self._has_stuck()
            if found := self._next():
                self._try(found)
                continue
            self._on_change()
            # Nothing has to be searched while the app only waits for a network scanner.
            pause = None if self._local or self._blocked else self._pause()
            if not self._wake.wait(pause):
                self._must_search = True

    def _try(self, found: Found) -> None:
        """Use a scanner, and prepare what comes after it."""
        self._gave_way = self._is_switching = False
        address = usb.address(found.name)
        while True:
            used = self._use(found)
            # Only try the scanner that failed. Opening it by name is the check that it
            # answers again. If even that fails, there's no point in another search.
            if (
                address in self._blocked
                and used
                and not self._is_closing
                and (model := usb.devices().get(address))
                and backends.free_stuck_scanners({address: model})
            ):
                continue
            if self._reopening:
                self._reopening = False
                self._waiting_for_return = self.is_stuck = address in self._blocked
                self._disconnected()
            if address not in self._blocked:
                break
            self._local = [s for s in self._local if usb.address(s.name) != address]
            return
        if found.network:
            if not self._gave_way and (not used or self._process.returncode):
                self._awake.discard(found.id)  # until the next look
        elif not used:
            self._local.remove(found)
            self._must_search = self._free_silent()
        elif not self._is_switching:
            self._must_search = True
            pause = self._pause()
            self._local = [other for other in self._local if other != found]
            self.is_stuck = self._has_stuck()
            self._on_change()
            self._wake.wait(pause)

    def _free_silent(self) -> bool:
        """Try once to get a scanner back that has not answered. True if it is worth a search."""
        if not self._is_silent or self._was_freed or self._is_closing:
            return False
        self._was_freed = True
        devices = {
            address: model
            for address, model in usb.devices().items()
            if address not in self._blocked
        }
        return backends.free_stuck_scanners(devices)

    def _has_stuck(self) -> bool:
        """Whether a scanner has to be switched off and on to get it back."""
        if self._waiting_for_return or self._blocked:
            return True
        connected = usb.devices()
        found = {usb.address(scanner.name) for scanner in self._local}
        last = self.current and usb.address(self.current.name)
        if last in connected and last not in found:
            return True
        if not backends.may_hang(connected.values()):
            return False
        is_ready = time.monotonic() - self._usb_changed > SETTLING_SECONDS
        return self._is_silent or (self._was_silent and is_ready)

    def _pause(self) -> float:
        settled = time.monotonic() - self._usb_changed > SETTLING_SECONDS
        lost = bool(self._local)  # a scanner was in use until now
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
        self._was_silent = any(
            device["model"] == backends.special(device["name"]).silent_model for device in devices
        )
        return [
            found
            for found in _with_ids(devices, known)
            if usb.address(found.name) not in self._blocked
        ]

    def _watch_usb(self) -> None:
        before = usb.devices()
        while not self._is_closing:
            time.sleep(USB_SECONDS)
            now = usb.devices()
            if now == before:
                continue
            removed, added = before.keys() - now.keys(), now.keys() - before.keys()
            self._blocked.difference_update(removed)
            before = now
            self._usb_changed = time.monotonic()
            self._was_freed = False
            if not self.connected:
                self._must_search = True
                self._give_way()
                self._wake.set()
            elif (
                removed
                and not self.current.network
                and usb.address(self.current.name) in (None, *removed)
            ):
                self.restart()
            else:
                self._update_list(added, now)

    def _update_list(self, added: set[str], connected: dict[str, str]) -> None:
        """Follow which other scanners there are while one is in use."""
        addresses = {found.id: usb.address(found.name) for found in self._local}
        known = [found for found in self._local if addresses[found.id] in (None, *connected)]
        if added:
            time.sleep(RETRY_SECONDS)  # until the new device is ready
            self._get_drivers()
            self._is_home.wait()  # some drivers ask all scanners in a search
            with self._lock:
                known = self._search(known)
        if self.connected and known != self._local:
            self._local = known
            self._on_change()

    # --- Network scanners --------------------------------------------------------------

    def _watch_network(self) -> None:
        """See which of the added scanners answer. Nothing else in the network is asked."""
        with ThreadPoolExecutor(8, thread_name_prefix="network") as pool:
            while not self._is_closing:
                self._look.clear()
                list(pool.map(self._look_at, self._network))
                is_needed = self.app_is_open or self._lock.locked()
                self._look.wait(NETWORK_SECONDS if is_needed else None)

    def _look_at(self, found: Found) -> None:
        if self.connected and self.current == found and self._lock.locked():
            is_gone = network.is_gone(found.network)
            self._missed[found.id] = self._missed[found.id] + 1 if is_gone else 0
            if self._missed[found.id] >= MISSED_LOOKS:
                log.warning("%s does not answer any more", found.label)
                self._process.kill()
            return
        self._missed[found.id] = 0
        answers = network.answers(found.network)
        if answers == (found.id in self._awake) or found not in self._network:
            return
        in_use = self.connected and self.current == found
        if in_use and self._lock.locked():
            return  # a scan has just begun
        log.info("%s %s", found.label, "answers" if answers else "does not answer")
        if answers:
            self._awake.add(found.id)
        else:
            self._awake.discard(found.id)
            if in_use:
                self.restart()
        self._on_change()
        self._wake.set()

    def _give_way(self) -> None:
        """Do not wait any longer for a network scanner that is just being opened."""
        if self._opening and self._opening.network:
            self._gave_way = True
            self._process.kill()

    # --- The scanner in use ------------------------------------------------------------

    def _use(self, found: Found) -> bool:
        """Work with a scanner until it is gone. False if it cannot be used."""
        used = False
        options = ["--reopen"] if self._reopening else []
        process = self._start_process(found.name, *options, stdin=subprocess.PIPE)
        if not process:
            return False
        self._process, self._opening = process, found

        def give_up() -> None:
            log.warning("%s does not answer", found.label)
            self._is_silent = not found.network
            process.kill()

        limit = threading.Timer(ANSWER_SECONDS, give_up)
        limit.daemon = True
        limit.start()
        try:
            for line in process.stdout:
                event = json.loads(line)
                match event["event"]:
                    case "ready":
                        limit.cancel()
                        used = True
                        self._opening = None
                        self._was_freed = False
                        self._blocked.discard(usb.address(found.name))
                        self._waiting_for_return = self.is_stuck = False
                        if self._reopening:
                            self._watch_buttons()
                            self._reopening = False
                            self._events.put({"event": "reopened"})
                            continue
                        self.current = found
                        self.capabilities = Capabilities(**event["capabilities"])
                        self._on_scanner(found, self.capabilities)
                        self._watch_buttons()
                        self._set_connected(True)
                    case "button":
                        log.info("button %s pressed", event["name"])
                        # It may read a whole folder, nothing else would be heard meanwhile.
                        press = threading.Thread(target=self._on_button, args=(event["name"],))
                        press.daemon = True
                        press.start()
                    case "unavailable":
                        log.log(
                            logging.DEBUG if used else logging.INFO,
                            "%s unavailable: %s",
                            found.label,
                            event["message"],
                        )
                    case _:
                        self._events.put(event)
        except Exception:  # for example a full disk, the scanner is tried again later
            log.exception("cannot use %s", found.label)
            self.restart()
        process.wait()
        limit.cancel()
        self._opening = None
        if not self._reopening:
            self._disconnected()
        return used

    def _disconnected(self) -> None:
        self._is_home.set()
        self._set_connected(False)
        self._events.put({"event": "failed", "message": "scanner disconnected"})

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
            if command == "scan" and self._stopped_at:
                raise ScanStopped("stopped")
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
            self._look.set()

    def _watch_buttons(self) -> None:
        interval = BUTTON_SECONDS if self.app_is_open else UNUSED_BUTTON_SECONDS
        with contextlib.suppress(ScannerError):
            self._send("watch_buttons", interval=interval)

    def scans_ended(self) -> None:
        """No more scan follows and the carriage is home. Until then, nothing asks the scanner."""
        self._is_home.set()
        if self.connected:
            with contextlib.suppress(ScannerError):
                self._send("listen")

    def stop(self) -> None:
        """Stop the running scan as soon as the driver allows it."""
        self._stopped_at = time.monotonic()
        if self.connected:
            with contextlib.suppress(ScannerError):
                self._send("stop")

    @contextlib.contextmanager
    def _not_stuck_later(self) -> Iterator[None]:
        """The scanner has answered after all, or it is gone and will be looked at again."""
        try:
            yield
        finally:
            if self.is_stuck and not self._waiting_for_return:
                self.is_stuck = False
                self._on_change()

    def _next_event(self, silence: float | None) -> dict:
        """Of the running scan. A driver that does not come back cannot follow a stop.

        Without a stop the user is told after ``silence`` seconds, and everything else goes on.
        """
        begun = time.monotonic()
        while True:
            try:
                event = self._events.get(timeout=0.5)
                if (
                    event.get("may_be_timeout")
                    and not event.get("table_timeout")
                    and not self._stopped_at
                ):
                    self._release_if_silent(time.monotonic() - begun)
                if self.is_stuck and event["event"] == "progress" and not self._stopped_at:
                    self.is_stuck = False
                    self._on_change()
                return event
            except queue.Empty:
                stopped = self._stopped_at
                is_silent = silence is not None and time.monotonic() - begun > silence
                if not stopped and is_silent and not self.is_stuck:
                    log.warning("%s sends nothing any more", self.current.label)
                    self.is_stuck = True
                    self._on_change()
                if not stopped or time.monotonic() - stopped < STOP_SECONDS or self.is_stuck:
                    continue
                log.warning("%s does not stop", self.current.label)
                if usb.address(self.current.name):
                    # It may hang for good if a query is cut off, so the user has to switch it off.
                    # Then its driver comes back, or the process is ended.
                    self.is_stuck = True
                    self._on_change()
                else:
                    self._stopped_at = time.monotonic()
                    self._process.kill()

    def _release_if_silent(self, seconds: float) -> None:
        """Only after a failed scan. A slow scanner can still send the next line."""
        address = usb.address(self.current.name)
        if not address or self.current.network:
            return
        timeout = backend_of(self.current.name) == "epkowa" and seconds >= USB_TIMEOUT
        if not self.is_stuck and not timeout:
            return
        self._blocked.add(address)
        self._waiting_for_return = self.is_stuck = True
        self._on_change()
        self.restart()

    def scan(
        self,
        area: Area,
        dpi: tuple[int, int],
        color: str,
        depth: int,
        *,
        on_progress: Callable[[np.ndarray, int], None],
        silence: float | None = None,
    ) -> np.ndarray:
        """Scan ``area`` and return the samples as (height, width, channels).

        ``on_progress`` gets the lines that have arrived and the number of all lines. After
        ``silence`` seconds without a new line the scanner counts as stuck until one comes.
        """
        self._is_home.clear()
        self._stopped_at = None
        with self._lock, self._not_stuck_later():
            if not self.connected:
                raise ScannerError("scanner not connected")
            while not self._events.empty():
                self._events.get_nowait()
            # /tmp is often a RAM disk. The raw scan can be several gigabytes.
            with tempfile.TemporaryDirectory(prefix="photo-scanner-", dir="/var/tmp") as folder:
                path = Path(folder) / "scan.raw"
                request = {
                    "path": str(path),
                    "area": [area.left, area.top, area.width, area.height],
                    "dpi": dpi,
                    "color": color,
                    "depth": depth,
                }
                self.retry_started = None
                self._send("scan", **request)
                while True:
                    event = self._next_event(None if self._reopening else silence)
                    match event["event"]:
                        case "reopened":
                            if self._stopped_at:
                                raise ScanStopped("stopped")
                            log.info("retrying the pass after a V330 table timeout")
                            self.retry_started = time.monotonic()
                            self._send("scan", **request)
                        case "prepared":
                            log.info(
                                "scan of %.1f x %.1f mm at %.1f, %.1f mm with %d x %d dpi, %s, "
                                "%d bit: %d pixels per line, %d lines",
                                *(area.width, area.height, area.left, area.top, *dpi),
                                *(color, depth, event["width"], event["lines"]),
                            )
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
                            if event.get("table_timeout") and (
                                address := usb.address(self.current.name)
                            ):
                                # Close even after a stop or a second timeout. Only the first
                                # failure waits for the same scanner to open again for a retry.
                                retry = self.retry_started is None and not self._stopped_at
                                self._reopening = retry
                                self._blocked.add(address)
                                self.restart()
                                if retry:
                                    continue
                            error = ScanStopped if self._stopped_at else ScannerError
                            raise error(event["message"])
                        case "finished":
                            if path.stat().st_size != event["lines"] * size:
                                raise ScannerError("lines are missing in the file")
                            # Stays on the disk and is gone with the last use of it.
                            samples = np.memmap(path, kind, "r").reshape(-1, *line)
                            on_progress(samples, len(samples))
                            return samples
