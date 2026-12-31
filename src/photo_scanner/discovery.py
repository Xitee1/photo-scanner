"""Searches the network for scanners, as long as somebody wants to add one."""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from zeroconf import IPVersion, ServiceBrowser, ServiceStateChange, Zeroconf

from photo_scanner.network import NetworkScanner, escl, wsd_scanners

log = logging.getLogger(__name__)

_SERVICES = {"_uscan._tcp.local.": "http", "_uscans._tcp.local.": "https"}
_ANSWER_MS = 3000
WSD_SECONDS = 10  # between two searches


class Search:
    """Runs until it is closed. ``on_change`` gets all scanners that are known so far."""

    def __init__(self, on_change: Callable[[list[NetworkScanner]], None]) -> None:
        self._on_change = on_change
        self._services: dict[str, NetworkScanner] = {}  # by their mDNS names
        self._wsd: list[NetworkScanner] = []
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pool = ThreadPoolExecutor(8, thread_name_prefix="search")
        self._zeroconf: Zeroconf | None = None
        try:
            self._zeroconf = Zeroconf(ip_version=IPVersion.V4Only)
            ServiceBrowser(self._zeroconf, list(_SERVICES), handlers=[self._service_changed])
        except OSError as error:
            log.warning("cannot use mDNS: %s", error)
        self._pool.submit(self._search_wsd)

    def close(self) -> None:
        self._closed.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._zeroconf:
            self._zeroconf.close()

    def _service_changed(
        self, zeroconf: Zeroconf, service_type: str, name: str, state_change: ServiceStateChange
    ) -> None:
        if self._closed.is_set():
            return
        if state_change is ServiceStateChange.Removed:
            with self._lock:
                self._services.pop(name, None)
            self._tell()
        else:
            self._pool.submit(self._look_at, service_type, name)

    def _look_at(self, service_type: str, name: str) -> None:
        info = self._zeroconf.get_service_info(service_type, name, _ANSWER_MS)
        addresses = info.parsed_addresses(IPVersion.V4Only) if info else []
        if not addresses:
            return
        told = {key.lower(): value or "" for key, value in info.decoded_properties.items()}
        scheme = _SERVICES[service_type]
        port = "" if info.port == {"http": 80, "https": 443}[scheme] else f":{info.port}"
        url = f"{scheme}://{addresses[0]}{port}/{told.get('rs', 'eSCL').strip('/')}"
        found = escl(url) or NetworkScanner(  # it may be busy
            label=told.get("ty") or name.removesuffix(f".{service_type}"),
            protocol="escl",
            url=url,
            uuid=told.get("uuid", "").lower(),
            has_flatbed="platen" in told.get("is", "platen"),
        )
        with self._lock:
            self._services[name] = found.model_copy(update={"location": told.get("note", "")})
        self._tell()

    def _search_wsd(self) -> None:
        while not self._closed.is_set():
            found = wsd_scanners()
            with self._lock:
                is_new, self._wsd = found != self._wsd, found
            if is_new:
                self._tell()
            self._closed.wait(WSD_SECONDS)

    def _tell(self) -> None:
        """A scanner is shown once, even if it can be reached in several ways."""
        with self._lock:
            known = sorted(self._services.values(), key=lambda scanner: scanner.url)  # http first
            hosts = {scanner.host for scanner in known}
            known += [scanner for scanner in self._wsd if scanner.host not in hosts]
        scanners: dict[str, NetworkScanner] = {}
        for scanner in known:
            scanners.setdefault(scanner.uuid or scanner.host, scanner)
        if not self._closed.is_set():
            self._on_change(sorted(scanners.values(), key=lambda s: (s.label.lower(), s.url)))
