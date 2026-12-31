"""Scanners in the network that speak eSCL (AirScan) or WSD."""

import logging
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import urlsplit

from lxml import etree
from pydantic import BaseModel, Field
from zeroconf import AddressResolverIPv4, IPVersion, Zeroconf

from photo_scanner import wsd
from photo_scanner.fetch import SECONDS, NoXml, fetch

log = logging.getLogger(__name__)

# Where scanners offer eSCL
_ESCL = [("http", 80), ("https", 443), ("http", 8080), ("http", 9095), ("https", 9096)]
_ESCL_PATH = "eSCL"
_CAPABILITIES = "ScannerCapabilities"
_PORTS = {"http": 80, "https": 443}


class NoFlatbed(Exception):
    """The scanner can only take in sheets. The argument is its label."""


class NetworkScanner(BaseModel):
    label: str
    protocol: Literal["escl", "wsd"]
    url: str
    uuid: str = ""
    location: str = ""  # if somebody has entered it in the scanner
    has_flatbed: bool = Field(True, exclude=True)

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname

    @property
    def id(self) -> str:
        """Stays the same with a new address if the scanner has an id of its own."""
        own = self.uuid.replace("-", "")[-12:]  # this is the end that differs
        return slug(f"airscan {self.label} {own or self.host}")

    @property
    def sane_name(self) -> str:
        """Opens the scanner without a search."""
        return f"airscan:{self.protocol}:{self.id}:{self.url}"


class Network(BaseModel):
    """What is kept in the config folder."""

    scanners: list[NetworkScanner] = []


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def text_of(tree: etree._Element, name: str) -> str:
    return (tree.findtext(f".//{{*}}{name}") or "").strip()


def escl(url: str) -> NetworkScanner | None:
    """Ask for a scanner at exactly this address."""
    try:
        answered, tree = fetch(f"{url}/{_CAPABILITIES}")
    except OSError as error:
        log.debug("no eSCL: %s", error)
        return None
    if etree.QName(tree).localname != _CAPABILITIES:
        return None
    url = answered.removesuffix(f"/{_CAPABILITIES}")
    return NetworkScanner(
        label=text_of(tree, "MakeAndModel") or urlsplit(url).hostname,
        protocol="escl",
        url=url,
        uuid=text_of(tree, "UUID").lower(),
        has_flatbed=tree.find(".//{*}Platen") is not None,
    )


def wsd_scanners(host: str | None = None) -> list[NetworkScanner]:
    """Scanners at a host, or in the whole network without one."""
    return [NetworkScanner(protocol="wsd", **found) for found in wsd.scanners(host)]


def _escl_urls(address: str, host: str) -> list[str]:
    """Where the scanner may answer, what was typed comes first."""
    parts = urlsplit(address)
    places = [(parts.scheme or "http", parts.port)]
    if parts.port and not parts.scheme:
        places.append(("https", parts.port))
    if not parts.port:
        places += _ESCL
    typed = parts.path.strip("/").removesuffix(_CAPABILITIES).strip("/")
    name = f"[{host}]" if ":" in host else host
    urls = []
    for scheme, port in places:
        end = "" if port in (None, _PORTS.get(scheme)) else f":{port}"
        urls += [f"{scheme}://{name}{end}/{path}" for path in (typed, _ESCL_PATH) if path]
    return list(dict.fromkeys(urls))


def _resolve(name: str) -> str | None:
    """The IP address of a name that ends with .local."""
    try:
        with Zeroconf(ip_version=IPVersion.V4Only) as zeroconf:
            resolver = AddressResolverIPv4(f"{name}.")
            resolver.request(zeroconf, 3000)
            return next(iter(resolver.parsed_addresses()), None)
    except OSError as error:
        log.warning("cannot use mDNS: %s", error)
        return None


def identify(address: str) -> NetworkScanner | None:
    """The scanner at an IP address, host name or URL, None if there is none.

    Raises NoFlatbed, or ValueError if it is not an address.
    """
    address = address.strip()
    if "://" not in address:
        address = f"//{address}"
    host = urlsplit(address).hostname
    if not host or re.search(r"[\s/\\]", host) or urlsplit(address).scheme not in ("", *_PORTS):
        raise ValueError("not an address")
    if host.endswith(".local"):  # nothing else in a container knows these names
        host = _resolve(host)
        if not host:
            return None
    without_flatbed = None
    pool = ThreadPoolExecutor(12)
    try:
        asked = [pool.submit(escl, url) for url in _escl_urls(address, host)]
        others = pool.submit(wsd_scanners, host)
        for answer in asked:
            if (scanner := answer.result()) and scanner.has_flatbed:
                return scanner
            without_flatbed = without_flatbed or scanner
        for scanner in others.result():
            if scanner.has_flatbed:
                return scanner
            without_flatbed = without_flatbed or scanner
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if without_flatbed:
        raise NoFlatbed(without_flatbed.label)
    return None


def answers(scanner: NetworkScanner) -> bool:
    """Whether a scanner is switched on and awake. It may also say that it is busy."""
    try:
        fetch(f"{scanner.url}/ScannerStatus" if scanner.protocol == "escl" else scanner.url)
    except HTTPError:
        return True
    except OSError as error:
        return isinstance(error, NoXml)
    return True


def is_gone(scanner: NetworkScanner) -> bool:
    """For a scanner that is busy with a scan, it may have no time for an answer."""
    parts = urlsplit(scanner.url)
    try:
        address = parts.hostname, parts.port or _PORTS[parts.scheme]
        socket.create_connection(address, SECONDS).close()
    except ConnectionRefusedError:
        return False
    except OSError:
        return True
    return False
