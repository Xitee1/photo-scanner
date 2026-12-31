"""Finds scanners with WS-Discovery. sane-airscan can do this only together with avahi."""

import logging
import select
import socket
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

import ifaddr
from lxml import etree

from photo_scanner.fetch import fetch

log = logging.getLogger(__name__)

GROUP, PORT = "239.255.255.250", 3702
SECONDS = 2.5  # to wait for answers
_REPEATED = 3  # times, because the network may lose a question
_ENVELOPE = """<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
 xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:p="http://schemas.xmlsoap.org/ws/2006/02/devprof"
 xmlns:c="http://schemas.microsoft.com/windows/2006/08/wdp/scan">
<s:Header><a:Action>{action}</a:Action><a:MessageID>urn:uuid:{id}</a:MessageID><a:To>{to}</a:To>
<a:ReplyTo><a:Address>http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</a:Address>
</a:ReplyTo></s:Header><s:Body>{body}</s:Body></s:Envelope>"""
_ELEMENTS = "http://schemas.microsoft.com/windows/2006/08/wdp/scan/GetScannerElements"
_CONFIGURATION = (
    "<c:GetScannerElementsRequest><c:RequestedElements><c:Name>c:ScannerConfiguration</c:Name>"
    "</c:RequestedElements></c:GetScannerElementsRequest>"
)


def _message(action: str, to: str, body: str = "") -> str:
    return _ENVELOPE.format(action=action, id=uuid.uuid4(), to=escape(to), body=body)


def _question() -> str:
    return _message(
        "http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe",
        "urn:schemas-xmlsoap-org:ws:2005:04:discovery",
        "<d:Probe><d:Types>p:Device</d:Types></d:Probe>",
    )


def _sockets(host: str | None) -> list[socket.socket]:
    """One for the host, or one for every network that this computer is in."""
    if host:
        return [socket.socket(socket.AF_INET, socket.SOCK_DGRAM)]
    sockets = []
    for adapter in ifaddr.get_adapters():
        for address in adapter.ips:
            if not address.is_IPv4 or address.ip.startswith("127."):
                continue
            port = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            port.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(address.ip))
            sockets.append(port)
    return sockets


def _devices(host: str | None) -> Iterator[tuple[str, str]]:
    """The id and the address of every device that answers."""
    seen = set()
    question = _question().encode()
    sockets = _sockets(host)
    try:
        begin = time.monotonic()
        asked = 0
        while (passed := time.monotonic() - begin) < SECONDS:
            if asked < _REPEATED and passed >= asked * 0.2:
                asked += 1
                for port in sockets:
                    try:
                        port.sendto(question, (host or GROUP, PORT))
                    except OSError as error:
                        log.debug("cannot ask with WSD: %s", error)
            for port in select.select(sockets, [], [], 0.1)[0]:
                try:
                    answer, (sender, _) = port.recvfrom(65535)
                    tree = etree.fromstring(answer)
                except (OSError, etree.XMLSyntaxError):
                    continue
                for match in tree.iterfind(".//{*}ProbeMatch"):
                    name = match.findtext("{*}EndpointReference/{*}Address", "").strip()
                    for url in match.findtext("{*}XAddrs", "").split():
                        if url.startswith("http") and "[" not in url and name not in seen:
                            seen.add(name)
                            yield name, _at(url, sender)
            if host and seen:
                return
    finally:
        for port in sockets:
            port.close()


def _at(url: str, host: str) -> str:
    """The same place at the address that has answered, as devices often tell only a name."""
    parts = urlsplit(url)
    end = f":{parts.port}" if parts.port else ""
    return parts._replace(netloc=f"{host}{end}").geturl()


def _scanner(name: str, url: str) -> dict | None:
    """What a device tells about its scanner, None if it has none."""
    try:
        action = "http://schemas.xmlsoap.org/ws/2004/09/transfer/Get"
        _, device = fetch(url, _message(action, name))
        service = next(
            hosted.findtext("{*}EndpointReference/{*}Address", "").strip()
            for hosted in device.iterfind(".//{*}Hosted")
            if "ScannerServiceType" in hosted.findtext("{*}Types", "")
        )
        service = _at(service, urlsplit(url).hostname)
        wanted = (
            "<c:RequestedElements><c:Name>c:ScannerConfiguration</c:Name></c:RequestedElements>"
        )
        body = f"<c:GetScannerElementsRequest>{wanted}</c:GetScannerElementsRequest>"
        _, scanner = fetch(service, _message(_ELEMENTS, service, body))
    except StopIteration:
        return None
    except OSError as error:
        log.debug("no scanner with WSD: %s", error)
        return None
    maker, model = (
        (device.findtext(f".//{{*}}{tag}") or "").strip() for tag in ("Manufacturer", "ModelName")
    )
    label = model if model.lower().startswith(maker.lower()) else f"{maker} {model}".strip()
    return {
        "label": label or urlsplit(url).hostname,
        "url": service,
        "uuid": name.lower().removeprefix("urn:").removeprefix("uuid:"),
        "has_flatbed": scanner.find(".//{*}Platen") is not None,
    }


def scanners(host: str | None = None) -> list[dict]:
    """Label, url, uuid and has_flatbed of the scanners at a host, or in the whole network."""
    try:
        devices = list(_devices(host))
    except OSError as error:  # the name of the host is not known
        log.debug("cannot search with WSD: %s", error)
        return []
    with ThreadPoolExecutor(8) as pool:
        return [found for found in pool.map(lambda device: _scanner(*device), devices) if found]
