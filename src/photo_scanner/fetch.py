"""Requests to devices in the local network, which all answer with XML."""

import ssl
from http.client import HTTPException
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

from lxml import etree

SECONDS = 5
_LARGEST = 1 << 20  # bytes of an answer


class NoXml(OSError):
    """Something has answered, but not with XML."""


def _tls() -> ssl.SSLContext:
    """Devices have certificates that they signed themselves, and often old software."""
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED
    context.set_ciphers("DEFAULT:@SECLEVEL=0")
    return context


_opener = build_opener(ProxyHandler({}), HTTPSHandler(context=_tls()))


def fetch(url: str, message: str | None = None) -> tuple[str, etree._Element]:
    """The address that has answered in the end, and its answer. Raises OSError if there is none.

    ``message`` is sent to the device if it is given.
    """
    kind = {"Content-Type": "application/soap+xml; charset=utf-8"} if message else {}
    try:
        request = Request(url, message and message.encode(), kind)
        with _opener.open(request, timeout=SECONDS) as answer:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            return answer.url, etree.fromstring(answer.read(_LARGEST), parser)
    except etree.XMLSyntaxError as error:
        raise NoXml(f"{url}: {error}") from error
    except (HTTPException, ValueError) as error:
        raise OSError(f"{url}: {error}") from error
