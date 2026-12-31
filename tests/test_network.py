"""Network scanners that are simulated on this computer. Nothing is sent into the network."""

import shutil
import ssl
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from photo_scanner import network, settings, wsd
from photo_scanner.network import NetworkScanner, NoFlatbed, identify
from photo_scanner.service import RequestError, Service
from tests.conftest import only_if

CAPABILITIES = """<?xml version="1.0"?>
<scan:ScannerCapabilities xmlns:pwg="http://www.pwg.org/schemas/2010/12/sm"
 xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03">
<pwg:MakeAndModel>Acme Net 1</pwg:MakeAndModel>
<scan:UUID>E3248000-80CE-11DB-8000-3C2AF4AAFF2B</scan:UUID>{source}</scan:ScannerCapabilities>"""


class Device(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/moved/ScannerCapabilities":
            self.send_response(302)
            self.send_header("Location", "/eSCL/ScannerCapabilities")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        page = "<html><body>Hello<br></body></html>"
        is_escl = self.path == "/eSCL/ScannerCapabilities"
        self.wfile.write((self.server.capabilities if is_escl else page).encode())


@pytest.fixture
def device(monkeypatch) -> Iterator[ThreadingHTTPServer]:
    monkeypatch.setattr(wsd, "SECONDS", 0.2)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Device)
    server.capabilities = CAPABILITIES.format(source="<scan:Platen/>")
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("address", ["{}", "{}/", "{}/eSCL", "{}/moved", "{}/status.html", "short"])
def test_finds_the_path(device, address):
    short = f" 127.0.0.1:{device.server_port} "
    found = identify(short if address == "short" else address.format(device.url))
    assert found.url == f"{device.url}/eSCL"
    assert found.id == "airscan-acme-net-1-3c2af4aaff2b"
    assert found.sane_name == f"airscan:escl:{found.id}:{found.url}"


def test_tries_the_usual_ports(device, monkeypatch):
    monkeypatch.setattr(network, "_ESCL", [("https", 9), ("http", device.server_port)])
    assert identify("http://127.0.0.1").url == f"{device.url}/eSCL"
    assert identify("localhost").host == "localhost"


@only_if(shutil.which("openssl"), "openssl is not installed")
def test_self_signed_certificate(device, tmp_path):
    key, certificate = tmp_path / "key.pem", tmp_path / "certificate.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:1024", "-nodes", "-days", "1"]
        + ["-subj", "/CN=printer", "-keyout", key, "-out", certificate],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.set_ciphers("DEFAULT:@SECLEVEL=0")
    context.load_cert_chain(certificate, key)
    device.socket = context.wrap_socket(device.socket, server_side=True)
    address = f"127.0.0.1:{device.server_port}"
    assert identify(address).url == f"https://{address}/eSCL"


def test_no_scanner_and_no_flatbed(device, monkeypatch):
    monkeypatch.setattr(network, "_ESCL", [])
    assert identify("127.0.0.1:9") is None
    known = NetworkScanner(label="Acme", protocol="escl", url=f"{device.url}/eSCL")
    assert network.answers(known)
    known.url = "http://127.0.0.1:9/eSCL"
    assert not network.answers(known)
    for text in ("", "  ", "ftp://127.0.0.1", "two words", "http://", "127.0.0.1:port"):
        with pytest.raises(ValueError):
            identify(text)
    device.capabilities = CAPABILITIES.format(source="<scan:Adf/>")
    with pytest.raises(NoFlatbed, match="Acme Net 1"):
        identify(device.url)


def test_added_scanners_are_kept(device, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")

    def app() -> Service:
        return Service(lambda event: None)

    first = app()
    first.add_scanner(device.url)
    with pytest.raises(RequestError, match="no_scanner_there"):
        first.add_scanner("127.0.0.1:9")
    known = [NetworkScanner(label="Acme Net 1", protocol="escl", url=f"{device.url}/eSCL")]
    again = app()
    assert [found.network.url for found in again.scanner.found] == [known[0].url]
    assert again.scanner_state()["scanners"][0]["network"]["host"] == "127.0.0.1"
    # The same scanner with another address is not a second one.
    first.network.scanners[0].url = "http://old/eSCL"
    first.add_scanner(device.url)
    assert [scanner.url for scanner in first.network.scanners] == [known[0].url]
    again.remove_scanner(again.scanner.found[0].id)
    assert not app().scanner.found
