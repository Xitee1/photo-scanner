"""What the app makes of the options of different backends."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from photo_scanner import flatbed
from photo_scanner.flatbed import Flatbed
from photo_scanner.sane import GRAY, RGB, Option, SaneError, backend_of

MM = {
    "tl-x": (0.0, 216.0, 0.0),
    "tl-y": (0.0, 297.0, 0.0),
    "br-x": (0.0, 216.0, 0.0),
    "br-y": (0.0, 297.0, 0.0),
}


def choice(*values: str | float) -> Option:
    return Option(isinstance(values[0], str), False, True, True, values=values)


def limits(low: float, high: float, step: float = 0, in_pixels: bool = False) -> Option:
    return Option(False, in_pixels, True, True, range=(low, high, step))


SENSOR = Option(False, False, True, False)
MATRIX = (1.2663, -0.2157, -0.0506, -0.1412, 1.2428, -0.1016, -0.0028, -0.3303, 1.3331)
CCT = {f"cct-{number}": value for number, value in enumerate(MATRIX, 1)}


class FakeDevice:
    """Options as a backend would have them, ``samples`` tells what the settings lead to."""

    def __init__(self, options: dict[str, Option], samples=None, **values: object) -> None:
        self.options = {name: limits(*area) for name, area in MM.items()} | options
        self.values = {name: option.values[0] for name, option in options.items() if option.values}
        self.values |= values
        self._samples = samples or self._usual
        self.history: list[tuple[str, object]] = []

    @staticmethod
    def _usual(values: dict) -> tuple[int, int]:
        mode = values.get("mode", "Color")
        return (RGB if "olor" in mode else GRAY), values.get("depth", 8)

    @property
    def names(self) -> list[str]:
        return list(self.options)

    def option(self, name: str) -> Option | None:
        return self.options.get(name)

    def set(self, name: str, value: object) -> None:
        option = self.options[name]
        assert not option.values or value in option.values
        self.values[name] = value
        self.history.append((name, value))

    def get(self, name: str) -> object:
        return self.values.get(name, 0)

    def parameters(self) -> SimpleNamespace:
        sample_format, depth = self._samples(self.values)
        return SimpleNamespace(format=sample_format, depth=depth, pixels_per_line=2550, lines=3510)


@pytest.fixture
def open_flatbed(monkeypatch):
    def open_(device: FakeDevice, name: str = "other:libusb:001:002") -> Flatbed:
        monkeypatch.setattr(flatbed, "Device", lambda _: device)
        return Flatbed(name)

    return open_


def test_epkowa_offers_what_it_always_did(open_flatbed):
    lists = (
        [100, 200, 300, 450, 600, 1200, 2400, 4800],
        [100, 300, 400, 600, 1200, 2400, 4800, 9600],
    )
    device = FakeDevice(
        {
            "mode": choice("Binary", "Gray", "Color"),
            "depth": choice(8, 16),
            "gamma-correction": choice("User defined (Gamma=1.0)", "User defined (Gamma=1.8)"),
            "resolution": choice(100, 200, 300, 600, 1200, 2400, 4800),
            "x-resolution": choice(*lists[0]),
            "y-resolution": choice(*lists[1]),
            "source": choice("Flatbed", "Transparency Unit"),
            "monitor-button": SENSOR,
            "wait-for-button": Option(False, False, True, True),
            **dict.fromkeys(CCT, limits(-2, 2)),
        },
        **CCT,
    )
    scanner = open_flatbed(device, "epkowa:interpreter:001:007")
    known = scanner.capabilities
    assert known.dpi_x == known.dpi_y == [300, 1200, 2400, 4800]
    assert (known.preview_dpi, known.colors, known.depths) == (100, ["color", "gray"], [8, 16])
    assert (known.width, known.height, known.linear) == (216, 297, True)
    assert known.buttons == ["1", "2", "3"]
    assert known.matrix == list(CCT.values())
    for value, pressed in ((0, set()), (1, set()), (2, {"1"}), (4, {"3"})):
        device.values["monitor-button"] = value
        assert scanner.pressed() == pressed

    device.history.clear()
    scanner.prepare((10, 20, 100, 70), (2400, 1200), "color", 16)
    assert device.history == [
        ("mode", "Color"),
        ("depth", 16),
        ("gamma-correction", "User defined (Gamma=1.0)"),
        *((name, int(name in ("cct-1", "cct-5", "cct-9"))) for name in CCT),
        ("resolution", 2400),
        ("x-resolution", 2400),
        ("y-resolution", 1200),
        ("tl-x", 0),
        ("tl-y", 0),
        ("br-x", 110),
        ("br-y", 90),
        ("tl-x", 10),
        ("tl-y", 20),
    ]


def test_bit_depth_in_the_mode(open_flatbed):
    modes = {"Color48": (RGB, 16), "Color24": (RGB, 8), "Gray16": (GRAY, 16), "Gray8": (GRAY, 8)}
    device = FakeDevice(
        {"mode": choice(*modes, "Lineart"), "resolution": choice(75, 150, 300)},
        lambda values: modes[values["mode"]],
    )
    scanner = open_flatbed(device)
    assert (scanner.capabilities.colors, scanner.capabilities.depths) == (
        ["color", "gray"],
        [8, 16],
    )
    scanner.prepare((0, 0, 50, 50), (300, 300), "gray", 16)
    assert device.values["mode"] == "Gray16"


def test_only_grey_with_8_bit(open_flatbed):
    modes = choice("Lineart", "Halftone", "True Gray", "Gray[Error Diffusion]")
    known = open_flatbed(FakeDevice({"mode": modes, "resolution": choice(75, 300)})).capabilities
    assert (known.colors, known.depths, known.dpi_y, known.buttons) == (["gray"], [8], [], [])
    assert (known.preview_dpi, known.linear, known.matrix) == (75, False, None)


@pytest.mark.parametrize(
    ("sources", "chosen"),
    [
        (("Automatic Document Feeder", "Flatbed"), "Flatbed"),
        (("ADF Duplex", "FlatBed"), "FlatBed"),
        (("Transparency", "Negative", "Normal"), "Normal"),
        (("adf", "fb"), "fb"),
    ],
)
def test_chooses_the_flatbed(open_flatbed, sources, chosen):
    device = FakeDevice({"source": choice(*sources), "resolution": choice(300)})
    open_flatbed(device)
    assert device.values["source"] == chosen


def test_feeder_alone_is_refused(open_flatbed):
    with pytest.raises(SaneError):
        open_flatbed(FakeDevice({"source": choice("ADF Front", "ADF Duplex")}))


def test_resolution_along_the_glass_is_set_free(open_flatbed):
    device = FakeDevice(
        {
            "resolution-bind": Option(False, False, True, True),
            "resolution": limits(50, 1200, 1),
            "y-resolution": limits(50, 600, 1),
        }
    )
    known = open_flatbed(device).capabilities
    assert device.values["resolution-bind"] is False
    assert known.dpi_x == [75, 100, 150, 200, 300, 400, 600, 800, 1200]
    assert known.dpi_y == [75, 100, 150, 200, 300, 400, 600]


def test_glass_in_pixels(open_flatbed):
    corners = {name: limits(0, 5100 if name.endswith("x") else 7020, in_pixels=True) for name in MM}
    device = FakeDevice({"resolution": choice(300, 600), **corners})
    scanner = open_flatbed(device)
    assert scanner.capabilities.width == pytest.approx(2550 / 300 * 25.4)
    scanner.prepare((0, 0, scanner.capabilities.width / 2, 100), (600, 600), "color", 8)
    assert device.values["br-x"] == pytest.approx(2550)


def test_finds_the_buttons(open_flatbed):
    names = ["scan", "email", "button 0", "button-2", "pdf1"]
    others = ["page-loaded", "cover-open", "power", "button-update", "need-calibration"]
    device = FakeDevice(
        {
            "resolution": choice(300),
            **dict.fromkeys([*names, *others], SENSOR),
            "email2": SENSOR,
        }
    )
    scanner = open_flatbed(device)
    assert scanner.capabilities.buttons == names
    device.values |= {"button-2": 1, "power": 1}
    assert scanner.pressed() == {"button-2"}


@pytest.mark.parametrize(
    ("name", "backend"),
    [
        ("genesys:libusb:001:004", "genesys"),
        ("net:192.168.1.2:epson2:libusb:001:004", "epson2"),
        ("net:[::1]:plustek:libusb:001:004", "plustek"),
        ("airscan:e0:Printer", "airscan"),
    ],
)
def test_backend_of_a_device(name, backend):
    assert backend_of(name) == backend


def test_a_full_disk_is_noticed(tmp_path):
    """Of the last lines only a part fits, and the system does not call this an error."""
    code = f"""
import resource, numpy as np
from photo_scanner.sane import write_all
resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000))
with open({str(tmp_path / "scan.raw")!r}, "wb", buffering=0) as file:
    write_all(file, np.zeros((3, 100, 3), np.uint8))
    try:
        write_all(file, np.zeros((3, 100, 3), np.uint8))
    except OSError as error:
        print(file.tell(), error.strerror)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout == "1000 File too large\n", result.stderr
