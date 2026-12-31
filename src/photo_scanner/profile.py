"""What the app keeps about one scanner, in a folder of its own."""

import io
from pathlib import Path

import numpy as np

from photo_scanner import settings
from photo_scanner.backends import special
from photo_scanner.capabilities import Capabilities
from photo_scanner.processing import LightField
from photo_scanner.scanner import Area, Found
from photo_scanner.settings import ScannerSettings, own
from photo_scanner.times import Times


def _folder(scanner: str) -> Path:
    return settings.CONFIG_DIR / "scanners" / scanner


def load_light(scanner: str) -> tuple[LightField, str] | None:
    """The light on the glass and when it was measured."""
    path = _folder(scanner) / "light.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return LightField(data["values"], float(data["step"])), str(data["measured"])


class Profile:
    def __init__(self, found: Found, capabilities: Capabilities) -> None:
        self.id = found.id
        self.capabilities = capabilities
        self.glass = Area(0, 0, capabilities.width, capabilities.height)
        backend = special(found.name)
        self.max_group_pixels = backend.max_group_pixels
        self.return_seconds = backend.return_seconds
        self.times = Times(_folder(self.id) / "times.yaml", backend.times)
        self.light = load_light(self.id)
        saved = settings.load(self._settings_file, ScannerSettings)
        self.settings = saved.within(capabilities)

    @property
    def _settings_file(self) -> Path:
        return _folder(self.id) / "settings.yaml"

    def save_settings(self, new: ScannerSettings) -> None:
        self.settings = new.within(self.capabilities)
        settings.save(self._settings_file, self.settings)

    def save_light(self, light: LightField, measured: str) -> None:
        buffer = io.BytesIO()
        np.savez(buffer, values=light.values, step=light.step, measured=measured)
        path = _folder(self.id) / "light.npz"
        settings.make_folder(path.parent)
        path.write_bytes(buffer.getvalue())
        own(path)
        self.light = light, measured
