"""Settings of the app, kept in one YAML file."""

import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import AfterValidator, BaseModel, Field, field_validator

from photo_scanner.scanner import RESOLUTIONS

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
PHOTOS_DIR = Path(os.environ.get("PHOTOS_DIR", "/photos"))

# "auto" adds the scan to its photo if that was on the glass just before
ButtonAction = Literal["auto", "photo", "scan", "note", "replace", "none"]
FileFormat = Literal["tiff", "tiff-zlib", "png"]
FORBIDDEN = set('/\\:*?"<>|')


def _in_order(streaks: tuple[int, int]) -> tuple[int, int]:
    if not 0 <= streaks[0] < streaks[1] <= 216:
        raise ValueError("not an area on the glass")
    return streaks


# Where the glass has streaks, from and to in mm from the left edge
Streaks = Annotated[tuple[int, int], AfterValidator(_in_order)]


class ScanSettings(BaseModel):
    """What can be set separately for photos and notes."""

    dpi_x: int
    dpi_y: int
    color: Literal["color", "gray"] = "color"
    depth: Literal[8, 16]
    cut_border: bool
    turn: bool = True
    remove_streaks: bool = True
    even_light: bool = True

    @field_validator("dpi_x", "dpi_y")
    @classmethod
    def _known_resolution(cls, value: int) -> int:
        if value not in RESOLUTIONS:
            raise ValueError("unsupported resolution")
        return value


class Settings(BaseModel):
    folder: str = "Foto-Scans"
    prefix: str = Field("foto", min_length=1)
    digits: int = Field(4, ge=3, le=5)
    file_format: FileFormat = "tiff-zlib"
    margin: Literal[3, 5, 10] = 3
    scan_button: Literal["auto", "photo"] = "auto"  # in the overview
    buttons: dict[int, ButtonAction] = {1: "auto", 2: "scan", 3: "note"}
    photo: ScanSettings = ScanSettings(dpi_x=2400, dpi_y=1200, depth=16, cut_border=True)
    note: ScanSettings = ScanSettings(dpi_x=300, dpi_y=300, depth=8, cut_border=False)
    streaks: Streaks | None = None

    @field_validator("prefix")
    @classmethod
    def _valid_prefix(cls, value: str) -> str:
        if FORBIDDEN & set(value) or value.startswith("."):
            raise ValueError("invalid characters")
        return value

    @field_validator("folder")
    @classmethod
    def _inside_photos_dir(cls, value: str) -> str:
        value = value.strip().strip("/")
        if not (PHOTOS_DIR / value).resolve().is_relative_to(PHOTOS_DIR.resolve()):
            raise ValueError("folder is outside the photos folder")
        return value

    @property
    def path(self) -> Path:
        return PHOTOS_DIR / self.folder

    @property
    def suffix(self) -> str:
        return ".png" if self.file_format == "png" else ".tif"


def own(path: Path) -> None:
    """Hand a file to the user who runs the container, the app itself runs as root."""
    uid, gid = os.environ.get("PUID"), os.environ.get("PGID")
    if uid and os.geteuid() == 0:
        os.chown(path, int(uid), int(gid or uid))


def write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.part")
    temporary.write_text(text, encoding="utf-8")
    own(temporary)
    temporary.replace(path)


def load() -> Settings:
    path = CONFIG_DIR / "settings.yaml"
    if not path.exists():
        return Settings()
    return Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def save(settings: Settings) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    write_text(CONFIG_DIR / "settings.yaml", yaml.safe_dump(settings.model_dump(), sort_keys=False))
