"""Settings of the app and of every scanner, kept in YAML files."""

import contextlib
import functools
import logging
import os
from pathlib import Path
from typing import Annotated, Literal, Self, TextIO

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)

from photo_scanner.capabilities import Capabilities, closest

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
PHOTOS_DIR = Path(os.environ.get("PHOTOS_DIR", "/photos"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/usr/share/photo-scanner"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "info")
log = logging.getLogger(__name__)

# "auto" adds the scan to its photo if that was on the glass just before
ButtonAction = Literal["auto", "photo", "scan", "note", "replace", "none"]
FileFormat = Literal["tiff", "tiff-zlib", "png"]
FORBIDDEN = set('/\\:*?"<>|')


def start_log(stream: TextIO | None = None) -> None:
    logging.basicConfig(
        level=LOG_LEVEL.upper(), format="%(asctime)s %(levelname)s %(message)s", stream=stream
    )


def _joined(areas: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """In order, those that touch or overlap become one."""
    joined: list[tuple[int, int]] = []
    for start, end in sorted(areas):
        if not 0 <= start < end:
            raise ValueError("not an area on the glass")
        if joined and start <= joined[-1][1]:
            start, end = joined[-1][0], max(end, joined.pop()[1])
        joined.append((start, end))
    return joined


# Where the glass has streaks, from and to in mm from the left edge
Streaks = Annotated[list[tuple[int, int]], AfterValidator(_joined)]


class Finish(BaseModel):
    """What happens to a scan, separate for photos and notes."""

    cut_border: bool
    turn: bool = True
    remove_streaks: bool = True
    even_light: bool = True


class Quality(BaseModel):
    """What the scanner has to do, separate for photos and notes."""

    dpi_x: int = Field(gt=0)
    dpi_y: int = Field(gt=0)
    color: Literal["color", "gray"] = "color"
    depth: Literal[8, 16]

    def within(self, scanner: Capabilities) -> Self:
        """The closest that the scanner can do."""
        dpi_x, dpi_y = closest(self.dpi_x, scanner.dpi_x), self.dpi_y
        if scanner.dpi_y:
            dpi_y = closest(dpi_y, scanner.dpi_y)
        else:  # the finer direction alone would not show more detail
            dpi_x = dpi_y = closest(min(self.dpi_x, dpi_y), scanner.dpi_x)
        return self.model_copy(
            update={
                "dpi_x": dpi_x,
                "dpi_y": dpi_y,
                "color": self.color if self.color in scanner.colors else scanner.colors[0],
                "depth": closest(self.depth, scanner.depths),
            }
        )


class ScanSettings(Finish, Quality):
    """Everything that applies to one scan."""


class ScannerSettings(BaseModel):
    """Settings that belong to one scanner."""

    photo: Quality = Quality(dpi_x=2400, dpi_y=1200, depth=16)
    note: Quality = Quality(dpi_x=300, dpi_y=300, depth=8)
    buttons: dict[str, ButtonAction] = {}
    streaks: Streaks | None = None  # None until they were marked

    @field_validator("streaks", mode="wrap")
    @classmethod
    def _marked(cls, value: object, validate: ValidatorFunctionWrapHandler) -> Streaks | None:
        """An entry that cannot be read must not stop the app, they are marked again then."""
        try:
            return validate(value)
        except ValidationError:
            return None

    def within(self, scanner: Capabilities) -> Self:
        """The closest that the scanner can do, with an action for each of its buttons."""
        standard = dict(zip(scanner.buttons, ("auto", "scan", "note"), strict=False))
        return self.model_copy(
            update={
                "photo": self.photo.within(scanner),
                "note": self.note.within(scanner),
                "buttons": {
                    name: self.buttons.get(name, standard.get(name, "none"))
                    for name in scanner.buttons
                },
            }
        )


class Settings(BaseModel):
    folder: str = ""  # below the one for the photos, empty for this one itself
    prefix: str = Field("foto", min_length=1)
    digits: int = Field(4, ge=3, le=5)
    file_format: FileFormat = "tiff-zlib"
    margin: Literal[3, 5, 10] = 3
    scan_button: Literal["auto", "photo"] = "auto"  # in the overview
    photo: Finish = Finish(cut_border=True)
    note: Finish = Finish(cut_border=False)
    scanner: str | None = None  # id of the chosen one, None takes the first
    sound: bool = True  # when a scan has ended

    @field_validator("prefix")
    @classmethod
    def _valid_prefix(cls, value: str) -> str:
        if FORBIDDEN & set(value) or value.startswith("."):
            raise ValueError("invalid characters")
        if len(value.encode()) > 200:  # the name of a file has at most 255 bytes
            raise ValueError("too long")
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


class Folders(BaseModel):
    """What the app remembers about the folders with photos, see library.py for their names."""

    current: str = ""  # new scans go there
    with_trash: list[str] = []  # may hold deleted files, beside the base
    renaming: list[str] = []  # the old and the new name, as long as not everything knows it
    usual: str = ""  # the id of the base, see usual.py
    former: list[str] = []  # those of the ones before, their drives may come back


def own(path: Path) -> None:
    """Hand a file to the user who runs the container, the app itself runs as root."""
    uid, gid = os.environ.get("PUID"), os.environ.get("PGID")
    if uid and os.geteuid() == 0:
        try:
            os.chown(path, int(uid), int(gid or uid))
        except FileNotFoundError:
            raise
        except OSError as error:  # a NAS may give all files the owner that it wants
            _tell_owner_stays(path.parent, str(error.strerror))


@functools.cache  # once for every folder
def _tell_owner_stays(folder: Path, reason: str) -> None:
    log.warning("cannot change the owner of files in %s: %s", folder, reason)


def make_folder(path: Path) -> None:
    if not path.exists():
        make_folder(path.parent)
        path.mkdir(exist_ok=True)
        own(path)


def write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.part")
    try:
        temporary.write_text(text, encoding="utf-8")
        own(temporary)
        temporary.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def load[Model: BaseModel](path: Path, model: type[Model]) -> Model:
    if not path.exists():
        return model()
    return model.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def save(path: Path, settings: BaseModel) -> None:
    make_folder(path.parent)
    write_text(path, yaml.safe_dump(settings.model_dump(), sort_keys=False))
