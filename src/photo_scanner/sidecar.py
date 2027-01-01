"""The sidecar: an XMP file with the note, date, tags and all the app knows about a photo.

Programs like Immich or digiKam read the note as the description of the photo and the date as the
day when it was taken. They may add entries of their own to the file, and those are kept.
"""

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from lxml import etree
from pydantic import TypeAdapter, ValidationError

from photo_scanner import dates
from photo_scanner.errors import RequestError
from photo_scanner.freshen import Look
from photo_scanner.settings import own

log = logging.getLogger(__name__)

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
SCAN = "https://github.com/Xitee1/photo-scanner/ns/"
# Immich prefers the second one, so both always hold the same text.
DESCRIPTIONS = (
    "{http://purl.org/dc/elements/1.1/}description",
    "{http://ns.adobe.com/tiff/1.0/}ImageDescription",
)
# Programs only take a full date with a time, so "1965" is written as 1 January at noon. The entry
# of our own keeps what is really known.
DATES = (
    "{http://ns.adobe.com/exif/1.0/}DateTimeOriginal",
    "{http://ns.adobe.com/photoshop/1.0/}DateCreated",
)
TAKEN = f"{{{SCAN}}}Taken"
# The first one holds whole paths like "Family/Oma", the second one only the last part of each.
TAGS_LIST = "{http://www.digikam.org/ns/1.0/}TagsList"
SUBJECT = "{http://purl.org/dc/elements/1.1/}subject"
_STANDARD = (*DESCRIPTIONS, *DATES, TAGS_LIST, SUBJECT)
_PREFIXES = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "tiff": "http://ns.adobe.com/tiff/1.0/",
    "exif": "http://ns.adobe.com/exif/1.0/",
    "photoshop": "http://ns.adobe.com/photoshop/1.0/",
    "digiKam": "http://www.digikam.org/ns/1.0/",
    "scan": SCAN,
}
_EMPTY = f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{RDF}"/></x:xmpmeta>'
# What an untouched sidecar may have. Note, date and tags are in other entries.
_FROM_APP = {"untouched", "master", "master_file", "master_digest"}
_FROM_APP |= {"scans", "note_scans", "waiting"}
_LANGUAGE = "{http://www.w3.org/XML/1998/namespace}lang"


class Automatic(TypedDict, total=False):
    angle: float
    crop_mm: list[float]


class Reference(TypedDict):
    """A scan that is not one of the photo any more, but that rotation and crop still refer to."""

    file: str  # from the folder of the photos
    entry: "ScanEntry"
    parts: NotRequired[list[str]]  # captures of scans that were cut out of it and lie the same way


class Cropped(TypedDict, total=False):
    """What the crop of a master was made for."""

    capture: str  # of the first scan, if it has one
    cut_border: bool


class MasterEntry(TypedDict, total=False):
    cut_border: bool
    detect_turn: bool
    remove_streaks: bool
    even_light: bool
    turn: int  # clockwise, angle and crop refer to the first scan as it lay on the glass
    check_turn: bool
    check_crop: bool  # it is not sure where the photo ends, so there may be more in it
    angle: float
    crop_mm: list[float]
    automatic: Automatic
    cropped: Cropped  # versions before did not write this down
    edited: bool
    freshen: Look
    first: Reference  # until the master is made again
    empty: bool  # the only scan was deleted, the photo waits for a new one
    combined_from: list[str]
    dpi: int
    size_mm: list[float]
    no_size: bool  # they are only a guess, like the resolution
    color: str
    depth: int


class ScanEntry(TypedDict, total=False):
    file: str
    capture: str  # no two scans have the same, also if they were made in the same second
    cut_from: str  # the capture of a scan with several photos, this is one of them
    scanned: str
    scanner: str
    dpi: list[int]  # across and along the glass
    color: str
    depth: int
    matrix: list[float]  # for the colours, not applied yet, see Capabilities
    position_mm: list[float]
    turn: int  # quarter turns clockwise since the scan, they lose nothing
    used: bool
    added: Literal["by_hand", "recognised"]  # to a photo, until its master is made again
    upright: int  # turn that a first look has suggested, until its master is made
    cut_off: bool  # it lay over the edge of the glass, until somebody says that this is fine
    angle_on_glass: float
    size_mm: list[float]
    dates: list[str]  # that were read on a note
    text: str  # that was read on a note, until somebody has taken or refused it
    known_text: str  # the same after that, another photo may still want it
    written: list[int]  # bytes and time of the file when the master was made from it
    streaks: str  # if there is too little lid around the photo to measure them
    # Of a picture from a camera, see camera.py. Its file is never changed.
    original: str  # the digest of the file
    view: list[float]  # corners of what is shown as the scan, in pixels of the file
    pixels: list[int]  # width and height of this
    paper_mm: list[float]  # corners of the photo in it, if they are clear
    light: str  # how it falls on the photo
    camera_setup: str  # when the white sheet was photographed
    no_size: bool  # nobody knows how large the photo is, so the mm are only a guess
    unclear: bool  # the photo is not where it should be after the white sheet
    more: bool  # there may be another photo beside it, until somebody says that there is none
    part: int  # which of the photos in the file it is, and how many there are
    parts: int
    finished: bool  # a note, it is shown with an even light


class WaitingEntry(TypedDict, total=False):
    """A scan of the photo that has no file yet, with the texts of it that are here already."""

    capture: str
    note: str
    taken: str
    tags: list[str]


class Sidecar(TypedDict, total=False):
    untouched: bool  # only the app has written it until now, see ``is_untouched``
    id: str  # stays with a new name, only there once something of the photo was deleted
    note: str
    taken: str  # see dates
    stamped: str  # the date if it comes from the stamp of the photo lab
    dismissed: list[str]  # dates from the notes that are not wanted
    keep_scans: bool  # they are left out when raw scans are deleted
    done: bool  # somebody has looked at the photo and needs nothing more
    tags: list[str]
    master: MasterEntry
    master_file: list[int]  # bytes and time of the master that the app has written
    master_digest: str  # of the same file, see images.digest
    scans: list[ScanEntry]
    note_scans: list[ScanEntry]
    waiting: list[WaitingEntry]


_sidecar = TypeAdapter(Sidecar)


def _rdf(name: str) -> str:
    return f"{{{RDF}}}{name}"


def _to_property(key: str) -> str:
    return f"{{{SCAN}}}" + "".join(word.capitalize() for word in key.split("_"))


def _to_key(tag: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", tag.removeprefix(f"{{{SCAN}}}")).lower()


def _is_own(tag: object) -> bool:
    return isinstance(tag, str) and tag.startswith(f"{{{SCAN}}}")


def load(path: Path) -> bytes:
    """The whole file, for ``read`` and ``write``."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise
    except OSError as error:
        raise _unreadable(path, error) from error


def _parse(path: Path, content: bytes) -> etree._Element:
    parser = etree.XMLParser(remove_blank_text=True, resolve_entities=False)
    try:
        root = etree.fromstring(content, parser)
    except etree.XMLSyntaxError as error:
        raise _unreadable(path, error) from error
    if root.tag != _rdf("RDF") and root.find(_rdf("RDF")) is None:
        raise _unreadable(path, "there is no RDF in it")
    return root


def _unreadable(path: Path, reason: object) -> RequestError:
    """Nothing is ever written to such a file, another program may still be busy with it."""
    log.debug("cannot read %s: %s", path, reason)
    return RequestError("unreadable", file=path.name)


def _blocks(root: etree._Element) -> list[etree._Element]:
    return root.findall(f".//{_rdf('RDF')}/{_rdf('Description')}")


def _read_entries(element: etree._Element) -> dict:
    """Our entries in an element. Some programs turn simple ones into attributes."""
    element = next(iter(element.findall(_rdf("Description"))), element)
    entries = {_to_key(tag): value for tag, value in element.attrib.items() if _is_own(tag)}
    return entries | {_to_key(e.tag): _read_value(e) for e in element if _is_own(e.tag)}


def _read_value(element: etree._Element) -> dict | list | str:
    items = element.find(_rdf("Seq"))
    if items is not None:
        return [_read_value(item) for item in items.findall(_rdf("li"))]
    return _read_entries(element) or element.text or ""


def _read_dates(blocks: list[etree._Element]) -> dict[str, str]:
    """All entries for the date as they are in the file."""
    found = {}
    for block in blocks:
        for tag in (*DATES, TAKEN):
            if value := block.get(tag) or block.findtext(tag):
                found[tag] = value
    return found


def _taken(entries: dict[str, str]) -> str | None:
    """The date as it was entered, or that of another program if it has changed the date."""
    own = dates.parse(entries.get(TAKEN, ""))
    known = [dates.from_xmp(entries[tag]) for tag in DATES if tag in entries]
    known = [date for date in known if date]
    changed = [date for date, moment in known if not own or moment != dates.moment(own)]
    return changed[0] if changed else own if known else None


def clean_tags(tags: Iterable[str]) -> list[str]:
    """Without empty and double ones. "/" stands between the parts of a path."""
    cleaned: dict[str, str] = {}
    for tag in tags:
        parts = (" ".join(part.split()) for part in tag.replace(",", " ").split("/"))
        if tag := "/".join(filter(None, parts)):
            cleaned.setdefault(tag.casefold(), tag)
    return list(cleaned.values())


def _leaf(tag: str) -> str:
    return tag.rpartition("/")[2]


def _read_tags(blocks: list[etree._Element], own: list[str]) -> list[str]:
    """The tags after all changes of other programs, ``own`` are those that the app has written.

    Many programs change only one of the two lists, so a tag is gone if it is missing in one, and
    new if it was added to one.
    """

    def items(tag: str) -> list[str]:
        found = [item for block in blocks for item in block.findall(f"{tag}//{_rdf('li')}")]
        return clean_tags(item.text or "" for item in found)

    listed, subjects = items(TAGS_LIST), items(SUBJECT)
    kept = [tag for tag in own if tag in listed and _leaf(tag) in subjects]
    known = {_leaf(tag) for tag in (*own, *listed)}
    new = [tag for tag in listed if tag not in own]
    return clean_tags([*kept, *new, *(tag for tag in subjects if tag not in known)])


def read(path: Path, content: bytes | None = None) -> Sidecar:
    """Raises a RequestError if it is broken or another program has not written all of it yet."""
    blocks = _blocks(_parse(path, load(path) if content is None else content))
    data: dict = {}
    for block in blocks:
        data |= _read_entries(block)
    for tag in DESCRIPTIONS:
        texts = [text for block in blocks for text in block.findall(f"{tag}//{_rdf('li')}")]
        texts.sort(key=lambda text: text.get(_LANGUAGE) != "x-default")
        if texts and texts[0].text:
            data["note"] = texts[0].text
            break
    data.pop("taken", None)
    if taken := _taken(_read_dates(blocks)):
        data["taken"] = taken
    if tags := _read_tags(blocks, data.pop("tags", None) or []):
        data["tags"] = tags
    try:
        return _sidecar.validate_python(data)
    except ValidationError as error:
        raise _unreadable(path, error) from error


def is_untouched(path: Path, content: bytes) -> bool:
    """Whether it is certain that nobody but the app has entered anything, and that no other program
    has written the file. Then nobody can miss it once there is a newer one.

    The app marks such a file. The mark is gone with the first change that somebody has asked for,
    and files of versions before never had one.
    """
    root = _parse(path, content)
    if root.tag != "{adobe:ns:meta/}xmpmeta" or len(root) != 1 or len(root[0]) != 1:
        return False
    block = root[0][0]
    values = {_to_key(entry.tag): entry.text for entry in block if _is_own(entry.tag)}
    if values.get("untouched") != "True" or not set(values) <= _FROM_APP:
        return False
    waiting = block.iterfind(f"{_to_property('waiting')}/{_rdf('Seq')}/{_rdf('li')}/*")
    if any(_to_key(entry.tag) != "capture" for entry in waiting if _is_own(entry.tag)):
        return False  # texts that were entered for a scan without a file
    around, structure = (root, root[0], block), {_rdf("Seq"), _rdf("li")}
    return (
        all(_is_own(one.tag) or one.tag in structure for one in block.iterdescendants())
        and [dict(one.attrib) for one in around] == [{}, {}, {_rdf("about"): ""}]
        and all(set(one.attrib) <= {_rdf("parseType")} for one in block.iterdescendants())
    )


def _fill(element: etree._Element, value: object) -> None:
    if isinstance(value, dict):
        element.set(_rdf("parseType"), "Resource")
        for key, item in value.items():
            _fill(etree.SubElement(element, _to_property(key)), item)
    elif isinstance(value, list | tuple):
        items = etree.SubElement(element, _rdf("Seq"))
        for item in value:
            _fill(etree.SubElement(items, _rdf("li")), item)
    else:
        element.text = str(value)


def _fill_standard(block: etree._Element, data: Sidecar, moments: dict[str, str]) -> None:
    """Write what other programs read."""
    if note := data.get("note"):
        for tag in DESCRIPTIONS:
            text = etree.SubElement(etree.SubElement(block, tag), _rdf("Alt"))
            text = etree.SubElement(text, _rdf("li"))
            text.set(_LANGUAGE, "x-default")
            text.text = note
    for tag, value in moments.items():
        etree.SubElement(block, tag).text = value
    if tags := data.get("tags"):
        leaves = dict.fromkeys(_leaf(tag) for tag in tags)
        for name, kind, items in ((TAGS_LIST, "Seq", tags), (SUBJECT, "Bag", leaves)):
            group = etree.SubElement(etree.SubElement(block, name), _rdf(kind))
            for item in items:
                etree.SubElement(group, _rdf("li")).text = item


def _moments(taken: str | None) -> dict[str, str]:
    return dict.fromkeys(DATES, dates.moment(taken).isoformat()) if taken else {}


def _new_block(about: str = "") -> etree._Element:
    block = etree.Element(_rdf("Description"), nsmap=_PREFIXES)
    block.set(_rdf("about"), about)
    return block


def packet(data: Sidecar) -> bytes:
    """Note, date and tags to be put into an image file."""
    root = etree.fromstring(_EMPTY)
    block = _new_block()
    _fill_standard(block, data, _moments(data.get("taken")))
    root[0].append(block)
    etree.cleanup_namespaces(root)
    begin, end = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>', '<?xpacket end="w"?>'
    return f"{begin}{etree.tostring(root, encoding='unicode')}{end}".encode()


def merged(before: Sidecar, ours: Sidecar, theirs: Sidecar) -> Sidecar:
    """``theirs`` with everything that ``ours`` has changed since ``before``.

    Another program has written it since the app has read it.
    """
    result = dict(theirs)
    for key in {**before, **ours}:
        old, new = before.get(key), ours.get(key)
        if new == old:
            continue
        both = theirs.get(key) not in (old, None)  # the other program has changed the same
        if both and key == "tags":
            gone = set(old or []) - set(new or [])
            kept = [tag for tag in theirs["tags"] if tag not in gone]
            added = [tag for tag in new or [] if tag not in (old or [])]
            result["tags"] = clean_tags([*kept, *added])
        elif both and key == "note" and new and new.startswith(old or ""):  # something was added
            result["note"] = f"{theirs['note']}\n{new.removeprefix(old or '').strip()}"
        elif new is None:
            result.pop(key, None)
        else:
            result[key] = new
    return result


def write(path: Path, data: Sidecar, old: Path | None = None, content: bytes | None = None) -> None:
    """Write ``data`` and keep what other programs have added to ``old``. ``content`` is that of
    ``old`` if it was read already."""
    root = etree.fromstring(_EMPTY)
    if old:
        root = _parse(old, load(old) if content is None else content)
    about = ""
    entries = _read_dates(_blocks(root))
    if data.get("taken") != _taken(entries):  # otherwise keep the time of another program
        entries = _moments(data.get("taken"))
        if entries:
            # ExifTool takes "1960/1965" for a fraction.
            entries[TAKEN] = data["taken"].replace("/", " - ")
    for block in _blocks(root):
        about = block.get(_rdf("about"), about)
        for entry in [e for e in block if _is_own(e.tag) or e.tag in _STANDARD]:
            block.remove(entry)
        for tag in [tag for tag in block.attrib if _is_own(tag) or tag in DATES]:
            del block.attrib[tag]
        if not len(block) and set(block.attrib) <= {_rdf("about")}:
            block.getparent().remove(block)

    block = _new_block(about)
    _fill_standard(block, data, entries)
    for key in (
        "untouched",
        "id",
        "stamped",
        "dismissed",
        "keep_scans",
        "done",
        "tags",
        "master",
        "master_file",
        "master_digest",
        "scans",
        "note_scans",
        "waiting",
    ):
        if data.get(key):
            _fill(etree.SubElement(block, _to_property(key)), data[key])
    root.find(f"{_rdf('RDF')}" if root.tag != _rdf("RDF") else ".").insert(0, block)
    path.write_text(etree.tostring(root, pretty_print=True, encoding="unicode"), encoding="utf-8")
    own(path)
