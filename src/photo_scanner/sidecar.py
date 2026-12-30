"""The sidecar: an XMP file with the note, the date and all the app knows about a photo.

Programs like Immich or digiKam read the note as the description of the photo and the date as the
day when it was taken. They may add entries of their own to the file, and those are kept.
"""

import re
from pathlib import Path
from typing import TypedDict

from lxml import etree
from pydantic import TypeAdapter

from photo_scanner import dates
from photo_scanner.settings import write_text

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
_PREFIXES = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "tiff": "http://ns.adobe.com/tiff/1.0/",
    "exif": "http://ns.adobe.com/exif/1.0/",
    "photoshop": "http://ns.adobe.com/photoshop/1.0/",
    "scan": SCAN,
}
_EMPTY = f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{RDF}"/></x:xmpmeta>'
_LANGUAGE = "{http://www.w3.org/XML/1998/namespace}lang"


class Automatic(TypedDict, total=False):
    angle: float
    crop_mm: list[float]


class MasterEntry(TypedDict, total=False):
    cut_border: bool
    detect_turn: bool
    remove_streaks: bool
    even_light: bool
    turn: int  # clockwise, angle and crop refer to the first scan as it lay on the glass
    check_turn: bool
    angle: float
    crop_mm: list[float]
    automatic: Automatic
    edited: bool
    combined_from: list[str]
    dpi: int
    size_mm: list[float]
    color: str
    depth: int


class ScanEntry(TypedDict, total=False):
    file: str
    scanned: str
    scanner: str
    dpi: list[int]  # across and along the glass
    color: str
    depth: int
    position_mm: list[float]
    turn: int  # quarter turns clockwise since the scan, they lose nothing
    used: bool
    angle_on_glass: float
    size_mm: list[float]


class Sidecar(TypedDict, total=False):
    note: str
    taken: str  # as it was entered, see dates.moment
    master: MasterEntry
    scans: list[ScanEntry]
    note_scans: list[ScanEntry]


_sidecar = TypeAdapter(Sidecar)


def _rdf(name: str) -> str:
    return f"{{{RDF}}}{name}"


def _to_property(key: str) -> str:
    return f"{{{SCAN}}}" + "".join(word.capitalize() for word in key.split("_"))


def _to_key(tag: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", tag.removeprefix(f"{{{SCAN}}}")).lower()


def _is_own(tag: object) -> bool:
    return isinstance(tag, str) and tag.startswith(f"{{{SCAN}}}")


def _parse(path: Path) -> etree._Element:
    parser = etree.XMLParser(remove_blank_text=True, resolve_entities=False)
    return etree.parse(path, parser).getroot()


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
    own = entries.get(TAKEN)
    known = [dates.from_xmp(entries[tag]) for tag in DATES if tag in entries]
    known = [date for date in known if date]
    changed = [text for text, moment in known if not own or moment != dates.moment(own)]
    return changed[0] if changed else own if known else None


def read(path: Path) -> Sidecar:
    blocks = _blocks(_parse(path))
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
    return _sidecar.validate_python(data)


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


def write(path: Path, data: Sidecar, old: Path | None = None) -> None:
    """Write ``data`` and keep what other programs have added to ``old``."""
    root = _parse(old) if old else etree.fromstring(_EMPTY)
    about = ""
    entries = _read_dates(_blocks(root))
    if data.get("taken") != _taken(entries):  # otherwise keep the time of another program
        entries = {}
        if taken := data.get("taken"):
            entries = dict.fromkeys(DATES, dates.moment(taken).isoformat()) | {TAKEN: taken}
    for block in _blocks(root):
        about = block.get(_rdf("about"), about)
        for entry in [e for e in block if _is_own(e.tag) or e.tag in (*DESCRIPTIONS, *DATES)]:
            block.remove(entry)
        for tag in [tag for tag in block.attrib if _is_own(tag) or tag in DATES]:
            del block.attrib[tag]
        if not len(block) and set(block.attrib) <= {_rdf("about")}:
            block.getparent().remove(block)

    block = etree.Element(_rdf("Description"), nsmap=_PREFIXES)
    block.set(_rdf("about"), about)
    if note := data.get("note"):
        for tag in DESCRIPTIONS:
            text = etree.SubElement(etree.SubElement(block, tag), _rdf("Alt"))
            text = etree.SubElement(text, _rdf("li"))
            text.set(_LANGUAGE, "x-default")
            text.text = note
    for tag, value in entries.items():
        etree.SubElement(block, tag).text = value
    for key in ("master", "scans", "note_scans"):
        if data.get(key):
            _fill(etree.SubElement(block, _to_property(key)), data[key])
    root.find(f"{_rdf('RDF')}" if root.tag != _rdf("RDF") else ".").insert(0, block)
    write_text(path, etree.tostring(root, pretty_print=True, encoding="unicode"))
