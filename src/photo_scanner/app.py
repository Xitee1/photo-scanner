"""Web server: JSON API, live events and the static files of the user interface."""

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from watchfiles import awatch

from photo_scanner import images
from photo_scanner.export import zip_file
from photo_scanner.previews import LARGE, SMALL
from photo_scanner.service import Request as ScanRequest
from photo_scanner.service import RequestError, Service
from photo_scanner.settings import LOG_LEVEL, ScannerSettings, Settings, Streaks, start_log
from photo_scanner.workers import be_modest

WEB = Path(__file__).parent / "web"
Share = Annotated[float, Query(ge=0, le=1)]  # of the width or height of a picture
FOREVER = {"Cache-Control": "max-age=31536000"}  # the address changes with the file
FOLDER_LABEL = os.environ.get("PHOTOS_LABEL", "")
LIVE = "/api/scanner/live.jpg"


class NoteBody(BaseModel):
    photo: str | None


class ScanBody(BaseModel):
    kind: str = Field(pattern="^(auto|photo|scan|note|setup)$")
    photo: str | None = None
    replace: bool = False


class SetupBody(BaseModel):
    streaks: Streaks


class PhotoBody(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    note: str | None = None
    taken: str | None = None
    tags: list[str] | None = None


class AddressBody(BaseModel):
    address: str = Field(min_length=1, max_length=500)


class NamesBody(BaseModel):
    names: list[str] = Field(min_length=1)


class DescribeBody(NamesBody):
    taken: str = ""
    note: str = ""
    tags: list[str] = []


class TurnBody(BaseModel):
    degrees: int = Field(multiple_of=90)
    file: str | None = None


class SplitBody(BaseModel):
    file: str


class MergeBody(NamesBody):
    names: list[str] = Field(min_length=2)


class EditBody(BaseModel):
    turn: int = Field(multiple_of=90)
    angle: float
    crop_mm: list[float] = Field(min_length=4, max_length=4)


class LookBody(BaseModel):
    brightness: int = Field(ge=-100, le=100)
    contrast: int = Field(ge=0, le=100)
    cast: int = Field(ge=0, le=100)
    spot: list[float] | None = Field(None, min_length=3, max_length=3)


class FreshenBody(NamesBody):
    look: LookBody


class Events:
    """Hands events from any thread to all open browser windows."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: set[asyncio.Queue[dict]] = set()

    def emit(self, event: dict) -> None:
        if self.loop:
            self.loop.call_soon_threadsafe(self._put, event)

    def _put(self, event: dict) -> None:
        for queue in self.queues:
            queue.put_nowait(event)


events = Events()
service = Service(events.emit)


async def _watch_folder() -> None:
    """Show changes that other programs make in the folder."""
    while True:
        folder = service.library.folder
        folder.mkdir(parents=True, exist_ok=True)
        stop = asyncio.Event()

        async def folder_changed(folder: Path = folder, stop: asyncio.Event = stop) -> None:
            while service.library.folder == folder:
                await asyncio.sleep(1)
            stop.set()

        check = asyncio.create_task(folder_changed())
        async for changes in awatch(folder, stop_event=stop, recursive=False):
            if any(not Path(path).name.startswith(".") for _, path in changes):
                await asyncio.to_thread(service.emit_photos)
        check.cancel()


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    events.loop = asyncio.get_running_loop()
    service.start()
    watcher = asyncio.create_task(_watch_folder())
    yield
    watcher.cancel()
    # When this process is gone, the container kills all others at once.
    await asyncio.to_thread(service.close)


app = FastAPI(title="Photo Scanner", lifespan=_lifespan, docs_url=None, redoc_url=None)


@app.exception_handler(RequestError)
async def _request_error(_: Request, error: RequestError) -> JSONResponse:
    return JSONResponse({"key": error.key, "params": error.params}, status_code=409)


@app.websocket("/api/events")
async def _events(socket: WebSocket) -> None:
    await socket.accept()
    queue: asyncio.Queue[dict] = asyncio.Queue()
    events.queues.add(queue)
    service.scanner.set_app_is_open(True)

    async def messages() -> AsyncIterator[dict]:
        yield {**service.settings_state(), "label": FOLDER_LABEL}
        yield service.scanner_state()
        yield await asyncio.to_thread(service.photos_state)
        while True:
            yield await queue.get()

    try:
        await _send_all(socket, messages())
    finally:
        events.queues.discard(queue)
        service.scanner.set_app_is_open(bool(events.queues))


async def _send_all(socket: WebSocket, messages: AsyncIterator[dict | list]) -> None:
    """Send everything that comes until the browser closes the connection."""

    async def send() -> None:
        async for message in messages:
            await socket.send_json(message)

    sender = asyncio.create_task(send())
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        with contextlib.suppress(asyncio.CancelledError, RuntimeError, WebSocketDisconnect):
            await sender


@app.websocket("/api/network")
async def _search_network(socket: WebSocket) -> None:
    """The scanners in the network, which is searched as long as this connection is open."""
    await socket.accept()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[list] = asyncio.Queue()

    def found(scanners: list[dict]) -> None:
        with contextlib.suppress(RuntimeError):  # the app has ended
            loop.call_soon_threadsafe(queue.put_nowait, scanners)

    async def messages() -> AsyncIterator[list]:
        while True:
            yield await queue.get()

    search = await asyncio.to_thread(service.search_network, found)
    try:
        await _send_all(socket, messages())
    finally:
        await asyncio.to_thread(search.close)


@app.post("/api/network", status_code=204)
def _post_network(body: AddressBody) -> None:
    service.add_scanner(body.address)


@app.delete("/api/network/{scanner}", status_code=204)
def _delete_network(scanner: str) -> None:
    service.remove_scanner(scanner)


@app.put("/api/settings")
def _put_settings(body: Settings) -> dict:
    service.update_settings(body)
    return service.settings_state()


@app.put("/api/scanner/settings")
def _put_scanner_settings(body: ScannerSettings) -> dict:
    service.update_scanner_settings(body)
    return service.settings_state()


@app.post("/api/scans", status_code=202)
def _post_scan(body: ScanBody) -> None:
    service.request(ScanRequest(body.kind, body.photo, body.replace))


@app.put("/api/scans/note", status_code=204)
def _put_note(body: NoteBody) -> None:
    service.choose_for_note(body.photo)


@app.delete("/api/scans", status_code=202)
def _delete_scan() -> None:
    service.stop()


@app.get(LIVE)
def _get_live() -> Response:
    """The picture, and in the headers what belongs to exactly this one."""
    picture = service.live.picture()
    if not picture:
        raise HTTPException(404)
    headers = {
        "Live-Version": str(picture.version),
        "Live-Rows": str(picture.rows),
        "Live-Edge": "" if picture.edge is None else str(picture.edge),
        "Cache-Control": "no-store",
    }
    return Response(picture.jpeg, media_type="image/jpeg", headers=headers)


@app.get("/api/setup/sheet.png")
def _get_sheet() -> Response:
    if not service.setup:
        raise HTTPException(404)
    return Response(service.setup.picture, media_type="image/png")


@app.put("/api/setup", status_code=204)
def _put_setup(body: SetupBody) -> None:
    service.finish_setup(body.streaks)


@app.patch("/api/photos/{name}")
def _patch_photo(name: str, body: PhotoBody) -> dict:
    new_name = service.update_photo(name, body.name, body.note, body.taken, body.tags)
    return {"name": new_name}


@app.get("/api/date")
def _get_date(text: str) -> dict:
    """What a typed date means."""
    return {"date": service.parse_date(text)}


@app.get("/api/download")
def _get_download(name: Annotated[list[str], Query()]) -> Response:
    """One photo as a JPG file, several in a ZIP file."""
    files = service.jpgs(name)
    if len(name) == 1:
        file = next(files, None)
        if not file:
            raise HTTPException(404)
        return Response(file[1], media_type="image/jpeg", headers=_attachment(file[0]))
    title = Path(service.settings.folder).name or Path(FOLDER_LABEL).name or "photos"
    content = zip_file(files)
    return StreamingResponse(content, 200, _attachment(f"{title}.zip"), "application/zip")


def _attachment(name: str) -> dict[str, str]:
    return {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"}


@app.post("/api/photos/{name}/turn", status_code=202)
def _post_turn(name: str, body: TurnBody) -> None:
    service.turn(name, body.degrees, body.file)


@app.post("/api/photos/describe", status_code=204)
def _post_describe(body: DescribeBody) -> None:
    service.describe(body.names, body.taken, body.note, body.tags)


@app.post("/api/photos/delete", status_code=204)
def _post_delete(body: NamesBody) -> None:
    service.delete_photos(body.names)


@app.post("/api/undo/{key}", status_code=202)
def _post_undo(key: str) -> None:
    service.undo(key)


@app.post("/api/photos/merge", status_code=202)
def _post_merge(body: MergeBody) -> None:
    service.merge(body.names)


@app.post("/api/photos/{name}/split", status_code=202)
def _post_split(name: str, body: SplitBody) -> None:
    service.split(name, body.file)


@app.put("/api/photos/{name}/turn/confirmed", status_code=204)
def _put_confirmed(name: str) -> None:
    service.confirm_turn(name)


@app.post("/api/photos/{name}/separate", status_code=202)
def _post_separate(name: str, body: SplitBody) -> None:
    service.separate(name, body.file)


@app.put("/api/photos/{name}/edit", status_code=202)
def _put_edit(name: str, body: EditBody) -> None:
    service.edit(name, body.turn, body.angle, body.crop_mm)


@app.get("/api/photos/{name}/freshen")
def _get_freshen(name: str) -> dict:
    """The settings that suit the photo."""
    return service.plain(name).suggested()


@app.get("/api/photos/{name}/freshen.jpg")
def _get_freshened(name: str, look: Annotated[LookBody, Query()]) -> Response:
    """What the master would look like."""
    picture = service.plain(name).picture(look.model_dump(exclude_none=True))
    return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.put("/api/photos/freshen", status_code=202)
def _put_freshen(body: FreshenBody) -> None:
    service.freshen(body.names, body.look.model_dump(exclude_none=True))


@app.get("/api/photos/{name}/spot")
def _get_spot(name: str, x: Share, y: Share, size: Share) -> dict:
    """The colour at a place of the master, without freshening up."""
    return {"spot": service.spot(name, x, y, size)}


@app.delete("/api/photos/{name}/suggested/{day}", status_code=204)
def _delete_suggested(name: str, day: str) -> None:
    service.dismiss_date(name, day)


@app.delete("/api/photos/{name}/files/{file}", status_code=204)
def _delete_file(name: str, file: str) -> None:
    service.delete_file(name, file)


def _path(file: str) -> Path:
    path = service.library.folder / file
    if path.parent != service.library.folder or file.startswith(".") or not path.is_file():
        raise HTTPException(404)
    return path


@app.get("/api/files/{file}/preview.jpg")
def _get_preview(file: str, size: int = SMALL) -> Response:
    """Answers at once. If there is no preview yet, an event tells when to ask again."""
    if size not in (SMALL, LARGE):
        raise HTTPException(404)
    path = service.library.folder / file
    data = service.previews.get(path if service.previews.is_shown(path) else _path(file), size)
    if data is None:
        raise HTTPException(503, headers={"Cache-Control": "no-store"})
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.get("/api/pending/{scan}/preview.jpg")
def _get_pending(scan: int) -> Response:
    """A scan while it is not clear yet which photo it is."""
    path = service.pending_path(scan)
    if not service.previews.is_shown(path):
        raise HTTPException(404)
    return Response(service.previews.get(path, SMALL), media_type="image/jpeg", headers=FOREVER)


@app.get("/api/files/{file}/full.jpg")
def _get_full(file: str) -> Response:
    data = images.full_size(images.read(_path(file)))
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.get("/api/files/{file}")
def _get_file(file: str) -> Response:
    path = _path(file)
    if path.suffix == ".xmp":
        return PlainTextResponse(path.read_text(encoding="utf-8"))
    return FileResponse(path)


app.mount("/", StaticFiles(directory=WEB, html=True))


def quieten(record: logging.LogRecord) -> bool:
    """Browsers ask for the live picture several times a second, that is only worth a debug line."""
    _, method, path, _, status = record.args
    if (method, path.partition("?")[0], status) == ("GET", LIVE, 200):
        record.levelno, record.levelname = logging.DEBUG, "DEBUG"
    return logging.getLogger(record.name).isEnabledFor(record.levelno)


def main() -> None:
    be_modest()
    start_log()
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").addFilter(quieten)
    # Downloads and windows that are still open get one second when the app ends.
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=8330,
        log_config=None,  # the same format as all other messages
        log_level=LOG_LEVEL.lower(),
        timeout_graceful_shutdown=1,
    )
