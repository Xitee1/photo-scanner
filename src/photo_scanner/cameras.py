"""What the app keeps about cameras: what the white sheet has shown for each of them."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import BaseModel

from photo_scanner import camera, settings
from photo_scanner.camera import Setup
from photo_scanner.raw import Shot


class Known(BaseModel):
    id: str
    is_on: bool = True
    camera: str
    focal: float
    pixels: tuple[int, int]
    is_raw: bool
    measured: str
    to_table: list[float]
    origin: tuple[float, float]
    light: str

    def setup(self) -> Setup:
        to_table = np.reshape(self.to_table, (3, 3))
        same = self.model_dump(
            include={"camera", "focal", "pixels", "is_raw", "measured", "origin"}
        )
        return Setup(**same, to_table=to_table, light=camera.unpacked(self.light))


class Saved(BaseModel):
    cameras: list[Known] = []


class Cameras:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._known = settings.load(path, Saved).cameras

    @staticmethod
    def described(setup: Setup) -> dict:
        return {
            "camera": setup.camera,
            "focal": setup.focal,
            "raw": setup.is_raw,
            "measured": setup.measured,
            "dpi": setup.dpi,
        }

    def state(self) -> list[dict]:
        """The newest comes first."""
        known = sorted(self._known, key=lambda one: one.measured, reverse=True)
        return [{"id": one.id, "on": one.is_on, **self.described(one.setup())} for one in known]

    def find(self, shot: Shot, pixels: tuple[int, int], is_raw: bool) -> Setup | None:
        """What holds for a picture, if it was measured and is not turned off."""
        for one in self._known:
            if one.is_on and (setup := one.setup()).fits(shot, pixels, is_raw):
                return setup
        return None

    def add(self, setup: Setup) -> None:
        """It takes the place of an earlier one of the same camera."""
        new = Known(
            id=uuid4().hex,
            camera=setup.camera,
            focal=setup.focal,
            pixels=setup.pixels,
            is_raw=setup.is_raw,
            measured=setup.measured,
            to_table=[float(value) for value in setup.to_table.ravel()],
            origin=setup.origin,
            light=camera.packed(setup.light),
        )

        def is_same(one: Known) -> bool:
            keys = ("camera", "focal", "pixels", "is_raw")
            return all(getattr(one, key) == getattr(new, key) for key in keys)

        self._save([*(one for one in self._known if not is_same(one)), new])

    def switch(self, camera_id: str, is_on: bool) -> None:
        self._save(
            [
                one.model_copy(update={"is_on": is_on}) if one.id == camera_id else one
                for one in self._known
            ]
        )

    def _save(self, known: list[Known]) -> None:
        settings.save(self._path, Saved(cameras=known))
        self._known = known
