"""Gets Epson's plugin and firmware for the Perfection V330 and V33.

Epson does not allow others to distribute them, so they are not part of the image. The app
downloads them from Epson when such a scanner is connected and keeps them in the config folder.
"""

import hashlib
import io
import logging
import shutil
import subprocess
import tarfile
import urllib.request

from photo_scanner.settings import CONFIG_DIR, own

log = logging.getLogger(__name__)

URL = (
    "https://download2.ebz.epson.net/iscan/plugin/perfection-v330/rpm/x64/"
    "iscan-perfection-v330-bundle-2.30.4.x64.rpm.tar.gz"
)
SHA256 = "118d518f7c9c3288f97988094abc5958c7840845e2c16ba7b52839ed2e01cc14"
PLUGIN = "libesci-interpreter-perfection-v330.so"
# The image points the driver to this folder, see docker/build-driver.sh.
FOLDER = CONFIG_DIR / "epson"
FILES = {
    f"usr/lib64/esci/{PLUGIN}.0.0.0": PLUGIN,
    "usr/share/esci/esfwad.bin": "esfwad.bin",
    "usr/share/iscan-data/device/*.xml": "iscan-data/device/",
    "usr/share/doc/*/COPYING.EPSON.en.txt": "COPYING.EPSON.en.txt",
}


def install() -> None:
    """Download the files, unless they are already there. Raises OSError if that fails."""
    if FOLDER.exists():
        return
    log.info("downloading the scanner plugin from Epson")
    with urllib.request.urlopen(URL, timeout=30) as response:
        bundle = response.read()
    if hashlib.sha256(bundle).hexdigest() != SHA256:
        raise OSError("the download from Epson has changed")
    temporary = FOLDER.with_name(".epson.part")
    shutil.rmtree(temporary, ignore_errors=True)
    unpacked = temporary / "package"
    unpacked.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
        name = next(n for n in archive.getnames() if "/esci-interpreter-perfection-v330-" in n)
        package = archive.extractfile(name).read()
    subprocess.run(["bsdtar", "-xf", "-", "-C", unpacked], input=package, check=True)
    for pattern, target in FILES.items():
        for path in unpacked.glob(pattern):
            goal = temporary / target / path.name if target.endswith("/") else temporary / target
            goal.parent.mkdir(parents=True, exist_ok=True)
            path.rename(goal)
    shutil.rmtree(unpacked)
    for path in [temporary, *temporary.rglob("*")]:
        own(path)
    temporary.rename(FOLDER)
