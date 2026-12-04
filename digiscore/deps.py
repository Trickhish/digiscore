"""
Things digiScore needs for scanned scores and does not ship: the Audiveris OMR
engine and Tesseract models with the legacy engine's components. Both are
downloaded on first use into the data folder:

    $DIGISCORE_HOME, else <repo>/vendor in a source checkout, else ~/.cache/digiscore

DIGISCORE_NO_DOWNLOAD=1 turns downloading off. `digiscore --setup` fetches
everything at once. Java (17 or later) is needed by Audiveris and is not
downloaded.
"""

import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional

AUDIVERIS_VERSION = "5.11.0"
_AUDIVERIS_URL = ("https://github.com/Audiveris/audiveris/releases/download/{v}/"
                  "Audiveris-{v}-ubuntu{ubuntu}-x86_64.deb")
_TESSDATA_URL = "https://github.com/tesseract-ocr/tessdata/raw/4.1.0/{lang}.traineddata"
TESSDATA_LANGS = ("eng", "fra", "osd")


def data_dir() -> Path:
    env = os.environ.get("DIGISCORE_HOME")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[1]
    if (repo / "pyproject.toml").is_file() and os.access(repo, os.W_OK):
        return repo / "vendor"
    return Path.home() / ".cache" / "digiscore"


def downloads_allowed() -> bool:
    return os.environ.get("DIGISCORE_NO_DOWNLOAD") != "1"


def _log(msg: str) -> None:
    print(f"[digiscore] {msg}", file=sys.stderr, flush=True)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "digiscore"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


# --- Tesseract models ---------------------------------------------------------

def tessdata_path() -> Path:
    return data_dir() / "tessdata"


def has_tessdata() -> bool:
    return all((tessdata_path() / f"{l}.traineddata").is_file() for l in TESSDATA_LANGS)


def ensure_tessdata() -> Optional[Path]:
    """The folder of Tesseract models with legacy components, downloading them if needed."""
    d = tessdata_path()
    if has_tessdata():
        return d
    if not downloads_allowed():
        return None
    for lang in TESSDATA_LANGS:
        f = d / f"{lang}.traineddata"
        if not f.is_file():
            _log(f"downloading the Tesseract model '{lang}' to {d}")
            try:
                _download(_TESSDATA_URL.format(lang=lang), f)
            except Exception as e:
                _log(f"could not download {lang}: {e}")
                return None
    return d


# --- Audiveris ----------------------------------------------------------------

def audiveris_binary() -> Path:
    return data_dir() / "audiveris" / "bin" / "NoteLite"


def _ubuntu_release() -> str:
    try:
        text = Path("/etc/os-release").read_text()
        for line in text.splitlines():
            if line.startswith("VERSION_ID="):
                major = int(line.split("=", 1)[1].strip('"').split(".")[0])
                return "24.04" if major >= 24 else "22.04"
    except Exception:
        pass
    return "24.04"


def _extract_deb(deb: Path, out: Path) -> None:
    """Unpack a .deb's files: with dpkg-deb when present, else by hand (ar + tar)."""
    out.mkdir(parents=True, exist_ok=True)
    if shutil.which("dpkg-deb"):
        subprocess.run(["dpkg-deb", "-x", str(deb), str(out)], check=True)
        return
    data = deb.read_bytes()
    if not data.startswith(b"!<arch>\n"):
        raise RuntimeError("not a .deb archive")
    pos = 8
    while pos + 60 <= len(data):
        name = data[pos:pos + 16].decode().strip()
        size = int(data[pos + 48:pos + 58].decode().strip())
        body = data[pos + 60:pos + 60 + size]
        pos += 60 + size + (size % 2)
        if name.startswith("data.tar"):
            if name.endswith(".zst"):
                raw = subprocess.run(["zstd", "-dc"], input=body, stdout=subprocess.PIPE, check=True).stdout
                tf = tarfile.open(fileobj=io.BytesIO(raw))
            else:
                tf = tarfile.open(fileobj=io.BytesIO(body))
            with tf:
                tf.extractall(out)
            return
    raise RuntimeError("no data member in the .deb")


def ensure_audiveris() -> Optional[Path]:
    """The Audiveris launcher, downloading and unpacking the release if needed."""
    binary = audiveris_binary()
    if binary.exists():
        return binary
    if not downloads_allowed():
        return None
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        _log("automatic Audiveris download covers Linux x86_64 only: install it from "
             "https://github.com/Audiveris/audiveris/releases and set NOTELITE_BIN")
        return None
    url = _AUDIVERIS_URL.format(v=AUDIVERIS_VERSION, ubuntu=_ubuntu_release())
    root = data_dir() / "audiveris"
    try:
        with tempfile.TemporaryDirectory(prefix="digiscore_dl_") as tmp:
            deb = Path(tmp) / "audiveris.deb"
            _log(f"downloading Audiveris {AUDIVERIS_VERSION} (about 80 MB) to {root}")
            _download(url, deb)
            unpacked = Path(tmp) / "x"
            _extract_deb(deb, unpacked)
            src = unpacked / "opt" / "audiveris"
            if not (src / "bin" / "Audiveris").is_file():
                raise RuntimeError("the package has no bin/Audiveris")
            if root.exists():
                shutil.rmtree(root)
            shutil.copytree(src, root, symlinks=True)
        link = root / "bin" / "NoteLite"
        if not link.exists():
            link.symlink_to("Audiveris")
        return binary
    except Exception as e:
        _log(f"could not install Audiveris: {e}")
        return None


def ensure_all() -> bool:
    ok = ensure_audiveris() is not None
    ok = ensure_tessdata() is not None and ok
    if shutil.which("java") is None:
        _log("Java 17 or later is needed by Audiveris and was not found on PATH")
        ok = False
    return ok
