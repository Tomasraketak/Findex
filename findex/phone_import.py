"""
Import fotek a videí z telefonu připojeného kabelem (režim „Přenos souborů“), z karty fotoaparátu Sony
a z dronu DJI (Mini 2 SE, Mini 2/3/4, Mavic, Air — z microSD karty ve čtečce i přímo z dronu na USB-C).

Karta Sony (A6300 a další Alpha) má fotky a videa na různých místech, projde se celá:
- ``DCIM/100MSDCF`` (nebo ``DCIM/10060405`` podle data) — JPG a RAW ``.ARW``
- ``PRIVATE/M4ROOT/CLIP`` — videa XAVC S (4K i HD); ``M4ROOT/THMBNL`` jsou jen miniatury → vynechat
- ``PRIVATE/AVCHD/BDMV/STREAM`` — videa AVCHD (``.MTS``)
- ``MP_ROOT/100ANV01`` — videa MP4 (i menší kopie z Dual Video REC)

Karta dronu DJI (Mini 2 SE a podobné):
- ``DCIM/100MEDIA`` (příp. ``101MEDIA``, ``DJI_001``) — fotky JPG i RAW ``.DNG``, videa ``.MP4`` / ``.MOV``
  a doprovodné soubory ``.SRT`` s GPS telemetrií (zkopírují se k videu automaticky pro mapu)
- ``DCIM/PANORAMA`` a ``DCIM/HYPERLAPSE`` — jednotlivé snímky pro složení (nezaškrtnuté předem)
- ``MISC`` (``MISC/THM``, ``IDX``, ``LOG``, ``GIS``) a ``.LRF`` / ``.THM`` — miniatury a logy dronu → vynechat

Zásady:
- **Zdrojové zařízení i karta se jen čtou.** Žádná cesta kódu nic nemaže, nepřesouvá ani nepřejmenovává:
  ze souborových zdrojů se čte přes ``open(..., "rb")``, z MTP zařízení ve Windows jen kopíruje
  (``Folder.CopyHere`` v pomocném skriptu ``phone_mtp.ps1``).
- **Duplicity se nekopírují** (volba, výchozí zapnuto): soubor se porovná s celým cílovým
  diskem — nejdřív velikost, pak obsah (BLAKE2b). Soubor stejné velikosti se musí kvůli porovnání
  přenést do dočasné složky; když je obsahově shodný, smaže se jen tahle dočasná kopie. Soubory,
  které už jednou ze stejného zařízení přišly, Findex pozná podle historie importů bez přenášení.
- **Po kopírování** se nové soubory ještě jednou porovnají s celým diskem; nalezené duplicity se jen
  nabídnou ke smazání (smaže se vždy jen nová kopie a jen po potvrzení uživatelem).
- Hotový soubor se objeví v cílové složce až celý (kopíruje se do skryté dočasné složky na stejném disku
  a pak se jen přejmenuje).
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from findex.config import PHOTO_EXTENSIONS, RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS
from findex.db import FindexDB, format_bytes_human, utc_now_iso
from findex.metadata import parse_date_from_filename

logger = logging.getLogger(__name__)

PS_SCRIPT = Path(__file__).with_name("phone_mtp.ps1")
STAGING_DIR_NAME = ".findex-import-tmp"
MIN_FREE_BYTES = 200 * 1024 * 1024

# Složky, které se na cílovém disku při hledání duplicit neprocházejí (systém, programy, koš)
_DISK_SKIP_DIRS = {
    "system volume information", "windows", "program files", "program files (x86)", "programdata",
    "appdata", "node_modules", "__pycache__", "$recycle.bin", "recycler", "proc", "sys", "dev",
}

_DISK_EXTENSIONS = SUPPORTED_EXTENSIONS | RAW_EXTENSIONS

LAYOUTS = {"date": "Podle data (rok / rok-měsíc)", "phone": "Zachovat složky z telefonu"}

STAGE_LABELS = {
    "idle": "Připojte telefon",
    "connecting": "Připojuji se k telefonu…",
    "scanning": "Hledám fotky a videa v telefonu…",
    "ready": "Vyberte, co a kam zkopírovat",
    "locating": "Doplňuji polohy z telefonu…",
    "disk_scan": "Procházím cílový disk (kvůli duplicitám)…",
    "copying": "Kopíruji z telefonu…",
    "reconnecting": "Telefon se odpojil. Čekám, až se zase připojí…",
    "verifying": "Kontroluji duplicity na disku…",
    "indexing": "Spouštím indexaci nových souborů…",
    "done": "Hotovo",
    "stopped": "Zastaveno",
    "error": "Chyba",
}

# Totéž u fotoaparátu (karta v počítači nebo foťák na kabelu)
CAMERA_STAGE_LABELS = {
    "connecting": "Otevírám kartu fotoaparátu…",
    "scanning": "Hledám na kartě fotky a videa…",
    "copying": "Kopíruji z karty…",
    "reconnecting": "Fotoaparát se odpojil. Čekám, až se zase připojí…",
}
CAMERA_DEVICE = {"name": "Fotoaparát Sony", "storage": "Paměťová karta"}

# Totéž u dronu DJI (microSD karta ve čtečce nebo zapnutý dron přes USB-C)
DRONE_STAGE_LABELS = {
    "connecting": "Otevírám kartu / dron DJI…",
    "scanning": "Hledám na kartě fotky a videa z dronu…",
    "copying": "Kopíruji z dronu DJI…",
    "reconnecting": "Dron DJI se odpojil. Čekám, až se zase připojí…",
}
DRONE_DEVICE = {"name": "Dron DJI", "storage": "Paměťová karta"}

PS_ERRORS = {
    "DEVICE_NOT_FOUND": "Telefon nebyl nalezen — je připojený kabelem a odemčený?",
    "STORAGE_NOT_FOUND": "Úložiště telefonu nebylo nalezeno — odemkněte telefon a povolte přenos souborů.",
    "UNKNOWN_ITEM": "Soubor v telefonu už není dostupný (telefon se mezitím odpojil?).",
    "BAD_DESTINATION": "Cílová složka není dostupná.",
}


class PhoneImportError(RuntimeError):
    """Chyba importu s českou zprávou pro uživatele."""


class ImportStopped(RuntimeError):
    pass


def media_kind(name: str) -> Optional[str]:
    ext = Path(name).suffix.lower()
    if ext in PHOTO_EXTENSIONS or ext in RAW_EXTENSIONS:
        return "photo"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return None


def is_raw(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in RAW_EXTENSIONS


# Složky karty Sony, kde jsou z obrázků jen miniatury videí
_SONY_VIDEO_DIRS = {"m4root", "avchd", "mp_root", "avf_info"}
_SONY_TOP_DIRS = {"dcim", "private", "mp_root", "m4root"}

# Složky a znaky microSD karty dronu DJI (Mini 2 SE, Mini 2/3/4, Mavic, Air…)
_DJI_TOP_DIRS = {"dcim", "misc"}
_DJI_MEDIA_DIR_RE = re.compile(r"^(?:\d{3}media|dji_\d{3})$", re.I)
_DJI_NUMBERED_DIR_RE = re.compile(r"^dji_\d{3}$", re.I)
_DJI_MISC_MARKERS = {"thm", "idx", "gis", "log"}


def wanted_file(rel_path: str, raw: bool, drone: bool = False) -> bool:
    """Fotka nebo video, které se má nabídnout ke kopírování (``raw``: i RAW z fotoaparátu nebo dronu)."""
    parts = rel_path.lower().split("/")
    if parts[-1].startswith("."):
        return False
    if drone and parts[0] == "misc":
        return False
    if "misc" in parts[:-1] and "thm" in parts[:-1]:
        return False
    kind = media_kind(parts[-1])
    if kind is None or (is_raw(parts[-1]) and not raw):
        return False
    return kind == "video" or not _SONY_VIDEO_DIRS.intersection(parts[:-1])


def _subdir(base: Path, *names: str) -> Optional[Path]:
    """Podsložka bez ohledu na velikost písmen (mimo Windows na ní záleží)."""
    cur = base
    for name in names:
        try:
            with os.scandir(cur) as it:
                hit = next((e.path for e in it if e.name.lower() == name and e.is_dir()), None)
        except OSError:
            return None
        if hit is None:
            return None
        cur = Path(hit)
    return cur


def is_sony_card(root: Path | str) -> bool:
    root = Path(root)
    if any(_subdir(root, *p) for p in (("private", "m4root"), ("private", "avchd"), ("m4root",), ("mp_root",))):
        return True
    dcim = _subdir(root, "dcim")
    try:
        return dcim is not None and any(re.fullmatch(r"\d{3}msdcf", n, re.I) for n in os.listdir(dcim))
    except OSError:
        return False


def sony_card_root(path: Path | str) -> Path:
    """Kořen karty, i když uživatel vybral složku uvnitř (``E:\\DCIM``, ``E:\\PRIVATE\\M4ROOT\\CLIP``)."""
    p = Path(os.path.abspath(path))
    for cand in reversed((p, *p.parents)):  # od kořene: i PRIVATE sama vypadá jako karta
        inside = cand == p or p.relative_to(cand).parts[0].lower() in _SONY_TOP_DIRS
        if inside and is_sony_card(cand):
            return cand
    return p


def _has_dji_files(folder: Path, limit: int = 200) -> bool:
    try:
        with os.scandir(folder) as it:
            for i, e in enumerate(it):
                if i >= limit:
                    break
                low = e.name.lower()
                if e.is_file(follow_symlinks=False) and (low.startswith("dji_") or low.endswith((".lrf", ".srt"))):
                    return True
    except OSError:
        return False
    return False


def is_dji_card(root: Path | str) -> bool:
    """Karta z dronu DJI (Mini 2 SE, Mini 2/3/4, Mavic, Air…) — ve čtečce i přímo v dronu na USB-C."""
    root = Path(root)
    if is_sony_card(root):
        return False
    dcim = _subdir(root, "dcim")
    if dcim is None:
        return False
    misc = _subdir(root, "misc")
    has_misc = misc is not None
    try:
        with os.scandir(dcim) as it:
            names_low = {e.name.lower(): Path(e.path) for e in it if e.is_dir(follow_symlinks=False)}
    except OSError:
        return False
    if any(_DJI_NUMBERED_DIR_RE.fullmatch(n) for n in names_low):
        return True
    media_dirs = [p for n, p in names_low.items() if _DJI_MEDIA_DIR_RE.fullmatch(n)]
    if media_dirs:
        if has_misc or "panorama" in names_low or "hyperlapse" in names_low:
            return True
        if any(_has_dji_files(p) for p in media_dirs):
            return True
    if "panorama" in names_low and has_misc:
        return True
    if misc is not None:
        try:
            if any(n.lower() in _DJI_MISC_MARKERS for n in os.listdir(misc)):
                return True
        except OSError:
            pass
    return False


def dji_card_root(path: Path | str) -> Path:
    """Kořen karty dronu DJI, i když uživatel vybral složku uvnitř (``E:\\DCIM``, ``E:\\DCIM\\100MEDIA``)."""
    p = Path(os.path.abspath(path))
    for cand in reversed((p, *p.parents)):
        inside = cand == p or p.relative_to(cand).parts[0].lower() in _DJI_TOP_DIRS
        if inside and is_dji_card(cand):
            return cand
    return p


def camera_folder_info(folder: str) -> Tuple[str, bool]:
    """Složka karty Sony → (popis, vybrat rovnou?)."""
    low = f"/{folder.lower()}/"
    if "/m4root/sub/" in low:
        return "náhledové kopie videí (proxy)", False
    if "/m4root/" in low:
        return "videa XAVC S (4K / HD)", True
    if "/avchd/" in low:
        return "videa AVCHD", True
    if "/mp_root/" in low:
        return "videa MP4 (u Dual Video REC menší kopie)", True
    return ("fotky", True) if low.startswith("/dcim/") else ("", True)


def drone_folder_info(folder: str) -> Tuple[str, bool]:
    """Složka karty dronu DJI → (popis, vybrat rovnou?)."""
    low = f"/{folder.lower()}/"
    if "/panorama/" in low:
        return "jednotlivé snímky pro složení panoramatu", False
    if "/hyperlapse/" in low:
        return "jednotlivé snímky pro hyperlapse", False
    if re.search(r"/dcim/(?:\d{3}media|dji_\d{3})/", low):
        return "fotky (JPG / DNG) a videa z dronu", True
    return ("fotky a videa z dronu", True) if low.startswith("/dcim/") else ("", True)


def skip_phone_dir(rel_dir: str) -> bool:
    """Složky telefonu, které se neimportují: skryté (.thumbnails, .trashed…) a data aplikací."""
    parts = [p for p in rel_dir.replace("\\", "/").split("/") if p]
    if any(p.startswith(".") for p in parts):
        return True
    low = "/".join(parts).lower()
    return low in ("android/data", "android/obb") or low.startswith(("android/data/", "android/obb/"))


def copy_priority(rel_path: str) -> int:
    low = rel_path.lower()
    if low.startswith("dcim/"):
        return 0
    if low.startswith(("pictures/", "movies/", "photos/", "camera/")):
        return 1
    return 2


@dataclass
class PhoneFile:
    key: str  # identifikátor pro backend (relativní cesta / id položky v PowerShellu)
    rel_path: str  # cesta v úložišti telefonu, s lomítky
    size: int  # -1 = neznámá
    mtime: float  # 0 = neznámý

    @property
    def name(self) -> str:
        return self.rel_path.rsplit("/", 1)[-1]

    @property
    def folder(self) -> str:
        return self.rel_path.rsplit("/", 1)[0] if "/" in self.rel_path else ""


def _safe_name(name: str) -> str:
    bad = '<>:"/\\|?*'
    out = "".join("_" if (c in bad or ord(c) < 32) else c for c in name).strip().rstrip(".")
    return out or "soubor"


# ---------------------------------------------------------------------------
# Hashování (s keší — kandidáti na disku se hashují jen jednou za import)
# ---------------------------------------------------------------------------

def partial_hash(path: Path, chunk: int = 64 * 1024) -> str:
    size = path.stat().st_size
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()


def full_hash(path: Path, stop: Optional[threading.Event] = None) -> str:
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as f:
        while True:
            if stop is not None and stop.is_set():
                raise ImportStopped()
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class HashCache:
    def __init__(self) -> None:
        self._partial: Dict[str, str] = {}
        self._full: Dict[str, str] = {}

    def forget(self, path: Path) -> None:
        self._partial.pop(str(path), None)
        self._full.pop(str(path), None)

    def same_content(self, a: Path, b: Path, stop: Optional[threading.Event] = None) -> bool:
        try:
            if a.stat().st_size != b.stat().st_size:
                return False
            if self.partial(a) != self.partial(b):
                return False
            return self.full(a, stop) == self.full(b, stop)
        except OSError:
            return False

    def partial(self, p: Path) -> str:
        k = str(p)
        if k not in self._partial:
            self._partial[k] = partial_hash(p)
        return self._partial[k]

    def full(self, p: Path, stop: Optional[threading.Event] = None) -> str:
        k = str(p)
        if k not in self._full:
            self._full[k] = full_hash(p, stop)
        return self._full[k]


# ---------------------------------------------------------------------------
# Cílový disk: kořen disku a rejstřík médií podle velikosti
# ---------------------------------------------------------------------------

def disk_scan_root(dest: Path) -> Path:
    """Kořen disku, na kterém leží cílová složka (Windows: E:\\, jinde přípojný bod)."""
    p = Path(os.path.abspath(dest))
    if os.name == "nt":
        return Path(p.anchor or str(p))
    cur = p
    while not os.path.ismount(cur) and cur.parent != cur:
        cur = cur.parent
    if str(cur) == "/":
        # Na Linuxu/macOS nechceme procházet celý systém — stačí domovská složka nebo cíl
        home = Path.home()
        try:
            p.relative_to(home)
            return home
        except ValueError:
            return p
    return cur


class DiskIndex:
    """Velikost → soubory na cílovém disku (jen foto/video přípony)."""

    def __init__(self) -> None:
        self.by_size: Dict[int, List[Path]] = {}
        self.files = 0
        self.root: Optional[Path] = None
        self._lock = threading.Lock()

    def add(self, path: Path, size: int) -> None:
        with self._lock:
            self.by_size.setdefault(int(size), []).append(path)
            self.files += 1

    def remove(self, path: Path, size: int) -> None:
        with self._lock:
            lst = self.by_size.get(int(size)) or []
            self.by_size[int(size)] = [p for p in lst if p != path]

    def candidates(self, size: int) -> List[Path]:
        with self._lock:
            return list(self.by_size.get(int(size)) or [])

    def scan(
        self,
        root: Path,
        skip: Iterable[Path] = (),
        stop: Optional[threading.Event] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self.root = root
        skip_set = {os.path.normcase(os.path.abspath(p)) for p in skip}
        stack = [str(root)]
        dirs = 0
        while stack:
            if stop is not None and stop.is_set():
                raise ImportStopped()
            d = stack.pop()
            dirs += 1
            try:
                with os.scandir(d) as it:
                    for e in it:
                        name = e.name
                        try:
                            if e.is_dir(follow_symlinks=False):
                                low = name.lower()
                                if name.startswith((".", "$")) or low in _DISK_SKIP_DIRS:
                                    continue
                                full = os.path.normcase(os.path.abspath(e.path))
                                if full in skip_set:
                                    continue
                                stack.append(e.path)
                            elif e.is_file(follow_symlinks=False):
                                if os.path.splitext(name)[1].lower() in _DISK_EXTENSIONS:
                                    self.add(Path(e.path), e.stat(follow_symlinks=False).st_size)
                        except OSError:
                            continue
            except OSError:
                continue
            if progress is not None and dirs % 50 == 0:
                progress(dirs, self.files)
        if progress is not None:
            progress(dirs, self.files)


# ---------------------------------------------------------------------------
# Zdroje: souborový (SD karta, telefon jako disk, gvfs na Linuxu) a MTP ve Windows
# ---------------------------------------------------------------------------

class FsBackend:
    """Složka / disk / úložiště telefonu dostupné jako běžná cesta. Jen čtení."""

    kind = "fs"

    def __init__(self, root: Path | str, camera: bool = False, drone: bool = False) -> None:
        self.root = Path(root)
        self.camera = camera
        self.drone = drone
        self.sidecars: Dict[str, str] = {}  # lower(rel bez přípony) → relativní cesta k .SRT
        if not self.root.is_dir():
            raise PhoneImportError(f"Složka „{root}“ není dostupná.")

    def scan(self, stop: threading.Event, progress: Callable[[int, int], None]) -> List[PhoneFile]:
        out: List[PhoneFile] = []
        self.sidecars = {}
        stack: List[Tuple[str, str]] = [(str(self.root), "")]
        dirs = 0
        raw = self.camera or self.drone
        while stack:
            if stop.is_set():
                raise ImportStopped()
            d, rel = stack.pop()
            dirs += 1
            try:
                with os.scandir(d) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                child_rel = f"{rel}/{e.name}" if rel else e.name
                try:
                    if e.is_dir(follow_symlinks=False):
                        if self.drone and child_rel.lower() == "misc":
                            continue
                        if not skip_phone_dir(child_rel):
                            stack.append((e.path, child_rel))
                    elif e.is_file(follow_symlinks=False):
                        if self.drone and e.name.lower().endswith(".srt") and not e.name.startswith("."):
                            self.sidecars[os.path.splitext(child_rel)[0].lower()] = child_rel
                            continue
                        if not wanted_file(child_rel, raw=raw, drone=self.drone):
                            continue
                        st = e.stat(follow_symlinks=False)
                        out.append(PhoneFile(key=child_rel, rel_path=child_rel, size=int(st.st_size), mtime=float(st.st_mtime)))
                except OSError:
                    continue
            if dirs % 25 == 0:
                progress(dirs, len(out))
        progress(dirs, len(out))
        return out

    def fetch(self, f: PhoneFile, staging: Path, stop: threading.Event, on_bytes: Callable[[int], None]) -> Path:
        src = self.root / f.rel_path
        staging.mkdir(parents=True, exist_ok=True)
        dst = staging / _safe_name(f.name)
        done = 0
        try:
            with open(src, "rb") as fi, open(dst, "wb") as fo:  # zdroj jen pro čtení
                while True:
                    if stop.is_set():
                        raise ImportStopped()
                    buf = fi.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fo.write(buf)
                    done += len(buf)
                    on_bytes(done)
                if self.camera or self.drone:  # kartu uživatel po importu nejspíš naformátuje → data opravdu na disk
                    fo.flush()
                    os.fsync(fo.fileno())
        except ImportStopped:
            _unlink_quiet(dst)
            raise
        except OSError as exc:
            _unlink_quiet(dst)
            raise PhoneImportError(f"Nepodařilo se přečíst {f.rel_path}: {exc}") from exc
        if f.size >= 0 and done != f.size:
            _unlink_quiet(dst)
            raise PhoneImportError(f"Soubor {f.rel_path} se nezkopíroval celý ({done} z {f.size} B).")
        return dst

    def has_sidecar(self, f: PhoneFile) -> bool:
        return self.drone and os.path.splitext(f.rel_path)[0].lower() in self.sidecars

    def copy_sidecar(self, f: PhoneFile, video_target: Path, staging: Path, stop: threading.Event) -> Optional[Path]:
        """Zkopíruje k videu doprovodný DJI ``.SRT`` soubor s GPS telemetrií (přejmenuje ho podle cílového videa)."""
        if not self.drone or media_kind(f.name) != "video":
            return None
        side_rel = self.sidecars.get(os.path.splitext(f.rel_path)[0].lower())
        if not side_rel:
            return None
        src = self.root / side_rel
        if not src.is_file():
            return None
        dst_final = video_target.with_suffix(Path(side_rel).suffix)
        if dst_final.exists():
            return None
        staging.mkdir(parents=True, exist_ok=True)
        tmp = staging / _safe_name(dst_final.name)
        try:
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                while True:
                    if stop.is_set():
                        raise ImportStopped()
                    buf = fi.read(1024 * 1024)
                    if not buf:
                        break
                    fo.write(buf)
                fo.flush()
                os.fsync(fo.fileno())
            os.replace(tmp, dst_final)
            try:
                st = src.stat()
                os.utime(dst_final, (st.st_mtime, st.st_mtime))
            except OSError:
                pass
            return dst_final
        except ImportStopped:
            _unlink_quiet(tmp)
            raise
        except OSError:
            _unlink_quiet(tmp)
            return None

    def close(self) -> None:
        pass


class PsHelper:
    """Dlouho běžící ``phone_mtp.ps1`` — JSON řádky na stdin/stdout."""

    def __init__(self, cmd: Optional[List[str]] = None, start_timeout: float = 45.0) -> None:
        if cmd is None:
            exe = shutil.which("powershell") or shutil.which("powershell.exe") or "powershell.exe"
            cmd = [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-STA", "-File", str(PS_SCRIPT)]
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=flags, bufsize=0,
            )
        except OSError as exc:
            raise PhoneImportError(f"Nepodařilo se spustit PowerShell pro čtení telefonu: {exc}") from exc
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr: List[str] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._read_out, daemon=True, name="findex-mtp-out").start()
        threading.Thread(target=self._read_err, daemon=True, name="findex-mtp-err").start()
        first = self._next(start_timeout)
        if not first.get("ready"):
            raise PhoneImportError("Pomocník pro čtení telefonu se nespustil." + self._err_tail())

    def _read_out(self) -> None:
        assert self.proc.stdout is not None
        for raw in iter(self.proc.stdout.readline, b""):
            self._lines.put(raw.decode("utf-8", "replace").strip())
        self._lines.put(None)

    def _read_err(self) -> None:
        assert self.proc.stderr is not None
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line:
                self._stderr.append(line)
                del self._stderr[:-20]

    def _err_tail(self) -> str:
        return (" " + " | ".join(self._stderr[-3:])) if self._stderr else ""

    def _next(self, timeout: float) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise PhoneImportError("Telefon neodpovídá (vypršel čas). Je odemčený a v režimu Přenos souborů?")
            try:
                line = self._lines.get(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if line is None:
                # Výstup se zavře o chvilku dřív, než proces skončí: počkat na něj a konec si pamatovat. Další příkaz
                # by se jinak ještě zapsal a minutu čekal na odpověď, která už nepřijde.
                self._lines.put(None)
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                raise PhoneImportError("Pomocník pro čtení telefonu skončil." + self._err_tail())
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                logger.debug("MTP helper: %s", line)
                continue
            if isinstance(msg, dict):
                return msg

    def request(
        self,
        payload: Dict[str, Any],
        on_message: Optional[Callable[[Dict[str, Any]], None]] = None,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        """Pošle příkaz a čeká na zprávu s ``done``. ``timeout`` platí mezi dvěma zprávami."""
        with self._lock:
            assert self.proc.stdin is not None
            try:
                self.proc.stdin.write((json.dumps(payload, ensure_ascii=True) + "\n").encode("ascii"))
                self.proc.stdin.flush()
            except OSError as exc:
                raise PhoneImportError("Spojení s telefonem se přerušilo." + self._err_tail()) from exc
            while True:
                msg = self._next(timeout)
                if msg.get("done"):
                    err = msg.get("error")
                    if err:
                        raise PhoneImportError(PS_ERRORS.get(str(err), f"Chyba při čtení telefonu: {err}"))
                    return msg
                if on_message is not None:
                    on_message(msg)

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.request({"cmd": "quit"}, timeout=5)
                except Exception:
                    pass
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


class MtpBackend:
    """Telefon připojený kabelem ve Windows (MTP) — čtení přes Průzkumník (``phone_mtp.ps1``)."""

    kind = "mtp"

    def __init__(self, device_path: str, device_name: str, storage: str, helper: Optional[PsHelper] = None,
                 camera: bool = False, drone: bool = False) -> None:
        self.camera = camera
        self.drone = drone
        self.device_path = device_path
        self.device_name = device_name
        self.storage = storage
        self.helper = helper or PsHelper()
        self.stall_timeout = 60.0
        # iPhone při přenosu převádí formáty, takže velikost neodpovídá; jinde menší soubor = nedokončený
        self.exact_size = not re.search(r"iphone|ipad|apple", device_name, re.I)
        self.incomplete: List[Dict[str, Any]] = []  # složky, které telefon nevydal celé
        self.sidecars: Dict[str, PhoneFile] = {}  # lower(rel bez přípony) → .SRT v MTP zařízení

    def scan(self, stop: threading.Event, progress: Callable[[int, int], None],
             known: Optional[Dict[str, Tuple[int, float]]] = None, only: Optional[List[str]] = None) -> List[PhoneFile]:
        """``known``: soubory, u kterých se velikost a datum nečtou znovu. ``only``: projít jen tyto složky."""
        out: List[PhoneFile] = []
        known = known or {}
        self.incomplete = []
        self.sidecars = {}
        raw = self.camera or self.drone

        def on_msg(msg: Dict[str, Any]) -> None:
            if stop.is_set():
                raise ImportStopped()
            if msg.get("bad") is not None and not skip_phone_dir(str(msg["bad"])):
                self.incomplete.append({"folder": str(msg["bad"]), "got": int(msg.get("got") or 0),
                                        "expect": int(msg.get("expect") or 0)})
            for f in _as_list(msg.get("f")):
                rel = str(f.get("p") or "")
                if not rel or skip_phone_dir(rel.rsplit("/", 1)[0] if "/" in rel else ""):
                    continue
                if self.drone and rel.lower().endswith(".srt") and not rel.lower().startswith("misc/"):
                    self.sidecars[os.path.splitext(rel)[0].lower()] = PhoneFile(
                        key=str(f.get("i")), rel_path=rel,
                        size=int(f.get("s") if f.get("s") is not None else -1), mtime=float(f.get("t") or 0),
                    )
                    continue
                if not wanted_file(rel, raw=raw, drone=self.drone):
                    continue
                if f.get("k") and rel in known:
                    out.append(PhoneFile(key=str(f.get("i")), rel_path=rel, size=known[rel][0], mtime=known[rel][1]))
                    continue
                out.append(PhoneFile(key=str(f.get("i")), rel_path=rel, size=int(f.get("s") if f.get("s") is not None else -1),
                                     mtime=float(f.get("t") or 0)))
            progress(int(msg.get("dirs") or 0), len(out))

        exts = _DISK_EXTENSIONS | ({".srt"} if self.drone else set()) if raw else SUPPORTED_EXTENSIONS
        cmd: Dict[str, Any] = {"cmd": "scan", "device": self.device_path, "device_name": self.device_name,
                               "storage": self.storage, "exts": sorted(exts)}
        if only is not None:
            cmd["only"] = sorted(set(only))
        list_file: Optional[Path] = None
        try:
            if known:  # seznam jde souborem: starý PowerShell nepřečte JSON větší než 2 MB
                fd, tmp_name = tempfile.mkstemp(prefix="findex-telefon-", suffix=".txt")
                list_file = Path(tmp_name)
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fo:
                    fo.write("\n".join(known))
                cmd["known_file"] = str(list_file)
            self.helper.request(cmd, on_message=on_msg, timeout=600.0)
        finally:
            if list_file is not None:
                _unlink_quiet(list_file)
        return out

    def fetch(self, f: PhoneFile, staging: Path, stop: threading.Event, on_bytes: Callable[[int], None]) -> Path:
        staging.mkdir(parents=True, exist_ok=True)
        for old in staging.iterdir():
            _unlink_quiet(old)
        self.helper.request({"cmd": "copy", "id": f.key, "dest": str(staging)}, timeout=60.0)
        last_size = -1
        last_change = time.monotonic()
        while True:
            if stop.is_set():
                _wait_and_clear(staging)
                raise ImportStopped()
            files = [p for p in staging.iterdir() if p.is_file() and not p.name.startswith("~")]
            if files:
                p = max(files, key=lambda x: x.stat().st_size)
                try:
                    sz = p.stat().st_size
                except OSError:
                    sz = -1
                now = time.monotonic()
                if sz != last_size:
                    last_size, last_change = sz, now
                    on_bytes(max(0, sz))
                partial = self.exact_size and 0 <= sz < f.size  # telefon se zasekl uprostřed souboru
                complete = (f.size >= 0 and sz == f.size) or (now - last_change >= 2.0 and sz > 0 and not partial)
                if complete:
                    # Windows: soubor, který kopírování ještě drží otevřený, nejde přejmenovat
                    done_path = p.with_name(p.name + ".done")
                    try:
                        os.replace(p, done_path)
                        final = p
                        os.replace(done_path, final)
                        return final
                    except OSError:
                        pass
            # Windows si u velkých souborů někdy hned vyhradí celou velikost — limit podle velikosti
            limit = max(self.stall_timeout, max(0, f.size) / (2 * 1024 * 1024) + 30)
            if time.monotonic() - last_change > limit:
                raise PhoneImportError(f"Kopírování {f.rel_path} se zastavilo — telefon se možná odpojil nebo zamkl.")
            time.sleep(0.1)

    def has_sidecar(self, f: PhoneFile) -> bool:
        return self.drone and os.path.splitext(f.rel_path)[0].lower() in self.sidecars

    def copy_sidecar(self, f: PhoneFile, video_target: Path, staging: Path, stop: threading.Event) -> Optional[Path]:
        if not self.drone or media_kind(f.name) != "video":
            return None
        side = self.sidecars.get(os.path.splitext(f.rel_path)[0].lower())
        if side is None:
            return None
        dst_final = video_target.with_suffix(Path(side.name).suffix)
        if dst_final.exists():
            return None
        try:
            staged = self.fetch(side, staging, stop, lambda _n: None)
            os.replace(staged, dst_final)
            if side.mtime > 0:
                try:
                    os.utime(dst_final, (side.mtime, side.mtime))
                except OSError:
                    pass
            return dst_final
        except ImportStopped:
            raise
        except Exception:
            return None

    def close(self) -> None:
        self.helper.close()


@contextlib.contextmanager
def keep_awake() -> Any:
    """Windows: počítač během čtení z telefonu neusne (uspání telefon odpojí). Displej zhasnout může."""
    k32 = None
    if os.name == "nt":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception as exc:  # noqa: BLE001
            logger.debug("Uspání nejde potlačit: %s", exc)
            k32 = None
    try:
        yield
    finally:
        if k32 is not None:
            k32.SetThreadExecutionState(0x80000000)


def group_folders(paths: Iterable[str]) -> List[Dict[str, Any]]:
    """Soubory → nejhlubší společné složky pod kořenem disku (``E:\\Zaloha\\Telefon`` · 3 210 souborů)."""
    groups: Dict[Tuple[str, ...], List[str]] = {}
    for p in paths:
        parent = Path(p).parent
        groups.setdefault(tuple(os.path.normcase(x) for x in parent.parts[:2]), []).append(str(parent))
    out = [{"folder": os.path.commonpath(v), "files": len(v)} for v in groups.values()]
    return sorted(out, key=lambda g: -g["files"])


def _path_inside(child: Path, parent: Path) -> bool:
    try:
        Path(os.path.abspath(child)).relative_to(Path(os.path.abspath(parent)))
        return True
    except ValueError:
        return False


def _unlink_quiet(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


def _wait_and_clear(d: Path, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        left = False
        for p in list(d.iterdir()) if d.is_dir() else []:
            try:
                p.unlink()
            except OSError:
                left = True
        if not left:
            return
        time.sleep(0.2)


# ---------------------------------------------------------------------------
# Hledání připojených telefonů
# ---------------------------------------------------------------------------

def _windows_drives() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        import ctypes

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        mask = k32.GetLogicalDrives()
        sys_drive = (os.environ.get("SystemDrive") or "C:").upper()[:2]
        for i in range(26):
            if not mask & (1 << i):
                continue
            letter = f"{chr(65 + i)}:"
            root = letter + "\\"
            dtype = k32.GetDriveTypeW(ctypes.c_wchar_p(root))
            if dtype not in (2, 3) or letter == sys_drive:  # 2 = vyměnitelný, 3 = pevný
                continue
            label_buf = ctypes.create_unicode_buffer(261)
            k32.GetVolumeInformationW(ctypes.c_wchar_p(root), label_buf, 261, None, None, None, None, 0)
            has_dcim = os.path.isdir(os.path.join(root, "DCIM"))
            sony = is_sony_card(root)
            dji = False if sony else is_dji_card(root)
            if dtype == 2 or has_dcim or sony or dji:
                out.append({
                    "root": root, "label": label_buf.value, "dcim": has_dcim,
                    "removable": dtype == 2, "sony": sony, "dji": dji,
                })
    except Exception as exc:  # noqa: BLE001
        logger.debug("Výpis disků selhal: %s", exc)
    return out


def _posix_candidates() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    uid = os.getuid() if hasattr(os, "getuid") else 0
    gvfs = Path(f"/run/user/{uid}/gvfs")
    if gvfs.is_dir():
        for dev in sorted(gvfs.iterdir()):
            if dev.name.startswith(("mtp:", "gphoto2:")):
                storages = [s for s in sorted(dev.iterdir()) if s.is_dir()] if dev.is_dir() else []
                name = dev.name.split("=", 1)[-1].replace("_", " ")
                sony = bool(_CAMERA_NAME.search(name))
                dji = (not sony) and bool(_DRONE_NAME.search(name))
                out.append({"name": name, "path": str(dev), "sony": sony, "dji": dji,
                            "storages": [{"id": str(s), "name": s.name} for s in storages]})
    user = os.environ.get("USER") or ""
    for base in (Path("/media") / user, Path("/run/media") / user, Path("/Volumes")):
        if not base.is_dir():
            continue
        for vol in sorted(base.iterdir()):
            sony = is_sony_card(vol)
            dji = False if sony else is_dji_card(vol)
            if sony or dji or (vol / "DCIM").is_dir():
                out.append({"name": vol.name, "path": str(vol),
                            "storages": [{"id": str(vol), "name": "Celý disk"}], "sony": sony, "dji": dji})
    return out


_CAMERA_NAME = re.compile(r"\b(ILCE|ILCA|ILME|DSC|ZV)-", re.I)  # telefony Sony Xperia sem nepatří
# Bez samotného „Mini/Air/Neo/Flip“ — to mají i telefony (iPhone mini, Galaxy Z Flip, Moto Edge Neo)
_DRONE_NAME = re.compile(r"\b(?:DJI|MAVIC|AVATA|PHANTOM|MINI\s*2\s*SE|FC7303|FC3582|FC8482)\b", re.I)


def list_devices(helper_factory: Optional[Callable[[], PsHelper]] = None) -> Dict[str, Any]:
    """Telefony, fotoaparáty, drony a karty, ze kterých jde importovat."""
    devices: List[Dict[str, Any]] = []
    notes: List[str] = []
    if os.name == "nt" or helper_factory is not None:
        helper = None
        try:
            helper = (helper_factory or PsHelper)()
            res = helper.request({"cmd": "devices"}, timeout=60)
            for d in _as_list(res.get("devices")):
                storages = [s for s in _as_list(d.get("storages")) if isinstance(s, dict)]
                dev_name = str(d.get("name") or "Telefon")
                is_cam = bool(_CAMERA_NAME.search(dev_name))
                is_drn = (not is_cam) and bool(_DRONE_NAME.search(dev_name))
                devices.append({
                    "id": "mtp:" + str(d.get("path") or ""),
                    "kind": "mtp",
                    "name": dev_name,
                    "detail": "Dron DJI (USB)" if is_drn else str(d.get("type") or "Telefon / přenosné zařízení"),
                    "device_path": str(d.get("path") or ""),
                    "camera": is_cam,
                    "drone": is_drn,
                    "mode": "camera" if is_cam else ("drone" if is_drn else "phone"),
                    "locked": not storages,
                    "storages": [{"id": str(s.get("name") or ""), "name": str(s.get("name") or "")} for s in storages],
                })
        except PhoneImportError as exc:
            notes.append(str(exc))
        finally:
            if helper is not None:
                helper.close()
    if os.name == "nt":
        for drv in _windows_drives():
            label = drv["label"] or ("Vyměnitelný disk" if drv["removable"] else "Disk")
            if drv["sony"]:
                detail = "Karta z fotoaparátu Sony"
            elif drv["dji"]:
                detail = "Karta / dron DJI (Mini 2 SE…)"
            else:
                detail = "Paměťová karta / telefon jako disk" + (" · složka DCIM" if drv["dcim"] else "")
            devices.append({
                "id": "fs:" + drv["root"], "kind": "fs", "name": f"{label} ({drv['root'][:2]})",
                "detail": detail,
                "camera": drv["sony"],
                "drone": drv["dji"],
                "mode": "camera" if drv["sony"] else ("drone" if drv["dji"] else "phone"),
                "locked": False, "storages": [{"id": drv["root"], "name": "Celý disk"}],
            })
    else:
        for c in _posix_candidates():
            sony, dji = bool(c.get("sony")), bool(c.get("dji"))
            if sony:
                detail = f"Karta z fotoaparátu Sony · {c['path']}"
            elif dji:
                detail = f"Karta / dron DJI · {c['path']}"
            else:
                detail = c["path"]
            devices.append({"id": "fs:" + c["path"], "kind": "fs", "name": c["name"],
                            "detail": detail, "camera": sony, "drone": dji,
                            "mode": "camera" if sony else ("drone" if dji else "phone"),
                            "locked": not c["storages"], "storages": c["storages"]})
    return {"devices": devices, "notes": notes}


# ---------------------------------------------------------------------------
# Databáze: historie importů (kvůli duplicitám a opakovaným importům)
# ---------------------------------------------------------------------------

IMPORT_SCHEMA = """
CREATE TABLE IF NOT EXISTS phone_imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    device TEXT NOT NULL DEFAULT '',
    storage TEXT NOT NULL DEFAULT '',
    dest_root TEXT NOT NULL DEFAULT '',
    layout TEXT NOT NULL DEFAULT 'date',
    skip_duplicates INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'running',
    message TEXT NOT NULL DEFAULT '',
    stats_json TEXT NOT NULL DEFAULT '{}',
    source_id INTEGER
);
CREATE TABLE IF NOT EXISTS phone_import_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id INTEGER NOT NULL REFERENCES phone_imports(id) ON DELETE CASCADE,
    device_key TEXT NOT NULL,
    phone_path TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT -1,
    mtime REAL NOT NULL DEFAULT 0,
    dest_path TEXT,
    status TEXT NOT NULL,
    dup_of TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_pif_device_path ON phone_import_files(device_key, phone_path);
CREATE INDEX IF NOT EXISTS idx_pif_import ON phone_import_files(import_id, status);
"""


RESUMABLE_STATUSES = ("interrupted", "stopped", "error")


def ensure_schema(db: FindexDB) -> None:
    with db.transaction() as conn:
        conn.executescript(IMPORT_SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(phone_imports)").fetchall()}
        if "folders_json" not in cols:
            # Vybrané složky z telefonu (NULL = všechny) — kvůli „Pokračovat v importu“
            conn.execute("ALTER TABLE phone_imports ADD COLUMN folders_json TEXT")


def recover_interrupted(db: FindexDB) -> int:
    """
    Po pádu nebo zavření Findexu uprostřed importu: import označí jako přerušený a uklidí jeho
    rozkopírované dočasné soubory (jen ve skryté ``.findex-import-tmp/<id>`` — nic jiného).
    Hotové soubory zůstávají a díky záznamům v ``phone_import_files`` se příště přeskočí.
    """
    ensure_schema(db)
    with db.transaction() as conn:
        rows = conn.execute("SELECT id, dest_root FROM phone_imports WHERE status='running'").fetchall()
        for r in rows:
            n = conn.execute(
                "SELECT COUNT(*) FROM phone_import_files WHERE import_id=? AND status='copied'", (int(r["id"]),)
            ).fetchone()[0]
            conn.execute(
                "UPDATE phone_imports SET status='interrupted', finished_at=?, message=?, stats_json=? WHERE id=?",
                (utc_now_iso(), "Import se přerušil (odpojené zařízení nebo zavřený Findex). Co se zkopírovalo, zůstává.",
                 json.dumps({"copied": int(n)}), int(r["id"])),
            )
    for r in rows:
        if not r["dest_root"]:
            continue
        staging = Path(str(r["dest_root"])) / STAGING_DIR_NAME / str(int(r["id"]))
        try:
            if staging.is_dir():
                for f in staging.iterdir():
                    if f.is_file() or f.is_symlink():
                        _unlink_quiet(f)
                for d in (staging, staging.parent):
                    try:
                        d.rmdir()
                    except OSError:
                        pass
        except OSError as exc:
            logger.warning("Úklid dočasné složky importu selhal: %s", exc)
    return len(rows)


def list_imports(db: FindexDB, limit: int = 20) -> List[Dict[str, Any]]:
    ensure_schema(db)
    conn = db._get_conn()
    rows = conn.execute("SELECT * FROM phone_imports ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["stats"] = json.loads(d.pop("stats_json") or "{}")
        d["duplicates_offered"] = conn.execute(
            "SELECT COUNT(*) FROM phone_import_files WHERE import_id=? AND status='copied' AND dup_of IS NOT NULL",
            (d["id"],),
        ).fetchone()[0]
        out.append(d)
    return out


def _display_rel(path: Optional[str], root: str) -> str:
    """Cesta pro zobrazení: uvnitř cílové složky relativně, jinak celá."""
    if not path:
        return ""
    try:
        return Path(path).relative_to(Path(root)).as_posix()
    except ValueError:
        return str(path)


def import_duplicates(db: FindexDB, import_id: int) -> Dict[str, Any]:
    """Nové kopie, které obsahem odpovídají souboru, který už na disku byl — nabídka ke smazání."""
    ensure_schema(db)
    conn = db._get_conn()
    imp = conn.execute("SELECT * FROM phone_imports WHERE id=?", (int(import_id),)).fetchone()
    if imp is None:
        raise KeyError(import_id)
    rows = conn.execute(
        "SELECT id, phone_path, dest_path, dup_of, size FROM phone_import_files "
        "WHERE import_id=? AND status='copied' AND dup_of IS NOT NULL ORDER BY dest_path",
        (int(import_id),),
    ).fetchall()
    items = []
    total = 0
    for r in rows:
        d = dict(r)
        d["exists"] = bool(d["dest_path"]) and Path(d["dest_path"]).is_file()
        d["dup_exists"] = bool(d["dup_of"]) and Path(d["dup_of"]).is_file()
        d["size_human"] = format_bytes_human(int(d["size"] or 0))
        d["filename"] = Path(d["dest_path"] or "").name
        d["dest_rel"] = _display_rel(d["dest_path"], imp["dest_root"])
        d["dup_rel"] = _display_rel(d["dup_of"], imp["dest_root"])
        if d["exists"]:
            total += int(d["size"] or 0)
        items.append(d)
    skipped = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size),0) FROM phone_import_files WHERE import_id=? AND status IN ('duplicate','known')",
        (int(import_id),),
    ).fetchone()
    return {
        "import_id": int(import_id),
        "items": items,
        "total_bytes": total,
        "total_human": format_bytes_human(total),
        "skipped_duplicates": int(skipped[0] or 0),
        "skipped_bytes_human": format_bytes_human(int(skipped[1] or 0)),
    }


def _send_to_trash(path: Path) -> bool:
    """Windows: do Koše. Jinde (nebo když Koš nejde) vrátí False a volající smaže napřímo."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        op = SHFILEOPSTRUCTW()
        op.wFunc = 3  # FO_DELETE
        op.pFrom = str(path) + "\0"
        op.fFlags = 0x40 | 0x10 | 0x04 | 0x400  # ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))  # type: ignore[attr-defined]
        return res == 0 and not path.exists()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Koš selhal: %s", exc)
        return False


def delete_import_duplicates(
    db: FindexDB,
    import_id: int,
    file_ids: List[int],
    forget_media: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """
    Smaže VYBRANÉ nové kopie z importu, které jsou obsahem shodné s jiným souborem na disku.
    Před smazáním se shoda znovu ověří; původní soubor (``dup_of``) se nikdy nemaže.
    """
    ensure_schema(db)
    conn = db._get_conn()
    wanted = {int(i) for i in file_ids}
    rows = conn.execute(
        "SELECT id, dest_path, dup_of FROM phone_import_files WHERE import_id=? AND status='copied' AND dup_of IS NOT NULL",
        (int(import_id),),
    ).fetchall()
    hc = HashCache()
    deleted, trashed, freed = 0, 0, 0
    errors: List[str] = []
    chosen = [r for r in rows if int(r["id"]) in wanted]
    # Řetězec nových kopií (B je kopie A, A je kopie původního): mazat od konce řetězce,
    # aby se každá kopie ověřovala proti souboru, který ještě existuje
    by_dest = {str(r["dest_path"]): r for r in chosen}

    def depth(r: Any, seen: Optional[set] = None) -> int:
        seen = seen or set()
        nxt = by_dest.get(str(r["dup_of"]))
        if nxt is None or int(nxt["id"]) in seen:
            return 0
        seen.add(int(r["id"]))
        return 1 + depth(nxt, seen)

    chosen.sort(key=lambda r: -depth(r))
    for r in chosen:
        new, orig = Path(r["dest_path"] or ""), Path(r["dup_of"] or "")
        if not new.is_file():
            errors.append(f"{new.name}: soubor už neexistuje")
            continue
        if new == orig or not orig.is_file() or not hc.same_content(new, orig):
            errors.append(f"{new.name}: původní soubor chybí nebo se liší — nechávám ho")
            continue
        size = new.stat().st_size
        try:
            if _send_to_trash(new):
                trashed += 1
            else:
                new.unlink()
        except OSError as exc:
            errors.append(f"{new.name}: {exc}")
            continue
        deleted += 1
        freed += size
        with db.transaction() as tx:
            tx.execute("UPDATE phone_import_files SET status='deleted' WHERE id=?", (int(r["id"]),))
        if forget_media is not None:
            try:
                forget_media(new)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Odebrání z indexu selhalo: %s", exc)
    return {
        "deleted": deleted,
        "to_trash": trashed,
        "freed_bytes": freed,
        "freed_human": format_bytes_human(freed),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Úloha importu
# ---------------------------------------------------------------------------

_LOOSE_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?=\D|\d{6})")


def target_rel_dir(f: PhoneFile, layout: str) -> str:
    if layout == "phone":
        parts = [_safe_name(p) for p in f.folder.split("/") if p]
        return "/".join(parts)
    stamp = parse_date_from_filename(f.name)
    if not stamp:
        m = _LOOSE_DATE.search(Path(f.name).stem)  # např. PXL_20231224_183000123 (s milisekundami)
        if m:
            stamp = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if stamp:
        y, m = stamp[:4], stamp[5:7]
    elif f.mtime > 0:
        dt = datetime.datetime.fromtimestamp(f.mtime)
        y, m = f"{dt.year:04d}", f"{dt.month:02d}"
    else:
        return "Bez data"
    return f"{y}/{y}-{m}"


def file_month(f: PhoneFile) -> str:
    return target_rel_dir(f, "date").rsplit("/", 1)[-1]


def _unique_target(dir_path: Path, name: str, taken: set) -> Path:
    stem, ext = os.path.splitext(name)
    cand = dir_path / name
    n = 1
    while cand.exists() or os.path.normcase(str(cand)) in taken:
        cand = dir_path / f"{stem}_{n}{ext}"
        n += 1
    return cand


class PhoneImportJob:
    """
    Jedna relace importu: připojení → seznam souborů v telefonu → kopírování → „můžete odpojit“
    → kontrola duplicit → indexace. Běží ve vlákně, stav čte UI přes ``status()``.
    """

    def __init__(
        self,
        db: FindexDB,
        ensure_source: Optional[Callable[[Path], Optional[int]]] = None,
        start_index: Optional[Callable[[int], bool]] = None,
        skip_paths: Optional[Callable[[], List[Path]]] = None,
        helper_factory: Optional[Callable[[], PsHelper]] = None,
        thumbs_dir: Optional[Path] = None,
        temp_dir: Optional[Path] = None,
        on_locations: Optional[Callable[[], None]] = None,
        visibility: Optional[Callable[[List[str]], Dict[str, Tuple[str, Optional[int]]]]] = None,
    ) -> None:
        # cesty na disku → ("ok" | "unindexed" | "outside", id zdroje): je soubor ve Findexu opravdu vidět?
        self.visibility = visibility
        self._spec: Dict[str, Any] = {}
        self._hits: Dict[str, str] = {}  # soubor v telefonu → kde na disku už je
        self.reconnect_wait = 15.0
        self.reconnect_limit = 12 * 3600.0
        self.thumbs_dir = thumbs_dir
        self.temp_dir = temp_dir
        self.on_locations = on_locations
        self.db = db
        self.ensure_source = ensure_source
        self.start_index = start_index
        self.skip_paths = skip_paths
        self.helper_factory = helper_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._backend: Any = None
        self._files: List[PhoneFile] = []
        self._device: Dict[str, Any] = {}
        self._state: Dict[str, Any] = self._blank()
        ensure_schema(db)
        try:
            recover_interrupted(db)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Kontrola přerušených importů selhala: %s", exc)

    # --- stav ---

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "stage": "idle", "stage_label": STAGE_LABELS["idle"], "running": False, "error": None,
            "device": None, "storage": None, "dirs": 0, "found": 0,
            "summary": None, "folders": [],
            "disk_root": None, "disk_files": 0, "dest_root": None,
            "total": 0, "done": 0, "bytes_total": 0, "bytes_done": 0, "current": None,
            "copied": 0, "skipped_duplicates": 0, "skipped_known": 0, "errors": 0, "error_list": [],
            "duplicates_after": 0, "safe_to_disconnect": False, "import_id": None,
            "index_started": False, "index_source_id": None, "speed_bps": 0, "eta_sec": None,
            "free_bytes": None, "started_at": None, "finished_at": None, "resume": None,
            "loc_offer": None, "loc": None, "loc_result": None,
            "incomplete": [], "hidden": None, "reconnects": 0, "camera": False, "drone": False, "mode": "phone",
        }

    def _set(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)
            if "stage" in kw:
                extra = (CAMERA_STAGE_LABELS if self._state["camera"]
                         else DRONE_STAGE_LABELS if self._state["drone"] else {})
                labels = {**STAGE_LABELS, **extra}
                self._state["stage_label"] = labels.get(kw["stage"], kw["stage"])

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            st["error_list"] = list(st["error_list"][-20:])
            return st

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # --- relace ---

    def _open_backend(self, spec: Dict[str, Any]) -> Any:
        kind = str(spec.get("kind") or "")
        if kind == "mtp":
            helper = (self.helper_factory or PsHelper)()
            try:
                return MtpBackend(str(spec.get("device_path") or ""), str(spec.get("device_name") or ""),
                                  str(spec.get("storage") or ""), helper=helper,
                                  camera=bool(spec.get("camera")), drone=bool(spec.get("drone")))
            except Exception:
                helper.close()
                raise
        path = str(spec.get("path") or spec.get("storage") or "")
        if not path:
            raise PhoneImportError("Vyberte telefon nebo složku.")
        return FsBackend(path, camera=bool(spec.get("camera")), drone=bool(spec.get("drone")))

    def scan(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """
        Připojí se k vybranému úložišti a najde v něm fotky a videa (nic nekopíruje).
        ``camera``: karta nebo foťák Sony; ``drone``: microSD karta nebo dron DJI (Mini 2 SE…) —
        vezmou se i RAW (ARW/DNG), u DJI i doprovodné ``.SRT`` s GPS a projde se celá karta,
        i když uživatel ukázal jen na složku v ní.
        """
        spec = dict(spec)
        path = str(spec.get("path") or spec.get("storage") or "")
        camera_expected = bool(spec.get("camera_expected") or spec.get("mode") == "camera")
        drone_expected = bool(spec.get("drone_expected") or spec.get("mode") == "drone")
        if spec.get("kind") != "mtp" and path:
            s_root = sony_card_root(path)
            is_sony = is_sony_card(s_root)
            d_root = dji_card_root(path)
            is_dji = (not is_sony) and is_dji_card(d_root)
            if is_sony:
                if drone_expected:
                    raise PhoneImportError("Tohle vypadá jako karta z fotoaparátu Sony, ne z dronu DJI. "
                                           "Přepněte nahoře na Fotoaparát Sony.")
                spec["camera"], spec["drone"], spec["path"] = True, False, str(s_root)
            elif is_dji:
                if camera_expected:
                    raise PhoneImportError("Tohle vypadá jako karta z dronu DJI, ne z fotoaparátu Sony. "
                                           "Přepněte nahoře na Dron DJI.")
                spec["camera"], spec["drone"], spec["path"] = False, True, str(d_root)
            elif camera_expected:
                raise PhoneImportError("Tohle nevypadá jako karta z fotoaparátu Sony: chybí složky DCIM a PRIVATE. "
                                       "Vyberte kartu samotnou (třeba E:\\).")
            elif drone_expected:
                raise PhoneImportError("Tohle nevypadá jako karta z dronu DJI: chybí složka DCIM/100MEDIA (nebo DJI_001). "
                                       "Vyberte kartu samotnou (třeba E:\\), nebo zapněte dron a připojte ho USB-C kabelem.")
            else:
                spec["camera"], spec["drone"] = False, False
        else:
            dev_name = str(spec.get("device_name") or "")
            is_sony = bool(camera_expected or _CAMERA_NAME.search(dev_name))
            is_dji = (not is_sony) and bool(drone_expected or _DRONE_NAME.search(dev_name))
            spec["camera"], spec["drone"] = is_sony, is_dji
        with self._lock:
            if self.busy:
                raise PhoneImportError("Import už běží.")
            self._close_backend()
            self._stop.clear()
            self._state = self._blank()
            name = str(spec.get("device_name") or spec.get("name") or spec.get("path") or "Telefon")
            storage = str(spec.get("storage_name") or spec.get("storage") or "")
            if spec["camera"]:  # písmeno ani jméno karty nehrají roli, historie importů má platit pro všechny
                name, storage = CAMERA_DEVICE["name"], CAMERA_DEVICE["storage"]
            elif spec["drone"]:
                name, storage = DRONE_DEVICE["name"], DRONE_DEVICE["storage"]
            self._state["camera"] = spec["camera"]
            self._state["drone"] = spec["drone"]
            self._state["mode"] = "camera" if spec["camera"] else ("drone" if spec["drone"] else "phone")
            self._device = {"name": name, "storage": storage, "kind": spec.get("kind")}
            self._spec = dict(spec)
            self._hits = {}
            self._set(stage="connecting", running=True, device=name, storage=storage, started_at=time.time())
            self._thread = threading.Thread(target=self._closing_db, args=(self._run_scan, spec), daemon=True, name="findex-phone-scan")
            self._thread.start()
        return self.status()

    def _device_key(self) -> str:
        return f"{self._device.get('name', '')}|{self._device.get('storage', '')}"

    def _closing_db(self, run: Callable[..., None], *args: Any) -> None:
        """Každé vlákno má vlastní spojení s databází → po doběhnutí ho zavřít."""
        try:
            run(*args)
        finally:
            self.db.close()

    def _run_scan(self, spec: Dict[str, Any]) -> None:
        try:
            self._backend = self._open_backend(spec)
            self._set(stage="scanning")
            with keep_awake():
                files = self._scan_backend(self._backend, lambda d, n: self._set(dirs=d, found=n))
            # Originály z fotoaparátu první: když je stejná fotka i ve WhatsAppu, zůstane ta z DCIM
            files.sort(key=lambda f: (copy_priority(f.rel_path), f.rel_path.lower()))
            self._files = files
            known = self._known_map()
            self._hits = {f.rel_path: w for f in files if (w := self._is_known(f, known))}
            self._set(stage="ready", running=False, found=len(files), summary=self._summary(files),
                      incomplete=list(getattr(self._backend, "incomplete", [])), hidden=self._hidden_info(self._hits.values()),
                      folders=self._folder_summary(files), resume=self._resume_info(files),
                      loc_offer=self._location_offer(files))
        except ImportStopped:
            self._close_backend()
            self._set(stage="stopped", running=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Import z telefonu — připojení selhalo: %s", exc)
            self._close_backend()
            self._set(stage="error", running=False, error=str(exc))

    def _scan_backend(self, backend: Any, progress: Callable[[int, int], None], only: Optional[List[str]] = None) -> List[PhoneFile]:
        if backend.kind != "mtp":
            return backend.scan(self._stop, progress)
        # Fotky s datem v názvu, které už na disku jsou: v telefonu se pod stejným jménem nezmění
        known = {}
        for rel, hit in self._known_map().items():
            name = rel.rsplit("/", 1)[-1]
            if hit[0] >= 0 and _LOOSE_DATE.search(Path(name).stem) and self._is_known(PhoneFile("", rel, hit[0], hit[1]), {rel: hit}):
                known[rel] = (hit[0], hit[1])
        return backend.scan(self._stop, progress, known=known, only=only)

    def _hidden_info(self, paths: Iterable[str]) -> Optional[Dict[str, Any]]:
        """Soubory z telefonu, které na disku jsou, ale Findex je neukazuje (mimo jeho složky / nezaindexované)."""
        if self.visibility is None:
            return None
        try:
            vis = self.visibility(sorted(set(paths)))
        except Exception as exc:  # noqa: BLE001 — jen informace navíc
            logger.warning("Kontrola, co je ve Findexu vidět, selhala: %s", exc)
            return None
        vis = {p: v for p, v in vis.items() if not is_raw(p)}  # RAW se neindexuje, není co napravovat
        outside = [p for p, (state, _sid) in vis.items() if state == "outside"]
        waiting = Counter(sid for state, sid in vis.values() if state == "unindexed")
        if not outside and not waiting:
            return None
        return {"outside": len(outside), "folders": group_folders(outside)[:20], "unindexed": sum(waiting.values()),
                "source_ids": sorted(int(s) for s in waiting if s is not None)}

    def _known_map(self) -> Dict[str, Tuple[int, float, str]]:
        """Soubory z tohoto telefonu, které už někdy dorazily (cesta v telefonu → velikost, čas, kde jsou)."""
        conn = self.db._get_conn()
        out: Dict[str, Tuple[int, float, str]] = {}
        for r in conn.execute(
            "SELECT phone_path, size, mtime, CASE WHEN status='deleted' THEN dup_of ELSE COALESCE(dest_path, dup_of) END "
            "AS where_ FROM phone_import_files "
            "WHERE device_key=? AND status IN ('copied','duplicate','known','deleted') ORDER BY id",
            (self._device_key(),),
        ):
            if r["where_"]:
                out[str(r["phone_path"])] = (int(r["size"]), float(r["mtime"]), str(r["where_"]))
        return out

    def _is_known(self, f: PhoneFile, known: Dict[str, Tuple[int, float, str]]) -> Optional[str]:
        hit = known.get(f.rel_path)
        if not hit:
            return None
        size, mtime, where = hit
        sizes = {s for s in (f.size, size) if s >= 0}  # telefon velikost někdy nehlásí
        if len(sizes) > 1:
            return None
        if f.mtime and mtime:
            # Windows hlásí čas z telefonu podle právě platného pásma: po změně času se posune o celé hodiny
            diff = abs(f.mtime - mtime)
            if diff > 14 * 3600 + 2 or min(diff % 3600, 3600 - diff % 3600) > 2:
                return None
        try:
            st = os.stat(where)
        except OSError:
            return None
        return where if stat.S_ISREG(st.st_mode) and (not sizes or st.st_size in sizes) else None

    def _resume_info(self, files: List[PhoneFile]) -> Optional[Dict[str, Any]]:
        """Nedokončený poslední import z tohoto telefonu → co zbývá a s jakým nastavením pokračovat."""
        conn = self.db._get_conn()
        r = conn.execute(
            "SELECT * FROM phone_imports WHERE device=? AND storage=? ORDER BY id DESC LIMIT 1",
            (self._device.get("name", ""), self._device.get("storage", "")),
        ).fetchone()
        if r is None or str(r["status"]) not in RESUMABLE_STATUSES:
            return None
        folders: Optional[List[str]] = None
        try:
            raw = r["folders_json"]
            folders = json.loads(raw) if raw else None
        except (ValueError, IndexError, KeyError):
            folders = None
        chosen = [f for f in files if folders is None or f.folder in set(folders)]
        remaining = [f for f in chosen if f.rel_path not in self._hits]
        if not remaining:
            return None
        return {
            "import_id": int(r["id"]), "status": str(r["status"]), "started_at": r["started_at"],
            "dest_root": str(r["dest_root"]), "layout": str(r["layout"]), "skip_duplicates": bool(r["skip_duplicates"]),
            "folders": folders, "done_files": len(chosen) - len(remaining), "remaining_files": len(remaining),
            "remaining_bytes": sum(max(0, f.size) for f in remaining),
            "remaining_human": format_bytes_human(sum(max(0, f.size) for f in remaining)),
        }

    def _summary(self, files: List[PhoneFile]) -> Dict[str, Any]:
        photos = sum(1 for f in files if media_kind(f.name) == "photo")
        size = sum(max(0, f.size) for f in files)
        n_known = sum(1 for f in files if f.rel_path in self._hits)
        months: Dict[str, Dict[str, Any]] = {}
        for f in files:
            m = months.setdefault(file_month(f), {"files": 0, "known": 0})
            m["files"] += 1
            m["known"] += int(f.rel_path in self._hits)
        has_sc = getattr(self._backend, "has_sidecar", None)
        n_srt = sum(1 for f in files if media_kind(f.name) == "video" and has_sc is not None and has_sc(f))
        return {
            "files": len(files), "photos": photos, "videos": len(files) - photos,
            "bytes": size, "size_human": format_bytes_human(size), "known": n_known,
            "raw": sum(1 for f in files if is_raw(f.name)),
            "srt": n_srt,
            "months": [{"month": k, **months[k]} for k in sorted(months, reverse=True)],
        }

    def _folder_summary(self, files: List[PhoneFile]) -> List[Dict[str, Any]]:
        groups: Dict[str, Dict[str, Any]] = {}
        for f in files:
            g = groups.setdefault(f.folder, {"folder": f.folder, "files": 0, "photos": 0, "videos": 0, "bytes": 0, "known": 0})
            g["files"] += 1
            g["photos" if media_kind(f.name) == "photo" else "videos"] += 1
            g["bytes"] += max(0, f.size)
            if f.rel_path in self._hits:
                g["known"] += 1
        out = sorted(groups.values(), key=lambda g: (-g["files"], g["folder"].lower()))
        for g in out:
            g["size_human"] = format_bytes_human(g["bytes"])
            g["label"] = g["folder"] or "(kořen úložiště)"
            if self._state["camera"]:
                g["note"], g["preselect"] = camera_folder_info(g["folder"])
            elif self._state["drone"]:
                g["note"], g["preselect"] = drone_folder_info(g["folder"])
            else:
                g["note"], g["preselect"] = "", True
        return out

    def start(
        self,
        dest_root: str,
        layout: str = "date",
        skip_duplicates: bool = True,
        folders: Optional[List[str]] = None,
        index_after: bool = True,
        scan_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.busy:
                raise PhoneImportError("Import už běží.")
            if self._state["stage"] != "ready" or self._backend is None:
                raise PhoneImportError("Nejdřív vyberte telefon a nechte najít fotky a videa.")
            dest = Path(dest_root.strip()) if dest_root else None
            if dest is None or not str(dest):
                raise PhoneImportError("Vyberte cílovou složku.")
            try:
                dest.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise PhoneImportError(f"Cílovou složku nejde vytvořit: {exc}") from exc
            if not os.access(dest, os.W_OK):
                raise PhoneImportError("Do cílové složky nejde zapisovat.")
            if layout not in LAYOUTS:
                layout = "date"
            chosen = self._files
            if folders is not None:
                allowed = set(folders)
                chosen = [f for f in self._files if f.folder in allowed]
            if not chosen:
                raise PhoneImportError("Není vybraná žádná složka s fotkami nebo videi.")
            self._stop.clear()
            self._set(stage="disk_scan", running=True, error=None, dest_root=str(dest), total=len(chosen),
                      done=0, bytes_total=sum(max(0, f.size) for f in chosen), bytes_done=0,
                      free_bytes=shutil.disk_usage(dest).free)
            folders_json = json.dumps(sorted(set(folders))) if folders is not None else None
            args = (dest, layout, bool(skip_duplicates), chosen, bool(index_after), scan_root, folders_json)
            self._thread = threading.Thread(target=self._closing_db, args=(self._run_import, *args), daemon=True, name="findex-phone-import")
            self._thread.start()
        return self.status()

    # --- jen polohy ---

    def _location_matches(self, files: List[PhoneFile], videos: bool = True) -> List[Any]:
        from findex import phone_geo

        known = self._known_map()
        # Soubor, který z tohoto telefonu zkopíroval sám Findex, je na disku tentýž — polohu navíc nemá
        empty = phone_geo.without_gps(self.db, self._device_key())
        todo = [f for f in files if (videos or media_kind(f.name) == "photo") and not self._is_known(f, known)
                and empty.get(f.rel_path) != (int(f.size), float(f.mtime))]
        return phone_geo.plan_matches(phone_geo.load_targets(self.db), todo, media_kind)

    def _location_offer(self, files: List[PhoneFile]) -> Optional[Dict[str, Any]]:
        """Kolika souborům archivu bez polohy odpovídá něco v telefonu (podle názvu a času, bez čtení telefonu)."""
        if self._state["camera"] or self._state["drone"]:
            return None  # platí jen pro originály v telefonu (u dronu se GPS zkopíruje přímo s EXIF / .SRT)
        try:
            matches = self._location_matches(files)
        except Exception as exc:  # noqa: BLE001 — nabídka navíc nesmí shodit import
            logger.warning("Hledání fotek bez polohy selhalo: %s", exc)
            return None
        out: Dict[str, Any] = {}
        for kind in ("photo", "video"):
            part = [m for m in matches if media_kind(m.file.name) == kind]
            size = sum(max(0, m.file.size) for m in part)
            out[kind] = {"files": len(part), "archive": len({t.id for m in part for t in m.targets}),
                         "size_human": format_bytes_human(size)}
        return out

    def start_locations(self, videos: bool = False) -> Dict[str, Any]:
        """Z telefonu přečte jen polohu fotek, které už v archivu jsou a polohu nemají. Nic neimportuje."""
        with self._lock:
            if self.busy:
                raise PhoneImportError("S telefonem se už pracuje.")
            if self._state["stage"] != "ready" or self._backend is None:
                raise PhoneImportError("Nejdřív vyberte telefon a nechte najít fotky a videa.")
            self._stop.clear()
            self._set(stage="locating", running=True, error=None, loc={"done": 0, "total": 0, "filled": 0}, loc_result=None)
            self._thread = threading.Thread(target=self._run_locations, args=(bool(videos),), daemon=True,
                                            name="findex-phone-geo")
            self._thread.start()
        return self.status()

    def _run_locations(self, videos: bool) -> None:
        from findex import phone_geo

        res: Dict[str, Any] = {"filled": 0, "error": None}
        staging: Optional[Path] = None
        try:
            if self.temp_dir is not None:
                Path(self.temp_dir).mkdir(parents=True, exist_ok=True)
                for left in Path(self.temp_dir).glob("findex-poloha-*"):  # po pádu uprostřed doplňování
                    shutil.rmtree(left, ignore_errors=True)
            staging = Path(tempfile.mkdtemp(prefix="findex-poloha-", dir=self.temp_dir))
            matches = self._location_matches(self._files, videos)
            res = phone_geo.run(
                self.db, matches, self._backend, self._device_key(), str(self._device.get("name") or "Telefon"),
                staging, self.thumbs_dir, media_kind, self._stop, lambda ev: self._set(loc=ev), ImportStopped,
            )
            if res["filled"] and self.on_locations is not None:
                self.on_locations()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Doplnění poloh z telefonu selhalo")
            res["error"] = str(exc)[:300]
        finally:
            self._set(stage="ready", running=False, loc_result=res, loc_offer=self._location_offer(self._files))
            self.db.close()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def reset(self) -> Dict[str, Any]:
        """Ukončí relaci (zavře spojení s telefonem). Běžící kopírování nejdřív zastaví."""
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=15)
        with self._lock:
            self._close_backend()
            self._files = []
            self._state = self._blank()
        return self.status()

    def shutdown(self) -> None:
        self.reset()

    def _close_backend(self) -> None:
        b, self._backend = self._backend, None
        if b is not None:
            try:
                b.close()
            except Exception:
                pass

    # --- vlastní import ---

    def _record(self, import_id: int, f: PhoneFile, status: str, dest: Optional[Path] = None,
                dup_of: Optional[Path] = None, error: Optional[str] = None, size: Optional[int] = None) -> int:
        with self.db.transaction() as conn:
            # Velikost, kterou telefon nehlásil, je po přenosu známá — příště se soubor pozná
            cur = conn.execute(
                "INSERT INTO phone_import_files(import_id, device_key, phone_path, size, mtime, dest_path, status, dup_of, error) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (import_id, self._device_key(), f.rel_path, int(f.size if f.size >= 0 or size is None else size), float(f.mtime),
                 str(dest) if dest else None, status, str(dup_of) if dup_of else None, error),
            )
            return int(cur.lastrowid)

    def _add_error(self, msg: str) -> None:
        with self._lock:
            self._state["errors"] += 1
            self._state["error_list"].append(msg)

    def _run_import(
        self, dest: Path, layout: str, skip_dup: bool, files: List[PhoneFile], index_after: bool,
        scan_root: Optional[str], folders_json: Optional[str] = None,
    ) -> None:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO phone_imports(started_at, device, storage, dest_root, layout, skip_duplicates, status, folders_json) "
                "VALUES (?,?,?,?,?,?, 'running', ?)",
                (utc_now_iso(), self._device.get("name", ""), self._device.get("storage", ""), str(dest), layout,
                 int(skip_dup), folders_json),
            )
            import_id = int(cur.lastrowid)
        self._set(import_id=import_id)
        staging = dest / STAGING_DIR_NAME / str(import_id)
        status, message = "done", ""
        new_files: List[Tuple[int, Path, PhoneFile]] = []
        hc = HashCache()
        index: Optional[DiskIndex] = None
        wheres: List[str] = []  # všechny soubory z telefonu, které na disku jsou
        awake = keep_awake()
        awake.__enter__()
        try:
            # 1) Co už dřív dorazilo, se jen zapíše (najednou) a nic se kvůli tomu nečte
            known = self._known_map()
            todo: Any = deque()
            rows = []
            for f in files:
                where = self._is_known(f, known)
                if where and not skip_dup and not _path_inside(Path(where), dest):
                    where = None  # bez přeskakování duplicit se nepřeskočí kopie v jiné složce — jen v této
                if where:
                    wheres.append(where)
                    rows.append((import_id, self._device_key(), f.rel_path, int(f.size), float(f.mtime), "known", where))
                else:
                    todo.append((f, 0))
            if rows:
                with self.db.transaction() as conn:
                    conn.executemany(
                        "INSERT INTO phone_import_files(import_id, device_key, phone_path, size, mtime, status, dup_of) "
                        "VALUES (?,?,?,?,?,?,?)", rows)
            finished = len(rows)
            self._set(skipped_known=len(rows), done=finished, bytes_total=sum(max(0, f.size) for f, _ in todo))

            # 2) Rejstřík celého cílového disku (kvůli duplicitám) — jen když je co kopírovat
            root = Path(scan_root) if scan_root else disk_scan_root(dest)
            self._set(disk_root=str(root))
            if todo and skip_dup:
                index = DiskIndex()
                skip = [dest / STAGING_DIR_NAME] + (self.skip_paths() if self.skip_paths else [])
                index.scan(root, skip=skip, stop=self._stop, progress=lambda d, n: self._set(disk_files=n))
                self._set(disk_files=index.files)

            # 3) Kopírování
            self._set(stage="copying")
            taken: set = set()
            t0 = time.monotonic()
            bytes_base = 0
            consecutive_errors = 0
            progressed = True  # přenesl se od posledního připojení aspoň jeden soubor?
            while todo:
                if self._stop.is_set():
                    raise ImportStopped()
                f, tries = todo.popleft()
                self._set(current=f.rel_path, done=finished)
                need = max(0, f.size) + MIN_FREE_BYTES
                try:
                    free = shutil.disk_usage(dest).free
                except OSError:
                    free = need
                self._set(free_bytes=free)
                if free < need:
                    raise PhoneImportError(
                        f"Na cílovém disku došlo místo (volno {format_bytes_human(free)}). "
                        "Uvolněte místo a spusťte import znovu — co už je zkopírované, se přeskočí."
                    )

                def on_bytes(n: int, _base: int = bytes_base) -> None:
                    elapsed = max(0.001, time.monotonic() - t0)
                    done_b = _base + n
                    speed = done_b / elapsed
                    left = max(0, self._state["bytes_total"] - done_b)
                    self._set(bytes_done=done_b, speed_bps=int(speed), eta_sec=int(left / speed) if speed > 0 else None)

                try:
                    staged = self._backend.fetch(f, staging, self._stop, on_bytes)
                    consecutive_errors = 0
                    progressed = True
                except ImportStopped:
                    raise
                except Exception as exc:  # noqa: BLE001
                    consecutive_errors += 1
                    if tries == 0:
                        todo.append((f, 1))  # zkusí se ještě jednou, až budou hotové ostatní
                    else:
                        self._record(import_id, f, "error", error=str(exc)[:300])
                        self._add_error(f"{f.rel_path}: {exc}")
                        finished += 1
                        bytes_base += max(0, f.size)
                    if self._backend is not None and self._backend.kind == "fs" and not self._backend.root.is_dir():
                        raise PhoneImportError("Karta nebo disk se odpojily. Připojte je a spusťte import znovu — "
                                               "co už je zkopírované, se přeskočí.") from exc
                    if self._backend is not None and self._backend.kind == "mtp":
                        dead = self._backend.helper.proc.poll() is not None
                        if progressed and (dead or consecutive_errors >= 3):
                            # Odpojený kabel, zamčený telefon, uspaný počítač: počkat a navázat
                            t_wait = time.monotonic()
                            fresh = self._reconnect([x for x, _ in todo])
                            t0 += time.monotonic() - t_wait
                            kept: Any = deque()
                            for x, n in todo:
                                if x.rel_path in fresh:
                                    kept.append((fresh[x.rel_path], n))
                                else:
                                    msg = "telefon ho po novém připojení už nenabízí"
                                    self._record(import_id, x, "error", error=msg)
                                    self._add_error(f"{x.rel_path}: {msg}")
                                    finished += 1
                                    bytes_base += max(0, x.size)
                            todo = kept
                            consecutive_errors, progressed = 0, False
                        elif dead or consecutive_errors >= 10:
                            raise PhoneImportError(
                                "Telefon přestal odpovídat (soubory se po sobě nedaří zkopírovat). Zkontrolujte kabel, "
                                "odemkněte telefon a spusťte import znovu — co už je zkopírované, se přeskočí."
                            ) from exc
                    continue
                finished += 1
                size = staged.stat().st_size
                bytes_base += max(0, f.size if f.size >= 0 else size)
                self._set(bytes_done=bytes_base)

                # Shoduje se obsahem s něčím, co už na disku je?
                dup: Optional[Path] = None
                if index is not None:
                    for cand in index.candidates(size):
                        if hc.same_content(staged, cand, self._stop):
                            dup = cand
                            break
                if dup is not None:
                    hc.forget(staged)
                    _unlink_quiet(staged)
                    self._record(import_id, f, "duplicate", dup_of=dup, size=size)
                    wheres.append(str(dup))
                    with self._lock:
                        self._state["skipped_duplicates"] += 1
                    continue

                rel_dir = target_rel_dir(f, layout)
                target_dir = dest / rel_dir if rel_dir else dest
                target_dir.mkdir(parents=True, exist_ok=True)
                name = _safe_name(f.name)
                if staged.suffix.lower() != Path(name).suffix.lower() and media_kind(staged.name):
                    name = Path(name).stem + staged.suffix  # např. iPhone převedl HEIC na JPG
                target = _unique_target(target_dir, name, taken)
                os.replace(staged, target)
                hc.forget(staged)
                if f.mtime > 0:
                    try:
                        os.utime(target, (f.mtime, f.mtime))
                    except OSError:
                        pass
                if media_kind(f.name) == "video" and hasattr(self._backend, "copy_sidecar"):
                    try:
                        self._backend.copy_sidecar(f, target, staging, self._stop)
                    except ImportStopped:
                        raise
                    except Exception as exc:  # noqa: BLE001 — doprovodný .SRT nesmí shodit import videa
                        logger.debug("Kopírování doprovodného .SRT pro %s selhalo: %s", f.rel_path, exc)
                taken.add(os.path.normcase(str(target)))
                row_id = self._record(import_id, f, "copied", dest=target, size=size)
                new_files.append((row_id, target, f))
                if index is not None:
                    index.add(target, size)
                with self._lock:
                    self._state["copied"] += 1
            self._set(done=len(files), current=None)
        except ImportStopped:
            status, message = "stopped", "Import byl zastaven. Co se stihlo zkopírovat, zůstává; příště se to přeskočí."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Import z telefonu selhal: %s", exc)
            status, message = "error", str(exc)
        finally:
            awake.__exit__(None, None, None)
            # Telefon už není potřeba — spojení zavřít a oznámit, že jde odpojit
            self._close_backend()
            _wait_and_clear(staging, seconds=3.0)
            for d in (staging, staging.parent):
                try:
                    d.rmdir()
                except OSError:
                    pass
            self._set(safe_to_disconnect=True, current=None)

        # 3) Kontrola duplicit po kopírování (celý disk) — jen nabídka, nic se nemaže
        dups = 0
        if new_files and status != "stopped":
            self._set(stage="verifying")
            try:
                dups = self._post_check(new_files, hc, index)
            except ImportStopped:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Kontrola duplicit selhala: %s", exc)
        self._set(duplicates_after=dups)

        # 4) Indexace nových souborů
        source_id = None
        if index_after and new_files and status != "stopped":
            self._set(stage="indexing")
            try:
                if self.ensure_source is not None:
                    source_id = self.ensure_source(dest)
                if source_id is not None and self.start_index is not None:
                    started = self.start_index(int(source_id))
                    self._set(index_started=bool(started), index_source_id=int(source_id))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Indexace po importu se nespustila: %s", exc)
                self._add_error(f"Indexace se nespustila: {exc}")
        # Co z telefonu na disku je, ale Findex to neukazuje (třeba z importu přerušeného v noci)
        hidden = self._hidden_info(wheres)
        if hidden and index_after and status != "stopped" and self.start_index is not None:
            for sid in hidden["source_ids"]:
                if sid != source_id:
                    started = self.start_index(int(sid))
                    self._set(index_started=bool(started) or self._state["index_started"], index_source_id=int(sid))
        self._set(hidden=hidden, incomplete=self._state["incomplete"])

        with self._lock:
            st = self._state
            stats = {k: st[k] for k in ("total", "copied", "skipped_duplicates", "skipped_known", "errors", "bytes_done")}
        stats["duplicates_after"] = dups
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE phone_imports SET finished_at=?, status=?, message=?, stats_json=?, source_id=? WHERE id=?",
                (utc_now_iso(), status, message, json.dumps(stats), source_id, import_id),
            )
        self._set(
            stage={"done": "done", "stopped": "stopped", "error": "error"}[status],
            running=False, error=message if status == "error" else None,
            finished_at=time.time(), stop_message=message if status == "stopped" else None,
        )

    def _reconnect(self, left: List[PhoneFile]) -> Dict[str, PhoneFile]:
        """Čeká na znovu připojený telefon a vrátí zbylé soubory s novými odkazy (cesta v telefonu → soubor)."""
        self._close_backend()
        deadline = time.monotonic() + self.reconnect_limit
        self._set(stage="reconnecting", current=None, eta_sec=None)
        want = {f.rel_path for f in left}
        error = ""
        while time.monotonic() < deadline:
            if self._stop.wait(self.reconnect_wait):
                raise ImportStopped()
            backend = None
            try:
                backend = self._open_backend(self._spec)
                found = self._scan_backend(backend, lambda d, n: None, only=[f.folder for f in left])
                fresh = {f.rel_path: f for f in found if f.rel_path in want}
                if fresh or not want:
                    self._backend = backend
                    self._set(stage="copying", reconnects=self._state["reconnects"] + 1)
                    return fresh
            except ImportStopped:
                if backend is not None:
                    backend.close()
                raise
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                logger.info("Telefon zatím není připojený: %s", exc)
            if backend is not None:
                backend.close()
        raise PhoneImportError(
            "Telefon se odpojil a znovu se nepřipojil. Připojte ho a spusťte import znovu — co už je zkopírované, "
            f"se přeskočí. {error}".strip()
        )

    def find_file(self, query: str, limit: int = 8) -> Dict[str, Any]:
        """„Kde je moje fotka?“: co se s ní stalo při importu — v telefonu, v historii importů, na disku, ve Findexu."""
        q = re.split(r"[\\/]", query.strip())[-1].lower()
        if len(q) < 4:
            raise PhoneImportError("Zadejte aspoň 4 znaky z názvu souboru.")
        scanned = [f for f in self._files if q in f.name.lower()] if self._files else []
        items: Dict[Tuple[str, str], Dict[str, Any]] = {
            (self._device_key(), f.rel_path): {"phone_path": f.rel_path, "in_phone": True} for f in scanned[:limit]}
        esc = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        conn = self.db._get_conn()
        for r in conn.execute(
            "SELECT p.*, i.started_at, i.device FROM phone_import_files p JOIN phone_imports i ON i.id = p.import_id "
            "WHERE p.phone_path LIKE ? ESCAPE '\\' ORDER BY p.id DESC LIMIT 400", (f"%{esc}%",)
        ):
            key = (str(r["device_key"]), str(r["phone_path"]))
            if key not in items and len(items) >= limit:
                continue
            it = items.setdefault(key, {"phone_path": key[1], "in_phone": None})
            if "status" in it:
                continue  # platí poslední záznam
            where = r["dup_of"] if r["status"] == "deleted" else (r["dest_path"] or r["dup_of"])
            it.update(status=str(r["status"]), device=str(r["device"]), when=r["started_at"], error=r["error"],
                      where=where, on_disk=bool(where) and Path(where).is_file())
        for it in items.values():
            it["findex"] = None
            if it.get("on_disk") and self.visibility is not None:
                it["findex"] = self.visibility([it["where"]])[it["where"]][0]
            it["verdict"] = self._verdict(it)
        archive = [str(r["rel_path"]) for r in conn.execute(
            "SELECT rel_path FROM media_files WHERE filename LIKE ? ESCAPE '\\' AND status='ok' LIMIT ?", (f"%{esc}%", limit))]
        if not items:
            note = ("Telefon takový soubor při posledním načtení nenabídl." if self._files else
                    "V historii importů není. Připojte telefon, nechte načíst fotky a zkuste to znovu.")
        else:
            note = ""
        return {"query": query.strip(), "items": list(items.values()), "archive": archive, "note": note}

    @staticmethod
    def _verdict(it: Dict[str, Any]) -> str:
        st = it.get("status")
        if st is None:
            return "V telefonu je a ještě se nekopírovala. Zkopíruje se při importu."
        if st == "error":
            return f"Nepodařilo se zkopírovat: {it.get('error') or 'neznámá chyba'}. Při dalším importu se zkusí znovu."
        if not it.get("on_disk"):
            return "Dřív se zkopírovala, ale na disku teď není (přesunutá, smazaná nebo odpojený disk)."
        if it.get("findex") == "outside":
            return "Na disku už je, ale ve složce, kterou Findex neprochází. Proto ji nevidíte."
        if is_raw(str(it.get("where") or "")):
            return "Je na disku. RAW soubory Findex neukazuje, hledejte stejnojmenné JPG."
        if it.get("findex") == "unindexed":
            return "Na disku je, jen ještě není zaindexovaná. Spusťte indexaci."
        return "Je na disku i ve Findexu." if it.get("findex") == "ok" else "Je na disku."

    def _post_check(self, new_files: List[Tuple[int, Path, PhoneFile]], hc: HashCache, index: Optional[DiskIndex] = None) -> int:
        """Porovná nové soubory s celým diskem (už bez telefonu). Shody jen zapíše jako nabídku."""
        root = Path(self._state.get("disk_root") or "")
        new_set = {os.path.normcase(str(p)) for _, p, _ in new_files}
        skip = self.skip_paths() if self.skip_paths else []
        if index is None:  # po importu s přeskakováním duplicit se použije rejstřík, který už je hotový
            index = DiskIndex()
            index.scan(root, skip=skip, stop=self._stop)
        found = 0
        ordered = sorted(new_files, key=lambda t: t[0])
        earlier_new: set = set()
        for row_id, path, _f in ordered:
            if self._stop.is_set():
                raise ImportStopped()
            try:
                size = path.stat().st_size
            except OSError:
                continue
            match = None
            for cand in index.candidates(size):
                key = os.path.normcase(str(cand))
                if key == os.path.normcase(str(path)):
                    continue
                # Nový soubor se porovnává s tím, co na disku bylo, nebo s dřívější novou kopií
                if key in new_set and key not in earlier_new:
                    continue
                if hc.same_content(path, cand, self._stop):
                    match = cand
                    break
            earlier_new.add(os.path.normcase(str(path)))
            if match is not None:
                found += 1
                with self.db.transaction() as conn:
                    conn.execute("UPDATE phone_import_files SET dup_of=? WHERE id=?", (str(match), row_id))
        return found


def phone_import_available() -> Dict[str, Any]:
    return {"platform": sys.platform, "mtp": os.name == "nt", "script": PS_SCRIPT.is_file()}
