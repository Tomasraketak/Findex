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
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from findex.config import PHOTO_EXTENSIONS, RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS
from findex.db import FindexDB, format_bytes_human, utc_now_iso
from findex.metadata import parse_date_from_filename

logger = logging.getLogger(__name__)

PS_SCRIPT = Path(__file__).with_name("phone_mtp.ps1")
STAGING_DIR_NAME = ".findex-import-tmp"
MIN_FREE_BYTES = 200 * 1024 * 1024
_PARTIAL_CHUNK = 64 * 1024
# Velká videa nad 16 MB s totožným názvem, velikostí i časem stačí na FS ověřit přes 9 kontrolních bloků
_SAMPLED_VERIFY_MIN_BYTES = 16 * 1024 * 1024
_MTP_FAST_MATCH_MIN_BYTES = 4096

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
# Hashování (s paměťovou i trvalou SQLite keší — kandidáti na disku se čtou jen jednou)
# ---------------------------------------------------------------------------

def _norm_key(p: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _same_mtime(t1: float, t2: float, allow_tz_shift: bool = True) -> bool:
    """Časy jsou stejné (±2 s), nebo posunuté o celé hodiny (Windows MTP / letní čas / jiné pásmo)."""
    diff = abs(t1 - t2)
    if diff <= 2.0:
        return True
    if not allow_tz_shift:
        return False
    return diff <= 14 * 3600 + 2 and min(diff % 3600, 3600 - diff % 3600) <= 2.0


def partial_hash(path: Path, chunk: int = _PARTIAL_CHUNK) -> str:
    """Rychlý částečný BLAKE2b hash (velikost + prvních a posledních 64 KB) — shodný s ``media_files.content_hash``."""
    size = path.stat().st_size
    h = hashlib.blake2b(digest_size=20)
    h.update(struct.pack("<Q", size))
    with open(path, "rb") as f:
        if size <= chunk * 2:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return h.hexdigest()


def sampled_hash(path: Path, chunk: int = _PARTIAL_CHUNK, stop: Optional[threading.Event] = None) -> str:
    """BLAKE2b přes 7 rovnoměrně rozmístěných 64KB bloků uvnitř velkého souboru (doplněk k ``partial_hash``)."""
    size = path.stat().st_size
    h = hashlib.blake2b(digest_size=20)
    h.update(struct.pack("<Q", size))
    span = max(0, size - chunk)
    with open(path, "rb") as f:
        for i in range(1, 8):
            if stop is not None and stop.is_set():
                raise ImportStopped()
            f.seek((span * i) // 8)
            h.update(f.read(chunk))
    return h.hexdigest()


class StreamHasher:
    """Spočítá částečný (shodný s ``media_files.content_hash``) i plný BLAKE2b hash v jediném průchodu."""

    def __init__(self, chunk: int = _PARTIAL_CHUNK) -> None:
        self._chunk = chunk
        self._limit = chunk * 2
        self._total = 0
        self._full = hashlib.blake2b(digest_size=20)
        self._head = bytearray()
        self._tail = bytearray()

    def update(self, data: bytes | memoryview) -> None:
        if not data:
            return
        n = len(data)
        self._full.update(data)
        if len(self._head) < self._limit:
            self._head.extend(data[: self._limit - len(self._head)])
        if n >= self._chunk:
            self._tail = bytearray(data[-self._chunk:])
        else:
            self._tail.extend(data)
            if len(self._tail) > self._chunk:
                del self._tail[:-self._chunk]
        self._total += n

    def finish(self) -> Tuple[str, str]:
        ph = hashlib.blake2b(digest_size=20)
        ph.update(struct.pack("<Q", self._total))
        if self._total <= self._limit:
            ph.update(self._head)
        else:
            ph.update(self._head[: self._chunk])
            ph.update(self._tail[-self._chunk:])
        return ph.hexdigest(), self._full.hexdigest()


def full_and_partial_hash(
    path: Path, stop: Optional[threading.Event] = None, chunk: int = _PARTIAL_CHUNK
) -> Tuple[str, str]:
    """V jednom sekvenčním čtení spočítá ``(partial_hash, full_hash)``."""
    sh = StreamHasher(chunk=chunk)
    with open(path, "rb") as f:
        while True:
            if stop is not None and stop.is_set():
                raise ImportStopped()
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            sh.update(buf)
    return sh.finish()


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
    """
    Vláknově bezpečná keš hashů s volitelnou trvalou vrstvou v SQLite (``disk_file_hashes``)
    a znovupoužitím ``media_files.content_hash``. Čtení z cílového HDD se serializuje, aby se
    u plotnového USB disku netloukly hlavičky; zdrojové soubory (SD karta / SSD) se čtou paralelně.
    """

    def __init__(self, persist: bool = False) -> None:
        self._persist = persist
        self._lock = threading.RLock()
        self._hdd_lock = threading.Lock()
        self._partial: Dict[str, str] = {}
        self._full: Dict[str, str] = {}
        self._sampled: Dict[str, str] = {}
        # norm_key -> (size, mtime_ns, partial_hash, full_hash) z disk_file_hashes
        self._db_hashes: Dict[str, Tuple[int, int, Optional[str], Optional[str]]] = {}
        # norm_key -> (size, mtime_sec, content_hash, taken_at) z media_files
        self._indexed: Dict[str, Tuple[int, float, Optional[str], Optional[str]]] = {}
        # norm_key -> (size, mtime_ns, partial_hash, full_hash) čekající na dávkový zápis
        self._pending: Dict[str, Tuple[int, int, Optional[str], Optional[str]]] = {}

    def preload(
        self,
        db: FindexDB,
        sizes: Iterable[int],
        indexed_info: Optional[Dict[str, Tuple[int, float, Optional[str], Optional[str]]]] = None,
    ) -> None:
        """Načte uložené hashe pro sledované velikosti (volat jen z hlavního vlákna importu)."""
        size_list = sorted({int(s) for s in sizes if int(s) >= 0})
        loaded: Dict[str, Tuple[int, int, Optional[str], Optional[str]]] = {}
        if size_list:
            conn = db._get_conn()
            for i in range(0, len(size_list), 900):
                chunk = size_list[i : i + 900]
                ph = ",".join("?" * len(chunk))
                for r in conn.execute(
                    f"SELECT path_key, size, mtime_ns, partial_hash, full_hash FROM disk_file_hashes WHERE size IN ({ph})",
                    chunk,
                ):
                    loaded[str(r["path_key"])] = (
                        int(r["size"]),
                        int(r["mtime_ns"]),
                        str(r["partial_hash"]) if r["partial_hash"] else None,
                        str(r["full_hash"]) if r["full_hash"] else None,
                    )
        with self._lock:
            self._db_hashes.update(loaded)
            if indexed_info:
                self._indexed.update(indexed_info)

    def indexed_taken_at(self, path: Path | str) -> Optional[str]:
        with self._lock:
            info = self._indexed.get(_norm_key(path))
            return info[3] if info else None

    def flush(self, db: FindexDB) -> int:
        """Dávkově zapíše nově spočítané hashe diskových souborů do ``disk_file_hashes`` (z hlavního vlákna)."""
        if not self._persist:
            return 0
        with self._lock:
            if not self._pending:
                return 0
            items = list(self._pending.items())
            self._pending.clear()
        now = utc_now_iso()
        rows = [(pk, sz, mt, ph, fh, now) for pk, (sz, mt, ph, fh) in items]
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO disk_file_hashes(path_key, size, mtime_ns, partial_hash, full_hash, updated_at) "
                "VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(path_key) DO UPDATE SET "
                "  partial_hash = CASE WHEN disk_file_hashes.size = excluded.size AND disk_file_hashes.mtime_ns = excluded.mtime_ns "
                "    THEN COALESCE(excluded.partial_hash, disk_file_hashes.partial_hash) ELSE excluded.partial_hash END, "
                "  full_hash = CASE WHEN disk_file_hashes.size = excluded.size AND disk_file_hashes.mtime_ns = excluded.mtime_ns "
                "    THEN COALESCE(excluded.full_hash, disk_file_hashes.full_hash) ELSE excluded.full_hash END, "
                "  size = excluded.size, mtime_ns = excluded.mtime_ns, updated_at = excluded.updated_at",
                rows,
            )
        return len(rows)

    def _queue_persist(self, nk: str, size: int, mtime_ns: int, ph: Optional[str], fh: Optional[str]) -> None:
        if not self._persist or size < 0 or mtime_ns <= 0:
            return
        prev = self._pending.get(nk)
        if prev is not None and prev[0] == size and prev[1] == mtime_ns:
            ph = ph or prev[2]
            fh = fh or prev[3]
        self._pending[nk] = (size, mtime_ns, ph, fh)
        old_db = self._db_hashes.get(nk)
        if old_db is not None and old_db[0] == size and old_db[1] == mtime_ns:
            ph = ph or old_db[2]
            fh = fh or old_db[3]
        self._db_hashes[nk] = (size, mtime_ns, ph, fh)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def forget(self, path: Path) -> None:
        nk = _norm_key(path)
        with self._lock:
            self._partial.pop(nk, None)
            self._full.pop(nk, None)
            self._sampled.pop(nk, None)

    def remember(
        self,
        path: Path,
        partial: Optional[str] = None,
        full: Optional[str] = None,
        size: Optional[int] = None,
        mtime_ns: Optional[int] = None,
        persist: bool = False,
    ) -> None:
        nk = _norm_key(path)
        with self._lock:
            if partial:
                self._partial[nk] = partial
            if full:
                self._full[nk] = full
            if persist and size is not None and mtime_ns is not None:
                self._queue_persist(nk, int(size), int(mtime_ns), partial, full)

    def move(
        self,
        src: Path,
        dst: Path,
        size: Optional[int] = None,
        mtime_ns: Optional[int] = None,
        persist: bool = True,
    ) -> Tuple[Optional[str], Optional[str]]:
        src_k = _norm_key(src)
        dst_k = _norm_key(dst)
        with self._lock:
            ph = self._partial.pop(src_k, None)
            fh = self._full.pop(src_k, None)
            sh = self._sampled.pop(src_k, None)
            if ph:
                self._partial[dst_k] = ph
            if fh:
                self._full[dst_k] = fh
            if sh:
                self._sampled[dst_k] = sh
            if persist and (ph or fh) and size is not None and mtime_ns is not None:
                self._queue_persist(dst_k, int(size), int(mtime_ns), ph, fh)
            return ph, fh

    def _resolve_stat(self, p: Path, size_hint: Optional[int], mtime_ns_hint: Optional[int]) -> Tuple[int, int]:
        if size_hint is not None and mtime_ns_hint is not None and size_hint >= 0 and mtime_ns_hint > 0:
            return int(size_hint), int(mtime_ns_hint)
        st = p.stat()
        return int(st.st_size), int(st.st_mtime_ns)

    def has_cached_partial(self, p: Path, size_hint: Optional[int] = None, mtime_ns_hint: Optional[int] = None) -> bool:
        nk = _norm_key(p)
        with self._lock:
            if nk in self._partial:
                return True
            if size_hint is not None and mtime_ns_hint is not None:
                row = self._db_hashes.get(nk)
                if row is not None and row[0] == size_hint and row[1] == mtime_ns_hint and row[2]:
                    return True
                idx = self._indexed.get(nk)
                if idx is not None and idx[0] == size_hint and idx[2] and abs(mtime_ns_hint / 1e9 - idx[1]) <= 0.01:
                    return True
            return False

    def has_cached_full(self, p: Path, size_hint: Optional[int] = None, mtime_ns_hint: Optional[int] = None) -> bool:
        nk = _norm_key(p)
        with self._lock:
            if nk in self._full:
                return True
            if size_hint is not None and mtime_ns_hint is not None:
                row = self._db_hashes.get(nk)
                if row is not None and row[0] == size_hint and row[1] == mtime_ns_hint and row[3]:
                    return True
            return False

    def peek_disk_hashes(
        self, p: Path | str, size_hint: int, mtime_ns_hint: int
    ) -> Tuple[Optional[str], Optional[str]]:
        """Vrátí ``(partial_hash, full_hash)`` z paměťové/DB keše bez jakéhokoli čtení z disku."""
        nk = _norm_key(p)
        with self._lock:
            ph = self._partial.get(nk)
            fh = self._full.get(nk)
            row = self._db_hashes.get(nk)
            if row is not None and row[0] == size_hint and row[1] == mtime_ns_hint:
                ph = ph or row[2]
                fh = fh or row[3]
            if ph is None:
                idx = self._indexed.get(nk)
                if idx is not None and idx[0] == size_hint and idx[2] and abs(mtime_ns_hint / 1e9 - idx[1]) <= 0.01:
                    ph = idx[2]
            return ph, fh

    def partial(
        self,
        p: Path,
        size_hint: Optional[int] = None,
        mtime_ns_hint: Optional[int] = None,
        is_disk: bool = False,
    ) -> str:
        nk = _norm_key(p)
        with self._lock:
            hit = self._partial.get(nk)
            if hit is not None:
                return hit
        if is_disk and self._persist:
            sz, mt = self._resolve_stat(p, size_hint, mtime_ns_hint)
            with self._lock:
                row = self._db_hashes.get(nk)
                if row is not None and row[0] == sz and row[1] == mt and row[2]:
                    self._partial[nk] = row[2]
                    return row[2]
                idx = self._indexed.get(nk)
                if idx is not None and idx[0] == sz and idx[2] and abs(mt / 1e9 - idx[1]) <= 0.01:
                    self._partial[nk] = idx[2]
                    self._queue_persist(nk, sz, mt, idx[2], None)
                    return idx[2]
            with self._hdd_lock:
                # Re-check po získání zámku
                with self._lock:
                    hit = self._partial.get(nk)
                    if hit is not None:
                        return hit
                st = p.stat()
                val = partial_hash(p)
                sz, mt = int(st.st_size), int(st.st_mtime_ns)
            with self._lock:
                self._partial[nk] = val
                self._queue_persist(nk, sz, mt, val, None)
            return val
        val = partial_hash(p)
        with self._lock:
            self._partial[nk] = val
        return val

    def sampled(self, p: Path, stop: Optional[threading.Event] = None, is_disk: bool = False) -> str:
        nk = _norm_key(p)
        with self._lock:
            hit = self._sampled.get(nk)
            if hit is not None:
                return hit
        if is_disk:
            with self._hdd_lock:
                with self._lock:
                    hit = self._sampled.get(nk)
                    if hit is not None:
                        return hit
                val = sampled_hash(p, stop=stop)
        else:
            val = sampled_hash(p, stop=stop)
        with self._lock:
            self._sampled[nk] = val
        return val

    def full(
        self,
        p: Path,
        stop: Optional[threading.Event] = None,
        size_hint: Optional[int] = None,
        mtime_ns_hint: Optional[int] = None,
        is_disk: bool = False,
    ) -> str:
        nk = _norm_key(p)
        with self._lock:
            hit = self._full.get(nk)
            if hit is not None:
                return hit
        if is_disk and self._persist:
            sz, mt = self._resolve_stat(p, size_hint, mtime_ns_hint)
            with self._lock:
                row = self._db_hashes.get(nk)
                if row is not None and row[0] == sz and row[1] == mt and row[3]:
                    self._full[nk] = row[3]
                    if row[2]:
                        self._partial.setdefault(nk, row[2])
                    return row[3]
            with self._hdd_lock:
                with self._lock:
                    hit = self._full.get(nk)
                    if hit is not None:
                        return hit
                st = p.stat()
                ph, fh = full_and_partial_hash(p, stop=stop)
                sz, mt = int(st.st_size), int(st.st_mtime_ns)
            with self._lock:
                self._partial[nk] = ph
                self._full[nk] = fh
                self._queue_persist(nk, sz, mt, ph, fh)
            return fh
        ph, fh = full_and_partial_hash(p, stop=stop)
        with self._lock:
            self._partial.setdefault(nk, ph)
            self._full[nk] = fh
        return fh

    def same_content(
        self,
        a: Path,
        b: Path,
        stop: Optional[threading.Event] = None,
        b_size: Optional[int] = None,
        b_mtime_ns: Optional[int] = None,
        b_is_disk: bool = False,
    ) -> bool:
        try:
            a_size = a.stat().st_size
            cand_size = b_size if (b_size is not None and b_size >= 0) else b.stat().st_size
            if a_size != cand_size:
                return False
            if self.partial(a) != self.partial(b, size_hint=b_size, mtime_ns_hint=b_mtime_ns, is_disk=b_is_disk):
                return False
            if a_size <= _PARTIAL_CHUNK * 2:
                return True  # částečný hash už pokryl celý soubor
            return self.full(a, stop) == self.full(
                b, stop, size_hint=b_size, mtime_ns_hint=b_mtime_ns, is_disk=b_is_disk
            )
        except OSError:
            return False


def _verify_disk_files(paths: Iterable[str]) -> Dict[str, int]:
    """
    Dávkově ověří existenci a velikost souborů na disku: místo tisíců samostatných ``os.stat()``
    načte každou složku jedním ``os.scandir()``. Vrací ``{cesta: st_size}`` pro existující běžné soubory.
    """
    by_dir: Dict[str, List[Tuple[str, str]]] = {}
    for p in set(paths):
        if not p:
            continue
        parent, name = os.path.split(p)
        by_dir.setdefault(parent or ".", []).append((p, os.path.normcase(name)))
    out: Dict[str, int] = {}
    for parent, items in by_dir.items():
        if len(items) == 1:
            p = items[0][0]
            try:
                st = os.stat(p)
                if stat.S_ISREG(st.st_mode):
                    out[p] = int(st.st_size)
            except OSError:
                pass
            continue
        wanted = {low for _, low in items}
        found: Dict[str, int] = {}
        try:
            with os.scandir(parent) as it:
                for e in it:
                    low = os.path.normcase(e.name)
                    if low not in wanted:
                        continue
                    try:
                        if e.is_symlink():
                            st = os.stat(e.path)
                            if stat.S_ISREG(st.st_mode):
                                found[low] = int(st.st_size)
                        elif e.is_file(follow_symlinks=False):
                            found[low] = int(e.stat(follow_symlinks=False).st_size)
                    except OSError:
                        continue
        except OSError:
            continue
        for p, low in items:
            sz = found.get(low)
            if sz is not None:
                out[p] = sz
    return out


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
    """Velikost → soubory na cílovém disku (jen foto/video přípony), včetně mtime a názvu z ``scandir``."""

    def __init__(self) -> None:
        # size -> [(path_str, mtime_ns, name_lower)]
        self._entries: Dict[int, List[Tuple[str, int, str]]] = {}
        self.files = 0
        self.root: Optional[Path] = None
        self._lock = threading.Lock()

    @property
    def by_size(self) -> Dict[int, List[Path]]:
        with self._lock:
            return {sz: [Path(p) for p, _, _ in lst] for sz, lst in self._entries.items()}

    def add(self, path: Path, size: int, mtime_ns: int = 0) -> None:
        p_str = str(path)
        name_low = path.name.lower()
        if mtime_ns <= 0:
            try:
                mtime_ns = int(path.stat().st_mtime_ns)
            except OSError:
                mtime_ns = 0
        with self._lock:
            self._entries.setdefault(int(size), []).append((p_str, int(mtime_ns), name_low))
            self.files += 1

    def remove(self, path: Path, size: int) -> None:
        p_str = str(path)
        with self._lock:
            lst = self._entries.get(int(size))
            if lst:
                self._entries[int(size)] = [e for e in lst if e[0] != p_str]

    def has_size(self, size: int) -> bool:
        with self._lock:
            return bool(self._entries.get(int(size)))

    def candidates(self, size: int) -> List[Path]:
        with self._lock:
            lst = self._entries.get(int(size))
            return [Path(p) for p, _, _ in lst] if lst else []

    def entry_candidates(self, size: int) -> List[Tuple[str, int, str]]:
        """Vrátí ``[(path_str, mtime_ns, name_lower), ...]`` bez zbytečné alokace ``Path``."""
        with self._lock:
            lst = self._entries.get(int(size))
            return list(lst) if lst else []

    def scan(
        self,
        root: Path,
        skip: Iterable[Path] = (),
        stop: Optional[threading.Event] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self.root = root
        skip_set = {os.path.normcase(os.path.abspath(p)) for p in skip}
        entries: Dict[int, List[Tuple[str, int, str]]] = {}
        files = 0
        stack = [str(root)]
        dirs = 0
        exts = _DISK_EXTENSIONS
        skip_dirs = _DISK_SKIP_DIRS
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
                                if name.startswith((".", "$")) or low in skip_dirs:
                                    continue
                                full = os.path.normcase(os.path.abspath(e.path))
                                if full in skip_set:
                                    continue
                                stack.append(e.path)
                            elif e.is_file(follow_symlinks=False):
                                dot = name.rfind(".")
                                if dot > 0 and name[dot:].lower() in exts:
                                    st = e.stat(follow_symlinks=False)
                                    sz = int(st.st_size)
                                    lst = entries.get(sz)
                                    item = (e.path, int(st.st_mtime_ns), name.lower())
                                    if lst is None:
                                        entries[sz] = [item]
                                    else:
                                        lst.append(item)
                                    files += 1
                        except OSError:
                            continue
            except OSError:
                continue
            if progress is not None and dirs % 50 == 0:
                progress(dirs, files)
        with self._lock:
            self._entries = entries
            self.files = files
        if progress is not None:
            progress(dirs, files)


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
        self.last_hashes: Optional[Tuple[str, str]] = None  # (partial, full) z posledního fetch()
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
        hasher = StreamHasher()
        self.last_hashes = None
        try:
            with open(src, "rb") as fi, open(dst, "wb") as fo:  # zdroj jen pro čtení
                while True:
                    if stop.is_set():
                        raise ImportStopped()
                    buf = fi.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fo.write(buf)
                    hasher.update(buf)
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
        self.last_hashes = hasher.finish()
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
        polls = 0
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
            polls += 1
            time.sleep(0.005 if polls <= 10 else (0.015 if polls <= 30 else 0.05))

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
    error TEXT,
    dest_size INTEGER,
    partial_hash TEXT,
    full_hash TEXT
);
CREATE INDEX IF NOT EXISTS idx_pif_device_path ON phone_import_files(device_key, phone_path);
CREATE INDEX IF NOT EXISTS idx_pif_import ON phone_import_files(import_id, status);
CREATE TABLE IF NOT EXISTS disk_file_hashes (
    path_key TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    partial_hash TEXT,
    full_hash TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dfh_size_full ON disk_file_hashes(size, full_hash);
"""


RESUMABLE_STATUSES = ("interrupted", "stopped", "error")


def ensure_schema(db: FindexDB) -> None:
    with db.transaction() as conn:
        conn.executescript(IMPORT_SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(phone_imports)").fetchall()}
        if "folders_json" not in cols:
            # Vybrané složky z telefonu (NULL = všechny) — kvůli „Pokračovat v importu“
            conn.execute("ALTER TABLE phone_imports ADD COLUMN folders_json TEXT")
        pif_cols = {r[1] for r in conn.execute("PRAGMA table_info(phone_import_files)").fetchall()}
        if "dest_size" not in pif_cols:
            conn.execute("ALTER TABLE phone_import_files ADD COLUMN dest_size INTEGER")
        if "partial_hash" not in pif_cols:
            conn.execute("ALTER TABLE phone_import_files ADD COLUMN partial_hash TEXT")
        if "full_hash" not in pif_cols:
            conn.execute("ALTER TABLE phone_import_files ADD COLUMN full_hash TEXT")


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

_LOOSE_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?=\D|$|\d{6})")
# Stabilní názvy na telefonech, které se pod stejným jménem nepřepisují (epoch ms, FB/Messenger, WhatsApp)
_STABLE_PHONE_EXTRA = re.compile(r"(?:^|\D)(?:1[5-9]\d{11}|(?:fb_img_|received_)\d{10,}|wa\d{4,})(?:\D|$)", re.I)
_NAME_STAMP_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])[-_ T.]?"
    r"([01]\d|2[0-3])[-_.]?([0-5]\d)[-_.]?([0-5]\d)(?:\d{3})?(?!\d)"
)


def _is_stable_mtp_name(name: str, camera: bool = False, drone: bool = False) -> bool:
    """Název, u kterého má smysl přeskočit pomalé MTP čtení velikosti/data při opakovaném skenu."""
    stem = Path(name).stem
    if _LOOSE_DATE.search(stem):
        return True
    if not camera and not drone and _STABLE_PHONE_EXTRA.search(stem):
        return True
    return False


def _name_stamp_dt(name: str) -> Optional[datetime.datetime]:
    """Úplné datum a čas z názvu (``IMG_20240812_101010.jpg`` → ``datetime``)."""
    m = _NAME_STAMP_RE.search(name)
    if not m:
        return None
    try:
        return datetime.datetime(*(int(x) for x in m.groups()))
    except ValueError:
        return None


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
        indexed_disk_info: Optional[
            Callable[[Iterable[int]], Dict[str, Tuple[int, float, Optional[str], Optional[str]]]]
        ] = None,
    ) -> None:
        # cesty na disku → ("ok" | "unindexed" | "outside", id zdroje): je soubor ve Findexu opravdu vidět?
        self.visibility = visibility
        # velikosti → {normcase_abs_path: (file_size, mtime, content_hash_64kb, taken_at_exif)} z media_files
        self.indexed_disk_info = indexed_disk_info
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
            "index_started": False, "index_source_id": None, "speed_bps": 0, "items_per_sec": 0.0, "eta_sec": None,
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

    def _wait_finishing(self) -> None:
        """Vlákno už nastavilo ``running=False``, ale ještě zavírá DB spojení — krátce počkáme na doběh."""
        with self._lock:
            t = self._thread
            running = bool(self._state.get("running"))
        if t is not None and t.is_alive() and not running:
            t.join(timeout=2.0)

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
        self._wait_finishing()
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
            known = self._known_map()
            verified = self._verify_known_paths(known)
            with keep_awake():
                files = self._scan_backend(
                    self._backend, lambda d, n: self._set(dirs=d, found=n), known_map=known, verified_sizes=verified
                )
            # Originály z fotoaparátu první: když je stejná fotka i ve WhatsAppu, zůstane ta z DCIM
            files.sort(key=lambda f: (copy_priority(f.rel_path), f.rel_path.lower()))
            self._files = files
            self._hits = {f.rel_path: w for f in files if (w := self._is_known(f, known, verified))}
            self._set(stage="ready", running=False, found=len(files), summary=self._summary(files),
                      incomplete=list(getattr(self._backend, "incomplete", [])), hidden=self._hidden_info(self._hits.values()),
                      folders=self._folder_summary(files), resume=self._resume_info(files),
                      loc_offer=self._location_offer(files, known_hits=self._hits))
        except ImportStopped:
            self._close_backend()
            self._set(stage="stopped", running=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Import z telefonu — připojení selhalo: %s", exc)
            self._close_backend()
            self._set(stage="error", running=False, error=str(exc))

    def _scan_backend(
        self,
        backend: Any,
        progress: Callable[[int, int], None],
        only: Optional[List[str]] = None,
        known_map: Optional[Dict[str, Tuple[int, float, str, Optional[int], Optional[str], Optional[str], Tuple[str, ...]]]] = None,
        verified_sizes: Optional[Dict[str, int]] = None,
    ) -> List[PhoneFile]:
        if backend.kind != "mtp":
            return backend.scan(self._stop, progress)
        # Fotky se stabilním názvem (datum / unikátní ID), které už na disku jsou: v telefonu se nepřepíšou
        kmap = known_map if known_map is not None else self._known_map()
        vsizes = verified_sizes if verified_sizes is not None else self._verify_known_paths(kmap)
        is_cam = bool(getattr(backend, "camera", False))
        is_drn = bool(getattr(backend, "drone", False))
        known: Dict[str, Tuple[int, float]] = {}
        for rel, hit in kmap.items():
            name = rel.rsplit("/", 1)[-1]
            if (
                hit[0] >= 0
                and _is_stable_mtp_name(name, camera=is_cam, drone=is_drn)
                and self._is_known(PhoneFile("", rel, hit[0], hit[1]), kmap, vsizes)
            ):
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

    def _known_map(
        self,
    ) -> Dict[str, Tuple[int, float, str, Optional[int], Optional[str], Optional[str], Tuple[str, ...]]]:
        """
        Soubory z tohoto zařízení, které už někdy dorazily:
        ``phone_path → (size, mtime, where, dest_size, partial_hash, full_hash, alt_wheres)``.
        """
        conn = self.db._get_conn()
        out: Dict[str, Tuple[int, float, str, Optional[int], Optional[str], Optional[str], Tuple[str, ...]]] = {}
        for r in conn.execute(
            "SELECT phone_path, size, mtime, dest_size, partial_hash, full_hash, "
            "CASE WHEN status='deleted' THEN dup_of ELSE COALESCE(dest_path, dup_of) END AS where_ "
            "FROM phone_import_files "
            "WHERE device_key=? AND status IN ('copied','duplicate','known','deleted') ORDER BY id",
            (self._device_key(),),
        ):
            where = str(r["where_"] or "")
            if not where:
                continue
            rel = str(r["phone_path"])
            sz = int(r["size"])
            mt = float(r["mtime"])
            dsz = int(r["dest_size"]) if r["dest_size"] is not None else None
            ph = str(r["partial_hash"]) if r["partial_hash"] else None
            fh = str(r["full_hash"]) if r["full_hash"] else None
            prev = out.get(rel)
            alts: List[str] = []
            if prev is not None:
                same_ver = (
                    (sz < 0 or prev[0] < 0 or sz == prev[0])
                    and (not mt or not prev[1] or _same_mtime(mt, prev[1], allow_tz_shift=True))
                )
                if same_ver:
                    if dsz is None:
                        dsz = prev[3]
                    if ph is None:
                        ph = prev[4]
                    if fh is None:
                        fh = prev[5]
                    if sz < 0:
                        sz = prev[0]
                    if not mt:
                        mt = prev[1]
                    for old_w in (prev[2], *prev[6]):
                        if old_w and old_w != where and old_w not in alts:
                            alts.append(old_w)
            out[rel] = (sz, mt, where, dsz, ph, fh, tuple(alts[:4]))
        return out

    @staticmethod
    def _verify_known_paths(known: Dict[str, Any]) -> Dict[str, int]:
        """Jedním dávkovým průchodem složek ověří existenci a velikost všech známých cest na disku."""
        paths: List[str] = []
        for hit in known.values():
            if len(hit) >= 3 and hit[2]:
                paths.append(str(hit[2]))
            if len(hit) > 6 and hit[6]:
                paths.extend(str(w) for w in hit[6] if w)
        return _verify_disk_files(paths)

    def _is_known(
        self,
        f: PhoneFile,
        known: Dict[str, Any],
        verified_sizes: Optional[Dict[str, int]] = None,
    ) -> Optional[str]:
        hit = known.get(f.rel_path)
        if not hit:
            return None
        size, mtime, where = int(hit[0]), float(hit[1]), str(hit[2])
        dest_size = hit[3] if len(hit) > 3 else None
        alt_wheres = hit[6] if len(hit) > 6 else ()
        sizes = {s for s in (f.size, size) if s >= 0}  # telefon velikost někdy nehlásí
        if len(sizes) > 1:
            return None
        if f.mtime and mtime and not _same_mtime(f.mtime, mtime, allow_tz_shift=True):
            return None
        # U iPhonu (HEIC → JPG) se velikost na disku liší od velikosti v telefonu — ověříme dest_size
        disk_sizes = {int(dest_size)} if (dest_size is not None and int(dest_size) >= 0) else sizes
        for cand_where in (where, *alt_wheres):
            if not cand_where:
                continue
            if verified_sizes is not None:
                st_size = verified_sizes.get(cand_where)
                if st_size is not None and (not disk_sizes or st_size in disk_sizes):
                    return cand_where
            else:
                try:
                    st = os.stat(cand_where)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and (not disk_sizes or st.st_size in disk_sizes):
                    return cand_where
        return None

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
        self._wait_finishing()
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
                      speed_bps=0, items_per_sec=0.0, eta_sec=None,
                      free_bytes=shutil.disk_usage(dest).free)
            folders_json = json.dumps(sorted(set(folders))) if folders is not None else None
            args = (dest, layout, bool(skip_duplicates), chosen, bool(index_after), scan_root, folders_json)
            self._thread = threading.Thread(target=self._closing_db, args=(self._run_import, *args), daemon=True, name="findex-phone-import")
            self._thread.start()
        return self.status()

    # --- jen polohy ---

    def _location_matches(
        self, files: List[PhoneFile], videos: bool = True, known_hits: Optional[Dict[str, str]] = None
    ) -> List[Any]:
        from findex import phone_geo

        if known_hits is not None:
            is_known_rel = known_hits.__contains__
        else:
            known = self._known_map()
            verified = self._verify_known_paths(known)
            hits = {f.rel_path for f in files if self._is_known(f, known, verified)}
            is_known_rel = hits.__contains__
        # Soubor, který z tohoto telefonu zkopíroval sám Findex, je na disku tentýž — polohu navíc nemá
        empty = phone_geo.without_gps(self.db, self._device_key())
        todo = [f for f in files if (videos or media_kind(f.name) == "photo") and not is_known_rel(f.rel_path)
                and empty.get(f.rel_path) != (int(f.size), float(f.mtime))]
        return phone_geo.plan_matches(phone_geo.load_targets(self.db), todo, media_kind)

    def _location_offer(
        self, files: List[PhoneFile], known_hits: Optional[Dict[str, str]] = None
    ) -> Optional[Dict[str, Any]]:
        """Kolika souborům archivu bez polohy odpovídá něco v telefonu (podle názvu a času, bez čtení telefonu)."""
        if self._state["camera"] or self._state["drone"]:
            return None  # platí jen pro originály v telefonu (u dronu se GPS zkopíruje přímo s EXIF / .SRT)
        try:
            matches = self._location_matches(files, known_hits=known_hits)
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
        self._wait_finishing()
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

    def _record(
        self,
        import_id: int,
        f: PhoneFile,
        status: str,
        dest: Optional[Path] = None,
        dup_of: Optional[Path] = None,
        error: Optional[str] = None,
        size: Optional[int] = None,
        partial_hash_val: Optional[str] = None,
        full_hash_val: Optional[str] = None,
    ) -> int:
        with self.db.transaction() as conn:
            # Velikost, kterou telefon nehlásil, je po přenosu známá — příště se soubor pozná;
            # dest_size si pamatuje skutečnou velikost na disku (důležité u iPhonu HEIC → JPG)
            dev_size = int(f.size if f.size >= 0 or size is None else size)
            disk_size = int(size) if size is not None else (dev_size if dev_size >= 0 else None)
            cur = conn.execute(
                "INSERT INTO phone_import_files"
                "(import_id, device_key, phone_path, size, mtime, dest_path, status, dup_of, error, dest_size, partial_hash, full_hash) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    import_id, self._device_key(), f.rel_path, dev_size, float(f.mtime),
                    str(dest) if dest else None, status, str(dup_of) if dup_of else None, error,
                    disk_size, partial_hash_val, full_hash_val,
                ),
            )
            return int(cur.lastrowid)

    def _add_error(self, msg: str) -> None:
        with self._lock:
            self._state["errors"] += 1
            self._state["error_list"].append(msg)

    @staticmethod
    def _order_candidates(
        f: PhoneFile, entries: List[Tuple[str, int, str]], size: int, hc: HashCache
    ) -> List[Tuple[str, int, str]]:
        """Seřadí kandidáty stejné velikosti: nejdřív shodný název + čas, pak už kešované hashe."""
        if len(entries) <= 1:
            return entries
        f_name = f.name.lower()
        date_name = bool(_LOOSE_DATE.search(Path(f.name).stem))

        def rank(e: Tuple[str, int, str]) -> Tuple[int, int, int]:
            p_str, mt_ns, n_low = e
            same_name = 0 if n_low == f_name else 1
            same_mt = (
                0 if (f.mtime > 0 and mt_ns > 0 and _same_mtime(f.mtime, mt_ns / 1e9, allow_tz_shift=date_name)) else 1
            )
            cached = 0 if hc.has_cached_partial(Path(p_str), size, mt_ns) else 1
            return (same_name, same_mt, cached)

        return sorted(entries, key=rank)

    def _check_fs_duplicate(
        self,
        src: Path,
        f: PhoneFile,
        entries: List[Tuple[str, int, str]],
        hc: HashCache,
        cand_pool: Optional[ThreadPoolExecutor] = None,
    ) -> Tuple[Optional[Path], Optional[str], Optional[str], int]:
        """
        Přímo nad zdrojovým souborem na FS (SD karta / disk) bez kopírování do dočasné složky ověří,
        jestli už totožný obsah na cílovém disku existuje.
        Chyby čtení zdroje (``src``) propouští ven kvůli detekci odpojené karty; chyby čtení kandidátů přeskočí.
        """
        if self._stop.is_set():
            raise ImportStopped()
        st = src.stat()
        size = int(st.st_size)
        if not entries or (f.size >= 0 and size != f.size):
            return None, None, None, size
        src_p = hc.partial(src, is_disk=False)
        ordered = self._order_candidates(f, entries, size, hc)
        f_name_low = f.name.lower()
        date_name = bool(_LOOSE_DATE.search(Path(f.name).stem))
        src_full: Optional[str] = None
        src_sampled: Optional[str] = None
        can_sample = size > _SAMPLED_VERIFY_MIN_BYTES and not is_raw(f.name)
        for p_str, cand_mtime_ns, cand_name_low in ordered:
            if self._stop.is_set():
                raise ImportStopped()
            cand = Path(p_str)
            try:
                cand_p = hc.partial(cand, size_hint=size, mtime_ns_hint=cand_mtime_ns, is_disk=True)
            except OSError:
                continue
            if cand_p != src_p:
                continue
            if size <= _PARTIAL_CHUNK * 2:
                # Částečný hash už pokryl 100 % obsahu souboru
                return cand, src_p, None, size
            # Velké video (> 16 MB) se shodným názvem, velikostí i časem: 9 kontrolních 64KB bloků napříč souborem
            if (
                can_sample
                and cand_name_low == f_name_low
                and f.mtime > 0
                and cand_mtime_ns > 0
                and _same_mtime(f.mtime, cand_mtime_ns / 1e9, allow_tz_shift=date_name)
            ):
                if src_sampled is None:
                    src_sampled = hc.sampled(src, stop=self._stop, is_disk=False)
                try:
                    cand_s = hc.sampled(cand, stop=self._stop, is_disk=True)
                except OSError:
                    continue
                if cand_s == src_sampled:
                    return cand, src_p, None, size
                continue
            # Plné 100% ověření BLAKE2b (u souborů >= 1 MB bez keše čteme kartu a cílový disk současně)
            if (
                cand_pool is not None
                and src_full is None
                and size >= 1024 * 1024
                and not hc.has_cached_full(cand, size, cand_mtime_ns)
            ):
                cand_fut = cand_pool.submit(hc.full, cand, self._stop, size, cand_mtime_ns, True)
                src_full = hc.full(src, stop=self._stop, is_disk=False)
                try:
                    cand_f = cand_fut.result()
                except OSError:
                    continue
            else:
                if src_full is None:
                    src_full = hc.full(src, stop=self._stop, is_disk=False)
                try:
                    cand_f = hc.full(cand, stop=self._stop, size_hint=size, mtime_ns_hint=cand_mtime_ns, is_disk=True)
                except OSError:
                    continue
            if src_full == cand_f:
                return cand, src_p, src_full, size
        return None, src_p, src_full, size

    def _mtp_fast_disk_match(
        self,
        f: PhoneFile,
        entries: List[Tuple[str, int, str]],
        hc: HashCache,
    ) -> Optional[Tuple[Path, int]]:
        """
        Rychlá kontrola pro MTP bez stahování celého souboru z telefonu:
        vyžaduje přesnou shodu názvu souboru, přesnou velikost v bajtech (>= 4 KB, ne RAW, ne iPhone)
        a nezávislé potvrzení času (shodný mtime, nebo EXIF/video čas pořízení z databáze Findexu).
        """
        if (
            self._backend is None
            or self._backend.kind != "mtp"
            or not getattr(self._backend, "exact_size", False)
            or f.size < _MTP_FAST_MATCH_MIN_BYTES
            or is_raw(f.name)
            or not entries
        ):
            return None
        f_name_low = f.name.lower()
        date_name = bool(_LOOSE_DATE.search(Path(f.name).stem))
        f_stamp = _name_stamp_dt(f.name)
        for p_str, cand_mtime_ns, cand_name_low in entries:
            if cand_name_low != f_name_low:
                continue
            # 1) Shodný mtime (u názvů bez data striktně ±2 s; u datových názvů i posun o celé hodiny pásma)
            if f.mtime > 0 and cand_mtime_ns > 0:
                if _same_mtime(f.mtime, cand_mtime_ns / 1e9, allow_tz_shift=date_name):
                    return Path(p_str), cand_mtime_ns
            # 2) Pokud Windows Průzkumník dřív změnil mtime při kopírování: ověřit proti EXIF/video času z Findexu
            if f_stamp is not None:
                taken_str = hc.indexed_taken_at(p_str)
                if taken_str:
                    try:
                        taken_dt = datetime.datetime.fromisoformat(taken_str[:19])
                        if abs((f_stamp - taken_dt).total_seconds()) <= 2.0:
                            return Path(p_str), cand_mtime_ns
                    except ValueError:
                        pass
        return None

    def _copy_to_dest_staging(self, src: Path, staging: Path) -> Tuple[Path, Optional[str], Optional[str]]:
        """Zkopíruje soubor z rychlé SSD dočasné složky do staging složky na cílovém disku (pro atomický rename)."""
        staging.mkdir(parents=True, exist_ok=True)
        dst = staging / src.name
        hasher = StreamHasher()
        try:
            with open(src, "rb") as fi, open(dst, "wb") as fo:
                while True:
                    if self._stop.is_set():
                        raise ImportStopped()
                    buf = fi.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fo.write(buf)
                    hasher.update(buf)
        except Exception:
            _unlink_quiet(dst)
            raise
        ph, fh = hasher.finish()
        return dst, ph, fh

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
        ssd_staging: Optional[Path] = None
        if self.temp_dir is not None:
            try:
                cand_tmp = Path(self.temp_dir) / f"findex-mtp-dup-{import_id}"
                if not _path_inside(cand_tmp, disk_scan_root(dest)):
                    ssd_staging = cand_tmp
            except Exception:
                ssd_staging = None
        status, message = "done", ""
        new_files: List[Tuple[int, Path, PhoneFile]] = []
        hc = HashCache(persist=True)
        index: Optional[DiskIndex] = None
        wheres: List[str] = []  # všechny soubory z telefonu, které na disku jsou
        pending_dup_rows: List[Tuple[Any, ...]] = []
        last_db_flush = time.monotonic()
        fs_pool: Optional[ThreadPoolExecutor] = None
        cand_pool: Optional[ThreadPoolExecutor] = None
        device_key = self._device_key()

        def flush_pending(force: bool = False) -> None:
            nonlocal last_db_flush
            now = time.monotonic()
            if not force and len(pending_dup_rows) < 50 and hc.pending_count() < 50 and (now - last_db_flush) < 0.5:
                return
            if pending_dup_rows:
                batch = list(pending_dup_rows)
                pending_dup_rows.clear()
                with self.db.transaction() as conn:
                    conn.executemany(
                        "INSERT INTO phone_import_files"
                        "(import_id, device_key, phone_path, size, mtime, status, dup_of, dest_size, partial_hash, full_hash) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
            hc.flush(self.db)
            last_db_flush = now

        awake = keep_awake()
        awake.__enter__()
        try:
            # 1) Co už dřív dorazilo, se ověří jedním dávkovým scandir a zapíše najednou
            known = self._known_map()
            verified = self._verify_known_paths(known)
            todo: Any = deque()
            rows = []
            # Soubory z historie, které zmizely ze staré cesty, ale známe jejich plný hash (mohly se jen přesunout)
            moved_hist: Dict[str, Tuple[int, Optional[str], str]] = {}
            for f in files:
                where = self._is_known(f, known, verified)
                if where and not skip_dup and not _path_inside(Path(where), dest):
                    where = None  # bez přeskakování duplicit se nepřeskočí kopie v jiné složce — jen v této
                if where:
                    hit = known.get(f.rel_path)
                    dsz = hit[3] if (hit and len(hit) > 3) else (f.size if f.size >= 0 else None)
                    ph = hit[4] if (hit and len(hit) > 4) else None
                    fh = hit[5] if (hit and len(hit) > 5) else None
                    wheres.append(where)
                    rows.append((import_id, device_key, f.rel_path, int(f.size), float(f.mtime), "known", where, dsz, ph, fh))
                else:
                    if skip_dup:
                        hit = known.get(f.rel_path)
                        if hit and len(hit) > 5 and hit[5]:
                            h_sz, h_mt = int(hit[0]), float(hit[1])
                            sz_ok = f.size < 0 or h_sz < 0 or f.size == h_sz
                            mt_ok = not f.mtime or not h_mt or _same_mtime(f.mtime, h_mt, allow_tz_shift=True)
                            dsz = int(hit[3]) if (hit[3] is not None and int(hit[3]) >= 0) else (f.size if f.size >= 0 else h_sz)
                            if sz_ok and mt_ok and dsz >= 0:
                                moved_hist[f.rel_path] = (dsz, hit[4], str(hit[5]))
                    todo.append((f, 0))
            if rows:
                with self.db.transaction() as conn:
                    conn.executemany(
                        "INSERT INTO phone_import_files"
                        "(import_id, device_key, phone_path, size, mtime, status, dup_of, dest_size, partial_hash, full_hash) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        rows,
                    )
            finished = len(rows)
            self._set(skipped_known=len(rows), done=finished, bytes_total=sum(max(0, f.size) for f, _ in todo))

            # 2) Rejstřík celého cílového disku + přednačtení keše hashů z SQLite — jen když je co kontrolovat
            root = Path(scan_root) if scan_root else disk_scan_root(dest)
            self._set(disk_root=str(root))
            if todo and skip_dup:
                index = DiskIndex()
                skip = [dest / STAGING_DIR_NAME] + (self.skip_paths() if self.skip_paths else [])
                index.scan(root, skip=skip, stop=self._stop, progress=lambda d, n: self._set(disk_files=n))
                self._set(disk_files=index.files)
                wanted_sizes = {f.size for f, _ in todo if f.size >= 0}
                wanted_sizes.update(dsz for dsz, _, _ in moved_hist.values() if dsz >= 0)
                needed_sizes = [s for s in wanted_sizes if index.has_size(s)]
                indexed_info = None
                if needed_sizes and self.indexed_disk_info is not None:
                    try:
                        indexed_info = self.indexed_disk_info(needed_sizes)
                    except Exception as exc:  # noqa: BLE001 — jen zrychlení
                        logger.debug("Načtení indexovaných hashů selhalo: %s", exc)
                if needed_sizes:
                    hc.preload(self.db, needed_sizes, indexed_info=indexed_info)

                # 2b) Přesunuté soubory z historie: najít na novém místě na disku podle plného hashe bez čtení zařízení
                if moved_hist:
                    still_todo: Any = deque()
                    moved_rows = []
                    for f, tries in todo:
                        mh = moved_hist.get(f.rel_path)
                        found_where: Optional[Path] = None
                        if mh is not None:
                            dsz, h_ph, h_fh = mh
                            for p_str, mt_ns, _n_low in index.entry_candidates(dsz):
                                if self._stop.is_set():
                                    raise ImportStopped()
                                cand = Path(p_str)
                                try:
                                    if h_ph and hc.partial(cand, size_hint=dsz, mtime_ns_hint=mt_ns, is_disk=True) != h_ph:
                                        continue
                                    if hc.full(cand, stop=self._stop, size_hint=dsz, mtime_ns_hint=mt_ns, is_disk=True) == h_fh:
                                        found_where = cand
                                        break
                                except OSError:
                                    continue
                        if found_where is not None:
                            wheres.append(str(found_where))
                            moved_rows.append((
                                import_id, device_key, f.rel_path, int(f.size), float(f.mtime),
                                "known", str(found_where), mh[0], mh[1], mh[2],
                            ))
                        else:
                            still_todo.append((f, tries))
                    if moved_rows:
                        with self.db.transaction() as conn:
                            conn.executemany(
                                "INSERT INTO phone_import_files"
                                "(import_id, device_key, phone_path, size, mtime, status, dup_of, dest_size, partial_hash, full_hash) "
                                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                                moved_rows,
                            )
                        finished += len(moved_rows)
                        todo = still_todo
                        self._set(
                            skipped_known=len(rows) + len(moved_rows),
                            done=finished,
                            bytes_total=sum(max(0, f.size) for f, _ in todo),
                        )

            # 3) Kopírování a blesková kontrola duplicit
            self._set(stage="copying")
            taken: set = set()
            newly_added_by_size: Dict[int, List[Tuple[str, int, str]]] = {}
            t0 = time.monotonic()
            bytes_base = 0
            processed_todo = 0
            consecutive_errors = 0
            progressed = True  # přenesl se od posledního připojení aspoň jeden soubor?
            last_ui_ts = 0.0
            cached_free = self._state.get("free_bytes")
            last_free_ts = t0
            copied_since_free = 0

            # U souborového zdroje (SD karta / disk) předpočítáváme kontroly kandidátů na 4 vláknech bez kopírování
            is_fs = self._backend is not None and self._backend.kind == "fs"
            prefetch_win = 16
            prefetch: Dict[int, Future] = {}
            if is_fs and index is not None:
                cand_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="findex-cand-hash")
                if len(todo) > 1:
                    fs_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="findex-fs-dup")

            def fill_prefetch() -> None:
                if fs_pool is None or index is None or self._backend is None:
                    return
                if len(prefetch) >= prefetch_win:
                    return
                for item_f, item_tries in todo:
                    if len(prefetch) >= prefetch_win:
                        break
                    fid = id(item_f)
                    if fid in prefetch or item_tries != 0 or item_f.size < 0:
                        continue
                    cands = index.entry_candidates(item_f.size)
                    if not cands:
                        continue
                    src_p = self._backend.root / item_f.rel_path
                    prefetch[fid] = fs_pool.submit(self._check_fs_duplicate, src_p, item_f, cands, hc, cand_pool)

            def update_progress(cur_rel: Optional[str], force: bool = False) -> None:
                nonlocal last_ui_ts
                now = time.monotonic()
                if not force and (now - last_ui_ts) < 0.05:
                    return
                last_ui_ts = now
                elapsed = max(0.001, now - t0)
                speed = bytes_base / elapsed
                ips = round(processed_todo / elapsed, 1) if processed_todo else 0.0
                left_b = max(0, self._state["bytes_total"] - bytes_base)
                eta = int(left_b / speed) if (speed > 0 and left_b > 0) else None
                self._set(
                    current=cur_rel, done=finished, bytes_done=bytes_base,
                    speed_bps=int(speed), items_per_sec=ips, eta_sec=eta,
                )

            while todo:
                if self._stop.is_set():
                    raise ImportStopped()
                fill_prefetch()
                f, tries = todo.popleft()
                update_progress(f.rel_path)

                # 3a) Rychlá kontrola bez kopírování do staging
                fs_prechecked_size: Optional[int] = None
                if index is not None:
                    if is_fs and self._backend is not None:
                        src = self._backend.root / f.rel_path
                        fut = prefetch.pop(id(f), None)
                        dup_fs: Optional[Path] = None
                        src_p_h: Optional[str] = None
                        src_f_h: Optional[str] = None
                        actual_sz: Optional[int] = None
                        precheck_failed = False
                        try:
                            if fut is not None:
                                dup_fs, src_p_h, src_f_h, actual_sz = fut.result()
                            elif f.size >= 0 and index.has_size(f.size):
                                dup_fs, src_p_h, src_f_h, actual_sz = self._check_fs_duplicate(
                                    src, f, index.entry_candidates(f.size), hc, cand_pool
                                )
                            elif f.size >= 0:
                                actual_sz = f.size
                            # Mohla vzniknout nová duplicita uvnitř téže karty (DCIM → WhatsApp) po odeslání prefetch
                            if dup_fs is None and actual_sz is not None:
                                extra = newly_added_by_size.get(actual_sz)
                                if extra:
                                    dup_fs, src_p_h, src_f_h, actual_sz = self._check_fs_duplicate(
                                        src, f, extra, hc, cand_pool
                                    )
                        except ImportStopped:
                            raise
                        except OSError:
                            precheck_failed = True
                            if not self._backend.root.is_dir():
                                raise PhoneImportError(
                                    "Karta nebo disk se odpojily. Připojte je a spusťte import znovu — "
                                    "co už je zkopírované, se přeskočí."
                                )
                        if not precheck_failed:
                            fs_prechecked_size = actual_sz
                            if dup_fs is not None:
                                hc.forget(src)
                                finished += 1
                                processed_todo += 1
                                sz_val = actual_sz if actual_sz is not None else max(0, f.size)
                                bytes_base += max(0, sz_val)
                                pending_dup_rows.append((
                                    import_id, device_key, f.rel_path, int(f.size if f.size >= 0 else sz_val),
                                    float(f.mtime), "duplicate", str(dup_fs), int(sz_val), src_p_h, src_f_h,
                                ))
                                wheres.append(str(dup_fs))
                                with self._lock:
                                    self._state["skipped_duplicates"] += 1
                                flush_pending(force=False)
                                update_progress(f.rel_path)
                                continue
                            hc.forget(src)
                    elif self._backend is not None and self._backend.kind == "mtp":
                        if f.size >= _MTP_FAST_MATCH_MIN_BYTES and index.has_size(f.size):
                            fast_hit = self._mtp_fast_disk_match(f, index.entry_candidates(f.size), hc)
                            if fast_hit is not None:
                                fast_dup, fast_mt_ns = fast_hit
                                f_ph, f_fh = hc.peek_disk_hashes(fast_dup, f.size, fast_mt_ns)
                                finished += 1
                                processed_todo += 1
                                bytes_base += max(0, f.size)
                                pending_dup_rows.append((
                                    import_id, device_key, f.rel_path, int(f.size),
                                    float(f.mtime), "duplicate", str(fast_dup), int(f.size), f_ph, f_fh,
                                ))
                                wheres.append(str(fast_dup))
                                with self._lock:
                                    self._state["skipped_duplicates"] += 1
                                flush_pending(force=False)
                                update_progress(f.rel_path)
                                continue

                # 3b) Kontrola volného místa jen když soubor opravdu přenášíme
                need = max(0, f.size) + MIN_FREE_BYTES
                now_f = time.monotonic()
                if (
                    cached_free is None
                    or cached_free < max(need * 2, 5 * 1024 * 1024 * 1024)
                    or copied_since_free >= 512 * 1024 * 1024
                    or (now_f - last_free_ts) >= 2.0
                ):
                    try:
                        cached_free = shutil.disk_usage(dest).free
                    except OSError:
                        cached_free = need
                    last_free_ts = now_f
                    copied_since_free = 0
                    self._set(free_bytes=cached_free)
                if cached_free < need:
                    raise PhoneImportError(
                        f"Na cílovém disku došlo místo (volno {format_bytes_human(cached_free)}). "
                        "Uvolněte místo a spusťte import znovu — co už je zkopírované, se přeskočí."
                    )

                def on_bytes(n: int, _base: int = bytes_base) -> None:
                    elapsed = max(0.001, time.monotonic() - t0)
                    done_b = _base + n
                    speed = done_b / elapsed
                    left = max(0, self._state["bytes_total"] - done_b)
                    ips = round(processed_todo / elapsed, 1) if processed_todo else 0.0
                    self._set(
                        bytes_done=done_b, speed_bps=int(speed), items_per_sec=ips,
                        eta_sec=int(left / speed) if speed > 0 else None,
                    )

                # U MTP kandidáta na duplicitu přenášíme na rychlé interní SSD (nezapisuje zbytečně na USB HDD)
                fetch_dir = staging
                if (
                    ssd_staging is not None
                    and self._backend is not None
                    and self._backend.kind == "mtp"
                    and index is not None
                    and f.size >= 0
                    and index.has_size(f.size)
                ):
                    try:
                        ssd_staging.mkdir(parents=True, exist_ok=True)
                        if shutil.disk_usage(ssd_staging).free >= need:
                            fetch_dir = ssd_staging
                    except OSError:
                        fetch_dir = staging

                if hasattr(self._backend, "last_hashes"):
                    self._backend.last_hashes = None
                try:
                    staged = self._backend.fetch(f, fetch_dir, self._stop, on_bytes)
                    consecutive_errors = 0
                    progressed = True
                except ImportStopped:
                    raise
                except Exception as exc:  # noqa: BLE001
                    flush_pending(force=True)
                    consecutive_errors += 1
                    if tries == 0:
                        todo.append((f, 1))  # zkusí se ještě jednou, až budou hotové ostatní
                    else:
                        self._record(import_id, f, "error", error=str(exc)[:300])
                        self._add_error(f"{f.rel_path}: {exc}")
                        finished += 1
                        processed_todo += 1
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
                                    processed_todo += 1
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
                processed_todo += 1
                size = staged.stat().st_size
                bytes_base += max(0, f.size if f.size >= 0 else size)
                copied_since_free += size
                if cached_free is not None:
                    cached_free = max(0, cached_free - size)

                lh = getattr(self._backend, "last_hashes", None)
                if lh is not None:
                    hc.remember(staged, partial=lh[0], full=lh[1])

                # Shoduje se obsahem s něčím, co už na disku je? (přeskočí se, pokud už FS pre-check velikost ověřil)
                dup: Optional[Path] = None
                if index is not None and not (fs_prechecked_size is not None and fs_prechecked_size == size):
                    cands = index.entry_candidates(size)
                    if cands:
                        for p_str, cand_mt_ns, _n_low in self._order_candidates(f, cands, size, hc):
                            cand = Path(p_str)
                            if hc.same_content(
                                staged, cand, self._stop, b_size=size, b_mtime_ns=cand_mt_ns, b_is_disk=True
                            ):
                                dup = cand
                                break
                if dup is not None:
                    nk_st = _norm_key(staged)
                    with hc._lock:
                        st_ph = hc._partial.get(nk_st)
                        st_fh = hc._full.get(nk_st)
                    hc.forget(staged)
                    _unlink_quiet(staged)
                    pending_dup_rows.append((
                        import_id, device_key, f.rel_path, int(f.size if f.size >= 0 else size),
                        float(f.mtime), "duplicate", str(dup), int(size), st_ph, st_fh,
                    ))
                    wheres.append(str(dup))
                    with self._lock:
                        self._state["skipped_duplicates"] += 1
                    flush_pending(force=False)
                    update_progress(f.rel_path)
                    continue

                rel_dir = target_rel_dir(f, layout)
                target_dir = dest / rel_dir if rel_dir else dest
                target_dir.mkdir(parents=True, exist_ok=True)
                name = _safe_name(f.name)
                if staged.suffix.lower() != Path(name).suffix.lower() and media_kind(staged.name):
                    name = Path(name).stem + staged.suffix  # např. iPhone převedl HEIC na JPG
                target = _unique_target(target_dir, name, taken)
                if fetch_dir != staging:
                    # Bylo staženo na SSD temp kvůli kontrole duplicity, ale je to nový soubor → přesun přes staging na dest
                    dest_staged, cp_ph, cp_fh = self._copy_to_dest_staging(staged, staging)
                    hc.forget(staged)
                    _unlink_quiet(staged)
                    os.replace(dest_staged, target)
                    hc.remember(target, partial=cp_ph, full=cp_fh)
                    staged_src_for_move: Optional[Path] = None
                else:
                    os.replace(staged, target)
                    staged_src_for_move = staged
                if f.mtime > 0:
                    try:
                        os.utime(target, (f.mtime, f.mtime))
                    except OSError:
                        pass
                try:
                    target_mtime_ns = int(target.stat().st_mtime_ns)
                except OSError:
                    target_mtime_ns = 0
                if staged_src_for_move is not None:
                    ph_t, fh_t = hc.move(staged_src_for_move, target, size=size, mtime_ns=target_mtime_ns, persist=True)
                else:
                    nk_t = _norm_key(target)
                    with hc._lock:
                        ph_t, fh_t = hc._partial.get(nk_t), hc._full.get(nk_t)
                    hc.remember(target, partial=ph_t, full=fh_t, size=size, mtime_ns=target_mtime_ns, persist=True)
                if media_kind(f.name) == "video" and hasattr(self._backend, "copy_sidecar"):
                    try:
                        self._backend.copy_sidecar(f, target, staging, self._stop)
                    except ImportStopped:
                        raise
                    except Exception as exc:  # noqa: BLE001 — doprovodný .SRT nesmí shodit import videa
                        logger.debug("Kopírování doprovodného .SRT pro %s selhalo: %s", f.rel_path, exc)
                taken.add(os.path.normcase(str(target)))
                flush_pending(force=False)
                row_id = self._record(
                    import_id, f, "copied", dest=target, size=size, partial_hash_val=ph_t, full_hash_val=fh_t
                )
                new_files.append((row_id, target, f))
                entry_tuple = (str(target), target_mtime_ns, target.name.lower())
                if index is not None:
                    index.add(target, size, mtime_ns=target_mtime_ns)
                newly_added_by_size.setdefault(size, []).append(entry_tuple)
                with self._lock:
                    self._state["copied"] += 1
                update_progress(f.rel_path, force=True)
            flush_pending(force=True)
            update_progress(None, force=True)
            self._set(done=len(files), current=None)
        except ImportStopped:
            status, message = "stopped", "Import byl zastaven. Co se stihlo zkopírovat, zůstává; příště se to přeskočí."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Import z telefonu selhal: %s", exc)
            status, message = "error", str(exc)
        finally:
            if fs_pool is not None:
                fs_pool.shutdown(wait=True, cancel_futures=True)
            if cand_pool is not None:
                cand_pool.shutdown(wait=True, cancel_futures=True)
            try:
                flush_pending(force=True)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Uložení dávky importu selhalo: %s", exc)
            awake.__exit__(None, None, None)
            # Telefon už není potřeba — spojení zavřít a oznámit, že jde odpojit
            self._close_backend()
            for stg in (ssd_staging, staging):
                if stg is None:
                    continue
                _wait_and_clear(stg, seconds=3.0)
                try:
                    stg.rmdir()
                except OSError:
                    pass
            try:
                staging.parent.rmdir()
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
        ordered = sorted(new_files, key=lambda t: t[0])
        sized: List[Tuple[int, Path, PhoneFile, int]] = []
        for row_id, path, f in ordered:
            try:
                sized.append((row_id, path, f, int(path.stat().st_size)))
            except OSError:
                continue
        if index is None:  # po importu s přeskakováním duplicit se použije rejstřík, který už je hotový
            index = DiskIndex()
            index.scan(root, skip=skip, stop=self._stop)
            needed = [s for s in {sz for _, _, _, sz in sized} if index.has_size(s)]
            if needed:
                indexed_info = None
                if self.indexed_disk_info is not None:
                    try:
                        indexed_info = self.indexed_disk_info(needed)
                    except Exception:
                        pass
                hc.preload(self.db, needed, indexed_info=indexed_info)
        updates: List[Tuple[str, int]] = []
        earlier_new: set = set()
        for row_id, path, f, size in sized:
            if self._stop.is_set():
                raise ImportStopped()
            path_key = os.path.normcase(str(path))
            cands = index.entry_candidates(size)
            match: Optional[Path] = None
            if len(cands) > 1 or (cands and os.path.normcase(cands[0][0]) != path_key):
                for p_str, cand_mt_ns, _n_low in self._order_candidates(f, cands, size, hc):
                    key = os.path.normcase(p_str)
                    if key == path_key:
                        continue
                    # Nový soubor se porovnává s tím, co na disku bylo, nebo s dřívější novou kopií
                    if key in new_set and key not in earlier_new:
                        continue
                    cand = Path(p_str)
                    if hc.same_content(path, cand, self._stop, b_size=size, b_mtime_ns=cand_mt_ns, b_is_disk=True):
                        match = cand
                        break
            earlier_new.add(path_key)
            if match is not None:
                updates.append((str(match), row_id))
        if updates:
            with self.db.transaction() as conn:
                conn.executemany("UPDATE phone_import_files SET dup_of=? WHERE id=?", updates)
        hc.flush(self.db)
        return len(updates)


def phone_import_available() -> Dict[str, Any]:
    return {"platform": sys.platform, "mtp": os.name == "nt", "script": PS_SCRIPT.is_file()}
