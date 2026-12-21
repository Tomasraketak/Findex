"""
Čtení polohy přímo ze souboru — odolně a jen z hlaviček (nic se nezapisuje, obraz se nedekóduje).

Pillow stačí na běžné fotky, ale u části souborů z telefonů polohu nevrátí: poškozená část EXIFu,
sekundy zapsané jako 0/0, souřadnice jen ve stupních nebo jen v XMP. Tady se proto hlavička projde
znovu vlastním tolerantním čtením a k výsledku se vrátí i **proč** poloha chybí:

* ``found`` — poloha nalezena
* ``wiped`` — pole pro souřadnice v souboru je, ale prázdné (samé nuly): telefon neměl GPS fix, nebo
  polohu vynulovala aplikace při kopírování / sdílení
* ``empty`` — GPS blok existuje, ale souřadnice v něm nejsou (v aparátu vypnuté ukládání polohy)
* ``none``  — soubor o poloze neříká nic
* ``error`` — hlavička nešla přečíst
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Tuple

from findex.metadata import _normalize_exif_datetime, gps_value_to_decimal, valid_gps

_TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"IIRO", b"IIU\x00")
_EXIF_RE = re.compile(rb"Exif\x00\x00(?=II\*\x00|MM\x00\*)")
_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.DOTALL)
_XMP_NS = b"http://ns.adobe.com/xap/1.0/\x00"
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_MAX_BLOCK = 8 * 1024 * 1024
_SCAN_BYTES = 4 * 1024 * 1024
_STATE_RANK = {"error": 0, "none": 1, "empty": 2, "wiped": 3, "found": 4}


@dataclass
class GpsRead:
    lat: Optional[float] = None
    lon: Optional[float] = None
    state: str = "none"
    taken_at: Optional[str] = None

    def merge(self, other: "GpsRead") -> None:
        if _STATE_RANK[other.state] > _STATE_RANK[self.state]:
            self.lat, self.lon, self.state = other.lat, other.lon, other.state
        self.taken_at = self.taken_at or other.taken_at


class _Tiff:
    """Minimální čtení TIFF/EXIF struktury; poškozené položky přeskočí místo výjimky."""

    def __init__(self, fh: BinaryIO, base: int = 0) -> None:
        self.fh, self.base = fh, base
        head = self._at(0, 8)
        self.e = "<" if head[:2] == b"II" else ">"
        self.first = struct.unpack(self.e + "I", head[4:8])[0] if len(head) == 8 else 0

    def _at(self, off: int, n: int) -> bytes:
        if off < 0 or n <= 0 or n > _MAX_BLOCK:
            return b""
        self.fh.seek(self.base + off)
        return self.fh.read(n)

    def ifd(self, off: int) -> Dict[int, Tuple[int, int, bytes]]:
        out: Dict[int, Tuple[int, int, bytes]] = {}
        raw = self._at(off, 2)
        if off <= 0 or len(raw) < 2:
            return out
        n = struct.unpack(self.e + "H", raw)[0]
        data = self._at(off + 2, min(n, 1000) * 12)
        for i in range(0, len(data) - 11, 12):
            tag, typ, cnt = struct.unpack(self.e + "HHI", data[i : i + 8])
            out.setdefault(tag, (typ, cnt, data[i + 8 : i + 12]))
        return out

    def value(self, ent: Optional[Tuple[int, int, bytes]]) -> Any:
        if not ent:
            return None
        typ, cnt, inline = ent
        size = _TYPE_SIZE.get(typ, 0) * cnt
        if not size or size > 65536:
            return None
        raw = inline[:size] if size <= 4 else self._at(struct.unpack(self.e + "I", inline)[0], size)
        if len(raw) < size:
            return None
        if typ == 2:
            return raw.split(b"\x00", 1)[0].decode("ascii", "ignore").strip()
        if typ in (1, 7):
            return raw
        if typ in (5, 10):
            v = struct.unpack(self.e + ("II" if typ == 5 else "ii") * cnt, raw)
            return tuple(v[k] / v[k + 1] if v[k + 1] else math.nan for k in range(0, len(v), 2))
        fmt = {3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I"}[typ]
        return struct.unpack(self.e + fmt * cnt, raw)


def _first_int(v: Any) -> int:
    return int(v[0]) if isinstance(v, tuple) and v else 0


def _from_tiff(fh: BinaryIO, base: int = 0) -> GpsRead:
    res = GpsRead()
    t = _Tiff(fh, base)
    ifd0 = t.ifd(t.first)
    try:
        sub = t.ifd(_first_int(t.value(ifd0.get(0x8769))))
        for ent in (sub.get(36867), sub.get(36868), ifd0.get(306)):
            v = t.value(ent)
            res.taken_at = _normalize_exif_datetime(v) if isinstance(v, str) and v else None
            if res.taken_at:
                break
    except Exception:  # noqa: BLE001 — datum nesmí zabránit přečtení polohy
        pass
    if 0x8825 in ifd0:
        gps = t.ifd(_first_int(t.value(ifd0[0x8825])))
        res.state = "empty"
        if 2 in gps or 4 in gps:
            lat = gps_value_to_decimal(t.value(gps.get(2)), str(t.value(gps.get(1)) or "N"))
            lon = gps_value_to_decimal(t.value(gps.get(4)), str(t.value(gps.get(3)) or "E"))
            lat, lon = valid_gps(lat, lon)
            res.state = "found" if lat is not None else "wiped"
            res.lat, res.lon = lat, lon
    if res.state != "found":
        xmp = t.value((1, *ifd0[700][1:])) if 700 in ifd0 else None
        if isinstance(xmp, bytes):
            res.merge(_from_xmp(xmp))
    return res


def _from_xmp(raw: bytes) -> GpsRead:
    from findex.geo import parse_xmp_gps

    lat, lon = parse_xmp_gps(raw.decode("utf-8", "ignore"))
    return GpsRead(lat, lon, "found") if lat is not None else GpsRead()


def _blocks(fh: BinaryIO, head: bytes) -> Iterator[Tuple[str, int, int]]:
    """Metadatové bloky souboru: (druh ``exif``/``xmp``, pozice, délka)."""
    if head[:2] == b"\xff\xd8":  # JPEG
        pos = 2
        while True:
            fh.seek(pos)
            h = fh.read(4)
            if len(h) < 4 or h[0] != 0xFF:
                return
            if h[1] == 0xFF:  # výplň mezi segmenty
                pos += 1
                continue
            if h[1] in (0xDA, 0xD9):
                return
            n = struct.unpack(">H", h[2:4])[0]
            if h[1] == 0xE1:
                sig = fh.read(min(len(_XMP_NS), max(0, n - 2)))
                if sig[:6] == b"Exif\x00\x00":
                    yield "exif", pos + 10, n - 8
                elif sig == _XMP_NS:
                    yield "xmp", pos + 4 + len(_XMP_NS), n - 2 - len(_XMP_NS)
            pos += 2 + max(2, n)
    elif head[:8] == b"\x89PNG\r\n\x1a\n":
        pos = 8
        while True:
            fh.seek(pos)
            h = fh.read(8)
            if len(h) < 8 or h[4:] == b"IEND":
                return
            n = struct.unpack(">I", h[:4])[0]
            if h[4:] == b"eXIf":
                yield "exif", pos + 8, n
            elif h[4:] == b"iTXt":
                yield "xmp", pos + 8, n
            pos += 12 + n
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        pos = 12
        while True:
            fh.seek(pos)
            h = fh.read(8)
            if len(h) < 8:
                return
            n = struct.unpack("<I", h[4:])[0]
            if h[:4] == b"EXIF":
                skip = 6 if fh.read(6) == b"Exif\x00\x00" else 0
                yield "exif", pos + 8 + skip, n - skip
            elif h[:4] == b"XMP ":
                yield "xmp", pos + 8, n
            pos += 8 + n + (n & 1)


def read_photo_gps(path: Path) -> GpsRead:
    """Poloha z fotky (JPEG, PNG, WebP, HEIC/AVIF, TIFF a RAW postavené na TIFFu)."""
    res = GpsRead()
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
            if head[:4] in _TIFF_MAGIC:
                return _from_tiff(fh)
            known = head[:2] == b"\xff\xd8" or head[:4] in (b"\x89PNG", b"RIFF")
            if known:
                for kind, pos, n in list(_blocks(fh, head)):
                    try:
                        if kind == "exif":
                            res.merge(_from_tiff(fh, pos))
                        elif 0 < n <= _MAX_BLOCK:
                            fh.seek(pos)
                            res.merge(_from_xmp(fh.read(n)))
                    except (struct.error, ValueError, OverflowError):
                        continue
                    if res.state == "found":
                        break
                return res
            # HEIC/AVIF a ostatní kontejnery: EXIF bývá na začátku
            fh.seek(0)
            data = fh.read(_SCAN_BYTES)
            for m in list(_EXIF_RE.finditer(data))[:4]:
                try:
                    res.merge(_from_tiff(fh, m.end()))
                except (struct.error, ValueError, OverflowError):
                    continue
            if res.state != "found":
                for m in list(_XMP_RE.finditer(data))[:2]:
                    res.merge(_from_xmp(m.group(0)))
    except OSError:
        return GpsRead(state="error")
    if res.state in ("found", "wiped", "empty"):
        return res
    # Poslední možnost: knihovna obrázků (EXIF až za obrazovými daty)
    try:
        import io

        from PIL import Image

        _register_heif()
        with Image.open(path) as img:
            raw = img.info.get("exif")
            if not raw:
                ex = img.getexif()
                raw = ex.tobytes() if ex else None
        if isinstance(raw, bytes) and raw:
            raw = raw[6:] if raw[:6] == b"Exif\x00\x00" else raw
            if raw[:4] in _TIFF_MAGIC:
                res.merge(_from_tiff(io.BytesIO(raw)))
    except Exception:  # noqa: BLE001
        pass
    return res


def _register_heif() -> None:
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except ImportError:
        pass


def difference_hash(img: Any) -> Optional[int]:
    """64bitový otisk obrázku (stejná fotka i po zmenšení a překomprimování ≈ stejný otisk)."""
    try:
        import numpy as np

        g = np.asarray(img.convert("L").resize((9, 8), 1), dtype=np.int16)  # 1 = LANCZOS
        if float(g.std()) < 6.0:
            return None  # skoro jednobarevný obrázek nic nerozliší
        return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)
    except Exception:  # noqa: BLE001
        return None


def image_file_hash(path: Path) -> Tuple[Optional[int], Optional[float]]:
    """(otisk, poměr stran) souboru s obrázkem — u JPEGu se dekóduje jen zmenšenina."""
    try:
        from PIL import Image, ImageOps

        _register_heif()
        with Image.open(path) as im:
            im.draft("L", (256, 256))
            im2 = ImageOps.exif_transpose(im)
            return difference_hash(im2), im2.width / max(1, im2.height)
    except Exception:  # noqa: BLE001
        return None, None


def hash_distance(a: Optional[int], b: Optional[int]) -> Optional[int]:
    return None if a is None or b is None else bin(a ^ b).count("1")
