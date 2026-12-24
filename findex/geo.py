"""
Poloha fotek a videí — dohledání a odhad tam, kde soubor sám GPS nemá.

Fotoaparáty bez GPS, drony, akční kamery a stažené kopie fotek polohu často nemají. Findex ji
zkouší zjistit postupně (od nejspolehlivějšího):

1. **Ze souboru a souborů vedle něj** (``probe``): hlavička souboru (EXIF i XMP, tolerantně —
   ``gps_reader``), XMP sidecar (Lightroom, darktable…), JSON z
   Google Fotek (Takeout), DJI ``.SRT`` titulky, Sony ``M01.XML``, telemetrie GoPro (GPMF).
   Když je v archivu táž fotka vícekrát (WhatsApp, upravená verze, starší kopie), převezme kopie
   bez polohy polohu od té, která ji má (``copy``). Z připojeného telefonu ji umí doplnit
   ``phone_geo`` (``phone``).
2. **Z importované trasy** (``geo_tracks``): GPX ze Stravy/Garminu, historie polohy Google
   (staré Records.json i Semantic Location History, nový Timeline.json z Androidu i iPhonu), KML.
3. **Z ostatních fotek a videí se stejným časem** (``infer``): když telefon s GPS fotil ve
   stejnou chvíli jako fotoaparát, poloha se převezme / dopočítá mezi dvěma body. Posun hodin
   fotoaparátu (jiné časové pásmo, nenastavené hodiny) se odhadne podle vizuálně téměř
   stejných záběrů z telefonu a fotoaparátu.
4. **Ručně** z detailu souboru (``manual``) — i pro celou složku, akci nebo den najednou.

U každé polohy se ukládá zdroj (``gps_source``) a odhad přesnosti v metrech (``gps_accuracy_m``),
takže UI může rozlišit „přesně z GPS“ od „přibližně podle fotek z telefonu“.
Odvozené polohy se při každém běhu přepočítají; polohu ze souboru ani ruční nikdy nepřepíšou.
"""

from __future__ import annotations

import bisect
import datetime as dt
import io
import json
import logging
import math
import os
import re
import struct
import subprocess
import threading
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, utc_now_iso
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable, find_ffprobe_executable
from findex.gps_reader import hash_distance, image_file_hash, read_photo_gps
from findex.metadata import (
    gps_from_video_tags,
    local_tz_offset_min,
    reverse_geocode_offline,
    valid_gps,
    video_local_time,
)

logger = logging.getLogger(__name__)

# Zdroje polohy: ze souboru (nikdy se nepřepisují) / odvozené (přepočítávají se)
FILE_SOURCES = ("exif", "sidecar", "gopro")
# „phone“ = přečteno z originálu v telefonu; na rozdíl od polohy ze souboru jde ručně opravit
ANCHOR_SOURCES = FILE_SOURCES + ("phone", "manual")
DERIVED_SOURCES = ("copy", "track", "nearby", "area")
_NOT_ANCHOR_SQL = "COALESCE(gps_source, '') NOT IN (" + ", ".join(f"'{s}'" for s in ANCHOR_SOURCES) + ")"

SOURCE_LABELS = {
    "exif": "ze souboru (GPS)",
    "sidecar": "z doprovodného souboru",
    "gopro": "z telemetrie kamery",
    "phone": "z originálu v telefonu",
    "copy": "z jiné kopie téže fotky",
    "manual": "zadáno ručně",
    "track": "podle importované trasy",
    "nearby": "podle fotek ze stejné doby",
    "area": "přibližně podle okolních fotek",
}

PROBE_VERSION = 2  # 2 = čte se znovu i hlavička fotky a všechny značky videa

# Odhad podle okolních záběrů
NEARBY_MAX_GAP_SEC = 30 * 60      # soused s GPS nejvýš 30 min od záběru
STAY_MAX_GAP_SEC = 4 * 3600       # „byl jsem na stejném místě před i po“ — až 4 h na každou stranu
STAY_MAX_KM = 1.0
AREA_MAX_GAP_SEC = 6 * 3600       # oblast (město): body s GPS do 6 h před i po, všechny v okruhu 15 km
AREA_MAX_KM = 15.0
MAX_SPEED_KMH = 300.0             # rychlejší přesun mezi dvěma body = nesmysl (jiný přístroj, chyba hodin)
TRACK_MAX_GAP_SEC = 15 * 60       # bod trasy nejvýš 15 min od záběru
TRACK_MAX_SPAN_SEC = 3 * 3600     # interpolace mezi dvěma body trasy nejvýš 3 h od sebe

# Posun hodin přístroje podle vizuálně téměř stejných záběrů
OFFSET_SEARCH_SEC = 14 * 3600
OFFSET_SIM = 0.90
OFFSET_MIN_VOTES = 3
OFFSET_BIN_SEC = 120


# ==============================================================================
# Pomocné funkce
# ==============================================================================


def km_between(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(h)))


def parse_local(ts: Any) -> Optional[dt.datetime]:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(str(ts).replace("T", " ")[:19])
    except ValueError:
        return None


def local_to_epoch(local: dt.datetime) -> float:
    """Naivní místní čas jako „sekundy“ na společné ose (bez zóny — slouží jen k porovnání časů)."""
    return (local - dt.datetime(1970, 1, 1)).total_seconds()


def local_to_utc_epoch(local: dt.datetime, tz_offset_min: Optional[int]) -> float:
    """Místní čas záběru → UTC (podle zóny ze souboru, jinak podle zóny tohoto počítače)."""
    if tz_offset_min is None:
        tz_offset_min = local_tz_offset_min(local.strftime("%Y-%m-%d %H:%M:%S"))
    return local_to_epoch(local) - 60.0 * float(tz_offset_min or 0)


def parse_iso_utc(text: Any) -> Optional[float]:
    """ISO čas s zónou („2024-07-15T12:30:22Z“, „…+02:00“) nebo epoch ms → UTC sekundy."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        v = float(text)
        return v / 1000.0 if v > 1e11 else v
    s = str(text).strip()
    if not s:
        return None
    if s.isdigit():
        v = float(s)
        return v / 1000.0 if v > 1e11 else v
    s = s.replace("Z", "+00:00")
    # Zkrátit zlomky sekund na 6 míst (fromisoformat je jinak odmítne ve starších Pythonech)
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.timestamp()


def fmt_offset(sec: float) -> str:
    sign = "−" if sec < 0 else "+"
    s = int(round(abs(sec)))
    h, rem = divmod(s, 3600)
    m = rem // 60
    if h and m:
        return f"{sign}{h} h {m} min"
    if h:
        return f"{sign}{h} h"
    return f"{sign}{m} min"


def fmt_gap(sec: float) -> str:
    sec = abs(sec)
    if sec < 90:
        return f"{int(round(sec))} s"
    if sec < 5400:
        return f"{int(round(sec / 60))} min"
    return f"{sec / 3600:.1f} h".replace(".", ",")


# ==============================================================================
# 1) Poloha ze souborů vedle fotky/videa a z telemetrie
# ==============================================================================


def _dms_text_to_decimal(text: str) -> Optional[float]:
    """„50,5.052N“, „50,5,3.12N“, „50:5:3.12“, „50.0842“ → desetinné stupně."""
    t = str(text).strip()
    if not t:
        return None
    ref = ""
    if t[-1].upper() in "NSEW":
        ref = t[-1].upper()
        t = t[:-1].strip()
    parts = [p for p in re.split(r"[,:\s°'\"]+", t) if p]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if not nums:
        return None
    val = abs(nums[0]) + (nums[1] / 60.0 if len(nums) > 1 else 0.0) + (nums[2] / 3600.0 if len(nums) > 2 else 0.0)
    if nums[0] < 0 or ref in ("S", "W"):
        val = -val
    return val if math.isfinite(val) else None


_XMP_LAT_RE = re.compile(r"GPSLatitude\s*(?:=\s*[\"']|>)\s*([^\"'<]+)", re.I)
_XMP_LON_RE = re.compile(r"GPSLongitude\s*(?:=\s*[\"']|>)\s*([^\"'<]+)", re.I)


def parse_xmp_gps(text: str) -> Tuple[Optional[float], Optional[float]]:
    lat_m = _XMP_LAT_RE.search(text)
    lon_m = _XMP_LON_RE.search(text)
    if not lat_m or not lon_m:
        return None, None
    return valid_gps(_dms_text_to_decimal(lat_m.group(1)), _dms_text_to_decimal(lon_m.group(1)))


def parse_google_takeout_json(text: str) -> Tuple[Optional[float], Optional[float]]:
    """JSON z Google Fotek (Takeout): ``geoData`` (upravená poloha) má přednost před ``geoDataExif``."""
    try:
        data = json.loads(text)
    except Exception:
        return None, None
    if not isinstance(data, dict):
        return None, None
    for key in ("geoData", "geoDataExif"):
        g = data.get(key)
        if isinstance(g, dict):
            lat, lon = valid_gps(g.get("latitude"), g.get("longitude"))
            if lat is not None:
                return lat, lon
    return None, None


_SRT_LATLON_RE = re.compile(r"\[\s*lat(?:itude)?\s*:\s*(-?\d+(?:\.\d+)?)\s*\]\s*\[\s*lon(?:gitude|g)?\s*:\s*(-?\d+(?:\.\d+)?)\s*\]", re.I)
_SRT_GPS_RE = re.compile(r"GPS\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", re.I)


def parse_dji_srt(text: str) -> Tuple[Optional[float], Optional[float]]:
    """DJI titulky s telemetrií: ``[latitude: 49.1] [longitude: 16.4]`` nebo starší ``GPS(lon,lat,alt)``."""
    for m in _SRT_LATLON_RE.finditer(text):
        lat, lon = valid_gps(float(m.group(1)), float(m.group(2)))
        if lat is not None:
            return lat, lon
    for m in _SRT_GPS_RE.finditer(text):
        a, b = float(m.group(1)), float(m.group(2))
        lon, lat = (a, b) if abs(b) <= 90 else (b, a)  # DJI píše délku první
        lat_v, lon_v = valid_gps(lat, lon)
        if lat_v is not None:
            return lat_v, lon_v
    return None, None


_SONY_ITEM_RE = re.compile(r"<Item\s+name=\"(LatitudeRef|Latitude|LongitudeRef|Longitude)\"\s+value=\"([^\"]*)\"", re.I)


def parse_sony_xml(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Sony ``C0001M01.XML`` (poloha z telefonu přes Imaging Edge / vestavěné GPS)."""
    vals = {k.lower(): v for k, v in _SONY_ITEM_RE.findall(text)}
    if "latitude" not in vals or "longitude" not in vals:
        return None, None
    lat = _dms_text_to_decimal(vals["latitude"] + vals.get("latituderef", ""))
    lon = _dms_text_to_decimal(vals["longitude"] + vals.get("longituderef", ""))
    return valid_gps(lat, lon)


def _read_text(path: Path, limit: int = 4 * 1024 * 1024) -> str:
    with open(path, "rb") as f:
        raw = f.read(limit)
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


_COPY_NO_RE = re.compile(r"\((\d+)\)$")
_EDITED_RE = re.compile(r"-(?:edited|upraveno|upravené|bearbeitet|modifié|editado)$")


def _takeout_matches(low_name: str, low_json: str) -> bool:
    """
    Patří JSON z Google Takeoutu k souboru? Google názvy mění: zkracuje je na 46 znaků, číslo kopie
    přesouvá za příponu (``IMG_1(1).jpg`` ↔ ``IMG_1.jpg(1).json``) a upravené verzi JSON nedá.
    """
    base = low_json[:-5]
    if base == low_name or base.startswith(low_name + "."):
        return True
    stem, ext = os.path.splitext(low_name)

    def split_no(text: str) -> Tuple[str, str]:
        m = _COPY_NO_RE.search(text)
        return (text[: m.start()], m.group(1)) if m else (text, "")

    stem, n_photo = split_no(stem)
    stem = _EDITED_RE.sub("", stem)
    if not n_photo:
        stem, n_photo = split_no(stem)
    base, n_json = split_no(base)
    if n_photo != n_json or not stem:
        return False
    core = stem + ext
    if base in (core, stem) or (base.startswith(core + ".") and "supplemental-metadata".startswith(base[len(core) + 1:])):
        return True
    return len(base) >= 40 and f"{core}.supplemental-metadata".startswith(base)


def sidecar_candidates(filename: str, siblings: Iterable[str]) -> List[Tuple[str, str]]:
    """Soubory vedle fotky/videa, které můžou nést polohu: [(název, druh)]."""
    stem, _ext = os.path.splitext(filename)
    low_name = filename.lower()
    low_stem = stem.lower()
    out: List[Tuple[str, str]] = []
    for sib in siblings:
        ls = sib.lower()
        if ls == low_name:
            continue
        if ls in (f"{low_name}.xmp", f"{low_stem}.xmp"):
            out.append((sib, "xmp"))
        elif ls.endswith(".json") and _takeout_matches(low_name, ls):
            out.append((sib, "takeout"))
        elif ls == f"{low_stem}.srt":
            out.append((sib, "srt"))
        elif re.fullmatch(re.escape(low_stem) + r"m\d{2}\.xml", ls):
            out.append((sib, "sony"))
    order = {"xmp": 0, "takeout": 1, "sony": 2, "srt": 3}
    out.sort(key=lambda x: order[x[1]])
    return out


def gps_from_sidecars(abs_path: Path, siblings: Iterable[str]) -> Tuple[Optional[float], Optional[float], str]:
    for name, kind in sidecar_candidates(abs_path.name, siblings):
        try:
            text = _read_text(abs_path.parent / name)
        except OSError:
            continue
        if kind == "xmp":
            lat, lon = parse_xmp_gps(text)
        elif kind == "takeout":
            lat, lon = parse_google_takeout_json(text)
        elif kind == "srt":
            lat, lon = parse_dji_srt(text)
        else:
            lat, lon = parse_sony_xml(text)
        if lat is not None and lon is not None:
            return lat, lon, name
    return None, None, ""


# --- GoPro GPMF (GPS v metadatové stopě „gpmd“) ---


_GPMF_TYPES = {
    "b": ("b", 1), "B": ("B", 1), "s": ("h", 2), "S": ("H", 2), "l": ("i", 4), "L": ("I", 4),
    "f": ("f", 4), "d": ("d", 8), "j": ("q", 8), "J": ("Q", 8),
}


def parse_gpmf_gps(data: bytes) -> List[Dict[str, Any]]:
    """
    Projde GPMF (KLV: 4B klíč, 1B typ, 1B velikost, 2B počet; data zarovnaná na 4 B) a vrátí
    vzorky GPS [{lat, lon, fix, dop, utc}] ze ``GPS5`` (HERO5–10) i ``GPS9`` (HERO11+).
    """
    samples: List[Dict[str, Any]] = []

    def walk(buf: bytes, start: int, end: int, ctx: Dict[str, Any]) -> None:
        i = start
        while i + 8 <= end:
            key = buf[i : i + 4]
            typ = chr(buf[i + 4])
            size = buf[i + 5]
            repeat = struct.unpack(">H", buf[i + 6 : i + 8])[0]
            length = size * repeat
            body = i + 8
            nxt = body + ((length + 3) & ~3)
            if nxt > end or key == b"\x00\x00\x00\x00":
                return
            try:
                k = key.decode("ascii")
            except UnicodeDecodeError:
                return
            if typ == "\x00":
                walk(buf, body, body + length, dict(ctx) if k == "STRM" else ctx)
            elif k == "SCAL" and typ in _GPMF_TYPES:
                fmt, sz = _GPMF_TYPES[typ]
                n = length // sz
                ctx["SCAL"] = list(struct.unpack(">" + fmt * n, buf[body : body + n * sz]))
            elif k == "GPSF" and typ in _GPMF_TYPES:
                fmt, sz = _GPMF_TYPES[typ]
                ctx["GPSF"] = struct.unpack(">" + fmt, buf[body : body + sz])[0]
            elif k == "GPSP" and typ in _GPMF_TYPES:
                fmt, sz = _GPMF_TYPES[typ]
                ctx["GPSP"] = struct.unpack(">" + fmt, buf[body : body + sz])[0]
            elif k == "GPSU" and typ == "U":
                ctx["GPSU"] = buf[body : body + 16].decode("ascii", errors="ignore")
            elif k == "TYPE" and typ == "c":
                ctx["TYPE"] = buf[body : body + length].decode("ascii", errors="ignore")
            elif k in ("GPS5", "GPS9") and size > 0:
                scal = ctx.get("SCAL") or [1]
                if k == "GPS5" and typ == "l":
                    n_val = size // 4
                    vals = struct.unpack(">" + "i" * (n_val * repeat), buf[body : body + n_val * 4 * repeat])
                    rows = [vals[r * n_val : (r + 1) * n_val] for r in range(repeat)]
                    fix = ctx.get("GPSF")
                    dop = ctx.get("GPSP")
                elif k == "GPS9" and typ == "?":
                    layout = ctx.get("TYPE") or "lllllllSS"
                    fmt = ">" + "".join(_GPMF_TYPES[c][0] for c in layout if c in _GPMF_TYPES)
                    rec = struct.calcsize(fmt)
                    if rec != size:
                        i = nxt
                        continue
                    rows = [struct.unpack(fmt, buf[body + r * rec : body + (r + 1) * rec]) for r in range(repeat)]
                    fix = rows[0][8] if rows and len(rows[0]) > 8 else ctx.get("GPSF")
                    dop = rows[0][7] if rows and len(rows[0]) > 7 else ctx.get("GPSP")
                else:
                    i = nxt
                    continue
                s_lat = float(scal[0] if len(scal) > 0 else 1) or 1.0
                s_lon = float(scal[1] if len(scal) > 1 else s_lat) or 1.0
                for row in rows:
                    samples.append({
                        "lat": row[0] / s_lat,
                        "lon": row[1] / s_lon,
                        "fix": fix,
                        "dop": dop,
                        "utc": ctx.get("GPSU"),
                    })
            i = nxt

    walk(data, 0, len(data), {})
    return samples


def gpmf_first_fix(samples: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Poloha ze začátku záznamu: medián prvních platných vzorků (fix ≥ 2D, DOP < 5). Vrací i UTC."""
    good = []
    for s in samples:
        if s.get("fix") is not None and int(s["fix"]) < 2:
            continue
        if s.get("dop") is not None and int(s["dop"]) >= 500:
            continue
        lat, lon = valid_gps(s["lat"], s["lon"])
        if lat is None:
            continue
        good.append((lat, lon, s.get("utc")))
        if len(good) >= 18:
            break
    if not good:
        return None, None, None
    lat = float(np.median([g[0] for g in good]))
    lon = float(np.median([g[1] for g in good]))
    utc: Optional[float] = None
    u = good[0][2]
    if u and len(u) >= 12:
        try:
            utc = dt.datetime.strptime(u[:12], "%y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            utc = None
    return round(lat, 6), round(lon, 6), utc


def _ffprobe(path: Path) -> Optional[Dict[str, Any]]:
    exe = find_ffprobe_executable()
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=CREATE_NO_WINDOW, timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        logger.debug("ffprobe selhal: %s", path, exc_info=True)
    return None


def _probe_tags(probe: Dict[str, Any]) -> Dict[str, str]:
    tags = {str(k).lower(): str(v) for k, v in ((probe.get("format") or {}).get("tags") or {}).items()}
    for st in probe.get("streams") or []:
        for k, v in (st.get("tags") or {}).items():
            tags.setdefault(str(k).lower(), str(v))
    return tags


def _pyav_tags(path: Path) -> Optional[Dict[str, str]]:
    try:
        import av  # type: ignore

        with av.open(str(path)) as c:
            return {str(k).lower(): str(v) for k, v in (c.metadata or {}).items()}
    except Exception:  # noqa: BLE001
        return None


def read_video_tags(path: Path) -> Optional[Dict[str, str]]:
    """Značky videa přes ffprobe, bez něj přes PyAV; ``None`` = video nejde otevřít."""
    probe = _ffprobe(path)
    return _probe_tags(probe) if probe else _pyav_tags(path)


def gopro_gps(path: Path, probe: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    idx = None
    for st in probe.get("streams") or []:
        if str(st.get("codec_tag_string") or "").lower() == "gpmd":
            idx = st.get("index")
            break
    if idx is None:
        return None, None, None
    exe = find_ffmpeg_executable()
    if not exe:
        return None, None, None
    try:
        proc = subprocess.run(
            [exe, "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:{int(idx)}", "-c", "copy", "-f", "rawvideo", "pipe:1"],
            capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=120,
        )
    except Exception:
        return None, None, None
    if not proc.stdout:
        return None, None, None
    try:
        return gpmf_first_fix(parse_gpmf_gps(proc.stdout))
    except Exception:
        logger.debug("GPMF nejde přečíst: %s", path, exc_info=True)
        return None, None, None


# ==============================================================================
# 2) Import trasy
# ==============================================================================


@dataclass
class TrackPoint:
    t: float          # UTC sekundy
    lat: float
    lon: float
    acc: Optional[float] = None


def _e7(v: Any) -> Optional[float]:
    try:
        return float(v) / 1e7
    except (TypeError, ValueError):
        return None


_LATLNG_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*,\s*(-?\d+(?:\.\d+)?)")


def _parse_latlng_text(text: Any) -> Tuple[Optional[float], Optional[float]]:
    """„50.0870°, 14.4210°“ (Android) nebo „geo:50.087,14.421“ (iPhone)."""
    if not text:
        return None, None
    m = _LATLNG_RE.search(str(text))
    if not m:
        return None, None
    return valid_gps(float(m.group(1)), float(m.group(2)))


def _add(points: List[TrackPoint], t: Optional[float], lat: Any, lon: Any, acc: Any = None) -> None:
    if t is None:
        return
    la, lo = valid_gps(lat, lon)
    if la is None or lo is None:
        return
    try:
        acc_f = float(acc) if acc is not None else None
    except (TypeError, ValueError):
        acc_f = None
    points.append(TrackPoint(float(t), la, lo, acc_f))


def _add_visit(points: List[TrackPoint], t0: Optional[float], t1: Optional[float], lat: Any, lon: Any, acc: float = 80.0) -> None:
    """Pobyt na místě → body každých 10 minut (aby šel záběr kdykoli během pobytu přiřadit)."""
    if t0 is None:
        return
    if t1 is None or t1 < t0:
        t1 = t0
    t1 = min(t1, t0 + 3 * 86400)
    t = t0
    while t < t1:
        _add(points, t, lat, lon, acc)
        t += 600.0
    _add(points, t1, lat, lon, acc)


def _add_path(points: List[TrackPoint], t0: Optional[float], t1: Optional[float],
              coords: Sequence[Tuple[Optional[float], Optional[float]]], acc: float = 150.0) -> None:
    """Body cesty bez vlastních časů → rozprostřít rovnoměrně mezi začátek a konec úseku."""
    pts = [(a, b) for a, b in coords if a is not None and b is not None]
    if t0 is None or not pts:
        return
    if t1 is None or t1 < t0:
        t1 = t0
    n = len(pts)
    for k, (la, lo) in enumerate(pts):
        frac = k / (n - 1) if n > 1 else 0.0
        _add(points, t0 + (t1 - t0) * frac, la, lo, acc)


def _google_semantic(objs: Iterable[Any], points: List[TrackPoint]) -> None:
    """Semantic Location History (Takeout, roky 2019–2024): placeVisit + activitySegment."""
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        pv = obj.get("placeVisit")
        if isinstance(pv, dict):
            loc = pv.get("location") or {}
            dur = pv.get("duration") or {}
            t0 = parse_iso_utc(dur.get("startTimestamp") or dur.get("startTimestampMs"))
            t1 = parse_iso_utc(dur.get("endTimestamp") or dur.get("endTimestampMs"))
            lat = _e7(loc.get("latitudeE7")) if loc.get("latitudeE7") is not None else _e7(pv.get("centerLatE7"))
            lon = _e7(loc.get("longitudeE7")) if loc.get("longitudeE7") is not None else _e7(pv.get("centerLngE7"))
            _add_visit(points, t0, t1, lat, lon)
        seg = obj.get("activitySegment")
        if isinstance(seg, dict):
            dur = seg.get("duration") or {}
            t0 = parse_iso_utc(dur.get("startTimestamp") or dur.get("startTimestampMs"))
            t1 = parse_iso_utc(dur.get("endTimestamp") or dur.get("endTimestampMs"))
            raw = (seg.get("simplifiedRawPath") or {}).get("points") or []
            timed = False
            for p in raw:
                t = parse_iso_utc(p.get("timestamp") or p.get("timestampMs"))
                if t is not None:
                    timed = True
                    _add(points, t, _e7(p.get("latE7")), _e7(p.get("lngE7")), p.get("accuracyMeters"))
            if not timed:
                coords: List[Tuple[Optional[float], Optional[float]]] = []
                sl = seg.get("startLocation") or {}
                coords.append((_e7(sl.get("latitudeE7")), _e7(sl.get("longitudeE7"))))
                for w in (seg.get("waypointPath") or {}).get("waypoints") or []:
                    coords.append((_e7(w.get("latE7")), _e7(w.get("lngE7"))))
                el = seg.get("endLocation") or {}
                coords.append((_e7(el.get("latitudeE7")), _e7(el.get("longitudeE7"))))
                _add_path(points, t0, t1, coords)


def _google_timeline_new(segments: Iterable[Any], points: List[TrackPoint]) -> None:
    """Nový export z aplikace Mapy (Android ``Timeline.json`` i iPhone ``location-history.json``)."""
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        t0 = parse_iso_utc(seg.get("startTime"))
        t1 = parse_iso_utc(seg.get("endTime"))
        visit = seg.get("visit")
        if isinstance(visit, dict):
            cand = visit.get("topCandidate") or {}
            pl = cand.get("placeLocation")
            lat, lon = _parse_latlng_text(pl.get("latLng") if isinstance(pl, dict) else pl)
            _add_visit(points, t0, t1, lat, lon)
        act = seg.get("activity")
        if isinstance(act, dict):
            def _ll(v: Any) -> Tuple[Optional[float], Optional[float]]:
                return _parse_latlng_text(v.get("latLng") if isinstance(v, dict) else v)
            a = _ll(act.get("start"))
            b = _ll(act.get("end"))
            _add_path(points, t0, t1, [a, b], acc=300.0)
        for p in seg.get("timelinePath") or []:
            if not isinstance(p, dict):
                continue
            lat, lon = _parse_latlng_text(p.get("point"))
            t = parse_iso_utc(p.get("time"))
            if t is None and t0 is not None and p.get("durationMinutesOffsetFromStartTime") is not None:
                try:
                    t = t0 + 60.0 * float(p["durationMinutesOffsetFromStartTime"])
                except (TypeError, ValueError):
                    t = None
            _add(points, t, lat, lon, 60.0)


def _google_json(data: Any, points: List[TrackPoint]) -> str:
    if isinstance(data, list):
        _google_timeline_new(data, points)
        return "google-timeline"
    if not isinstance(data, dict):
        return ""
    if isinstance(data.get("locations"), list):  # Records.json / Location History.json
        for r in data["locations"]:
            if not isinstance(r, dict):
                continue
            t = parse_iso_utc(r.get("timestamp") or r.get("timestampMs"))
            _add(points, t, _e7(r.get("latitudeE7")), _e7(r.get("longitudeE7")), r.get("accuracy"))
        return "google-records"
    if isinstance(data.get("timelineObjects"), list):
        _google_semantic(data["timelineObjects"], points)
        return "google-semantic"
    if isinstance(data.get("semanticSegments"), list) or isinstance(data.get("rawSignals"), list):
        _google_timeline_new(data.get("semanticSegments") or [], points)
        for sig in data.get("rawSignals") or []:
            pos = (sig or {}).get("position") if isinstance(sig, dict) else None
            if isinstance(pos, dict):
                lat, lon = _parse_latlng_text(pos.get("LatLng") or pos.get("latLng"))
                _add(points, parse_iso_utc(pos.get("timestamp")), lat, lon, pos.get("accuracyMeters"))
        return "google-timeline"
    return ""


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_gpx(raw: bytes, points: List[TrackPoint]) -> None:
    import xml.etree.ElementTree as ET

    for _ev, el in ET.iterparse(io.BytesIO(raw), events=("end",)):
        name = _xml_local(el.tag)
        if name in ("trkpt", "rtept", "wpt"):
            t = None
            for ch in el:
                if _xml_local(ch.tag) == "time" and ch.text:
                    t = parse_iso_utc(ch.text)
            _add(points, t, el.get("lat"), el.get("lon"), 15.0)
            el.clear()


def _parse_kml(raw: bytes, points: List[TrackPoint]) -> None:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(raw)
    for el in root.iter():
        name = _xml_local(el.tag)
        if name == "Track":  # gx:Track: střídavě <when> a <gx:coord>
            whens = [parse_iso_utc(c.text) for c in el if _xml_local(c.tag) == "when"]
            coords = [c.text for c in el if _xml_local(c.tag) == "coord"]
            for t, c in zip(whens, coords):
                parts = (c or "").split()
                if len(parts) >= 2:
                    _add(points, t, parts[1], parts[0], 30.0)
        elif name == "Placemark":
            when = None
            span: Tuple[Optional[float], Optional[float]] = (None, None)
            coord = None
            for c in el.iter():
                cn = _xml_local(c.tag)
                if cn == "when" and when is None and c.text:
                    when = parse_iso_utc(c.text)
                elif cn == "begin" and c.text:
                    span = (parse_iso_utc(c.text), span[1])
                elif cn == "end" and c.text:
                    span = (span[0], parse_iso_utc(c.text))
                elif cn == "Point":
                    for cc in c:
                        if _xml_local(cc.tag) == "coordinates" and cc.text:
                            coord = cc.text.strip().split(",")
            if coord and len(coord) >= 2:
                if span[0] is not None:
                    _add_visit(points, span[0], span[1], coord[1], coord[0])
                elif when is not None:
                    _add(points, when, coord[1], coord[0], 50.0)


def parse_track_bytes(name: str, raw: bytes) -> Tuple[str, List[TrackPoint]]:
    """Rozpozná formát podle obsahu a vrátí (druh, body v UTC). ZIP (Google Takeout) projde celý."""
    points: List[TrackPoint] = []
    low = name.lower()
    head = raw[:4096].lstrip()
    kind = ""
    if raw[:2] == b"PK":
        kinds = set()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for info in zf.infolist():
                n = info.filename.lower()
                if info.is_dir() or not n.endswith((".json", ".gpx", ".kml")) or info.file_size > 1_500_000_000:
                    continue
                if "/" in n and "location history" not in n and "timeline" not in n and not n.endswith((".gpx", ".kml")):
                    # V Takeoutu jsou i JSONy fotek apod. — trasy jen z historie polohy
                    if "semantic" not in n and "records" not in n:
                        continue
                k, pts = parse_track_bytes(info.filename, zf.read(info))
                if pts:
                    kinds.add(k)
                    points.extend(pts)
        kind = "+".join(sorted(kinds)) or "zip"
    elif low.endswith(".gpx") or b"<gpx" in head[:600]:
        _parse_gpx(raw, points)
        kind = "gpx"
    elif low.endswith((".kml",)) or b"<kml" in head[:600]:
        _parse_kml(raw, points)
        kind = "kml"
    else:
        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"Soubor nejde přečíst jako GPX, KML ani JSON historie polohy ({exc})") from exc
        kind = _google_json(data, points)
        if not kind:
            raise ValueError("Neznámý formát JSON — čekám historii polohy Google (Records.json, Timeline.json, "
                             "location-history.json nebo měsíční soubory Semantic Location History).")
    points.sort(key=lambda p: p.t)
    # Odstranit duplicity (stejný čas)
    dedup: List[TrackPoint] = []
    for p in points:
        if dedup and abs(dedup[-1].t - p.t) < 0.5:
            continue
        dedup.append(p)
    return kind, dedup


def import_track(db: FindexDB, name: str, raw: bytes) -> Dict[str, Any]:
    kind, points = parse_track_bytes(name, raw)
    if not points:
        raise ValueError("V souboru nejsou žádné body s časem a polohou.")
    with db.transaction() as tx:
        cur = tx.execute(
            "INSERT INTO geo_tracks(name, kind, imported_at, point_count, t_from, t_to) VALUES (?, ?, ?, ?, ?, ?)",
            (name[:200], kind, utc_now_iso(), len(points), points[0].t, points[-1].t),
        )
        tid = int(cur.lastrowid)
        tx.executemany(
            "INSERT INTO geo_track_points(track_id, t_utc, lat, lon, acc_m) VALUES (?, ?, ?, ?, ?)",
            [(tid, p.t, p.lat, p.lon, p.acc) for p in points],
        )
    return {"id": tid, "name": name, "kind": kind, "point_count": len(points),
            "t_from": points[0].t, "t_to": points[-1].t}


def list_tracks(db: FindexDB) -> List[Dict[str, Any]]:
    rows = db._get_conn().execute("SELECT * FROM geo_tracks ORDER BY t_from DESC, id DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for k in ("t_from", "t_to"):
            d[k + "_str"] = (
                dt.datetime.fromtimestamp(float(r[k])).strftime("%d. %m. %Y") if r[k] is not None else ""
            )
        out.append(d)
    return out


def delete_track(db: FindexDB, track_id: int) -> bool:
    with db.transaction() as tx:
        tx.execute("DELETE FROM geo_track_points WHERE track_id = ?", (int(track_id),))
        cur = tx.execute("DELETE FROM geo_tracks WHERE id = ?", (int(track_id),))
    return cur.rowcount > 0


# ==============================================================================
# 3) Odhad polohy
# ==============================================================================


@dataclass
class _Anchor:
    t: float
    lat: float
    lon: float
    acc: float
    media_id: Optional[int] = None
    label: str = ""


class _AnchorLine:
    """Body s polohou seřazené v čase — hledání sousedů před a po."""

    def __init__(self, anchors: List[_Anchor]) -> None:
        self.anchors = sorted(anchors, key=lambda a: a.t)
        self.times = [a.t for a in self.anchors]

    def around(self, t: float) -> Tuple[Optional[_Anchor], Optional[_Anchor]]:
        i = bisect.bisect_right(self.times, t)
        prev = self.anchors[i - 1] if i > 0 else None
        nxt = self.anchors[i] if i < len(self.anchors) else None
        return prev, nxt

    def window(self, t0: float, t1: float) -> List[_Anchor]:
        i = bisect.bisect_left(self.times, t0)
        j = bisect.bisect_right(self.times, t1)
        return self.anchors[i:j]


def _interp(a: _Anchor, b: _Anchor, t: float) -> Tuple[float, float, float]:
    span = max(1e-6, b.t - a.t)
    f = min(1.0, max(0.0, (t - a.t) / span))
    lat = a.lat + (b.lat - a.lat) * f
    lon = a.lon + (b.lon - a.lon) * f
    return lat, lon, f


def _conflicting(anchors: Sequence[_Anchor], limit: int = 60) -> bool:
    """Nedají se body stihnout ani letadlem? (rychlost > MAX_SPEED_KMH, min. 1 min rozestup)."""
    pts = list(anchors)
    if len(pts) < 2:
        return False
    if len(pts) > limit:
        step = len(pts) / limit
        pts = [pts[int(i * step)] for i in range(limit)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a, b = pts[i], pts[j]
            hours = max(60.0, abs(b.t - a.t)) / 3600.0
            if km_between((a.lat, a.lon), (b.lat, b.lon)) / hours > MAX_SPEED_KMH:
                return True
    return False


def estimate_from_line(line: _AnchorLine, t: float, track: bool = False) -> Optional[Dict[str, Any]]:
    """Poloha v čase ``t`` z bodů okolo (interpolace / nejbližší / pobyt / oblast)."""
    if not line.anchors:
        return None
    prev, nxt = line.around(t)
    max_gap = TRACK_MAX_GAP_SEC if track else NEARBY_MAX_GAP_SEC
    # Body okolo si odporují (např. dvě fotky ve stejnou chvíli v Praze a na Fidži — jiný přístroj
    # se špatně nastavenými hodinami): odhad by byl náhodný, raději žádný.
    if _conflicting(line.window(t - max_gap, t + max_gap)):
        return None
    gp = (t - prev.t) if prev else None
    gn = (nxt.t - t) if nxt else None

    if prev and nxt:
        d_km = km_between((prev.lat, prev.lon), (nxt.lat, nxt.lon))
        span = max(1.0, nxt.t - prev.t)
        speed_kmh = d_km / (span / 3600.0)
        max_span = TRACK_MAX_SPAN_SEC if track else 2 * NEARBY_MAX_GAP_SEC
        if span <= max_span and (gp <= max_gap or gn <= max_gap or track) and speed_kmh <= MAX_SPEED_KMH:
            lat, lon, f = _interp(prev, nxt, t)
            base = max(prev.acc, nxt.acc, 20.0)
            # Odchylka od přímky mezi body je největší uprostřed; k tomu pohyb od bližšího bodu
            acc = base + 0.3 * d_km * 1000.0 * (1.0 - abs(2.0 * f - 1.0)) + 0.4 * min(gp, gn)
            near, other = (prev, nxt) if gp <= gn else (nxt, prev)
            return {"lat": lat, "lon": lon, "acc": acc, "via": near, "other": other, "gap": min(gp, gn), "kind": "interp"}

    # Jen jeden blízký soused
    best = None
    for a, g in ((prev, gp), (nxt, gn)):
        if a is not None and g is not None and g <= max_gap and (best is None or g < best[1]):
            best = (a, g)
    if best is not None:
        a, g = best
        acc = max(a.acc, 20.0) + 1.4 * g  # ~5 km/h pěšky
        return {"lat": a.lat, "lon": a.lon, "acc": acc, "via": a, "gap": g, "kind": "nearest"}

    # Pobyt: stejné místo před i po (např. celý den na chatě, fotky z telefonu jen ráno a večer)
    if prev and nxt and gp <= STAY_MAX_GAP_SEC and gn <= STAY_MAX_GAP_SEC:
        d_km = km_between((prev.lat, prev.lon), (nxt.lat, nxt.lon))
        if d_km <= STAY_MAX_KM:
            near, other = (prev, nxt) if gp <= gn else (nxt, prev)
            return {"lat": (prev.lat + nxt.lat) / 2, "lon": (prev.lon + nxt.lon) / 2,
                    "acc": 300.0 + d_km * 500.0, "via": near, "other": other,
                    "gap": min(gp, gn), "kind": "stay"}

    if track:
        return None

    # Oblast: body před i po (do 6 h), všechny v okruhu 15 km → aspoň město
    win = line.window(t - AREA_MAX_GAP_SEC, t + AREA_MAX_GAP_SEC)
    before = [a for a in win if a.t <= t]
    after = [a for a in win if a.t > t]
    if before and after:
        lat_c = float(np.mean([a.lat for a in win]))
        lon_c = float(np.mean([a.lon for a in win]))
        radius = max(km_between((lat_c, lon_c), (a.lat, a.lon)) for a in win)
        if radius <= AREA_MAX_KM:
            near = min(win, key=lambda a: abs(a.t - t))
            return {"lat": lat_c, "lon": lon_c, "acc": max(1500.0, radius * 1000.0), "via": near,
                    "gap": abs(near.t - t), "kind": "area"}
    return None


def _device_key(r: Dict[str, Any]) -> str:
    cam = (r.get("camera_model") or "").strip()
    if cam:
        return "cam:" + cam.lower()
    return f"dir:{r.get('source_id')}:{r.get('folder') or ''}"


def _robust_offset(deltas: Sequence[float]) -> Tuple[Optional[float], int]:
    """Nejčastější posun (s tolerancí ±2 min) — vrací (posun v s, počet hlasů)."""
    if len(deltas) < OFFSET_MIN_VOTES:
        return None, 0
    arr = np.sort(np.asarray(deltas, dtype=np.float64))
    best_n, best_c = 0, 0.0
    j = 0
    for i in range(len(arr)):
        while arr[i] - arr[j] > 2 * OFFSET_BIN_SEC:
            j += 1
        n = i - j + 1
        if n > best_n:
            best_n, best_c = n, float(np.median(arr[j : i + 1]))
    if best_n < OFFSET_MIN_VOTES or best_n < 0.5 * len(arr):
        return None, best_n
    if abs(best_c) <= OFFSET_BIN_SEC:
        best_c = 0.0
    return best_c, best_n


def estimate_clock_offsets(
    targets: List[Dict[str, Any]],
    anchors: List[Dict[str, Any]],
    get_vectors: Optional[Callable[[Sequence[int]], np.ndarray]],
) -> Dict[int, Tuple[float, int]]:
    """
    Posun hodin přístroje bez GPS vůči přístrojům s GPS: pro záběry z fotoaparátu najde vizuálně
    téměř stejné záběry z telefonu (± 14 h) a z rozdílů časů vezme nejčastější hodnotu.
    Odhaduje se po „sezeních“ (záběry jednoho přístroje bez pauzy delší než 2 dny), takže změna
    času (letní čas, cesta do jiného pásma) se pozná. Vrací {media_id: (posun s, hlasů)}.
    """
    out: Dict[int, Tuple[float, int]] = {}
    if get_vectors is None:
        return out
    anc = sorted([a for a in anchors if a.get("embedding_idx") is not None], key=lambda a: a["t"])
    if not anc:
        return out
    anc_t = np.array([a["t"] for a in anc], dtype=np.float64)
    by_dev: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in targets:
        by_dev[_device_key(r)].append(r)

    for dev, rows in by_dev.items():
        rows.sort(key=lambda r: r["t"])
        sessions: List[List[Dict[str, Any]]] = []
        for r in rows:
            if sessions and r["t"] - sessions[-1][-1]["t"] <= 2 * 86400:
                sessions[-1].append(r)
            else:
                sessions.append([r])
        all_deltas: List[float] = []
        sess_result: List[Tuple[List[Dict[str, Any]], Optional[float], int]] = []
        for sess in sessions:
            with_vec = [r for r in sess if r.get("embedding_idx") is not None]
            if len(with_vec) > 400:
                step = len(with_vec) / 400.0
                with_vec = [with_vec[int(k * step)] for k in range(400)]
            deltas: List[float] = []
            if with_vec:
                lo = bisect.bisect_left(anc_t, sess[0]["t"] - OFFSET_SEARCH_SEC)
                hi = bisect.bisect_right(anc_t, sess[-1]["t"] + OFFSET_SEARCH_SEC)
                cand = anc[lo:hi]
                if len(cand) > 6000:
                    step = len(cand) / 6000.0
                    cand = [cand[int(k * step)] for k in range(6000)]
                if cand:
                    try:
                        tv = get_vectors([int(r["embedding_idx"]) for r in with_vec])
                        av = get_vectors([int(a["embedding_idx"]) for a in cand])
                    except Exception:
                        logger.debug("Vektory pro odhad posunu hodin nejdou načíst", exc_info=True)
                        tv = av = None
                    if tv is not None and av is not None and tv.size and av.size:
                        sims = tv @ av.T
                        cand_t = np.array([a["t"] for a in cand])
                        for k, r in enumerate(with_vec):
                            dt_all = cand_t - r["t"]
                            row = np.where(np.abs(dt_all) <= OFFSET_SEARCH_SEC, sims[k], -1.0)
                            j = int(np.argmax(row))
                            if row[j] >= OFFSET_SIM:
                                deltas.append(float(dt_all[j]))
            all_deltas.extend(deltas)
            off, n = _robust_offset(deltas)
            sess_result.append((sess, off, n))
        dev_off, dev_n = _robust_offset(all_deltas)
        for sess, off, n in sess_result:
            use, votes = (off, n) if off is not None else (dev_off, dev_n)
            if use is None or use == 0.0:
                continue
            for r in sess:
                out[int(r["id"])] = (use, votes)
    return out


def _place_fields(lat: float, lon: float) -> Dict[str, Any]:
    loc = reverse_geocode_offline(lat, lon) or {}
    return {
        "city": loc.get("city") or None,
        "admin1": loc.get("admin1") or None,
        "country_code": loc.get("country_code") or None,
        "country": loc.get("country") or None,
    }


_CHAT_NAME_RE = re.compile(r"-WA\d{4}|^FB_IMG_|^received_|^signal-", re.I)
COPY_MIN_COS = 0.90      # předvýběr podle AI vektoru, rozhoduje otisk náhledu
COPY_MAX_HASH_DIST = 5   # z 64 bitů
DAY_AREA_MAX_KM = 15.0


def find_copy_locations(
    targets: Sequence[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    get_vectors: Callable[[Sequence[int]], np.ndarray],
    thumbs_dir: Path,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[int, Tuple[float, float, str, Optional[float], str]]:
    """Táž fotka v archivu podruhé (WhatsApp, zmenšená, upravená): kopie bez polohy ji převezme od originálu."""
    out: Dict[int, Tuple[float, float, str, Optional[float], str]] = {}
    if not targets or not anchors:
        return out

    def unit(rows: Sequence[Dict[str, Any]]) -> np.ndarray:
        v = np.asarray(get_vectors([int(r["embedding_idx"]) for r in rows]), dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)  # na místě: matice má stovky MB
        return v

    hashes: Dict[str, Tuple[Optional[int], Optional[float]]] = {}

    def thumb_hash(r: Dict[str, Any]) -> Tuple[Optional[int], Optional[float]]:
        rel = str(r["thumb_rel_path"])
        if rel not in hashes:
            hashes[rel] = image_file_hash(Path(thumbs_dir) / rel)
        return hashes[rel]

    a_vec = unit(anchors)
    for i in range(0, len(targets), 512):
        if stop_event is not None and stop_event.is_set():
            break
        if progress:
            progress({"stage": "copies", "done": i, "total": len(targets)})
        part = targets[i : i + 512]
        sims = unit(part) @ a_vec.T
        k = min(3, sims.shape[1])
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, t in enumerate(part):
            for j in sorted(top[row], key=lambda x: -sims[row, x]):
                if sims[row, j] < COPY_MIN_COS:
                    break
                a = anchors[int(j)]
                (h1, r1), (h2, r2) = thumb_hash(t), thumb_hash(a)
                dist = hash_distance(h1, h2)
                if dist is not None and dist <= COPY_MAX_HASH_DIST and abs((r1 or 0) / (r2 or 1) - 1) <= 0.03:
                    out[int(t["id"])] = (float(a["gps_lat"]), float(a["gps_lon"]), "copy", a["gps_accuracy_m"],
                                         f"stejná fotka jako {a['filename']}")
                    break
    return out


def _folders_with_true_mtime(rows: Sequence[Any]) -> set:
    """
    Složky, kde datum souboru odpovídá času pořízení: aspoň 5 snímků s EXIF časem a u ≥ 80 % z nich
    se liší nejvýš o 2 min. Tam se dá věřit i datu souborů, které vlastní čas nemají.
    """
    votes: Dict[Tuple[Any, Any], List[bool]] = defaultdict(list)
    for r in rows:
        if r["taken_at_source"] == "exif" and r["mtime"]:
            local = parse_local(r["taken_at"])
            if local is not None:
                try:
                    diff = (dt.datetime.fromtimestamp(float(r["mtime"])) - local).total_seconds()
                except (OSError, OverflowError, ValueError):
                    continue
                votes[(r["source_id"], r["folder"])].append(abs(diff) <= 120)
    return {k for k, v in votes.items() if len(v) >= 5 and sum(v) >= 0.8 * len(v)}


def _cluster(pts: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float, float]]:
    """(střed, poloměr v km), pokud jsou všechny body v jedné oblasti."""
    c = (float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])))
    if any(abs(p[0] - c[0]) > 0.2 for p in pts):  # rychlé vyřazení (0,2° ≈ 22 km)
        return None
    spread = max(km_between(c, p) for p in pts)
    return (round(c[0], 6), round(c[1], 6), spread) if spread <= DAY_AREA_MAX_KM else None


FOLDER_MAX_DAYS = 3


def _folder_area(
    targets: Sequence[Dict[str, Any]], rows: Sequence[Any], desired: Dict[int, Any]
) -> Dict[int, Tuple[float, float, str, Optional[float], str]]:
    """
    Složka z jedné krátké akce, jejíž snímky se známou polohou jsou všechny v jedné oblasti: oblast
    dostane i zbytek. Delší složky (karta fotoaparátu, „Fotky“) se neodhadují.
    """
    wanted = {(t["source_id"], t["folder"]) for t in targets if t["folder"]}
    pts: Dict[Any, List[Tuple[float, float]]] = defaultdict(list)
    days: Dict[Any, List[dt.datetime]] = defaultdict(list)
    size: Dict[Any, int] = defaultdict(int)
    for r in rows:
        key = (r["source_id"], r["folder"])
        if key not in wanted:
            continue
        size[key] += 1
        local = parse_local(r["taken_at"])
        if local is not None and r["taken_at_source"] != "mtime":
            days[key].append(local)
        if r["gps_lat"] is not None and (r["gps_source"] or "exif") in ANCHOR_SOURCES:
            pts[key].append((float(r["gps_lat"]), float(r["gps_lon"])))
        else:
            est = desired.get(int(r["id"]))
            if est is not None and est[2] != "area":
                pts[key].append((est[0], est[1]))
    found: Dict[Any, Tuple[float, float, float]] = {}
    for key, p in pts.items():
        d = days[key]
        if len(p) >= max(3, 0.1 * size[key]) and d and (max(d) - min(d)).days < FOLDER_MAX_DAYS:
            c = _cluster(p)
            if c is not None:
                found[key] = c
    out: Dict[int, Tuple[float, float, str, Optional[float], str]] = {}
    for t in targets:
        key = (t["source_id"], t["folder"])
        c = found.get(key)
        if c is not None:
            out[int(t["id"])] = (c[0], c[1], "area", round(max(1500.0, c[2] * 1000.0), 0),
                                 f"oblast ostatních snímků ze stejné složky ({len(pts[key])})")
    return out


def _day_area(
    targets: Sequence[Dict[str, Any]], anchors: Sequence[Dict[str, Any]], track: Sequence[Any] = ()
) -> Dict[int, Tuple[float, float, str, Optional[float], str]]:
    """Soubor, u kterého je znám jen den: přibližná oblast, pokud se ten den fotilo na jednom místě."""
    by_day: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    times: Dict[str, List[float]] = defaultdict(list)
    if targets:
        for a in anchors:
            by_day[str(a["taken_at"])[:10]].append((float(a["gps_lat"]), float(a["gps_lon"])))
            times[str(a["taken_at"])[:10]].append(float(a["t"]))
        for p in track:
            local = dt.datetime.fromtimestamp(float(p["t_utc"]))
            times[local.strftime("%Y-%m-%d")].append(local_to_epoch(local))
            by_day[local.strftime("%Y-%m-%d")].append((float(p["lat"]), float(p["lon"])))
    areas: Dict[str, Optional[Tuple[float, float, float]]] = {}
    out: Dict[int, Tuple[float, float, str, Optional[float], str]] = {}
    for t in targets:
        day = str(t["taken_at"])[:10]
        pts = by_day.get(day) or []
        if len(pts) < 2:
            continue
        # Známý čas mimo dosah okolních bodů: pár bodů z jedné chvíle o zbytku dne nic neříká
        if "utc" in t and (len(pts) < 3 or max(times[day]) - min(times[day]) < 2 * 3600):
            continue
        if day not in areas:
            areas[day] = _cluster(pts)
        c = areas[day]
        if c is not None:
            out[int(t["id"])] = (c[0], c[1], "area", round(max(1500.0, c[2] * 1000.0), 0),
                                 f"oblast bodů s GPS z téhož dne ({len(pts)})")
    return out


def infer_locations(
    db: FindexDB,
    get_vectors: Optional[Callable[[Sequence[int]], np.ndarray]] = None,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_event: Optional[threading.Event] = None,
    thumbs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Přepočítá odvozené polohy celého archivu. Vrací souhrn po zdrojích.
    Se ``thumbs_dir`` hledá i kopie téže fotky; bez něj ponechá dřív nalezené.
    """
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT id, source_id, folder, filename, taken_at, taken_at_source, camera_model, gps_lat, gps_lon,
               gps_source, gps_accuracy_m, gps_note, embedding_idx, tz_offset_min, media_type, thumb_rel_path, mtime
        FROM media_files WHERE status = 'ok'
        """
    ).fetchall()

    anchors: List[Dict[str, Any]] = []
    targets: List[Dict[str, Any]] = []
    current: Dict[int, Tuple[Any, ...]] = {}
    skipped_no_time = 0
    copy_from: List[Dict[str, Any]] = []
    copy_to: List[Dict[str, Any]] = []
    day_targets: List[Dict[str, Any]] = []
    mtime_ok = _folders_with_true_mtime(rows)
    mtime_used = 0
    loose: List[Dict[str, Any]] = []  # bez polohy, ale patří do složky / dne (hrubý odhad nakonec)
    for r in rows:
        d = dict(r)
        local = parse_local(d["taken_at"])
        chat = bool(_CHAT_NAME_RE.search(str(d["filename"])))
        if d["taken_at_source"] == "mtime" and not chat and (d["source_id"], d["folder"]) in mtime_ok:
            d["taken_at_source"] = "mtime_ok"
        src = d["gps_source"]
        has_file_gps = d["gps_lat"] is not None and d["gps_lon"] is not None and (src in ANCHOR_SOURCES or src is None)
        if d["media_type"] == "photo" and d["embedding_idx"] is not None and d["thumb_rel_path"]:
            (copy_from if has_file_gps else copy_to).append(d)
        if has_file_gps:
            if local is not None and d["taken_at_source"] != "mtime":
                d["t"] = local_to_epoch(local)
                d["acc"] = float(d["gps_accuracy_m"] or (30.0 if src != "manual" else 50.0))
                anchors.append(d)
            continue
        current[int(d["id"])] = (d["gps_lat"], d["gps_lon"], src, d["gps_accuracy_m"], d["gps_note"])
        if not chat:
            loose.append(d)
        if d["taken_at_source"] == "mtime_ok":
            mtime_used += 1
        if local is None or d["taken_at_source"] == "mtime":
            skipped_no_time += 1  # čas z data souboru (kopírování) — nedá se mu věřit
            continue
        d["t"] = local_to_epoch(local)
        if d["taken_at_source"] == "filename" and str(d["taken_at"]).endswith("00:00:00"):
            # V názvu je jen den. Přijaté fotky z WhatsAppu mohl vyfotit kdokoli kdekoli.
            if not chat:
                day_targets.append(d)
            else:
                skipped_no_time += 1
            continue
        d["utc"] = local_to_utc_epoch(local, d["tz_offset_min"])
        targets.append(d)

    if progress:
        progress({"stage": "offsets", "done": 0, "total": len(targets)})
    offsets = estimate_clock_offsets(targets, anchors, get_vectors) if targets and anchors else {}

    line = _AnchorLine([
        _Anchor(a["t"], float(a["gps_lat"]), float(a["gps_lon"]), a["acc"], int(a["id"]), str(a["filename"]))
        for a in anchors
    ])
    tp = conn.execute("SELECT t_utc, lat, lon, acc_m FROM geo_track_points ORDER BY t_utc").fetchall()
    track_line = _AnchorLine([_Anchor(float(p["t_utc"]), float(p["lat"]), float(p["lon"]),
                                      float(p["acc_m"] or 30.0)) for p in tp])

    desired: Dict[int, Optional[Tuple[float, float, str, Optional[float], str]]] = {}
    counts: Dict[str, int] = defaultdict(int)
    if thumbs_dir is not None and get_vectors is not None:
        copies = find_copy_locations(copy_to, copy_from, get_vectors, thumbs_dir, progress, stop_event)
    else:
        copies = {m: (float(c[0]), float(c[1]), "copy", c[3], c[4]) for m, c in current.items()
                  if c[2] == "copy" and c[0] is not None}
    desired.update(copies)
    counts["copy"] = len(copies)
    for mid, est_day in _day_area(day_targets, anchors).items():
        if mid not in desired:
            desired[mid] = est_day
            counts["area"] += 1
    for k, r in enumerate(targets):
        if stop_event is not None and stop_event.is_set():
            break
        if progress and k % 500 == 0:
            progress({"stage": "infer", "done": k, "total": len(targets)})
        if int(r["id"]) in copies:
            continue
        off, votes = offsets.get(int(r["id"]), (0.0, 0))
        t = r["t"] + off
        candidates: List[Tuple[str, Dict[str, Any]]] = []
        if track_line.anchors:
            est = estimate_from_line(track_line, r["utc"] + off, track=True)
            if est:
                candidates.append(("track", est))
        est = estimate_from_line(line, t)
        if est:
            candidates.append(("area" if est["kind"] == "area" else "nearby", est))
        if not candidates:
            desired[int(r["id"])] = None
            continue
        src, est = min(candidates, key=lambda c: c[1]["acc"])
        note_parts: List[str] = []
        if src == "track":
            note_parts.append(f"trasa: stejné místo před i po záběru ({fmt_gap(est['gap'])})" if est["kind"] == "stay"
                              else f"bod trasy {fmt_gap(est['gap'])} od záběru")
        else:
            via: _Anchor = est["via"]
            other: Optional[_Anchor] = est.get("other")
            gap = fmt_gap(est["gap"])
            if est["kind"] == "interp" and other is not None:
                note_parts.append(f"dopočteno mezi {via.label} a {other.label} (nejbližší {gap})")
            elif est["kind"] == "stay" and other is not None:
                note_parts.append(f"stejné místo před i po: {via.label} a {other.label} (nejbližší {gap})")
            elif est["kind"] == "area":
                note_parts.append(f"oblast fotek s GPS před i po (nejbližší {via.label}, {gap})")
            else:
                note_parts.append(f"podle {via.label} ({gap})")
        if off:
            note_parts.append(f"posun hodin přístroje {fmt_offset(off)} (podle {votes} podobných záběrů)")
        acc = float(min(50000.0, est["acc"]))
        desired[int(r["id"])] = (round(est["lat"], 6), round(est["lon"], 6), src, round(acc, 0), "; ".join(note_parts))
        counts[src] += 1

    if stop_event is not None and stop_event.is_set():
        return {"interrupted": True}

    # Co zbylo: aspoň přibližná oblast podle téhož dne, potom podle zbytku složky
    rest = [r for r in loose if desired.get(int(r["id"])) is None]
    timed = [r for r in rest if "t" in r]
    for mid, est_day in _day_area(timed, anchors, tp).items():
        desired[mid] = est_day
        counts["area"] += 1
    rest = [r for r in rest if desired.get(int(r["id"])) is None]
    for mid, est_dir in _folder_area(rest, rows, desired).items():
        desired[mid] = est_dir
        counts["area"] += 1

    # Zapsat jen změny (odvozené polohy, které už neplatí, smazat)
    updates: List[Tuple[Any, ...]] = []
    clears: List[int] = []
    for mid, cur in current.items():
        new = desired.get(mid)
        if new is None:
            if cur[2] in DERIVED_SOURCES or cur[0] is not None:
                clears.append(mid)
            continue
        if cur[0] is not None and abs(float(cur[0]) - new[0]) < 1e-6 and abs(float(cur[1]) - new[1]) < 1e-6 \
                and cur[2] == new[2] and cur[4] == new[4]:
            continue
        place = _place_fields(new[0], new[1])
        updates.append((new[0], new[1], new[2], new[3], new[4], place["city"], place["admin1"],
                        place["country_code"], place["country"], mid))
    if progress:
        progress({"stage": "saving", "done": len(targets), "total": len(targets)})
    with db.transaction() as tx:
        if updates:
            tx.executemany(
                f"""
                UPDATE media_files SET gps_lat=?, gps_lon=?, gps_source=?, gps_accuracy_m=?, gps_note=?,
                       city=?, admin1=?, country_code=?, country=? WHERE id=? AND {_NOT_ANCHOR_SQL}
                """,
                updates,
            )
        if clears:
            tx.executemany(
                f"""
                UPDATE media_files SET gps_lat=NULL, gps_lon=NULL, gps_source=NULL, gps_accuracy_m=NULL,
                       gps_note=NULL, city=NULL, admin1=NULL, country_code=NULL, country=NULL
                WHERE id=? AND {_NOT_ANCHOR_SQL}
                """,
                [(m,) for m in clears],
            )
    changed = [u[-1] for u in updates] + clears
    for i in range(0, len(changed), 500):
        db.sync_fts_for_media_ids(changed[i : i + 500])
    devices_shifted = len({_device_key(r) for r in targets if int(r["id"]) in offsets})
    return {
        "anchors": len(anchors),
        "targets": len(targets),
        "assigned": sum(counts.values()),
        "by_source": dict(counts),
        "unresolved": sum(1 for v in desired.values() if v is None),
        "no_time": skipped_no_time,
        "mtime_used": mtime_used,
        "clock_shifted_devices": devices_shifted,
        "changed": len(changed),
    }


# ==============================================================================
# Dohledání polohy ze souborů (jednou pro každý soubor, znovu po změně souboru)
# ==============================================================================


def probe_files(
    db: FindexDB,
    config: FindexConfig,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT m.id, m.source_id, m.rel_path, m.folder, m.filename, m.media_type, m.mtime, m.taken_at,
               m.taken_at_source, m.gps_lat, m.gps_source, m.tz_offset_min
        FROM media_files m LEFT JOIN media_geo_probe p ON p.media_id = m.id
        WHERE m.status = 'ok' AND (p.media_id IS NULL OR p.version < ? OR p.mtime IS NOT m.mtime)
        """,
        (PROBE_VERSION,),
    ).fetchall()
    total = len(rows)
    found = {"exif": 0, "sidecar": 0, "gopro": 0}
    time_fixed = 0
    unavailable = 0
    listing: Dict[str, Optional[List[str]]] = {}
    done_ids: List[Tuple[int, int, float, str, Optional[str]]] = []

    def flush() -> None:
        if done_ids:
            with db.transaction() as tx:
                tx.executemany(
                    "INSERT INTO media_geo_probe(media_id, version, mtime, probed_at, gps_state) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(media_id) DO UPDATE SET version=excluded.version, mtime=excluded.mtime, "
                    "probed_at=excluded.probed_at, gps_state=excluded.gps_state",
                    done_ids,
                )
            done_ids.clear()

    for k, r in enumerate(rows):
        if stop_event is not None and stop_event.is_set():
            break
        if progress and k % 25 == 0:
            progress({"stage": "probe", "done": k, "total": total, "current": r["filename"]})
        has_file_gps = r["gps_lat"] is not None and r["gps_source"] in ANCHOR_SOURCES
        is_video = r["media_type"] == "video"
        if has_file_gps and not is_video:
            done_ids.append((int(r["id"]), PROBE_VERSION, r["mtime"], utc_now_iso(),
                             "found" if r["gps_source"] in FILE_SOURCES else None))
            continue
        try:
            abs_path = resolve_media_abs_path(config, str(r["rel_path"]), r["source_id"])
        except (OSError, ValueError):
            abs_path = None
        if abs_path is None:
            unavailable += 1  # zkusí se znovu, až bude disk / soubor k dispozici
            continue
        upd: Dict[str, Any] = {}
        state: Optional[str] = "found" if has_file_gps else "none"
        if not is_video:
            got = read_photo_gps(abs_path)
            state = got.state
            if got.lat is not None:
                upd.update(gps_lat=got.lat, gps_lon=got.lon, gps_source="exif", gps_accuracy_m=None, gps_note=None)
                found["exif"] += 1
            if got.taken_at and r["taken_at_source"] == "mtime":
                upd.update(taken_at=got.taken_at, taken_at_source="exif")
                time_fixed += 1
        if not has_file_gps and "gps_lat" not in upd:
            key = str(abs_path.parent)
            if key not in listing:
                try:
                    listing[key] = [n for n in os.listdir(abs_path.parent)
                                    if n.lower().endswith((".xmp", ".json", ".srt", ".xml"))]
                except OSError:
                    listing[key] = None
            sibs = listing[key] or []
            lat, lon, sc_name = gps_from_sidecars(abs_path, sibs) if sibs else (None, None, "")
            if lat is not None:
                upd.update(gps_lat=lat, gps_lon=lon, gps_source="sidecar", gps_accuracy_m=None,
                           gps_note=f"ze souboru {sc_name}")
                found["sidecar"] += 1
        if is_video:
            probe = _ffprobe(abs_path)
            tags = _probe_tags(probe) if probe else _pyav_tags(abs_path)
            if tags is not None:
                if r["taken_at_source"] == "video_meta":
                    new_t, tz = video_local_time(tags, str(r["filename"]))
                    if new_t and (new_t != r["taken_at"] or tz != r["tz_offset_min"]):
                        upd.update(taken_at=new_t, tz_offset_min=tz)
                        if new_t != r["taken_at"]:
                            time_fixed += 1
                if not has_file_gps and "gps_lat" not in upd:
                    lat, lon = gps_from_video_tags(tags)
                    if lat is not None:
                        upd.update(gps_lat=lat, gps_lon=lon, gps_source="exif", gps_accuracy_m=None, gps_note=None)
                        found["exif"] += 1
                if probe and not has_file_gps and "gps_lat" not in upd:
                    lat, lon, _utc = gopro_gps(abs_path, probe)
                    if lat is not None:
                        upd.update(gps_lat=lat, gps_lon=lon, gps_source="gopro", gps_accuracy_m=None,
                                   gps_note="z GPS telemetrie kamery")
                        found["gopro"] += 1
            else:
                state = "error"
        if upd:
            if "gps_lat" in upd:
                upd.update(_place_fields(upd["gps_lat"], upd["gps_lon"]))
            cols = ", ".join(f"{c} = ?" for c in upd)
            with db.transaction() as tx:
                tx.execute(f"UPDATE media_files SET {cols} WHERE id = ?", (*upd.values(), int(r["id"])))
            if "gps_lat" in upd:
                db.sync_fts_for_media_ids([int(r["id"])])
        if upd.get("gps_lat") is not None:
            state = "found"
        done_ids.append((int(r["id"]), PROBE_VERSION, r["mtime"], utc_now_iso(), state))
        if len(done_ids) >= 200:
            flush()
    flush()
    return {"checked": total, "found": found, "time_fixed": time_fixed, "unavailable": unavailable}


# ==============================================================================
# Ruční poloha
# ==============================================================================


def scope_media_ids(db: FindexDB, media_id: int, scope: str) -> List[int]:
    """Soubory, kterým se má nastavit stejná poloha: jen tento / celá složka / akce / den (stejný přístroj)."""
    conn = db._get_conn()
    row = conn.execute("SELECT id, source_id, folder, taken_at, camera_model FROM media_files WHERE id = ?",
                       (int(media_id),)).fetchone()
    if row is None:
        raise KeyError(media_id)
    if scope == "folder":
        q = "SELECT id, gps_source FROM media_files WHERE status='ok' AND source_id = ? AND folder = ?"
        params: Tuple[Any, ...] = (row["source_id"], row["folder"])
    elif scope == "event":
        q = ("SELECT m.id, m.gps_source FROM media_files m JOIN event_media e ON e.media_id = m.id "
             "WHERE m.status='ok' AND e.event_id = (SELECT event_id FROM event_media WHERE media_id = ?)")
        params = (int(media_id),)
    elif scope == "day":
        q = ("SELECT id, gps_source FROM media_files WHERE status='ok' AND substr(taken_at, 1, 10) = ? "
             "AND COALESCE(camera_model, '') = ?")
        params = (str(row["taken_at"] or "")[:10], row["camera_model"] or "")
    else:
        return [int(media_id)]
    ids = []
    for r in conn.execute(q, params).fetchall():
        # Polohu ze souboru ani jinou ruční nepřepisovat (kromě souboru, u kterého uživatel kliknul)
        if int(r["id"]) == int(media_id) or r["gps_source"] not in ANCHOR_SOURCES:
            ids.append(int(r["id"]))
    if int(media_id) not in ids:
        ids.append(int(media_id))
    return ids


def set_manual_location(db: FindexDB, ids: Sequence[int], lat: Optional[float], lon: Optional[float]) -> int:
    """Nastaví (nebo s ``lat=None`` smaže) ruční polohu. Polohu ze souboru nemaže."""
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    if lat is None or lon is None:
        with db.transaction() as tx:
            tx.executemany(
                "UPDATE media_files SET gps_lat=NULL, gps_lon=NULL, gps_source=NULL, gps_accuracy_m=NULL, gps_note=NULL, "
                "city=NULL, admin1=NULL, country_code=NULL, country=NULL WHERE id=? AND gps_source = 'manual'",
                [(i,) for i in ids],
            )
    else:
        la, lo = valid_gps(lat, lon)
        if la is None:
            raise ValueError("Neplatné souřadnice.")
        place = _place_fields(la, lo)
        with db.transaction() as tx:
            tx.executemany(
                "UPDATE media_files SET gps_lat=?, gps_lon=?, gps_source='manual', gps_accuracy_m=NULL, gps_note=NULL, "
                "city=?, admin1=?, country_code=?, country=? WHERE id=? AND COALESCE(gps_source, '') NOT IN ('exif', 'sidecar', 'gopro')",
                [(la, lo, place["city"], place["admin1"], place["country_code"], place["country"], i) for i in ids],
            )
    for i in range(0, len(ids), 500):
        db.sync_fts_for_media_ids(ids[i : i + 500])
    return len(ids)


def location_totals(db: FindexDB) -> Dict[str, int]:
    rows = db._get_conn().execute(
        """
        SELECT COALESCE(CASE WHEN gps_lat IS NULL THEN 'none' ELSE COALESCE(gps_source, 'exif') END, 'none') AS s,
               COUNT(*) AS n
        FROM media_files WHERE status = 'ok' GROUP BY s
        """
    ).fetchall()
    out = {str(r["s"]): int(r["n"]) for r in rows}
    total = sum(out.values())
    return {
        "media": total,
        "with_location": total - out.get("none", 0),
        "from_file": sum(out.get(s, 0) for s in FILE_SOURCES),
        "from_phone": out.get("phone", 0),
        "manual": out.get("manual", 0),
        "derived": sum(out.get(s, 0) for s in DERIVED_SOURCES),
        "without": out.get("none", 0),
        "by_source": out,
    }


# Proč soubor nemá polohu (pořadí = pořadí v přehledu)
MISSING_REASONS = {
    "screenshot": "Snímky obrazovky – polohu nikdy nemají",
    "chat": "Z WhatsAppu, Messengeru apod. – aplikace polohu při odeslání maže",
    "wiped": "Pole pro polohu je v souboru prázdné – telefon neměl signál GPS, nebo ji cestou vymazala jiná aplikace",
    "empty": "Uložené bez souřadnic – ve fotoaparátu nejspíš bylo vypnuté ukládání polohy",
    "none": "V souboru o poloze není nic",
    "error": "Soubor se nepodařilo přečíst",
    "unchecked": "Ještě nezkontrolováno (odpojený disk nebo dohledávání neproběhlo)",
}
_SCREENSHOT_RE = re.compile(r"screen[-_ ]?shot|screen[-_ ]?record|sn[ií]m(?:ek|ky)[-_ ]obrazovky|screenrecorder", re.I)


def location_diagnosis(db: FindexDB) -> Dict[str, Any]:
    """Proč část archivu nemá polohu: počty podle příčiny a podle přístroje (kolik fotek jím pořízených ji má)."""
    reasons: Dict[str, int] = defaultdict(int)
    cams: Dict[str, Dict[str, int]] = {}
    years: Dict[str, Dict[str, int]] = {}
    groups: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    for r in db._get_conn().execute(
        """
        SELECT m.id, m.source_id, m.taken_at, m.taken_at_source, m.filename, m.folder, m.camera_model, m.gps_lat, m.gps_source, p.gps_state, p.version
        FROM media_files m LEFT JOIN media_geo_probe p ON p.media_id = m.id WHERE m.status = 'ok'
        """
    ):
        exact = r["gps_lat"] is not None and (r["gps_source"] or "exif") in ANCHOR_SOURCES + ("copy",)
        name = str(r["filename"])
        if r["camera_model"]:
            c = cams.setdefault(str(r["camera_model"]), {"total": 0, "exact": 0, "from_file": 0, "estimated": 0,
                                                          "wiped": 0, "empty": 0, "none": 0})
            c["total"] += 1
            c["from_file"] += int(exact and (r["gps_source"] or "exif") in FILE_SOURCES)
            c["estimated"] += int(not exact and r["gps_lat"] is not None)
            c["exact"] += int(exact)
            if not exact and r["gps_state"] in ("wiped", "empty", "none"):
                c[str(r["gps_state"])] += 1
        shot = bool(_SCREENSHOT_RE.search(f"{r['folder'] or ''}/{name}"))
        has = r["gps_lat"] is not None
        day = str(r["taken_at"] or "")[:10] if r["taken_at_source"] != "mtime" else ""
        if not shot:
            y = years.setdefault(day[:4] or "bez data", {"exact": 0, "estimated": 0, "missing": 0})
            y["exact" if exact else "estimated" if has else "missing"] += 1
        if not has and not shot and r["folder"]:
            g = groups.setdefault((r["source_id"], str(r["folder"])), {"count": 0, "media_id": int(r["id"]), "from": "", "to": ""})
            g["count"] += 1
            if day:
                g["from"] = min(g["from"] or day, day)
                g["to"] = max(g["to"], day)
        if exact:
            continue
        path = f"{r['folder'] or ''}/{name}"
        if shot:
            why = "screenshot"
        elif _CHAT_NAME_RE.search(name) or "whatsapp" in path.lower():
            why = "chat"
        elif r["version"] is None or int(r["version"]) < PROBE_VERSION:
            why = "unchecked"
        else:
            why = str(r["gps_state"] or "none")
            why = why if why in MISSING_REASONS else "none"
        reasons[why] += 1
    return {
        "missing": sum(reasons.values()),
        "reasons": [{"id": k, "label": v, "count": reasons[k]} for k, v in MISSING_REASONS.items() if reasons.get(k)],
        "cameras": sorted(({"camera": k, **v} for k, v in cams.items()), key=lambda c: -(c["total"] - c["exact"]))[:12],
        "years": [{"year": k, **years[k]} for k in sorted(years, reverse=True)],
        "folders": sorted(({"folder": k[1], **g} for k, g in groups.items() if g["count"] >= 5), key=lambda g: -g["count"])[:20],
    }


# ==============================================================================
# Úloha na pozadí
# ==============================================================================


GEO_STAGE_LABELS = {
    "starting": "Připravuji…",
    "probe": "Čtu polohu ze souborů a z dat vedle nich",
    "copies": "Hledám kopie týchž fotek s polohou",
    "offsets": "Porovnávám hodiny fotoaparátů s telefonem",
    "infer": "Dopočítávám polohu podle času",
    "saving": "Ukládám",
    "stopping": "Zastavuji…",
    "done": "Hotovo",
    "stopped": "Zastaveno",
    "error": "Dohledání polohy selhalo",
}


class GeoJobManager:
    """Dohledání a odhad polohy — rychlé, jen procesor; spouští se po indexaci a po importu trasy."""

    def __init__(self, config: FindexConfig, db: FindexDB,
                 get_vectors: Optional[Callable[[Sequence[int]], np.ndarray]] = None,
                 on_finished: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.config = config
        self.db = db
        self.get_vectors = get_vectors
        self.on_finished = on_finished
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._rerun = False
        self._state: Dict[str, Any] = {"running": False, "stage": "idle", "stage_label": "", "done": 0, "total": 0,
                                       "current": "", "result": None, "error": None, "started_at": None,
                                       "finished_at": None}

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        try:
            st["totals"] = location_totals(self.db)
        except Exception:
            st["totals"] = None
        try:
            st["tracks"] = list_tracks(self.db)
        except Exception:
            st["tracks"] = []
        return st

    def start(self, probe: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                self._rerun = True  # doběhne a spustí se znovu s novými daty
                return dict(self._state)
            self._launch(probe)
        return self.status()

    def _launch(self, probe: bool) -> None:
        self._state.update(running=True, stage="starting", stage_label=GEO_STAGE_LABELS["starting"], done=0,
                           total=0, current="", error=None, started_at=time.time(), finished_at=None)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(probe,), name="findex-geo", daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._rerun = False
            if self._state["running"]:
                self._state.update(stage="stopping", stage_label=GEO_STAGE_LABELS["stopping"])
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _progress(self, ev: Dict[str, Any]) -> None:
        with self._lock:
            stage = ev.get("stage")
            if stage in GEO_STAGE_LABELS and self._state["stage"] != "stopping":
                self._state["stage"] = stage
                self._state["stage_label"] = GEO_STAGE_LABELS[stage]
            for k in ("done", "total", "current"):
                if k in ev:
                    self._state[k] = ev[k]

    def _run(self, probe: bool) -> None:
        result: Dict[str, Any] = {}
        try:
            if probe:
                result["probe"] = probe_files(self.db, self.config, progress=self._progress, stop_event=self._stop)
            if not self._stop.is_set():
                result["infer"] = infer_locations(self.db, self.get_vectors, progress=self._progress,
                                                  stop_event=self._stop,
                                                  thumbs_dir=self.config.thumbs_dir if probe else None)
            final = "stopped" if self._stop.is_set() else "done"
            with self._lock:
                self._state.update(stage=final, stage_label=GEO_STAGE_LABELS[final], result=result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Dohledání polohy selhalo")
            with self._lock:
                self._state.update(stage="error", stage_label=GEO_STAGE_LABELS["error"], error=str(exc)[:400])
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["finished_at"] = time.time()
                again = self._rerun and not self._stop.is_set()
                self._rerun = False
                if again:
                    self._launch(probe=False)
            pr = result.get("probe") or {}
            changed = bool((result.get("infer") or {}).get("changed") or pr.get("time_fixed")
                           or sum((pr.get("found") or {}).values()))
            if not again and self.on_finished is not None and changed:
                try:
                    self.on_finished(result)
                except Exception:
                    logger.debug("on_finished selhal", exc_info=True)
            self.db.close()
