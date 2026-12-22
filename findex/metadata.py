"""
Extrakce metadat (EXIF + HEIC/HEIF + video ffprobe/PyAV), offline převod GPS -> město/stát,
RapidOCR na CPU, generování offline WebP náhledů a rychlý read-only částečný BLAKE2b hash.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import logging
import math
import os
import queue
import re
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageOps

# Povolit běžná velká panoramata (100–250 MP) bez DecompressionBombError, ale blokovat gigapixelové poškozené hlavičky
Image.MAX_IMAGE_PIXELS = 250_000_000

from findex.coco_cz import country_name_cz
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable, find_ffprobe_executable

logger = logging.getLogger(__name__)

# Registrace HEIC/HEIF/AVIF dekodéru v Pillow (iPhone fotky apod.)
try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except Exception:
    HEIF_ENABLED = False

# Mapování tag ID -> název pro čistý EXIF JSON
_TAG_NAMES = {k: v for k, v in ExifTags.TAGS.items()}
_GPS_TAG_NAMES = {k: v for k, v in ExifTags.GPSTAGS.items()}

# Běžné vzory data v názvech souborů z telefonů a fotoaparátů
_FILENAME_DATE_PATTERNS = [
    re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])[-_ T.]?([01]\d|2[0-3])[-_.]?([0-5]\d)[-_.]?([0-5]\d)(?:\d{3})?(?!\d)"),  # i s milisekundami (Motorola, Pixel)
    re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-_.](0[1-9]|1[0-2])[-_.](0[1-9]|[12]\d|3[01])(?!\d)"),
]

_ISO6709_RE = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


def compute_partial_hash_from_bytes(data: bytes, chunk_kb: int = 64) -> str:
    """
    Rychlý BLAKE2b hash složený z přesné velikosti + prvních N KB + posledních N KB souboru.
    Používá se přímo nad bajty načtenými sekvenčně z HDD bez druhého čtení z disku.
    """
    size = len(data)
    chunk_bytes = max(4096, int(chunk_kb) * 1024)
    h = hashlib.blake2b(digest_size=20)
    h.update(struct.pack("<Q", size))
    if size <= chunk_bytes * 2:
        h.update(data)
    else:
        h.update(data[:chunk_bytes])
        h.update(data[-chunk_bytes:])
    return h.hexdigest()


def compute_partial_hash_from_file(file_path: Path | str, chunk_kb: int = 64) -> str:
    """
    Přísně read-only částečný BLAKE2b hash souboru na disku (velikost + prvních 64 KB + posledních 64 KB).
    """
    p = Path(file_path)
    size = p.stat().st_size
    chunk_bytes = max(4096, int(chunk_kb) * 1024)
    h = hashlib.blake2b(digest_size=20)
    h.update(struct.pack("<Q", size))
    with open(p, "rb") as f:
        if size <= chunk_bytes * 2:
            h.update(f.read())
        else:
            h.update(f.read(chunk_bytes))
            f.seek(max(0, size - chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest()


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            if val.denominator == 0:
                return None
            f = float(val.numerator) / float(val.denominator)
        elif isinstance(val, tuple) and len(val) == 2:
            if val[1] == 0:
                return None
            f = float(val[0]) / float(val[1])
        else:
            f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        text = val.decode("utf-8", errors="ignore")
    else:
        text = str(val)
    return text.replace("\x00", "").strip()


def _normalize_exif_datetime(raw: str) -> Optional[str]:
    text = _clean_str(raw)
    if not text or text.startswith("0000"):
        return None
    # EXIF formát: "2024:07:15 14:30:22" nebo ISO "2024-07-15T14:30:22Z"
    m = re.match(
        r"^(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})",
        text,
    )
    if m:
        y, mo, d, hh, mm, ss = [int(x) for x in m.groups()]
        if 1970 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d}:{ss:02d}"
    m2 = re.match(r"^(\d{4})[:\-](\d{2})[:\-](\d{2})", text)
    if m2:
        y, mo, d = [int(x) for x in m2.groups()]
        if 1970 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d} 00:00:00"
    return None


_TZ_RE = re.compile(r"(Z|[+-]\d{2}:?\d{2})\s*$")


def parse_tz_offset_min(raw: Any) -> Optional[int]:
    """„+02:00“ / „+0200“ / „Z“ → minuty od UTC (``None``, když chybí nebo je nesmyslný)."""
    text = _clean_str(raw)
    if not text:
        return None
    m = _TZ_RE.search(text)
    if not m:
        return None
    tz = m.group(1)
    if tz == "Z":
        return 0
    sign = -1 if tz[0] == "-" else 1
    digits = tz[1:].replace(":", "")
    try:
        mins = sign * (int(digits[:2]) * 60 + int(digits[2:4]))
    except ValueError:
        return None
    return mins if -14 * 60 <= mins <= 14 * 60 else None


def local_tz_offset_min(naive_local: str) -> Optional[int]:
    """Posun místního času tohoto počítače od UTC v daný okamžik (zohlední letní čas)."""
    try:
        d = datetime.datetime.fromisoformat(str(naive_local).replace("T", " ")[:19])
        off = d.astimezone().utcoffset()
        return int(off.total_seconds() // 60) if off is not None else None
    except Exception:
        return None


# Telefony zapisují do MP4 ``creation_time`` v UTC (podle normy); fotoaparáty často místní čas bez zóny
_PHONE_MAKES = ("apple", "samsung", "google", "xiaomi", "redmi", "poco", "huawei", "honor", "oneplus", "oppo",
                "vivo", "realme", "motorola", "nokia", "sony mobile", "nothing", "fairphone", "asus", "lg")


def video_local_time(tags: Dict[str, str], filename: str) -> Tuple[Optional[str], Optional[int]]:
    """
    Místní čas pořízení videa a posun od UTC v minutách.

    * iPhone: ``com.apple.quicktime.creationdate`` je místní čas i se zónou — má přednost.
    * Android a ostatní telefony: ``creation_time`` je v UTC → převod na místní čas počítače.
    * Fotoaparáty: ``creation_time`` bývá místní čas označený jako UTC → nechá se, jak je.
    Pokud název souboru (např. VID_20240715_143022) nese čas posunutý přesně o celé hodiny,
    použije se ten (telefon jej pojmenoval v místním čase).
    """
    apple = tags.get("com.apple.quicktime.creationdate")
    if apple:
        parsed = _normalize_exif_datetime(apple)
        if parsed:
            return parsed, parse_tz_offset_min(apple)
    creation = tags.get("creation_time") or ""
    parsed = _normalize_exif_datetime(creation) if creation else None
    if not parsed:
        return None, None
    make = (tags.get("com.apple.quicktime.make") or tags.get("make") or tags.get("com.android.manufacturer") or "").lower()
    is_phone = any(k.startswith("com.android.") for k in tags) or any(b in make for b in _PHONE_MAKES)
    tz_given = parse_tz_offset_min(creation)
    if is_phone and tz_given == 0:
        try:
            utc = datetime.datetime.fromisoformat(parsed).replace(tzinfo=datetime.timezone.utc)
            local = utc.astimezone()
            parsed = local.strftime("%Y-%m-%d %H:%M:%S")
            off = local.utcoffset()
            tz_given = int(off.total_seconds() // 60) if off is not None else None
        except Exception:
            pass
    elif not is_phone:
        tz_given = None  # „Z“ u fotoaparátu nic neznamená
    fn = parse_date_from_filename(filename)
    if fn and not fn.endswith("00:00:00"):
        try:
            diff = (datetime.datetime.fromisoformat(fn) - datetime.datetime.fromisoformat(parsed)).total_seconds()
            hours = round(diff / 3600.0)
            if hours != 0 and abs(hours) <= 14 and abs(diff - hours * 3600) <= 90:
                return fn, (tz_given + hours * 60) if tz_given is not None else None
        except Exception:
            pass
    return parsed, tz_given


def parse_date_from_filename(filename: str) -> Optional[str]:
    stem = Path(filename).stem
    for pat in _FILENAME_DATE_PATTERNS:
        m = pat.search(stem)
        if not m:
            continue
        groups = m.groups()
        if len(groups) == 6:
            y, mo, d, hh, mm, ss = [int(x) for x in groups]
            return f"{y:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d}:{ss:02d}"
        if len(groups) == 3:
            y, mo, d = [int(x) for x in groups]
            return f"{y:04d}-{mo:02d}-{d:02d} 00:00:00"
    return None


def mtime_to_iso(mtime: float) -> str:
    try:
        dt = datetime.datetime.fromtimestamp(mtime)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def gps_value_to_decimal(value: Any, ref: str = "") -> Optional[float]:
    """
    EXIF souřadnice → desetinné stupně. Přijme i nestandardní zápisy z telefonů: sekundy ``0/0``,
    jen stupně a minuty, jen desetinné stupně nebo text („50,5.052N“).
    """
    if isinstance(value, bytes):
        value = value.split(b"\x00", 1)[0].decode("ascii", "ignore")
    if isinstance(value, str):
        nums: List[Optional[float]] = [_safe_float(p) for p in re.findall(r"-?\d+(?:\.\d+)?", value)]
        ref = value.strip()[-1:] if value.strip()[-1:].upper() in ("N", "S", "E", "W") else ref
    elif isinstance(value, (tuple, list)):
        nums = [_safe_float(v) for v in value[:3]]
    else:
        nums = [_safe_float(value)]
    if not nums or nums[0] is None:
        return None
    deg = nums[0]
    if len(nums) == 1:
        if deg == int(deg):
            return None  # jen celé stupně = chyba až 100 km, to není poloha
        dec = abs(deg)
    else:
        if nums[1] is None:
            return None
        dec = abs(deg) + nums[1] / 60.0 + ((nums[2] or 0.0) if len(nums) > 2 else 0.0) / 3600.0
    if deg < 0 or ref.strip().upper()[:1] in ("S", "W"):
        dec = -dec
    return round(dec, 6) if math.isfinite(dec) else None


def _format_camera_model(make: str, model: str) -> str:
    make_c = make.strip()
    model_c = model.strip()
    if not model_c:
        return make_c
    if not make_c:
        return model_c
    if model_c.lower().startswith(make_c.lower()):
        return model_c
    return f"{make_c} {model_c}"


class OfflineGeocoder:
    """
    Offline převod GPS souřadnic -> město / region / stát pomocí ``reverse_geocoder``
    v bezpečném jednovláknovém režimu ``mode=1`` (bez spawnování podprocesů na Windows).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[float, float], Dict[str, str]] = {}
        self._rg = None
        self._available: Optional[bool] = None

    def _ensure_loaded(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import reverse_geocoder as rg  # type: ignore

            self._rg = rg
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def lookup(self, lat: Optional[float], lon: Optional[float]) -> Dict[str, str]:
        if lat is None or lon is None:
            return {}
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return {}
        # Zaokrouhlení na ~110 m pro okamžitou cache trefu u fotek ze stejného místa
        key = (round(float(lat), 3), round(float(lon), 3))
        cached = self._cache.get(key)
        if cached is not None:
            return dict(cached)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return dict(cached)
            if not self._ensure_loaded() or self._rg is None:
                return {}
            try:
                res_list = self._rg.search([(float(lat), float(lon))], mode=1, verbose=False)
                if not res_list:
                    return {}
                top = res_list[0]
                cc = _clean_str(top.get("cc", "")).upper()
                out = {
                    "city": _clean_str(top.get("name", "")),
                    "admin1": _clean_str(top.get("admin1", "")),
                    "country_code": cc,
                    "country": country_name_cz(cc),
                }
                self._cache[key] = out
                return dict(out)
            except Exception:
                return {}


_GLOBAL_GEOCODER = OfflineGeocoder()


def reverse_geocode_offline(lat: Optional[float], lon: Optional[float]) -> Dict[str, str]:
    return _GLOBAL_GEOCODER.lookup(lat, lon)


def extract_photo_metadata(
    img: Image.Image,
    filename: str,
    mtime: float,
    geocoder: Optional[OfflineGeocoder] = None,
) -> Dict[str, Any]:
    """Extrahuje EXIF (datum, foťák, rozlišení, GPS -> město/stát) s bezpečným fallbackem."""
    geo = geocoder or _GLOBAL_GEOCODER
    width, height = img.size
    exif_summary: Dict[str, Any] = {}

    camera_make = ""
    camera_model = ""
    taken_at: Optional[str] = None
    taken_at_source: str = "mtime"
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    tz_offset_min: Optional[int] = None

    try:
        exif = img.getexif()
        if exif:
            # Základní IFD
            camera_make = _clean_str(exif.get(271, ""))
            camera_model = _clean_str(exif.get(272, ""))
            base_dt = _normalize_exif_datetime(_clean_str(exif.get(306, "")))

            # Exif Sub-IFD (0x8769)
            exif_ifd = {}
            try:
                exif_ifd = exif.get_ifd(0x8769) or {}
            except Exception:
                exif_ifd = {}

            dt_orig = _normalize_exif_datetime(_clean_str(exif_ifd.get(36867, "")))
            dt_dig = _normalize_exif_datetime(_clean_str(exif_ifd.get(36868, "")))
            chosen_dt = dt_orig or dt_dig or base_dt
            if chosen_dt:
                taken_at = chosen_dt
                taken_at_source = "exif"
            # Časové pásmo (OffsetTimeOriginal / OffsetTimeDigitized / OffsetTime) — hlavně telefony
            for tag in (36881, 36882, 36880):
                tz_offset_min = parse_tz_offset_min(exif_ifd.get(tag))
                if tz_offset_min is not None:
                    break

            # Technické údaje pro Lightbox
            fnum = _safe_float(exif_ifd.get(33437))
            if fnum:
                exif_summary["aperture"] = f"f/{fnum:.1f}"
            exp = _safe_float(exif_ifd.get(33434))
            if exp and exp > 0:
                exif_summary["exposure"] = f"1/{int(round(1.0 / exp))} s" if exp < 0.5 else f"{exp:.2f} s"
            iso = exif_ifd.get(34855)
            if isinstance(iso, (tuple, list)) and iso:
                iso = iso[0]
            if iso:
                exif_summary["iso"] = int(iso) if str(iso).isdigit() else _clean_str(iso)
            focal = _safe_float(exif_ifd.get(37386))
            if focal:
                exif_summary["focal_length"] = f"{focal:.0f} mm"
            lens = _clean_str(exif_ifd.get(42036, ""))
            if lens:
                exif_summary["lens"] = lens
            software = _clean_str(exif.get(305, ""))
            if software:
                exif_summary["software"] = software

    except Exception:
        pass
    # GPS zvlášť: chyba v jiné části EXIFu nesmí polohu zahodit
    try:
        gps_ifd = img.getexif().get_ifd(0x8825) or {}
        if gps_ifd:
            gps_lat = gps_value_to_decimal(gps_ifd.get(2), _clean_str(gps_ifd.get(1, "N")) or "N")
            gps_lon = gps_value_to_decimal(gps_ifd.get(4), _clean_str(gps_ifd.get(3, "E")) or "E")
            if tz_offset_min is None and taken_at:
                tz_offset_min = _tz_from_gps_time(gps_ifd, taken_at)
    except Exception:
        pass
    gps_lat, gps_lon = valid_gps(gps_lat, gps_lon)

    if not taken_at:
        fn_dt = parse_date_from_filename(filename)
        if fn_dt:
            taken_at = fn_dt
            taken_at_source = "filename"
        else:
            taken_at = mtime_to_iso(mtime)
            taken_at_source = "mtime"

    full_model = _format_camera_model(camera_make, camera_model)
    if full_model:
        exif_summary["camera"] = full_model

    loc = geo.lookup(gps_lat, gps_lon) if (gps_lat is not None and gps_lon is not None) else {}

    return {
        "width": int(width),
        "height": int(height),
        "taken_at": taken_at,
        "taken_at_source": taken_at_source,
        "camera_make": camera_make or None,
        "camera_model": full_model or None,
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "gps_source": "exif" if gps_lat is not None else None,
        "tz_offset_min": tz_offset_min,
        "city": loc.get("city") or None,
        "admin1": loc.get("admin1") or None,
        "country_code": loc.get("country_code") or None,
        "country": loc.get("country") or None,
        "exif_json": exif_summary,
    }


def valid_gps(lat: Optional[float], lon: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """Zahodí nesmyslné souřadnice (mimo rozsah, NaN, „0,0“ které píší přístroje bez GPS fixu)."""
    if lat is None or lon is None:
        return None, None
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None, None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None, None
    if abs(lat_f) < 1e-6 and abs(lon_f) < 1e-6:
        return None, None
    return round(lat_f, 6), round(lon_f, 6)


def _tz_from_gps_time(gps_ifd: Dict[Any, Any], local_dt: str) -> Optional[int]:
    """Posun od UTC z rozdílu EXIF času a GPS času (GPSDateStamp + GPSTimeStamp jsou v UTC)."""
    try:
        date_s = _clean_str(gps_ifd.get(29))
        ts = gps_ifd.get(7)
        if not date_s or not isinstance(ts, (tuple, list)) or len(ts) < 3:
            return None
        h, m, sec = (_safe_float(x) for x in ts[:3])
        if h is None or m is None or sec is None:
            return None
        d = datetime.datetime.strptime(date_s.replace("-", ":")[:10], "%Y:%m:%d")
        utc = d + datetime.timedelta(hours=h, minutes=m, seconds=sec)
        diff = (datetime.datetime.fromisoformat(local_dt) - utc).total_seconds() / 60.0
        q = int(round(diff / 15.0)) * 15  # časová pásma jsou po čtvrthodinách
        if abs(diff - q) <= 3 and -14 * 60 <= q <= 14 * 60:
            return q
    except Exception:
        return None
    return None


def _iso6709_number(text: str, deg_digits: int) -> float:
    """±DD.DDDD, ±DDMM.MMM nebo ±DDMMSS.S → desetinné stupně (podle počtu číslic před tečkou)."""
    sign = -1.0 if text[0] == "-" else 1.0
    whole, _, frac = text[1:].partition(".")
    if len(whole) <= deg_digits:
        return float(text)
    deg, rest = whole[:deg_digits], whole[deg_digits:]
    if len(rest) <= 2:
        return sign * (float(deg) + float(f"{rest}.{frac or 0}") / 60.0)
    return sign * (float(deg) + float(rest[:2]) / 60.0 + float(f"{rest[2:]}.{frac or 0}") / 3600.0)


def _parse_iso6709_location(loc_str: str) -> Tuple[Optional[float], Optional[float]]:
    m = _ISO6709_RE.search((loc_str or "").strip())
    if not m:
        return None, None
    try:
        return valid_gps(_iso6709_number(m.group(1), 2), _iso6709_number(m.group(2), 3))
    except ValueError:
        return None, None


def gps_from_video_tags(tags: Dict[str, str]) -> Tuple[Optional[float], Optional[float]]:
    """Poloha ze všech značek videa, které ji můžou nést (Android, iPhone, jazykové varianty ``location-ces``)."""
    for k, v in tags.items():
        key = str(k).lower()
        if key.startswith("location") or "iso6709" in key or key in ("\u00a9xyz", "xyz"):
            lat, lon = _parse_iso6709_location(str(v))
            if lat is not None:
                return lat, lon
    return None, None


def _rotation_from_pyav_frame(frame: Any) -> int:
    """Přečte úhel rotace (ve stupních) z DISPLAYMATRIX side data dekódovaného snímku PyAV."""
    side_data = getattr(frame, "side_data", None)
    if not side_data:
        return 0
    items = side_data.items() if hasattr(side_data, "items") else [(getattr(sd, "type", None), sd) for sd in side_data]
    for key, sd in items:
        key_name = getattr(key, "name", str(key or "")).upper()
        if "DISPLAYMATRIX" not in key_name:
            continue
        try:
            raw = bytes(sd)
            if len(raw) >= 36:
                vals = struct.unpack("<9i", raw[:36])
                a = vals[0] / 65536.0
                b = vals[1] / 65536.0
                if a != 0.0 or b != 0.0:
                    return int(round(-math.degrees(math.atan2(b, a))))
        except Exception:
            pass
    return 0


def _parse_ffmpeg_rotation(stderr: str) -> int:
    """Vyčte úhel rotace z výstupu `ffmpeg -i` (Display Matrix nebo starší tag rotate)."""
    if not stderr:
        return 0
    m = re.search(r"display\s*matrix:\s*rotation\s+of\s+(-?\d+(?:\.\d+)?)\s+degrees", stderr, re.IGNORECASE)
    if m:
        try:
            return int(round(float(m.group(1))))
        except Exception:
            pass
    m2 = re.search(r"^\s*rotate\s*:\s*(-?\d+)", stderr, re.IGNORECASE | re.MULTILINE)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            pass
    return 0


def extract_video_metadata(
    abs_path: Path | str,
    filename: str,
    mtime: float,
    geocoder: Optional[OfflineGeocoder] = None,
) -> Dict[str, Any]:
    """
    Extrahuje metadata videa přes ``ffprobe``, případně ``PyAV`` nebo ``ffmpeg -i`` fallback.
    Započítává rotaci telefonu, datum pořízení, GPS tagy z mobilů a kodek.
    """
    geo = geocoder or _GLOBAL_GEOCODER
    p = Path(abs_path)

    width: Optional[int] = None
    height: Optional[int] = None
    duration_sec: float = 0.0
    fps: float = 0.0
    rotation: int = 0
    taken_at: Optional[str] = None
    taken_at_source: str = "mtime"
    camera_make: str = ""
    camera_model: str = ""
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    tz_offset_min: Optional[int] = None
    exif_summary: Dict[str, Any] = {}

    ffprobe_exe = find_ffprobe_executable()
    probed = False

    if ffprobe_exe:
        try:
            proc = subprocess.run(
                [
                    ffprobe_exe,
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    "-show_streams",
                    str(p),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                fmt = data.get("format") or {}
                tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
                if fmt.get("duration"):
                    duration_sec = float(fmt["duration"])

                for stream in data.get("streams") or []:
                    if stream.get("codec_type") == "video" and width is None:
                        width = int(stream.get("width") or 0) or None
                        height = int(stream.get("height") or 0) or None
                        exif_summary["video_codec"] = str(stream.get("codec_name") or "")
                        r_fps = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
                        if "/" in r_fps:
                            num, den = r_fps.split("/", 1)
                            if float(den) > 0:
                                fps = round(float(num) / float(den), 3)
                        st_tags = {str(k).lower(): str(v) for k, v in (stream.get("tags") or {}).items()}
                        if "rotate" in st_tags:
                            try:
                                rotation = int(st_tags["rotate"])
                            except Exception:
                                pass
                        for side in stream.get("side_data_list") or []:
                            if "rotation" in side:
                                try:
                                    rotation = int(round(float(side["rotation"])))
                                except Exception:
                                    pass
                        tags.update({k: v for k, v in st_tags.items() if k not in tags})
                    elif stream.get("codec_type") == "audio" and "audio_codec" not in exif_summary:
                        exif_summary["audio_codec"] = str(stream.get("codec_name") or "")

                parsed, tz_offset_min = video_local_time(tags, filename)
                if parsed:
                    taken_at = parsed
                    taken_at_source = "video_meta"

                camera_make = tags.get("com.apple.quicktime.make", "") or tags.get("make", "")
                camera_model = tags.get("com.apple.quicktime.model", "") or tags.get("model", "")
                gps_lat, gps_lon = gps_from_video_tags(tags)
                probed = True
        except Exception:
            probed = False

    # Fallback 1: PyAV
    if not probed:
        try:
            import av  # type: ignore

            with av.open(str(p)) as container:
                if container.duration:
                    duration_sec = round(float(container.duration) / float(av.time_base), 3)
                meta = {str(k).lower(): str(v) for k, v in (container.metadata or {}).items()}
                parsed, tz_offset_min = video_local_time(meta, filename)
                if parsed:
                    taken_at = parsed
                    taken_at_source = "video_meta"
                camera_make = meta.get("com.apple.quicktime.make", "")
                camera_model = meta.get("com.apple.quicktime.model", "")
                gps_lat, gps_lon = gps_from_video_tags(meta)

                if container.streams.video:
                    vs = container.streams.video[0]
                    width = int(vs.codec_context.width or 0) or None
                    height = int(vs.codec_context.height or 0) or None
                    exif_summary["video_codec"] = str(vs.codec_context.name or "")
                    if vs.average_rate:
                        fps = round(float(vs.average_rate), 3)
                    st_meta = {str(k).lower(): str(v) for k, v in (vs.metadata or {}).items()}
                    if "rotate" in st_meta:
                        try:
                            rotation = int(st_meta["rotate"])
                        except Exception:
                            pass
                    if rotation == 0:
                        # Moderní telefony ukládají rotaci do DISPLAYMATRIX side data (ne do tagu rotate)
                        try:
                            for first_frame in container.decode(vs):
                                rotation = _rotation_from_pyav_frame(first_frame)
                                break
                        except Exception:
                            pass
                if container.streams.audio:
                    exif_summary["audio_codec"] = str(container.streams.audio[0].codec_context.name or "")
                probed = True
        except Exception:
            pass

    # Fallback 2: ffmpeg -i stderr
    if not probed:
        ffmpeg_exe = find_ffmpeg_executable()
        if ffmpeg_exe:
            try:
                proc = subprocess.run(
                    [ffmpeg_exe, "-hide_banner", "-i", str(p)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=CREATE_NO_WINDOW,
                    timeout=10,
                )
                stderr = proc.stderr or ""
                m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
                if m_dur:
                    duration_sec = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
                m_res = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr)
                if m_res:
                    width, height = int(m_res.group(1)), int(m_res.group(2))
                m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
                if m_fps:
                    fps = round(float(m_fps.group(1)), 3)
                rotation = _parse_ffmpeg_rotation(stderr)
            except Exception:
                pass

    if abs(rotation) % 180 == 90 and width and height:
        width, height = height, width

    if not taken_at:
        fn_dt = parse_date_from_filename(filename)
        if fn_dt:
            taken_at = fn_dt
            taken_at_source = "filename"
        else:
            taken_at = mtime_to_iso(mtime)
            taken_at_source = "mtime"

    full_model = _format_camera_model(camera_make, camera_model)
    if full_model:
        exif_summary["camera"] = full_model
    if duration_sec:
        exif_summary["duration_sec"] = round(duration_sec, 2)
    if fps:
        exif_summary["fps"] = fps

    gps_lat, gps_lon = valid_gps(gps_lat, gps_lon)
    loc = geo.lookup(gps_lat, gps_lon) if (gps_lat is not None and gps_lon is not None) else {}

    return {
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 3) if duration_sec else 0.0,
        "fps": fps or None,
        "taken_at": taken_at,
        "taken_at_source": taken_at_source,
        "camera_make": camera_make or None,
        "camera_model": full_model or None,
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "gps_source": "exif" if gps_lat is not None else None,
        "tz_offset_min": tz_offset_min,
        "city": loc.get("city") or None,
        "admin1": loc.get("admin1") or None,
        "country_code": loc.get("country_code") or None,
        "country": loc.get("country") or None,
        "exif_json": exif_summary,
    }


def open_image_from_bytes(raw_bytes: bytes) -> Tuple[Image.Image, Image.Image]:
    """
    Otevře obrázek z bajtů v RAM a vrátí dvojici ``(original_for_exif, oriented_rgb)``.
    EXIF se čte z originálu před `exif_transpose`, samotné zpracování běží na správně otočeném RGB.
    """
    bio = io.BytesIO(raw_bytes)
    orig = Image.open(bio)
    orig.load()
    transposed = ImageOps.exif_transpose(orig)
    rgb = _to_rgb(transposed)
    return orig, rgb


def open_image_for_indexing(
    raw_bytes: bytes,
    max_side: int = 1024,
) -> Tuple[Image.Image, Image.Image, Tuple[int, int]]:
    """
    Rychlé otevření fotky pro indexaci:
    - Přečte skutečné původní rozměry (po zohlednění EXIF rotace) a zachová EXIF hlavičky na ``orig``.
    - U velkých JPEGů využije libjpeg DCT ``draft()`` dekódování přímo do nižšího rozlišení
      (4–7× rychlejší dekódování a zlomek spotřeby RAM oproti plnému 24–48 MP dekódování).
    - Vrátí ``(orig_for_exif, oriented_rgb_max_side, (orig_width, orig_height))``.
    """
    bio = io.BytesIO(raw_bytes)
    orig = Image.open(bio)
    full_w, full_h = orig.size
    try:
        exif = orig.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
    except Exception:
        orient = 1
    if orient in (5, 6, 7, 8):
        full_w, full_h = full_h, full_w

    target_side = max(256, int(max_side))
    if orig.format == "JPEG" and max(orig.size) > target_side:
        try:
            orig.draft("RGB", (target_side, target_side))
        except Exception:
            pass

    orig.load()
    transposed = ImageOps.exif_transpose(orig)
    rgb = _to_rgb(transposed)
    if max(rgb.size) > target_side:
        if rgb is orig:
            rgb = rgb.copy()
        rgb.thumbnail((target_side, target_side), Image.Resampling.BILINEAR)
    return orig, rgb, (int(full_w), int(full_h))


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (15, 23, 42))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def apply_video_rotation(img: Image.Image, rotation: int) -> Image.Image:
    """Otočí dekódovaný snímek videa podle úhlu z Display Matrix / rotate tagu (stupně proti směru hodin)."""
    norm = int(round(rotation)) % 360
    if norm == 270:  # -90° = otočit o 90° po směru hodin
        return img.transpose(Image.Transpose.ROTATE_270)
    if norm == 90:   # +90° = otočit o 90° proti směru hodin
        return img.transpose(Image.Transpose.ROTATE_90)
    if norm == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    return img


def save_webp_thumbnail(
    img: Image.Image,
    thumbs_dir: Path,
    key_seed: str,
    max_size: int = 360,
    quality: int = 75,
    overwrite: bool = False,
) -> str:
    """
    Uloží offline WebP náhled (max ``max_size`` px delší strana) do sharded podsložky na SSD
    a vrátí relativní POSIX cestu uvnitř ``thumbs_dir``.
    """
    digest = hashlib.blake2b(key_seed.encode("utf-8"), digest_size=12).hexdigest()
    sub = digest[:2]
    rel = f"{sub}/{digest}.webp"
    dest = thumbs_dir / sub / f"{digest}.webp"
    if not overwrite and dest.is_file() and dest.stat().st_size > 0:
        return rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    thumb = _to_rgb(img).copy()
    thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    thumb.save(dest, format="WEBP", quality=quality, method=2)
    return rel


def _probe_video_display_dims(abs_path: Path) -> Tuple[Optional[int], Optional[int], int]:
    """Rychle zjistí skutečné zobrazované rozlišení videa (šířka, výška, rotace) včetně Display Matrix."""
    width: Optional[int] = None
    height: Optional[int] = None
    rotation = 0

    ffprobe_exe = find_ffprobe_executable()
    if ffprobe_exe:
        try:
            proc = subprocess.run(
                [
                    ffprobe_exe, "-v", "quiet", "-print_format", "json",
                    "-select_streams", "v:0", "-show_streams", str(abs_path),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=CREATE_NO_WINDOW, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                streams = (json.loads(proc.stdout) or {}).get("streams") or []
                if streams:
                    st = streams[0]
                    width = int(st.get("width") or 0) or None
                    height = int(st.get("height") or 0) or None
                    st_tags = {str(k).lower(): str(v) for k, v in (st.get("tags") or {}).items()}
                    if "rotate" in st_tags:
                        try:
                            rotation = int(st_tags["rotate"])
                        except Exception:
                            pass
                    for side in st.get("side_data_list") or []:
                        if "rotation" in side:
                            try:
                                rotation = int(round(float(side["rotation"])))
                            except Exception:
                                pass
        except Exception:
            width = height = None

    if width is None or height is None:
        try:
            import av  # type: ignore

            with av.open(str(abs_path)) as container:
                if container.streams.video:
                    vs = container.streams.video[0]
                    width = int(vs.codec_context.width or 0) or None
                    height = int(vs.codec_context.height or 0) or None
                    st_meta = {str(k).lower(): str(v) for k, v in (vs.metadata or {}).items()}
                    if "rotate" in st_meta:
                        try:
                            rotation = int(st_meta["rotate"])
                        except Exception:
                            pass
                    if rotation == 0:
                        for first_frame in container.decode(vs):
                            rotation = _rotation_from_pyav_frame(first_frame)
                            break
        except Exception:
            width = height = None

    if width is None or height is None:
        ffmpeg_exe = find_ffmpeg_executable()
        if ffmpeg_exe:
            try:
                proc = subprocess.run(
                    [ffmpeg_exe, "-hide_banner", "-i", str(abs_path)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    creationflags=CREATE_NO_WINDOW, timeout=10,
                )
                stderr = proc.stderr or ""
                m_res = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr)
                if m_res:
                    width, height = int(m_res.group(1)), int(m_res.group(2))
                rotation = _parse_ffmpeg_rotation(stderr)
            except Exception:
                pass

    if abs(rotation) % 180 == 90 and width and height:
        width, height = height, width
    return width, height, rotation


def _extract_video_frame_for_thumb(
    abs_path: Path, timestamp_sec: float, rotation: int, ffmpeg_exe: Optional[str]
) -> Optional[Image.Image]:
    """Vytáhne jeden správně otočený snímek z videa pro regeneraci náhledu."""
    t = max(0.0, float(timestamp_sec))
    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-ss", f"{t:.3f}", "-i", str(abs_path),
                    "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "-",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=CREATE_NO_WINDOW, timeout=20,
            )
            if proc.returncode == 0 and proc.stdout:
                with Image.open(io.BytesIO(proc.stdout)) as im:
                    return im.convert("RGB")
        except Exception:
            pass
    try:
        import av  # type: ignore

        with av.open(str(abs_path)) as container:
            if not container.streams.video:
                return None
            vs = container.streams.video[0]
            if t > 0:
                try:
                    container.seek(int(t * av.time_base), any_frame=False, backward=True)
                except Exception:
                    pass
            for frame in container.decode(vs):
                img = frame.to_image().convert("RGB")
                rot = rotation or _rotation_from_pyav_frame(frame)
                return apply_video_rotation(img, rot)
    except Exception:
        pass
    return None


def _thumb_is_landscape(path: Path) -> bool:
    """Vrátí True, pokud existující WebP náhled má šířku větší než výšku."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
            return w > h
    except Exception:
        return False


def repair_portrait_video_thumbnails(db: Any, config: Any) -> Dict[str, int]:
    """
    Opraví dříve zaindexovaná videa na výšku, u kterých chyběla detekce Display Matrix rotace
    (v DB měly prohozené width/height a na SSD roztažený širokoúhlý WebP náhled).
    """
    from findex.config import resolve_media_abs_path

    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT id, source_id, rel_path, width, height, duration_sec, thumb_rel_path
        FROM media_files
        WHERE media_type = 'video' AND status = 'ok'
        """
    ).fetchall()

    checked = 0
    repaired = 0
    offline = 0
    ffmpeg_exe = find_ffmpeg_executable()
    max_size = int(getattr(config, "thumb_max_size", 360) or 360)
    quality = int(getattr(config, "thumb_quality", 75) or 75)
    thumbs_dir = Path(config.thumbs_dir)

    for r in rows:
        abs_path = resolve_media_abs_path(config, str(r["rel_path"]), r["source_id"])
        if not abs_path or not abs_path.is_file():
            offline += 1
            continue
        checked += 1
        db_w = int(r["width"] or 0)
        db_h = int(r["height"] or 0)
        cover_rel = r["thumb_rel_path"]
        cover_path = (thumbs_dir / cover_rel) if cover_rel else None
        # Rychlý filtr: pokud DB už má portrét a náhled je portrét, není třeba otevírat video
        if db_h > db_w and (cover_path is None or not _thumb_is_landscape(cover_path)):
            continue

        true_w, true_h, rot = _probe_video_display_dims(abs_path)
        if not true_w or not true_h or true_h <= true_w:
            continue

        need_db_fix = (db_w != true_w or db_h != true_h)
        need_cover_fix = bool(cover_path and _thumb_is_landscape(cover_path))
        frames = conn.execute(
            "SELECT timestamp_sec, thumb_rel_path FROM video_frames WHERE media_id = ? AND thumb_rel_path IS NOT NULL",
            (int(r["id"]),),
        ).fetchall()

        # Mapovat každé unikátní thumb_rel_path -> čas snímku
        thumb_ts: Dict[str, float] = {}
        for fr in frames:
            t_rel = str(fr["thumb_rel_path"])
            if t_rel not in thumb_ts:
                thumb_ts[t_rel] = float(fr["timestamp_sec"] or 0.0)

        targets: List[Tuple[str, float]] = []
        seen_rel = set()
        if cover_rel and need_cover_fix:
            dur = float(r["duration_sec"] or 0.0)
            ts = thumb_ts.get(str(cover_rel), min(1.0, dur / 2.0) if dur > 0 else 0.0)
            targets.append((str(cover_rel), ts))
            seen_rel.add(str(cover_rel))
        for t_rel, ts in thumb_ts.items():
            if t_rel in seen_rel:
                continue
            if _thumb_is_landscape(thumbs_dir / t_rel):
                targets.append((t_rel, ts))
                seen_rel.add(t_rel)

        if not need_db_fix and not targets:
            continue

        if need_db_fix:
            with db._write_lock:
                conn.execute(
                    "UPDATE media_files SET width = ?, height = ? WHERE id = ?",
                    (int(true_w), int(true_h), int(r["id"])),
                )
                conn.commit()

        for t_rel, ts in targets:
            im = _extract_video_frame_for_thumb(abs_path, ts, rot, ffmpeg_exe)
            if im is None:
                continue
            dest = thumbs_dir / t_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            thumb = _to_rgb(im).copy()
            thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            thumb.save(dest, format="WEBP", quality=quality, method=2)

        repaired += 1

    return {"checked": checked, "repaired": repaired, "offline": offline}



def ocr_installed() -> bool:
    """Je nainstalované RapidOCR (starší balíček do Pythonu 3.12, nebo ``rapidocr`` 3.x)?"""
    import sys
    from importlib.util import find_spec

    names = ("rapidocr_onnxruntime", "rapidocr")
    return any(sys.modules.get(n) is not None for n in names) or any(
        n not in sys.modules and find_spec(n) is not None for n in names
    )


# Rozpoznávač latinky PP-OCRv5 (Apache 2.0, 7,9 MB). Výchozí model RapidOCR je čínsko-anglický a písmena
# ě š č ř ž ů vůbec nezná: na českých nápisech četl správně 32 % slov, tenhle 93 % (měření v docs/AUDIT.md).
OCR_LATIN_REPO = "monkt/paddleocr-onnx"
OCR_LATIN_REVISION = "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"
OCR_LATIN_FILES = {
    "languages/latin/rec.onnx": "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409",
    "languages/latin/dict.txt": "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff",
}


def ensure_latin_ocr_model(cache_dir: Optional[Path]) -> Optional[Tuple[str, str]]:
    """
    Cesty ``(rec.onnx, dict.txt)`` k modelu latinky; při prvním použití ho stáhne a ověří otisk.
    ``None`` = nejde stáhnout (offline) → OCR poběží s výchozím modelem, jen bez české diakritiky.
    """
    if cache_dir is None:
        return None
    target = Path(cache_dir) / "ocr_latin"
    out: List[str] = []
    for remote, digest in OCR_LATIN_FILES.items():
        dest = target / Path(remote).name
        if not dest.is_file():
            try:
                from huggingface_hub import hf_hub_download

                src = hf_hub_download(
                    OCR_LATIN_REPO, remote, revision=OCR_LATIN_REVISION, cache_dir=str(Path(cache_dir) / "huggingface")
                )
                data = Path(src).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"nesedí otisk souboru {remote}")
                target.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Model OCR pro češtinu se nepodařilo stáhnout (%s) — texty budou bez háčků a čárek.", exc)
                return None
        out.append(str(dest))
    return out[0], out[1]


class _RapidOcr3:
    """``rapidocr`` 3.x (Python 3.13+) s rozhraním staršího ``rapidocr-onnxruntime``."""

    def __init__(self, use_cuda: bool = False, rec_model_path: Optional[str] = None, rec_keys_path: Optional[str] = None) -> None:
        from rapidocr import RapidOCR  # type: ignore

        params: Dict[str, Any] = {
            "Global.use_cls": False, "Global.log_level": "error",
            "EngineConfig.onnxruntime.use_cuda": bool(use_cuda),
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        if rec_model_path:
            params.update({"Rec.model_path": rec_model_path, "Rec.rec_keys_path": rec_keys_path})
        self._eng = RapidOCR(params=params)

    def __call__(self, arr: Any, use_cls: bool = False) -> Tuple[List[Any], None]:
        res = self._eng(arr, use_cls=use_cls)
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        boxes = getattr(res, "boxes", None)
        boxes = boxes if boxes is not None else [None] * len(txts)
        return [[b, t, c] for b, t, c in zip(boxes, txts, scores)], None


class OcrEngine:
    """
    RapidOCR (``rapidocr-onnxruntime``, na Pythonu 3.13+ ``rapidocr``) pro text z fotek a klíčových snímků videí.

    * Čte latinku včetně české diakritiky (model PP-OCRv5 latin, stáhne se při prvním použití).
    * Dvě kola: v prvním se na zmenšené fotce jen zjistí, jestli na ní nějaký text je; teprve pak se čte
      ve vyšším rozlišení (``max_side``). Fotky bez textu, tedy většina, proto nejsou pomalejší.

    * Je-li k dispozici ``onnxruntime-gpu`` s funkčním CUDA, běží OCR na grafické kartě přes
      pool souběžných instancí (výchozí ``gpu_pool_size=4``, omezená VRAM aréna na session a
      vypnutý klasifikátor 180° rotace ``use_cls=False``), takže se CPU vlákna neblokují na
      jednom globálním zámku.
    * Jinak izolovaná CPU instance na každém pracovním vlákně (``threading.local``)
      s omezeným počtem ORT vláken.
    """

    def __init__(
        self,
        min_confidence: float = 0.50,
        max_side: int = 1600,
        use_gpu: bool = True,
        gpu_pool_size: int = 4,
        models_cache: Optional[Path] = None,
        probe_side: int = 1024,
    ) -> None:
        self.models_cache = Path(models_cache) if models_cache else None
        self.probe_side = int(probe_side)
        self._latin: Optional[Tuple[str, str]] = None
        self._latin_checked = False
        self._error_logged = False
        self.min_confidence = min_confidence
        self.max_side = max_side
        self.use_gpu = use_gpu
        self.gpu_pool_size = max(1, int(gpu_pool_size))
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._gpu_pool: "queue.Queue[Any]" = queue.Queue()
        self._gpu_created = 0
        self._gpu_create_lock = threading.Lock()
        self._available: Optional[bool] = None
        self.active_device = "cpu"
        self._mode: Optional[str] = None  # "gpu" | "cpu"

    @property
    def available(self) -> bool:
        """Je v prostředí nainstalovaná některá verze RapidOCR?"""
        return self._ensure_initialized()

    @property
    def reads_czech(self) -> bool:
        return self._latin is not None

    def _rec_kwargs(self) -> Dict[str, str]:
        if not self._latin_checked:
            self._latin = ensure_latin_ocr_model(self.models_cache)
            self._latin_checked = True
        if self._latin is None:
            return {}
        return {"rec_model_path": self._latin[0], "rec_keys_path": self._latin[1]}

    def _build(self, **kwargs: Any) -> Any:
        """Vytvoří instanci RapidOCR; když latinka selže, zkusí výchozí model."""
        rec = self._rec_kwargs()
        for extra in ([rec, {}] if rec else [{}]):
            try:
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore
                except ImportError:
                    return _RapidOcr3(use_cuda=bool(kwargs.get("det_use_cuda")), **extra)
                return RapidOCR(**kwargs, **extra)
            except Exception:
                if not extra:
                    raise
                logger.warning("Model OCR pro češtinu nejde spustit, použiji výchozí", exc_info=True)
                self._latin = None
        return None

    @staticmethod
    def _patch_rapidocr_for_gpu() -> None:
        """RapidOCR volí cudnn_conv_algo_search=EXHAUSTIVE a neomezenou kNextPowerOfTwo arénu —
        u proměnlivých velikostí obrázků to znamená zdlouhavé ladění a zbytečnou rezervaci VRAM.
        HEURISTIC + kSameAsRequested + 512 MB limit na session jsou okamžité a úsporné."""
        try:
            from rapidocr_onnxruntime.utils import infer_engine  # type: ignore
        except Exception:
            return
        if getattr(infer_engine, "_findex_patched", False):
            return
        orig = getattr(infer_engine, "InferenceSession", None)
        if orig is None:
            return

        def _session(path_or_bytes: Any, sess_options: Any = None, providers: Any = None, **kw: Any) -> Any:
            if providers:
                fixed = []
                for p in providers:
                    if isinstance(p, tuple) and p and p[0] == "CUDAExecutionProvider":
                        opts = dict(p[1] or {})
                        opts["cudnn_conv_algo_search"] = "HEURISTIC"
                        opts["arena_extend_strategy"] = "kSameAsRequested"
                        opts.setdefault("gpu_mem_limit", 512 * 1024 * 1024)
                        fixed.append((p[0], opts))
                    else:
                        fixed.append(p)
                providers = fixed
            return orig(path_or_bytes, sess_options=sess_options, providers=providers, **kw)

        infer_engine.InferenceSession = _session
        infer_engine._findex_patched = True

    def _create_gpu_engine(self) -> Any:
        from .gpu_runtime import ort_cuda_available

        if not self.use_gpu or not ort_cuda_available():
            return None
        try:
            self._patch_rapidocr_for_gpu()
            eng = self._build(
                det_use_cuda=True,
                cls_use_cuda=False,
                rec_use_cuda=True,
                use_cls=False,
                intra_op_num_threads=2,
                inter_op_num_threads=1,
            )
        except Exception:
            logger.warning("RapidOCR na GPU se nepodařilo spustit, OCR poběží na procesoru", exc_info=True)
            return None
        # ověření, že session opravdu běží na CUDA
        try:
            from .gpu_runtime import session_uses_cuda

            sess = getattr(getattr(eng, "text_det", None), "infer", None)
            sess = getattr(sess, "session", None)
            if sess is not None and not session_uses_cuda(sess):
                logger.warning("RapidOCR: CUDA požadována, ale session běží na CPU")
                return None
        except Exception:
            pass
        return eng

    def _ensure_initialized(self) -> bool:
        if self._available is False:
            return False
        if self._mode is not None:
            return True
        with self._init_lock:
            if self._available is False:
                return False
            if self._mode is not None:
                return True
            if not ocr_installed():
                self._available = False
                logger.warning("OCR je vypnuté: chybí balíček RapidOCR (spusťte znovu setup.bat)")
                return False
            first_gpu = self._create_gpu_engine()
            if first_gpu is not None:
                self._gpu_pool.put(first_gpu)
                self._gpu_created = 1
                self._mode = "gpu"
                self.active_device = "cuda"
            else:
                self._mode = "cpu"
                self.active_device = "cpu"
            self._available = True
            logger.info(
                "OCR běží na: %s",
                f"GPU (CUDA, pool={self.gpu_pool_size})" if self._mode == "gpu" else "procesoru",
            )
            return True

    def warmup(self) -> None:
        """Předehřeje režim OCR (GPU/CPU) a první instanci bez čekání na první dávku."""
        self._ensure_initialized()

    def _acquire_gpu_engine(self) -> Any:
        try:
            return self._gpu_pool.get_nowait()
        except queue.Empty:
            pass

        should_create = False
        with self._gpu_create_lock:
            if self._gpu_created < self.gpu_pool_size:
                self._gpu_created += 1
                should_create = True

        if should_create:
            eng = self._create_gpu_engine()
            if eng is not None:
                return eng
            with self._gpu_create_lock:
                self._gpu_created = max(0, self._gpu_created - 1)

        return self._gpu_pool.get()

    def _get_cpu_engine(self) -> Any:
        eng = getattr(self._local, "engine", None)
        if eng is not None:
            return eng
        try:
            with self._init_lock:
                eng = self._build(use_cls=False, intra_op_num_threads=2, inter_op_num_threads=1)
            self._local.engine = eng
            return eng
        except Exception:
            logger.warning("OCR se nepodařilo spustit", exc_info=True)
            self._available = False
            return None

    @staticmethod
    def _invoke_engine(eng: Any, arr: Any) -> Any:
        try:
            return eng(arr, use_cls=False)
        except TypeError:
            return eng(arr)

    def unload(self) -> None:
        """Uvolní GPU pool RapidOCR (a VRAM) po dokončení indexace."""
        with self._init_lock:
            while True:
                try:
                    self._gpu_pool.get_nowait()
                except queue.Empty:
                    break
            with self._gpu_create_lock:
                self._gpu_created = 0
            if self._mode == "gpu":
                self._mode = None

    def _run(self, rgb: Image.Image, side: int) -> List[Any]:
        if max(rgb.size) > side:
            rgb = rgb.copy()
            rgb.thumbnail((side, side), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb)
        if self._mode == "gpu":
            eng = self._acquire_gpu_engine()
            try:
                result, _ = self._invoke_engine(eng, arr)
            finally:
                self._gpu_pool.put(eng)
        else:
            eng = self._get_cpu_engine()
            if eng is None:
                return []
            result, _ = self._invoke_engine(eng, arr)
        return [it for it in (result or []) if it and len(it) >= 3]

    def extract_text(self, img: Image.Image) -> str:
        if not self._ensure_initialized():
            return ""
        try:
            rgb = _to_rgb(img)
            result = self._run(rgb, min(self.probe_side, self.max_side))
            if result and max(rgb.size) > self.probe_side * 1.15 and self.max_side > self.probe_side:
                # Na fotce text je → přečíst ho znovu ostřeji (drobné písmo: 84 % → 95 % správných slov)
                result = self._run(rgb, self.max_side) or result
            lines: List[str] = []
            for item in result:
                text = str(item[1] or "").strip()
                try:
                    conf = float(item[2])
                except Exception:
                    conf = 1.0
                if text and conf >= self.min_confidence:
                    lines.append(text.replace("ū", "ů").replace("Ū", "Ů"))  # čeština ū nemá, model si je plete
            return "\n".join(lines).strip()
        except Exception:
            # Jedna vadná fotka nesmí zastavit indexaci, ale chyba se nesmí ztratit beze stopy
            if not self._error_logged:
                self._error_logged = True
                logger.warning("OCR selhalo (další stejné chyby už nevypisuji)", exc_info=True)
            return ""
