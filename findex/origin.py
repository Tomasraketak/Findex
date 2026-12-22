"""
Původ souboru: vyfotil ho uživatel foťákem / telefonem, nebo je to snímek obrazovky či přijatý obrázek?

Rozhoduje se jen z toho, co už je v indexu (název, složka, foťák z EXIF) — nic se nepřeindexovává
a přesunutý nebo přejmenovaný soubor se vyhodnotí znovu sám.

Pořadí pravidel:
1. jednoznačný název (``Screenshot_…``, ``IMG-…-WA0001``, ``FB_IMG_…``) platí vždy,
2. foťák v EXIF → vlastní záběr, i když leží třeba ve složce „Download“,
3. bez foťáku rozhodne složka (WhatsApp, Instagram, Screenshots…),
4. bez foťáku a bez takové složky: fotka je „ostatní“ (aplikace EXIF při odeslání mažou); video se
   pozná podle názvu, jaký dávají foťáky (Android do videí model často nezapisuje).
"""

from __future__ import annotations

import re
from functools import lru_cache

CAMERA = "camera"
ORIGINS = {
    CAMERA: "Vyfocené foťákem",
    "screenshot": "Snímky obrazovky",
    "chat": "WhatsApp, Messenger",
    "social": "Instagram, sítě",
    "other": "Stažené a ostatní",
}
FOREIGN_ORIGINS = tuple(k for k in ORIGINS if k != CAMERA)

_SCREEN = r"screen[-_ ]?shots?|screen[-_ ]?record(?:ing|er)?s?|sn[ií]m(?:ek|ky)[-_ ]obrazovky|z[aá]znam[-_ ]obrazovky"
_SCREEN_NAME_RE = re.compile(_SCREEN, re.I)

_NAME_RULES = (
    ("screenshot", _SCREEN_NAME_RE),
    ("chat", re.compile(
        r"(?:^(?:IMG|VID|PTT|AUD|STK)-\d{8}-WA\d+)|whatsapp|^received_\d+|^signal-\d{4}|^viber[_ ]|"
        r"^photo_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}|^video_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}|messenger_creation",
        re.I)),
    ("social", re.compile(r"^FB_IMG_\d+|^Snapchat-\d+|^instagram|^InShot_|^tiktok|^Reddit_|^Twitter_", re.I)),
)

# Celé názvy složek (ne jejich části): archivní složka „na instagram“ s vlastními fotkami sem nepatří
_FOLDER_RULES = (
    ("screenshot", re.compile(rf"(?:{_SCREEN})", re.I)),
    ("chat", re.compile(r"whatsapp(?:[ _].*)?|messenger|telegram(?:[ _].*)?|signal|viber(?:[ _].*)?|discord", re.I)),
    ("social", re.compile(r"instagram|facebook|snapchat|tiktok|twitter|reddit|pinterest", re.I)),
    ("other", re.compile(r"downloads?|stažené(?: soubory)?|bluetooth", re.I)),
)

_CAMERA_VIDEO_NAME_RE = re.compile(
    r"^(?:VID|MVI|MOV|PXL|DSC[NF]?|_DSC|GOPR|G[HXLP]\d{2}|DJI|CIMG|SAM|C\d{4}|P\d{7}|M\d{4}|IMG_\d|\d{8}[_-]\d{6}|\d{4}-\d{2}-\d{2} )",
    re.I,
)
_RAW_EXT = (".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".raf", ".pef", ".srw")
_IPHONE_SCREEN_RE = re.compile(r"^IMG_\d+\.png$", re.I)


@lru_cache(maxsize=200_000)
def classify_origin(filename: str, folder: str, camera_model: str, media_type: str) -> str:
    name = filename or ""
    for origin, pattern in _NAME_RULES:
        if pattern.search(name):
            return origin
    if camera_model:
        return CAMERA
    parts = [p for p in (folder or "").replace("\\", "/").split("/") if p]
    for origin, pattern in _FOLDER_RULES:
        if any(pattern.fullmatch(p) for p in parts):
            return origin
    if _IPHONE_SCREEN_RE.match(name):
        return "screenshot"
    if name.lower().endswith(_RAW_EXT):
        return CAMERA
    if media_type == "video" and _CAMERA_VIDEO_NAME_RE.match(name):
        return CAMERA
    return "other"


def _sql_origin(filename, folder, camera_model, media_type) -> str:
    return classify_origin(str(filename or ""), str(folder or ""), str(camera_model or ""), str(media_type or ""))


def register_sql(conn) -> None:
    """``media_origin(filename, folder, camera_model, media_type)`` pro dotazy nad ``media_files``."""
    conn.create_function("media_origin", 4, _sql_origin, deterministic=True)
