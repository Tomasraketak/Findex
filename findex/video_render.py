"""
Pokročilý střih a finální render videa pro Findex (CPU + GPU NVENC přes FFmpeg).

Podporuje:
- Plátna a poměry stran: 9:16 (Reels 1080×1920), 16:9 (1920×1080), 1:1 (1080×1080), 4:5 (1080×1350), auto.
- Finální kvalitu (NVENC CQ 18 / libx264 CRF 18, 25/30/60 fps) i rychlý náhled.
- Split-screen 2× nebo 3× vedle sebe (např. 2 nebo 3 vertikální videa vedle sebe v landscape 16:9 videu).
- Přechody mezi záběry (xfade + acrossfade), rozsvícení z černé na začátku.
- Základní efekty na klipu: rychlost (slow-mo / zrychlení), Ken Burns u fotek, ořez + zoom + auto-centrování
  na obličeje, rozmazané pozadí (blur_bg), barevné presety a doladění jasu/kontrastu/saturace, hlasitost.
- Samostatné stopy dabingu (voiceover) s automatickým ztišováním hudby pod hlasem (auto-ducking).
- Textové vrstvy (nadpisy, popisky, lower-thirds) a dynamické Reels titulky (ASS s fallbackem na Pillow PNG).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import tempfile
import textwrap
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

from findex.config import FindexConfig
from findex.edit_export import resolve_item_path, safe_filename, sequence_size
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable

logger = logging.getLogger("findex.video_render")

VALID_ASPECT_RATIOS = ("auto", "9:16", "16:9", "1:1", "4:5")
VALID_FPS = (25, 30, 60)
VALID_FIT_MODES = ("auto", "cover", "blur_bg", "contain")
VALID_KEN_BURNS = ("none", "zoom_in", "zoom_out", "pan_left", "pan_right")
VALID_COLOR_PRESETS = ("none", "vivid", "cinematic", "bw", "warm", "cool")
VALID_SUBTITLE_STYLES = ("reels_bold", "karaoke", "classic", "minimal")
VALID_SUBTITLE_SOURCES = ("auto", "voiceover", "clips", "both", "none")
VALID_OVERLAY_POSITIONS = ("top", "center", "bottom", "lower_third")
VALID_OVERLAY_STYLES = ("title", "lower_third", "caption", "pill", "minimal")
VALID_TRANSITIONS = (
    "none",
    "fade",
    "fadeblack",
    "fadewhite",
    "dissolve",
    "wipeleft",
    "wiperight",
    "wipeup",
    "wipedown",
    "slideleft",
    "slideright",
    "smoothleft",
    "smoothright",
    "circleopen",
    "zoomin",
    "circleclose",
    "slideup",
    "slidedown",
    "smoothup",
    "smoothdown",
    "radial",
    "hblur",
    "pixelize",
    "fadegrays",
)
VALID_ROTATIONS = (0, 90, 180, 270)
MAX_REVERSE_SEC = 15.0  # ffmpeg drží celý obrácený záběr v paměti

ASPECT_DIMENSIONS_1080: Dict[str, Tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

DEFAULT_PROJECT_SETTINGS: Dict[str, Any] = {
    "aspect_ratio": "auto",
    "fps": 30,
    "fit_mode": "cover",
    "split_gap": 8,
    "split_bg": "#0b0d14",
    "music_ducking_db": -12.0,
    "subtitle_style": "reels_bold",
    "subtitle_source": "auto",
    "subtitle_position": "bottom",
    "subtitle_color": "#FFFFFF",
    "subtitle_highlight": "#FFE135",
    "subtitle_size": 56,
    "fade_out_sec": 0.0,
    "normalize_audio": False,
    "music_loop": True,
}

DEFAULT_CLIP_EFFECTS: Dict[str, Any] = {
    "transition": "none",
    "transition_sec": 0.45,
    "speed": 1.0,
    "fit_mode": "auto",
    "crop_x": None,
    "crop_y": 0.5,
    "auto_face_crop": True,
    "zoom": 1.0,
    "ken_burns": "none",
    "color_preset": "none",
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "volume": 1.0,
    "muted": False,
    "rotate": 0,
    "flip_h": False,
    "reverse": False,
    "stabilize": False,
    "denoise": False,
    "sharpen": 0.0,
    "vignette": False,
    "audio_fade_in": 0.0,
    "audio_fade_out": 0.0,
    "panels": [],
}

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else hi if val > hi else val


def _clean_hex(val: Any, default: str) -> str:
    s = str(val or "").strip()
    if _HEX_RE.match(s):
        return "#" + s.lstrip("#").upper()
    return default


def _to_float(val: Any, default: float) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int) -> int:
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def normalize_project_settings(raw: Any) -> Dict[str, Any]:
    """Sloučí uložené nastavení projektu s výchozími hodnotami a ohlídá platné rozsahy."""
    src: Dict[str, Any] = {}
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                src = parsed
        except Exception:
            src = {}
    elif isinstance(raw, dict):
        src = raw

    out = dict(DEFAULT_PROJECT_SETTINGS)
    ar = str(src.get("aspect_ratio") or out["aspect_ratio"]).strip()
    out["aspect_ratio"] = ar if ar in VALID_ASPECT_RATIOS else "auto"

    fps = _to_int(src.get("fps"), out["fps"])
    out["fps"] = min(VALID_FPS, key=lambda x: abs(x - fps))

    fm = str(src.get("fit_mode") or out["fit_mode"]).strip()
    out["fit_mode"] = fm if fm in ("cover", "blur_bg", "contain") else "cover"

    out["split_gap"] = int(_clamp(_to_int(src.get("split_gap"), out["split_gap"]), 0, 64))
    out["split_bg"] = _clean_hex(src.get("split_bg"), out["split_bg"])
    out["music_ducking_db"] = round(_clamp(_to_float(src.get("music_ducking_db"), out["music_ducking_db"]), -30.0, 0.0), 1)

    ss = str(src.get("subtitle_style") or out["subtitle_style"]).strip()
    out["subtitle_style"] = ss if ss in VALID_SUBTITLE_STYLES else "reels_bold"

    src_mode = str(src.get("subtitle_source") or out["subtitle_source"]).strip()
    out["subtitle_source"] = src_mode if src_mode in VALID_SUBTITLE_SOURCES else "auto"

    spos = str(src.get("subtitle_position") or out["subtitle_position"]).strip()
    out["subtitle_position"] = spos if spos in ("bottom", "center", "top") else "bottom"

    out["subtitle_color"] = _clean_hex(src.get("subtitle_color"), out["subtitle_color"])
    out["subtitle_highlight"] = _clean_hex(src.get("subtitle_highlight"), out["subtitle_highlight"])
    out["subtitle_size"] = int(_clamp(_to_int(src.get("subtitle_size"), out["subtitle_size"]), 24, 120))
    out["fade_out_sec"] = round(_clamp(_to_float(src.get("fade_out_sec"), 0.0), 0.0, 5.0), 2)
    out["normalize_audio"] = bool(src.get("normalize_audio", False))
    out["music_loop"] = bool(src.get("music_loop", True))
    return out


def normalize_panel(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or raw.get("media_id") is None:
        return None
    try:
        mid = int(raw["media_id"])
    except (TypeError, ValueError):
        return None
    in_sec = max(0.0, _to_float(raw.get("in_sec"), 0.0))
    raw_out = raw.get("out_sec")
    out_sec = max(0.0, _to_float(raw_out, 0.0)) if raw_out not in (None, "") else None
    cx = raw.get("crop_x")
    cy = raw.get("crop_y")
    preset = str(raw.get("color_preset") or "none").strip()
    kb = str(raw.get("ken_burns") or "none").strip()
    return {
        "media_id": mid,
        "in_sec": round(in_sec, 3),
        "out_sec": round(out_sec, 3) if out_sec is not None else None,
        "speed": round(_clamp(_to_float(raw.get("speed"), 1.0), 0.25, 4.0), 3),
        "crop_x": round(_clamp(_to_float(cx, 0.5), 0.0, 1.0), 3) if cx not in (None, "") else None,
        "crop_y": round(_clamp(_to_float(cy, 0.5), 0.0, 1.0), 3),
        "zoom": round(_clamp(_to_float(raw.get("zoom"), 1.0), 1.0, 2.5), 3),
        "ken_burns": kb if kb in VALID_KEN_BURNS else "none",
        "color_preset": preset if preset in VALID_COLOR_PRESETS else "none",
        "volume": round(_clamp(_to_float(raw.get("volume"), 0.0), 0.0, 2.0), 2),
        "muted": bool(raw.get("muted", True)),
    }


def normalize_clip_effects(raw: Any) -> Dict[str, Any]:
    """Normalizuje efekty a případný split-screen (panels) jednoho záběru."""
    src: Dict[str, Any] = {}
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                src = parsed
        except Exception:
            src = {}
    elif isinstance(raw, dict):
        src = raw

    out = dict(DEFAULT_CLIP_EFFECTS)
    tr = str(src.get("transition") or "none").strip().lower()
    out["transition"] = tr if tr in VALID_TRANSITIONS else "none"
    out["transition_sec"] = round(_clamp(_to_float(src.get("transition_sec"), 0.45), 0.1, 2.0), 3)
    out["speed"] = round(_clamp(_to_float(src.get("speed"), 1.0), 0.25, 4.0), 3)

    fm = str(src.get("fit_mode") or "auto").strip()
    out["fit_mode"] = fm if fm in VALID_FIT_MODES else "auto"

    cx = src.get("crop_x")
    out["crop_x"] = round(_clamp(_to_float(cx, 0.5), 0.0, 1.0), 3) if cx not in (None, "") else None
    out["crop_y"] = round(_clamp(_to_float(src.get("crop_y"), 0.5), 0.0, 1.0), 3)
    out["auto_face_crop"] = bool(src.get("auto_face_crop", True))
    out["zoom"] = round(_clamp(_to_float(src.get("zoom"), 1.0), 1.0, 2.5), 3)

    kb = str(src.get("ken_burns") or "none").strip()
    out["ken_burns"] = kb if kb in VALID_KEN_BURNS else "none"

    cp = str(src.get("color_preset") or "none").strip()
    out["color_preset"] = cp if cp in VALID_COLOR_PRESETS else "none"

    out["brightness"] = round(_clamp(_to_float(src.get("brightness"), 0.0), -0.5, 0.5), 3)
    out["contrast"] = round(_clamp(_to_float(src.get("contrast"), 1.0), 0.5, 2.0), 3)
    out["saturation"] = round(_clamp(_to_float(src.get("saturation"), 1.0), 0.0, 2.5), 3)
    out["volume"] = round(_clamp(_to_float(src.get("volume"), 1.0), 0.0, 2.0), 2)
    out["muted"] = bool(src.get("muted", False))
    rot = _to_int(src.get("rotate"), 0) % 360
    out["rotate"] = rot if rot in VALID_ROTATIONS else 0
    for key in ("flip_h", "reverse", "stabilize", "denoise", "vignette"):
        out[key] = bool(src.get(key, False))
    out["sharpen"] = round(_clamp(_to_float(src.get("sharpen"), 0.0), 0.0, 1.0), 2)
    out["audio_fade_in"] = round(_clamp(_to_float(src.get("audio_fade_in"), 0.0), 0.0, 5.0), 2)
    out["audio_fade_out"] = round(_clamp(_to_float(src.get("audio_fade_out"), 0.0), 0.0, 5.0), 2)

    panels: List[Dict[str, Any]] = []
    if isinstance(src.get("panels"), list):
        for p in src["panels"][:2]:  # max 2 doprovodné panely → celkem až 3 vedle sebe
            norm = normalize_panel(p)
            if norm is not None:
                panels.append(norm)
    out["panels"] = panels
    return out


def normalize_overlay(raw: Dict[str, Any]) -> Dict[str, Any]:
    oid = str(raw.get("id") or f"txt_{uuid.uuid4().hex[:8]}").strip()
    text = str(raw.get("text") or "").strip()[:300]
    start = max(0.0, _to_float(raw.get("start_sec"), 0.0))
    end = _to_float(raw.get("end_sec"), start + 3.0)
    if end <= start + 0.1:
        end = start + 2.5
    pos = str(raw.get("position") or "center").strip()
    style = str(raw.get("style") or "title").strip()
    return {
        "id": oid,
        "text": text,
        "start_sec": round(start, 3),
        "end_sec": round(end, 3),
        "position": pos if pos in VALID_OVERLAY_POSITIONS else "center",
        "style": style if style in VALID_OVERLAY_STYLES else "title",
        "font_size": int(_clamp(_to_int(raw.get("font_size"), 64), 20, 160)),
        "color": _clean_hex(raw.get("color"), "#FFFFFF"),
        "bg_color": _clean_hex(raw.get("bg_color"), "#000000"),
        "bg_opacity": round(_clamp(_to_float(raw.get("bg_opacity"), 0.55), 0.0, 1.0), 2),
        "outline": int(_clamp(_to_int(raw.get("outline"), 3), 0, 10)),
    }


def normalize_voiceover(raw: Dict[str, Any]) -> Dict[str, Any]:
    vid = str(raw.get("id") or f"vo_{uuid.uuid4().hex[:8]}").strip()
    path = str(raw.get("path") or "").strip()
    name = str(raw.get("name") or re.sub(r"^\d{3}_vo_", "", path.replace("\\", "/").rsplit("/", 1)[-1]) or "dabing")
    dur = _to_float(raw.get("duration_sec"), 0.0)
    in_sec = max(0.0, _to_float(raw.get("in_sec"), 0.0))
    raw_out = raw.get("out_sec")
    out_sec = _to_float(raw_out, dur if dur > in_sec else in_sec) if raw_out not in (None, "") else (dur if dur > 0 else None)
    if out_sec is not None and out_sec <= in_sec:
        out_sec = dur if dur > in_sec else None
    start_sec = max(0.0, _to_float(raw.get("start_sec"), 0.0))
    transcript = raw.get("transcript") if isinstance(raw.get("transcript"), list) else []
    clean_tr: List[Dict[str, Any]] = []
    for seg in transcript:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        s = max(0.0, _to_float(seg.get("start"), 0.0))
        e = max(s + 0.1, _to_float(seg.get("end"), s + 1.0))
        clean_tr.append({"start": round(s, 3), "end": round(e, 3), "text": txt})
    return {
        "id": vid,
        "path": path,
        "name": name,
        "start_sec": round(start_sec, 3),
        "in_sec": round(in_sec, 3),
        "out_sec": round(out_sec, 3) if out_sec is not None else None,
        "duration_sec": round(dur, 3) if dur > 0 else None,
        "volume": round(_clamp(_to_float(raw.get("volume"), 1.15), 0.0, 2.5), 2),
        "transcript": clean_tr,
    }


def effective_clip_length(in_sec: float, out_sec: float, effects: Optional[Dict[str, Any]] = None) -> float:
    """Délka záběru na časové ose po započtení rychlosti přehrávání."""
    raw_len = max(0.0, float(out_sec) - float(in_sec))
    speed = float((effects or {}).get("speed") or 1.0)
    speed = _clamp(speed, 0.25, 4.0)
    return round(raw_len / speed, 3)


def clip_timeline_positions(items: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, float]], float]:
    """
    Spočítá skutečné pozice (start_sec, end_sec, xfade_overlap) každého klipu na časové ose
    včetně případných přechodů (xfade zkracuje celkovou délku o dobu překryvu).
    """
    positions: List[Dict[str, float]] = []
    cursor = 0.0
    for idx, it in enumerate(items):
        length = max(0.0, float(it.get("length_sec") or 0.0))
        eff = it.get("effects") or {}
        tr = str(eff.get("transition") or "none")
        overlap = 0.0
        if idx > 0 and tr != "none":
            prev_len = max(0.0, float(items[idx - 1].get("length_sec") or 0.0))
            wanted = float(eff.get("transition_sec") or 0.45)
            max_ov = max(0.0, min(prev_len, length) * 0.45)
            overlap = round(min(wanted, max_ov), 3) if max_ov >= 0.08 else 0.0
        start = max(0.0, cursor - overlap)
        end = start + length
        positions.append({
            "start_sec": round(start, 3),
            "end_sec": round(end, 3),
            "length_sec": round(length, 3),
            "overlap_sec": overlap,
        })
        cursor = end
    return positions, round(cursor, 3)


def frame_plan(items: Sequence[Dict[str, Any]], fps: int) -> List[Tuple[int, int]]:
    """
    ``[(délka, překryv s předchozím)]`` v celých snímcích. Zaokrouhlují se hranice na ose, ne délky, takže se
    chyba u dlouhého střihu nesčítá a střihy zůstanou na beatu i pod titulky.
    """
    positions, _ = clip_timeline_positions(items)
    out: List[Tuple[int, int]] = []
    prev_end = 0
    for i, p in enumerate(positions):
        start, end = int(round(p["start_sec"] * fps)), int(round(p["end_sec"] * fps))
        overlap = max(0, prev_end - start) if i and p["overlap_sec"] > 0 else 0
        end = max(end, prev_end - overlap + max(2, overlap + 1))
        out.append((end - (prev_end - overlap), overlap))
        prev_end = end
    return out


def effective_project_duration(items: Sequence[Dict[str, Any]]) -> float:
    _, total = clip_timeline_positions(items)
    return total


# ==============================================================================
# Rozlišení plátna & chytré centrování na obličeje
# ==============================================================================


def resolve_canvas_size(
    items: List[Dict[str, Any]],
    settings: Dict[str, Any],
    quality: str = "final",
    height: Optional[int] = None,
) -> Tuple[int, int]:
    """Spočítá výstupní rozlišení (sudé rozměry) podle poměru stran a kvality."""
    ar = str(settings.get("aspect_ratio") or "auto")
    if ar in ASPECT_DIMENSIONS_1080:
        base_w, base_h = ASPECT_DIMENSIONS_1080[ar]
    else:
        w, h = sequence_size(items)
        if h > w:
            base_w, base_h = 1080, 1920
        elif w == h:
            base_w, base_h = 1080, 1080
        else:
            base_w, base_h = 1920, 1080

    if quality == "final" and height is None:
        return base_w // 2 * 2, base_h // 2 * 2

    target_h = int(_clamp(height or (360 if quality == "preview" else 1080), 144, 2160))
    if base_h > base_w:
        # Vertikální video: parametr height vyjadřuje šířku/krátkou stranu jako v storyboard.preview_size
        if quality == "preview" and target_h <= 1080:
            out_w = target_h
            out_h = int(round(out_w * base_h / base_w))
            if out_h > 1920:
                out_h = 1920
                out_w = int(round(out_h * base_w / base_h))
        else:
            out_h = target_h
            out_w = int(round(out_h * base_w / base_h))
    else:
        out_h = target_h
        out_w = int(round(out_h * base_w / base_h))
    return max(64, out_w // 2 * 2), max(64, out_h // 2 * 2)


def detect_face_crop_x(db: Any, media_id: int, in_sec: float = 0.0, out_sec: Optional[float] = None) -> Optional[float]:
    """Vodorovný střed obličejů v daném úseku (0..1 šířky záběru)."""
    focus = detect_face_focus(db, media_id, in_sec, out_sec)
    return round(_clamp(focus[0], 0.12, 0.88), 3) if focus else None


def focus_to_crop(focus: float, size: float, window: float, anchor: float = 0.5) -> float:
    """
    Poloha bodu v záběru → podíl posunu ořezu (0 = okraj vlevo/nahoře, 1 = vpravo/dole), aby bod skončil
    na ``anchor`` výřezu. Není to totéž číslo: obličej v 70 % šířky vyžaduje jiný posun podle toho, kolik se ořezává.
    """
    if size - window < 1:
        return 0.5
    return _clamp((focus * size - anchor * window) / (size - window), 0.0, 1.0)


def face_crop_position(
    focus: Tuple[float, float], src_size: Tuple[int, int], w: int, h: int, zoom: float = 1.0,
    rotate: int = 0, flip_h: bool = False,
) -> Tuple[float, float]:
    """``(crop_x, crop_y)`` pro vyplnění ``w×h`` tak, aby obličej byl vodorovně uprostřed a svisle v horní polovině."""
    fx, fy = focus
    sw, sh = src_size
    if rotate == 90:
        fx, fy, sw, sh = 1 - fy, fx, sh, sw
    elif rotate == 180:
        fx, fy = 1 - fx, 1 - fy
    elif rotate == 270:
        fx, fy, sw, sh = fy, 1 - fx, sh, sw
    if flip_h:
        fx = 1 - fx
    if sw <= 0 or sh <= 0:
        return round(fx, 3), round(fy, 3)
    k = max(w * zoom / sw, h * zoom / sh)
    return (
        round(focus_to_crop(fx, sw * k, w), 3),
        round(focus_to_crop(fy, sh * k, h, anchor=0.42), 3),
    )


def detect_face_focus(
    db: Any, media_id: int, in_sec: float = 0.0, out_sec: Optional[float] = None
) -> Optional[Tuple[float, float]]:
    """Střed obličejů ``(x, y)`` v úseku jako podíl rozměrů; větší obličeje váží víc než lidé v pozadí."""
    if db is None:
        return None
    try:
        conn = db._get_conn()
        m = conn.execute("SELECT width, height, media_type FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        if not m:
            return None
        w, h = float(m["width"] or 0.0), float(m["height"] or 0.0)
        rows = conn.execute(
            "SELECT timestamp_sec, bbox_json, det_score FROM faces WHERE media_id = ? AND not_face = 0 "
            "ORDER BY det_score DESC LIMIT 400",
            (int(media_id),),
        ).fetchall()
    except Exception:
        return None
    pts: List[Tuple[float, float, float]] = []
    for r in rows:
        ts = r["timestamp_sec"]
        if m["media_type"] == "video" and ts is not None and out_sec is not None:
            if not (in_sec - 0.8 <= float(ts) <= out_sec + 0.8):
                continue
        try:
            box = json.loads(r["bbox_json"] or "[]")
            if len(box) >= 4:
                x1, y1, x2, y2 = (float(v) for v in box[:4])
                if max(x2, y2) > 1.5 and w > 0 and h > 0:
                    x1, x2, y1, y2 = x1 / w, x2 / w, y1 / h, y2 / h
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
                    pts.append((cx, cy, max(1e-6, (x2 - x1) * (y2 - y1))))
        except Exception:
            continue
    if not pts:
        return None
    total = sum(p[2] for p in pts)
    return sum(p[0] * p[2] for p in pts) / total, sum(p[1] * p[2] for p in pts) / total


# ==============================================================================
# FFmpeg schopnosti & enkodér (NVENC GPU vs CPU)
# ==============================================================================

_CAPS: Dict[str, Any] = {}


def _ffmpeg_has(ffmpeg: str, what: str, name: str) -> bool:
    key = f"{ffmpeg}:{what}:{name}"
    if key not in _CAPS:
        try:
            res = subprocess.run(
                [ffmpeg, "-hide_banner", f"-{what}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=CREATE_NO_WINDOW,
            )
            _CAPS[key] = f" {name} " in (res.stdout or "")
        except Exception:
            _CAPS[key] = False
    return bool(_CAPS[key])


def nvenc_works(ffmpeg: str) -> bool:
    key = f"{ffmpeg}:nvenc_ok"
    if key not in _CAPS:
        ok = False
        if _ffmpeg_has(ffmpeg, "encoders", "h264_nvenc"):
            try:
                res = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                        "-f", "lavfi", "-i", "color=c=black:s=256x144:d=0.2",
                        "-c:v", "h264_nvenc", "-f", "null", "-",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=30,
                    creationflags=CREATE_NO_WINDOW,
                )
                ok = res.returncode == 0
            except Exception:
                ok = False
        _CAPS[key] = ok
    return bool(_CAPS[key])


def video_codec_args(ffmpeg: str, quality: str = "preview") -> List[str]:
    is_final = quality == "final"
    if nvenc_works(ffmpeg):
        if is_final:
            return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-pix_fmt", "yuv420p"]
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "27", "-pix_fmt", "yuv420p"]
    if is_final:
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-threads", "2", "-pix_fmt", "yuv420p"]


def _probe(ffmpeg: str, src: str) -> Dict[str, Any]:
    """Zvuk a barevný prostor zdroje: ``{"audio": bool, "transfer": "hlg" | "pq" | None, "tagged": bool}``."""
    try:
        key = f"probe:{src}:{os.stat(src).st_mtime_ns}"
    except OSError:
        key = f"probe:{src}"
    if key in _CAPS:
        return _CAPS[key]
    out: Dict[str, Any] = {"audio": False, "transfer": None, "tagged": False}
    try:
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-i", src],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception:
        return out
    err = res.stderr or ""
    out["audio"] = " Audio:" in err
    video = next((ln for ln in err.splitlines() if " Video:" in ln), "")
    if "arib-std-b67" in video:
        out["transfer"] = "hlg"
    elif "smpte2084" in video:
        out["transfer"] = "pq"
    out["tagged"] = bool(re.search(r"\b(bt709|bt470bg|smpte170m|bt2020)", video))
    if len(_CAPS) > 4000:
        _CAPS.clear()
    _CAPS[key] = out
    return out


def _has_audio(ffmpeg: str, src: str) -> bool:
    return bool(_probe(ffmpeg, src)["audio"])


def probe_audio_duration(path: str) -> Optional[float]:
    """Zjistí délku audio souboru v sekundách (FFmpeg / PyAV)."""
    ffmpeg = None
    try:
        ffmpeg = find_ffmpeg_executable()
    except Exception:
        pass
    if ffmpeg:
        try:
            res = subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-i", path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=CREATE_NO_WINDOW,
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
            if m:
                return round(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 3)
        except Exception:
            pass
    try:
        import av  # type: ignore

        with av.open(path) as container:
            if container.duration:
                return round(float(container.duration) / 1_000_000.0, 3)
    except Exception:
        pass
    return None


def _run(
    cmd: List[str], cwd: Optional[str] = None, timeout: int = 6 * 3600, stop: Optional[threading.Event] = None
) -> subprocess.CompletedProcess:
    """Spustí ffmpeg; po ``stop`` ho hned ukončí (dřív „Zastavit“ čekalo, až běžící záběr doběhne)."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        cwd=cwd,
    )
    deadline = time.monotonic() + timeout
    while True:
        try:
            out, err = proc.communicate(timeout=0.25)
            return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            stopped = stop is not None and stop.is_set()
            if stopped or time.monotonic() > deadline:
                proc.kill()
                proc.communicate()
                if stopped:
                    raise InterruptedError("Render byl zastaven.") from None
                raise


def _last_err(res: subprocess.CompletedProcess, default: str) -> str:
    err = (res.stderr or default).strip().splitlines()
    return err[-1][:260] if err else default


def render_workers(quality: str = "final") -> int:
    cpus = os.cpu_count() or 2
    if quality == "final":
        return max(1, min(4, cpus // 2))
    return max(1, min(6, cpus // 2))


# ==============================================================================
# Filtry pro jednotlivé záběry a split-screen (2× / 3× vedle sebe)
# ==============================================================================


def _atempo_chain(speed: float) -> str:
    """FFmpeg atempo přijímá jen rozsah 0.5..2.0 → zřetězí více filtrů pro 0.25..4.0."""
    s = _clamp(float(speed), 0.25, 4.0)
    parts: List[str] = []
    while s > 2.0 + 1e-6:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5 - 1e-6:
        parts.append("atempo=0.5")
        s /= 0.5
    if abs(s - 1.0) > 1e-4:
        parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def _color_filter_parts(effects: Dict[str, Any]) -> List[str]:
    preset = str(effects.get("color_preset") or "none")
    br = float(effects.get("brightness") or 0.0)
    ct = float(effects.get("contrast") if effects.get("contrast") is not None else 1.0)
    sat = float(effects.get("saturation") if effects.get("saturation") is not None else 1.0)

    parts: List[str] = []
    if preset == "vivid":
        ct *= 1.10
        sat *= 1.25
        br += 0.02
    elif preset == "cinematic":
        ct *= 1.14
        sat *= 0.88
        br -= 0.02
        parts.append("colorbalance=rs=-0.03:gs=0.00:bs=0.05")
    elif preset == "bw":
        sat = 0.0
        ct *= 1.15
    elif preset == "warm":
        parts.append("colorbalance=rs=0.08:gs=0.02:bs=-0.06")
    elif preset == "cool":
        parts.append("colorbalance=rs=-0.06:gs=0.00:bs=0.08")

    br = _clamp(br, -0.5, 0.5)
    ct = _clamp(ct, 0.4, 2.2)
    sat = _clamp(sat, 0.0, 2.8)
    if abs(br) > 0.005 or abs(ct - 1.0) > 0.005 or abs(sat - 1.0) > 0.005:
        parts.append(f"eq=brightness={br:.3f}:contrast={ct:.3f}:saturation={sat:.3f}")
    return parts


COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def _source_filters(ffmpeg: str, src: str, is_photo: bool, height: int, effects: Dict[str, Any]) -> List[str]:
    """Úpravy zdroje před ořezem: HDR → SDR, otočení, zrcadlení, stabilizace, odšumění."""
    parts: List[str] = []
    info = _probe(ffmpeg, src)
    if info["transfer"] and _ffmpeg_has(ffmpeg, "filters", "zscale") and _ffmpeg_has(ffmpeg, "filters", "tonemap"):
        # Videa z iPhonu (HLG) a nových mobilů (PQ) by jinak vyšla vybledlá
        parts.append(
            "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:param=0.5:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    elif not is_photo and not info["tagged"] and height >= 720:
        parts.append("setparams=colorspace=bt709")  # HD bez značky je bt709, ffmpeg by hádal bt601
    if effects.get("stabilize") and not is_photo:
        parts.append("deshake=rx=32:ry=32:edge=mirror")
    if effects.get("denoise"):
        parts.append("hqdn3d=3:2.5:5:4")
    rot = int(effects.get("rotate") or 0)
    if rot:
        parts.append({90: "transpose=clock", 180: "hflip,vflip", 270: "transpose=cclock"}[rot])
    if effects.get("flip_h"):
        parts.append("hflip")
    return parts


def _finish_filters(effects: Dict[str, Any]) -> List[str]:
    """Úpravy hotového výřezu: barvy, doostření, vinětace."""
    parts = _color_filter_parts(effects)
    sharp = float(effects.get("sharpen") or 0.0)
    if sharp > 0.01:
        parts.append(f"unsharp=5:5:{0.3 + 1.2 * sharp:.2f}:5:5:0")
    if effects.get("vignette"):
        parts.append("vignette=PI/4.5")
    return parts


def _audio_chain(length: float, speed: float, volume: float, effects: Optional[Dict[str, Any]] = None) -> str:
    """Zvuk jednoho vstupu přesně na délku slotu (rychlost, pozpátku, hlasitost, náběh a doznění)."""
    eff = effects or {}
    ac: List[str] = []
    if eff.get("reverse"):
        ac.append("areverse")
    tempo = _atempo_chain(speed)
    if tempo:
        ac.append(tempo)
    if abs(volume - 1.0) > 0.01:
        ac.append(f"volume={volume:.3f}")
    ac += ["aresample=48000", "aformat=channel_layouts=stereo"]
    fin = min(float(eff.get("audio_fade_in") or 0.0), length)
    fout = min(float(eff.get("audio_fade_out") or 0.0), length)
    if fin > 0.01:
        ac.append(f"afade=t=in:st=0:d={fin:.3f}")
    ac += [f"apad=whole_dur={length:.4f}", f"atrim=0:{length:.4f}", "asetpts=PTS-STARTPTS"]
    if fout > 0.01:
        ac.append(f"afade=t=out:st={length - fout:.3f}:d={fout:.3f}")
    return ",".join(ac)


def _cover_crop_filter(w: int, h: int, crop_x: float, crop_y: float, zoom: float = 1.0) -> str:
    z = _clamp(zoom, 1.0, 2.5)
    sw = max(w, int(round(w * z)) // 2 * 2)
    sh = max(h, int(round(h * z)) // 2 * 2)
    cx = _clamp(crop_x, 0.0, 1.0)
    cy = _clamp(crop_y, 0.0, 1.0)
    return (
        f"scale={sw}:{sh}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h}:(iw-{w})*{cx:.3f}:(ih-{h})*{cy:.3f}"
    )


def _ken_burns_upscale(w: int, h: int, is_photo: bool) -> Tuple[int, int]:
    """Vypočítá mezilehlé zvětšení zdroje před zoompan pro hladký pohyb bez OOM."""
    max_dim = max(1, max(w, h))
    if is_photo:
        sf = min(3.0, 3840.0 / max_dim)
        sf = max(2.0 if max_dim <= 1920 else 1.5, sf)
    else:
        sf = min(2.0, 2560.0 / max_dim)
        sf = max(1.5 if max_dim <= 1920 else 1.0, sf)
    up_w = max(w, int(round(w * sf)) // 2 * 2)
    up_h = max(h, int(round(h * sf)) // 2 * 2)
    return up_w, up_h


def _ken_burns_zoompan_filter(
    w: int,
    h: int,
    length: float,
    fps: int,
    mode: str,
    *,
    is_photo: bool = True,
    zoom: float = 1.0,
    crop_x: float = 0.5,
    crop_y: float = 0.5,
) -> str:
    frames = max(2, int(round(length * fps)))
    denom = max(1, frames - 1)
    # Čárka v min(1\,on/...) musí být v FFmpeg výrazu escapovaná zpětným lomítkem.
    p_expr = f"min(1\\,on/{denom})"
    z_base = _clamp(zoom, 1.0, 2.5)
    cx = _clamp(crop_x, 0.0, 1.0)
    cy = _clamp(crop_y, 0.0, 1.0)

    if mode == "zoom_in":
        z0 = z_base
        z1 = min(3.0, z_base * 1.20)
        dz = z1 - z0
        z_expr = f"{z0:.3f}+{dz:.3f}*{p_expr}"
        x_expr = f"(iw-iw/zoom)*{cx:.3f}"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    elif mode == "zoom_out":
        z0 = min(3.0, z_base * 1.20)
        z1 = z_base
        dz = z0 - z1
        z_expr = f"{z0:.3f}-{dz:.3f}*{p_expr}"
        x_expr = f"(iw-iw/zoom)*{cx:.3f}"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    elif mode == "pan_left":
        zp = min(3.0, max(1.18, z_base * 1.15))
        z_expr = f"{zp:.3f}"
        x_expr = f"(iw-iw/zoom)*(1-{p_expr})"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    else:  # pan_right
        zp = min(3.0, max(1.18, z_base * 1.15))
        z_expr = f"{zp:.3f}"
        x_expr = f"(iw-iw/zoom)*{p_expr}"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"

    d_val = frames if is_photo else 1
    return f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={d_val}:s={w}x{h}:fps={fps}"


def _ken_burns_filter(
    w: int,
    h: int,
    length: float,
    fps: int,
    mode: str,
    *,
    is_photo: bool = True,
    zoom: float = 1.0,
    crop_x: float = 0.5,
    crop_y: float = 0.5,
) -> str:
    up_w, up_h = _ken_burns_upscale(w, h, is_photo)
    cx = _clamp(crop_x, 0.0, 1.0)
    cy = _clamp(crop_y, 0.0, 1.0)
    cover_cx = 0.5 if mode in ("pan_left", "pan_right") else cx
    zp = _ken_burns_zoompan_filter(
        w, h, length, fps, mode, is_photo=is_photo, zoom=zoom, crop_x=cx, crop_y=cy
    )
    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h}:(iw-{up_w})*{cover_cx:.3f}:(ih-{up_h})*{cy:.3f},"
        f"{zp}"
    )


def _panel_video_chain(
    in_label: str,
    out_label: str,
    w: int,
    h: int,
    length: float,
    fps: int,
    is_photo: bool,
    fit_mode: str,
    crop_x: float,
    crop_y: float,
    zoom: float,
    ken_burns: str,
    speed: float,
    color_parts: List[str],
    bg_hex: str,
    source_parts: Sequence[str] = (),
    reverse: bool = False,
) -> List[str]:
    """
    Vytvoří filter_complex řetězec pro jeden obrazový vstup (celý záběr nebo 1 panel split-screenu).
    Výstup má vždy přesně ``round(length * fps)`` snímků: kratší zdroj podrží poslední snímek.
    """
    filters: List[str] = []
    frames = max(1, int(round(length * fps)))
    exact = [f"trim=end_frame={frames}", "setpts=PTS-STARTPTS"]
    exact_tail = ["setsar=1", *exact, "scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p"]
    pre: List[str] = []
    if is_photo:
        if ken_burns == "none":
            pre.append(f"fps={fps}")
        pre += source_parts
    else:
        # Začátek na nule: proměnlivá frekvence z mobilu a první snímek až po bodu „in“ jinak posunou obraz proti zvuku
        pre.append("setpts=PTS-STARTPTS" if abs(speed - 1.0) <= 1e-3 else f"setpts=(PTS-STARTPTS)/{speed:.4f}")
        pre.append(f"fps={fps}")
        pre += source_parts
        if reverse:
            box = f"{max(w, h) * 2}"
            pre += [f"scale=w=min(iw\\,{box}):h=min(ih\\,{box}):force_original_aspect_ratio=decrease", "format=yuv420p", "reverse"]
        pre.append(f"tpad=stop_mode=clone:stop_duration={length + 1:.3f}")

    if ken_burns != "none":
        up_w, up_h = _ken_burns_upscale(w, h, is_photo)
        zp = _ken_burns_zoompan_filter(
            w, h, length, fps, ken_burns, is_photo=is_photo, zoom=zoom, crop_x=crop_x, crop_y=crop_y
        )
        tail = [zp] + list(color_parts) + exact_tail
        if fit_mode == "blur_bg":
            pre_str = (",".join(pre) + ",") if pre else ""
            blur_r = max(12, min(48, int(round(24 * up_w / max(1, w)))))
            filters.append(f"[{in_label}]{pre_str}split=2[_bg_{out_label}][_fg_{out_label}]")
            filters.append(
                f"[_bg_{out_label}]scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
                f"crop={up_w}:{up_h},boxblur={blur_r}:6[_bg2_{out_label}]"
            )
            filters.append(
                f"[_fg_{out_label}]scale={up_w}:{up_h}:force_original_aspect_ratio=decrease[_fg2_{out_label}]"
            )
            filters.append(
                f"[_bg2_{out_label}][_fg2_{out_label}]overlay=(W-w)/2:(H-h)/2:shortest=1,{','.join(tail)}[{out_label}]"
            )
            return filters
        if fit_mode == "contain":
            bg = bg_hex.lstrip("#")
            chain = list(pre) + [
                f"scale={up_w}:{up_h}:force_original_aspect_ratio=decrease,pad={up_w}:{up_h}:(ow-iw)/2:(oh-ih)/2:0x{bg}"
            ] + tail
            filters.append(f"[{in_label}]{','.join(chain)}[{out_label}]")
            return filters
        chain = list(pre) + [
            _ken_burns_filter(
                w, h, length, fps, ken_burns, is_photo=is_photo, zoom=zoom, crop_x=crop_x, crop_y=crop_y
            )
        ] + list(color_parts) + exact_tail
        filters.append(f"[{in_label}]{','.join(chain)}[{out_label}]")
        return filters

    if fit_mode == "blur_bg":
        pre_str = (",".join(pre) + ",") if pre else ""
        color_str = ("," + ",".join(color_parts)) if color_parts else ""
        zoom_str = f",{_cover_crop_filter(w, h, crop_x, crop_y, zoom)}" if float(zoom) > 1.001 else ""
        filters.append(f"[{in_label}]{pre_str}split=2[_bg_{out_label}][_fg_{out_label}]")
        filters.append(
            f"[_bg_{out_label}]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},boxblur=24:6{color_str}[_bg2_{out_label}]"
        )
        filters.append(
            f"[_fg_{out_label}]scale={w}:{h}:force_original_aspect_ratio=decrease{color_str}[_fg2_{out_label}]"
        )
        filters.append(
            f"[_bg2_{out_label}][_fg2_{out_label}]overlay=(W-w)/2:(H-h)/2:shortest=1{zoom_str},"
            f"{','.join(exact_tail)}[{out_label}]"
        )
        return filters

    chain = list(pre)
    if fit_mode == "cover":
        chain.append(_cover_crop_filter(w, h, crop_x, crop_y, zoom))
    else:
        bg = bg_hex.lstrip("#")
        chain.append(f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:0x{bg}")
        if float(zoom) > 1.001:
            chain.append(_cover_crop_filter(w, h, crop_x, crop_y, zoom))
    chain.extend(color_parts)
    chain.extend(exact_tail)
    filters.append(f"[{in_label}]{','.join(chain)}[{out_label}]")
    return filters


def _photo_for_ffmpeg(src: str, folder: Path) -> str:
    """
    Fotka jako otočené RGB: ffmpeg neotáčí podle EXIF a HEIC ani RAW nepřečte.
    Když ji neotevře ani Pillow, vrátí se původní cesta a chybu ohlásí ffmpeg.
    """
    try:
        with Image.open(src) as im:
            im.draft("RGB", (3840, 3840))
            img = ImageOps.exif_transpose(im)
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                img = Image.new("RGB", rgba.size, (0, 0, 0))
                img.paste(rgba, mask=rgba.getchannel("A"))
            img = img.convert("RGB")
            img.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
            out = folder / f"photo_{uuid.uuid4().hex}.jpg"
            img.save(out, "JPEG", quality=95, subsampling=0)
        return str(out)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Fotku %s nelze připravit pro render: %s", src, exc)
        return src


def _build_slot_command(
    ffmpeg: str,
    config: FindexConfig,
    db: Any,
    item: Dict[str, Any],
    settings: Dict[str, Any],
    dst: str,
    size: Tuple[int, int],
    fps: int,
    quality: str,
    frames: Optional[int] = None,
) -> Tuple[Optional[List[str]], Optional[str]]:
    """
    Sestaví FFmpeg příkaz pro jeden slot časové osy — buď klasický záběr, nebo
    2× / 3× split-screen (např. 2–3 vertikální videa vedle sebe v landscape videu).
    """
    w, h = size
    eff = normalize_clip_effects(item.get("effects"))
    length = max(0.15, float(item.get("length_sec") or effective_clip_length(item["in_sec"], item["out_sec"], eff)))
    frames = frames or max(2, int(round(length * fps)))
    length = frames / fps
    bg_hex = str(settings.get("split_bg") or "#0b0d14")
    # Mezisoubory mají zvuk bez komprese: AAC přidává na začátek i konec každého dílu ticho a obraz se rozjíždí
    out_args = [
        *video_codec_args(ffmpeg, quality), *COLOR_TAGS, "-video_track_timescale", "90000",
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", "-frames:v", str(frames), dst,
    ]

    def position(spec: Dict[str, Any], e: Dict[str, Any], box: Tuple[int, int], t_in: float, t_out: float, use_face: bool) -> Tuple[float, float]:
        cy = float(e["crop_y"])
        if e["crop_x"] is not None:
            return float(e["crop_x"]), cy
        focus = detect_face_focus(db, int(spec["media_id"]), t_in, t_out) if use_face else None
        if focus is None:
            return 0.5, cy
        dims = (int(spec.get("width") or 0), int(spec.get("height") or 0))
        if not all(dims) and db is not None:
            r = db._get_conn().execute("SELECT width, height FROM media_files WHERE id = ?", (int(spec["media_id"]),)).fetchone()
            dims = (int(r["width"] or 0), int(r["height"] or 0)) if r else (0, 0)
        x, y = face_crop_position(focus, dims, box[0], box[1], float(e["zoom"]), int(e["rotate"]), bool(e["flip_h"]))
        return x, (y if abs(cy - 0.5) < 1e-3 else cy)

    src0, exists0 = resolve_item_path(config, item)
    if not exists0:
        return None, f"{item['filename']}: disk není připojený"
    if item.get("media_type") == "photo":
        src0 = _photo_for_ffmpeg(src0, Path(dst).parent)

    # Zkontroluj split-screen panely (1 nebo 2 další média vedle primárního) — zachovej obohacená metadata (rel_path, source_id…)
    raw_panels = ((item.get("effects") or {}).get("panels") if isinstance(item.get("effects"), dict) else None) or []
    resolved_panels: List[Tuple[Dict[str, Any], str]] = []
    for raw_p in raw_panels[:2]:
        if not isinstance(raw_p, dict) or raw_p.get("media_id") is None:
            continue
        norm_p = normalize_panel(raw_p)
        if norm_p is None:
            continue
        merged_p = {**raw_p, **norm_p}
        if not merged_p.get("rel_path") and db is not None:
            row = db._get_conn().execute(
                "SELECT source_id, rel_path, filename, media_type, duration_sec FROM media_files WHERE id = ?",
                (int(merged_p["media_id"]),),
            ).fetchone()
            if row:
                merged_p.update(dict(row))
        p_src, p_ok = resolve_item_path(config, merged_p) if merged_p.get("rel_path") else ("", False)
        if p_ok:
            if merged_p.get("media_type") == "photo":
                p_src = _photo_for_ffmpeg(p_src, Path(dst).parent)
            resolved_panels.append((merged_p, p_src))

    is_split = len(resolved_panels) >= 1
    cmd: List[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    fc: List[str] = []

    if not is_split:
        is_photo = item.get("media_type") == "photo"
        speed = float(eff["speed"])
        raw_dur = max(0.15, float(item["out_sec"]) - float(item["in_sec"]))
        fit = eff["fit_mode"] if eff["fit_mode"] != "auto" else settings["fit_mode"]
        cx, cy = position(
            item, eff, (w, h), float(item["in_sec"]), float(item["out_sec"]),
            bool(eff.get("auto_face_crop")) and (fit == "cover" or float(eff["zoom"]) > 1.001 or eff["ken_burns"] in ("zoom_in", "zoom_out")),
        )
        reverse = bool(eff["reverse"]) and not is_photo and length <= MAX_REVERSE_SEC + 0.05
        eff = {**eff, "reverse": reverse}
        has_a = (not is_photo) and (not eff["muted"]) and float(eff["volume"]) > 0.001 and _has_audio(ffmpeg, src0)

        if is_photo:
            if eff["ken_burns"] != "none":
                cmd += ["-i", src0]
            else:
                cmd += ["-loop", "1", "-framerate", str(fps), "-i", src0]
        else:
            cmd += ["-ss", f"{float(item['in_sec']):.3f}", "-t", f"{raw_dur:.3f}", "-i", src0]

        if not has_a:
            cmd += ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]

        fc.extend(
            _panel_video_chain(
                "0:v:0", "vout", w, h, length, fps, is_photo, fit, cx, cy, float(eff["zoom"]),
                str(eff["ken_burns"]), speed, _finish_filters(eff), bg_hex,
                source_parts=_source_filters(ffmpeg, src0, is_photo, int(item.get("height") or 0), eff), reverse=reverse,
            )
        )
        if has_a:
            fc.append(f"[0:a:0]{_audio_chain(length, speed, float(eff['volume']), eff)}[aout]")
        else:
            fc.append(f"[1:a:0]atrim=0:{length:.4f},asetpts=PTS-STARTPTS[aout]")

        cmd += [
            "-filter_complex", ";".join(fc),
            "-map", "[vout]", "-map", "[aout]", *out_args,
        ]
        return cmd, None

    # --- Split-screen 2× nebo 3× vedle sebe ---
    all_specs: List[Tuple[Dict[str, Any], str, bool]] = [(item, src0, True)] + [(p, s, False) for p, s in resolved_panels[:2]]
    k = len(all_specs)
    gap = int(round(int(settings.get("split_gap", 8)) * (w / 1920.0)))
    gap = max(0, gap // 2 * 2)
    cell_w = max(32, ((w - gap * (k - 1)) // k) // 2 * 2)
    cell_h = h
    total_panels_w = cell_w * k + gap * (k - 1)
    x_start = max(0, (w - total_panels_w) // 2)

    audio_inputs: List[Tuple[int, float, float]] = []  # (input_idx, speed, volume)

    for idx, (spec, p_src, is_primary) in enumerate(all_specs):
        p_is_photo = spec.get("media_type") == "photo"
        p_eff = eff if is_primary else normalize_clip_effects(spec)
        p_speed = float(p_eff["speed"])
        p_in = float(spec.get("in_sec") or 0.0)
        p_raw_need = length * p_speed
        p_dur = float(spec.get("duration_sec") or 0.0)
        if not p_is_photo and p_dur > 0:
            p_raw_avail = max(0.15, p_dur - p_in)
            p_trim = min(p_raw_need, p_raw_avail)
        else:
            p_trim = p_raw_need

        if p_is_photo:
            if p_eff["ken_burns"] != "none":
                cmd += ["-i", p_src]
            else:
                cmd += ["-loop", "1", "-framerate", str(fps), "-i", p_src]
        else:
            cmd += ["-ss", f"{p_in:.3f}", "-t", f"{p_trim:.3f}", "-i", p_src]

        cx, cy = position(spec, p_eff, (cell_w, cell_h), p_in, p_in + p_trim, True)
        # Uvnitř split-screen buňky vždy vyplnit buňku (cover), ať tam nejsou dvojité pruhy
        fc.extend(
            _panel_video_chain(
                f"{idx}:v:0", f"p{idx}", cell_w, cell_h, length, fps, p_is_photo, "cover",
                cx, cy, float(p_eff["zoom"]), str(p_eff["ken_burns"]), p_speed,
                _finish_filters(p_eff), bg_hex,
                source_parts=_source_filters(ffmpeg, p_src, p_is_photo, int(spec.get("height") or 0), p_eff),
            )
        )

        p_muted = bool(p_eff["muted"])
        p_vol = float(p_eff["volume"])
        if not p_is_photo and not p_muted and p_vol > 0.001 and _has_audio(ffmpeg, p_src):
            audio_inputs.append((idx, p_speed, p_vol))

    # Podkladové plátno + overlay jednotlivých panelů vedle sebe
    bg_col = bg_hex.lstrip("#")
    fc.append(f"color=c=0x{bg_col}:s={w}x{h}:r={fps}:d={length:.3f},format=yuv420p[canvas0]")
    for idx in range(k):
        x = x_start + idx * (cell_w + gap)
        nxt = "vout" if idx == k - 1 else f"canvas{idx + 1}"
        fc.append(f"[canvas{idx}][p{idx}]overlay=x={x}:y=0:shortest=1[{nxt}]")

    fades = {k_: eff[k_] for k_ in ("audio_fade_in", "audio_fade_out")}
    if not audio_inputs:
        cmd += ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        fc.append(f"[{k}:a:0]atrim=0:{length:.3f},asetpts=PTS-STARTPTS[aout]")
    elif len(audio_inputs) == 1:
        a_idx, a_sp, a_vol = audio_inputs[0]
        fc.append(f"[{a_idx}:a:0]{_audio_chain(length, a_sp, a_vol, fades)}[aout]")
    else:
        alabels: List[str] = []
        for j, (a_idx, a_sp, a_vol) in enumerate(audio_inputs):
            fc.append(f"[{a_idx}:a:0]{_audio_chain(length, a_sp, a_vol, fades)}[pa{j}]")
            alabels.append(f"[pa{j}]")
        fc.append(f"{''.join(alabels)}amix=inputs={len(alabels)}:duration=first:normalize=0[aout]")

    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]", "-map", "[aout]", *out_args,
    ]
    return cmd, None


# ==============================================================================
# Přechody (xfade + acrossfade)
# ==============================================================================


def _join_segments(
    ffmpeg: str,
    parts: List[Tuple[Path, float, Dict[str, Any]]],
    out_path: Path,
    quality: str,
    tmp: Path,
    overlaps: Optional[Sequence[float]] = None,
    fade_out: float = 0.0,
    fps: int = 30,
    stop: Optional[threading.Event] = None,
) -> float:
    """
    Spojí vyrenderované sloty do jednoho videa.
    Bez přechodů použije okamžitý lossless concat; s přechody použije xfade + acrossfade.
    Vrací skutečnou délku výsledného videa v sekundách.
    """
    has_xfade = any(
        i > 0 and str(eff.get("transition") or "none") != "none"
        for i, (_, _, eff) in enumerate(parts)
    )
    first_fade = str(parts[0][2].get("transition") or "none") in ("fade", "fadeblack", "fadewhite")

    audio_br = "256k" if quality == "final" else "128k"
    if not has_xfade and not first_fade and fade_out < 0.05:
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p, _, _ in parts), encoding="utf-8")
        res = _run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "0", "-i", str(listing),
            "-c:v", "copy", "-c:a", "aac", "-b:a", audio_br, "-movflags", "+faststart", str(out_path),
        ], stop=stop)
        if res.returncode != 0 or not out_path.is_file():
            raise RuntimeError(_last_err(res, "ffmpeg selhal při spojování záběrů"))
        return round(sum(d for _, d, _ in parts), 3)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for p, _, _ in parts:
        cmd += ["-i", str(p)]

    fc: List[str] = []
    cur_v = "0:v:0"
    cur_a = "0:a:0"
    cur_dur = float(parts[0][1])

    if first_fade:
        d0 = min(float(parts[0][2].get("transition_sec") or 0.45), max(0.1, cur_dur * 0.45))
        color = "white" if parts[0][2].get("transition") == "fadewhite" else "black"
        fc.append(f"[0:v:0]fade=t=in:st=0:d={d0:.3f}:color={color}[v0f]")
        fc.append(f"[0:a:0]afade=t=in:st=0:d={d0:.3f}[a0f]")
        cur_v, cur_a = "v0f", "a0f"

    for i in range(1, len(parts)):
        _, seg_dur, eff = parts[i]
        tr = str(eff.get("transition") or "none")
        ov = 0.0
        if overlaps is not None:
            ov = float(overlaps[i])
        elif tr != "none":
            max_ov = min(cur_dur, seg_dur) * 0.45
            wanted = float(eff.get("transition_sec") or 0.45)
            ov = round(min(wanted, max_ov), 3) if max_ov >= 0.08 else 0.0

        nv = f"vx{i}"
        na = f"ax{i}"
        if ov >= 0.05 and tr != "none" and _ffmpeg_has(ffmpeg, "filters", "xfade"):
            offset = max(0.0, cur_dur - ov - 0.002)  # těsně před hranicí snímku, ať zaokrouhlení nepřidá snímek
            fc.append(f"[{cur_v}][{i}:v:0]xfade=transition={tr}:duration={ov:.6f}:offset={offset:.6f}[{nv}]")
            fc.append(f"[{cur_a}][{i}:a:0]acrossfade=d={ov:.4f}:c1=tri:c2=tri[{na}]")
            cur_dur = cur_dur + seg_dur - ov
        else:
            # concat mění časovou základnu a snímkovou frekvenci; bez srovnání by další xfade celý render shodil
            fc.append(f"[{cur_v}][{cur_a}][{i}:v:0][{i}:a:0]concat=n=2:v=1:a=1[{nv}c][{na}]")
            fc.append(f"[{nv}c]fps={fps},settb=1/90000[{nv}]")
            cur_dur = cur_dur + seg_dur
        cur_v, cur_a = nv, na

    if fade_out >= 0.05:
        fd = min(fade_out, cur_dur)
        fc.append(f"[{cur_v}]fade=t=out:st={cur_dur - fd:.3f}:d={fd:.3f}[vend]")
        fc.append(f"[{cur_a}]afade=t=out:st={cur_dur - fd:.3f}:d={fd:.3f}[aend]")
        cur_v, cur_a = "vend", "aend"

    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", f"[{cur_v}]", "-map", f"[{cur_a}]",
        *video_codec_args(ffmpeg, quality), *COLOR_TAGS,
        "-c:a", "aac", "-b:a", audio_br, "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(out_path),
    ]
    res = _run(cmd, stop=stop)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(_last_err(res, "ffmpeg selhal při přechodech mezi záběry"))
    return round(cur_dur, 3)


# ==============================================================================
# Textové vrstvy a dynamické Reels titulky (ASS + Pillow PNG fallback)
# ==============================================================================


def _hex_to_ass(hex_color: str, alpha_0_255: int = 0) -> str:
    c = _clean_hex(hex_color, "#FFFFFF").lstrip("#")
    r, g, b = c[0:2], c[2:4], c[4:6]
    a = int(_clamp(alpha_0_255, 0, 255))
    return f"&H{a:02X}{b}{g}{r}"


def _ass_ts(sec: float) -> str:
    cs = int(round(max(0.0, float(sec)) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc_ass(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def split_long_cues(cues: Sequence[Dict[str, Any]], max_chars: int, max_lines: int = 2) -> List[Dict[str, Any]]:
    """Dlouhou větu rozdělí na víc titulků za sebou (čas podle počtu znaků); dřív se text za třetím řádkem ztratil."""
    out: List[Dict[str, Any]] = []
    for cue in cues:
        text = " ".join(str(cue.get("text") or "").split())
        lines = textwrap.wrap(text, max_chars)
        if not lines:
            continue
        blocks = [lines[i : i + max_lines] for i in range(0, len(lines), max_lines)]
        s, e = float(cue["start"]), float(cue["end"])
        sizes = [sum(len(x) for x in b) for b in blocks]
        t = s
        for b, n in zip(blocks, sizes):
            end = t + (e - s) * n / max(1, sum(sizes))
            out.append({**cue, "start": t, "end": end, "lines": b, "text": " ".join(b)})
            t = end
    return out


def build_ass_content(
    width: int,
    height: int,
    settings: Dict[str, Any],
    overlays: Sequence[Dict[str, Any]],
    subtitle_cues: Sequence[Dict[str, Any]],
) -> str:
    """
    Sestaví ASS soubor kombinující dynamické Reels titulky (z dabingu/řeči) a vlastní textové vrstvy.
    """
    scale = min(width, height) / 1080.0
    sub_style = str(settings.get("subtitle_style") or "reels_bold")
    sub_pos = str(settings.get("subtitle_position") or "bottom")
    sub_size = max(18, int(round(int(settings.get("subtitle_size") or 56) * scale)))
    sub_col = _hex_to_ass(settings.get("subtitle_color") or "#FFFFFF", 0)
    sub_hi = _hex_to_ass(settings.get("subtitle_highlight") or "#FFE135", 0)
    sub_align = {"bottom": 2, "center": 5, "top": 8}.get(sub_pos, 2)
    margin_v = int(round(height * (0.16 if height > width and sub_pos == "bottom" else 0.08)))
    margin_h = max(24, int(round(width * 0.06)))

    sub_border_style = 3 if sub_style == "minimal" else 1
    sub_outline = max(2, int(round(4 * scale))) if sub_style in ("reels_bold", "karaoke") else max(1, int(round(2 * scale)))
    sub_shadow = max(1, int(round(2 * scale))) if sub_style != "minimal" else 0
    sub_back = _hex_to_ass("#000000", 110 if sub_style == "minimal" else 150)
    sub_bold = -1 if sub_style in ("reels_bold", "karaoke") else 0

    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: ReelsSub,DejaVu Sans,{sub_size},{sub_col},{sub_hi},&H00000000,{sub_back},"
        f"{sub_bold},0,0,0,100,100,0,0,{sub_border_style},{sub_outline},{sub_shadow},"
        f"{sub_align},{margin_h},{margin_h},{margin_v},1",
        f"Style: OverlayBase,DejaVu Sans,{max(20, int(round(64 * scale)))},&H00FFFFFF,&H00FFFFFF,&H00000000,&H88000000,"
        f"-1,0,0,0,100,100,0,0,1,{max(2, int(round(3 * scale)))},2,5,{margin_h},{margin_h},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    lines = [header]

    # 1) Dynamické Reels titulky
    upper = sub_style == "reels_bold"
    max_chars = int(_clamp((width - 2 * margin_h) / (sub_size * (0.74 if upper else 0.6)), 10, 42))
    for cue in split_long_cues(subtitle_cues, max_chars):
        s = float(cue["start"])
        e = float(cue["end"])
        if e <= s + 0.05:
            continue
        if sub_style == "karaoke":
            words = [w for ln in cue["lines"] for w in ln.split()]
            breaks = {sum(len(ln.split()) for ln in cue["lines"][: k + 1]) for k in range(len(cue["lines"]) - 1)}
            if len(words) > 1:
                # Zvýrazňování jednotlivých slov po krocích (funguje i v libass bez externích skriptů)
                # Delší slovo trvá déle: čas podle počtu písmen, ne rovným dílem
                marks = [s]
                for w_txt in words:
                    marks.append(marks[-1] + (e - s) * (len(w_txt) + 1) / (sum(map(len, words)) + len(words)))
                for wi in range(len(words)):
                    ws, we = marks[wi], (marks[wi + 1] if wi < len(words) - 1 else e)
                    styled = []
                    for j, w_txt in enumerate(words):
                        ew = _esc_ass(w_txt)
                        if j == wi:
                            styled.append(f"{{\\c{sub_hi}\\fscx108\\fscy108}}{ew}{{\\c{sub_col}\\fscx100\\fscy100}}")
                        else:
                            styled.append(ew)
                    joined_w = "".join(("\\N" if j in breaks else " " if j else "") + t for j, t in enumerate(styled))
                    lines.append(f"Dialogue: 1,{_ass_ts(ws)},{_ass_ts(we)},ReelsSub,,0,0,0,,{joined_w}")
                continue
        body = "\\N".join(_esc_ass(ln.upper() if upper else ln) for ln in cue["lines"])
        tag = "{\\fad(80,80)}"
        lines.append(f"Dialogue: 1,{_ass_ts(s)},{_ass_ts(e)},ReelsSub,,0,0,0,,{tag}{body}")

    # 2) Vlastní textové vrstvy / nadpisy
    for ov in overlays:
        txt = str(ov.get("text") or "").strip()
        if not txt:
            continue
        s = float(ov["start_sec"])
        e = float(ov["end_sec"])
        if e <= s + 0.05:
            continue
        pos = str(ov.get("position") or "center")
        st = str(ov.get("style") or "title")
        fs = max(16, int(round(int(ov.get("font_size") or 64) * scale)))
        col = _hex_to_ass(ov.get("color") or "#FFFFFF", 0)
        bg_alpha = int(round((1.0 - float(ov.get("bg_opacity", 0.55))) * 255))
        bg_col = _hex_to_ass(ov.get("bg_color") or "#000000", bg_alpha)
        outline = max(0, int(round(int(ov.get("outline", 3)) * scale)))

        if pos == "top":
            an, px, py = 8, width // 2, int(round(height * 0.10))
        elif pos == "bottom":
            an, px, py = 2, width // 2, int(round(height * 0.86))
        elif pos == "lower_third":
            an, px, py = 1, int(round(width * 0.07)), int(round(height * 0.84))
        else:
            an, px, py = 5, width // 2, height // 2

        tags = [f"\\an{an}", f"\\pos({px},{py})", f"\\fs{fs}", f"\\c{col}", "\\fad(180,180)"]
        if st in ("pill", "lower_third", "caption"):
            tags.append(f"\\bord{max(6, int(round(10 * scale)))}")
            tags.append(f"\\3c{bg_col}")
            tags.append("\\shad0")
        elif st == "minimal":
            tags.append(f"\\bord{max(1, outline)}")
            tags.append("\\3c&H00000000&")
            tags.append("\\shad0")
        else:  # title
            tags.append(f"\\bord{outline}")
            tags.append("\\3c&H00000000&")
            tags.append(f"\\shad{max(2, int(round(3 * scale)))}")

        body = _esc_ass(txt)
        lines.append(f"Dialogue: 2,{_ass_ts(s)},{_ass_ts(e)},OverlayBase,,0,0,0,,{{{''.join(tags)}}}{body}")

    return "\n".join(lines) + "\n"


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_overlay_png(width: int, height: int, ov: Dict[str, Any], out_png: Path) -> None:
    """Fallback pro FFmpeg bez libass: vykreslí textovou vrstvu jako průhledný PNG."""
    scale = min(width, height) / 1080.0
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    fs = max(16, int(round(int(ov.get("font_size") or 64) * scale)))
    font = _font(fs)
    txt = str(ov.get("text") or "").strip()
    bbox = draw.multiline_textbbox((0, 0), txt, font=font, align="center")
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pos = str(ov.get("position") or "center")
    if pos == "top":
        x, y = (width - tw) // 2, int(height * 0.10)
    elif pos == "bottom":
        x, y = (width - tw) // 2, int(height * 0.84) - th
    elif pos == "lower_third":
        x, y = int(width * 0.07), int(height * 0.82) - th
    else:
        x, y = (width - tw) // 2, (height - th) // 2

    if str(ov.get("style") or "title") in ("pill", "lower_third", "caption"):
        pad = max(10, int(14 * scale))
        bc = _clean_hex(ov.get("bg_color"), "#000000").lstrip("#")
        alpha = int(round(float(ov.get("bg_opacity", 0.55)) * 255))
        draw.rounded_rectangle(
            [x - pad, y - pad // 2, x + tw + pad, y + th + pad // 2],
            radius=max(8, int(12 * scale)),
            fill=(int(bc[0:2], 16), int(bc[2:4], 16), int(bc[4:6], 16), alpha),
        )
    fc = _clean_hex(ov.get("color"), "#FFFFFF").lstrip("#")
    fill = (int(fc[0:2], 16), int(fc[2:4], 16), int(fc[4:6], 16), 255)
    stroke = max(0, int(round(int(ov.get("outline", 3)) * scale)))
    draw.multiline_text((x, y), txt, font=font, fill=fill, align="center", stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    img.save(out_png, "PNG")


# ==============================================================================
# Finální mix zvuku (klipy + hudba s auto-duckingem + dabing) a textů/titulků
# ==============================================================================


def _final_mix_pass(
    ffmpeg: str,
    joined: Path,
    out_path: Path,
    total: float,
    size: Tuple[int, int],
    settings: Dict[str, Any],
    music_info: Optional[Dict[str, Any]],
    voiceovers: List[Dict[str, Any]],
    overlays: List[Dict[str, Any]],
    subtitle_cues: List[Dict[str, Any]],
    quality: str,
    tmp: Path,
    stop: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Přimíchá hudbu, voiceover(y) s auto-duckingem, textové vrstvy a Reels titulky."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(joined)]
    next_idx = 1

    music_idx: Optional[int] = None
    if music_info and Path(str(music_info.get("path") or "")).is_file():
        off = max(0.0, float(music_info.get("offset_sec") or 0.0))
        if settings.get("music_loop", True):
            cmd += ["-stream_loop", "-1"]  # skladba kratší než střih začne znovu, místo aby půlka videa byla potichu
        cmd += ["-ss", f"{off:.3f}", "-i", str(music_info["path"])]
        music_idx = next_idx
        next_idx += 1

    vo_inputs: List[Tuple[int, Dict[str, Any]]] = []
    for vo in voiceovers:
        p = str(vo.get("path") or "")
        if p and Path(p).is_file():
            vo_in = max(0.0, float(vo.get("in_sec") or 0.0))
            vo_out = vo.get("out_sec")
            if vo_in > 0:
                cmd += ["-ss", f"{vo_in:.3f}"]
            if vo_out is not None and float(vo_out) > vo_in:
                cmd += ["-t", f"{float(vo_out) - vo_in:.3f}"]
            cmd += ["-i", p]
            vo_inputs.append((next_idx, vo))
            next_idx += 1

    has_graphics = bool(overlays) or bool(subtitle_cues)
    use_ass = has_graphics and _ffmpeg_has(ffmpeg, "filters", "ass")
    png_overlays: List[Tuple[int, float, float]] = []
    ass_name: Optional[str] = None

    if has_graphics:
        if use_ass:
            ass_text = build_ass_content(size[0], size[1], settings, overlays, subtitle_cues)
            ass_name = "graphics.ass"
            (tmp / ass_name).write_text(ass_text, encoding="utf-8")
        else:
            for oi, ov in enumerate(overlays):
                png = tmp / f"ov_{oi:03d}.png"
                _render_overlay_png(size[0], size[1], ov, png)
                cmd += ["-loop", "1", "-i", str(png)]
                png_overlays.append((next_idx, float(ov["start_sec"]), float(ov["end_sec"])))
                next_idx += 1

    fc: List[str] = []
    v_map = "0:v:0"
    reencode_v = False

    if ass_name:
        fc.append(f"[0:v:0]ass={ass_name}[vout]")
        v_map = "[vout]"
        reencode_v = True
    elif png_overlays:
        cur = "0:v:0"
        for j, (p_idx, s_t, e_t) in enumerate(png_overlays):
            nxt = "vout" if j == len(png_overlays) - 1 else f"vov{j}"
            fc.append(f"[{cur}][{p_idx}:v:0]overlay=0:0:enable='between(t,{s_t:.3f},{e_t:.3f})':shortest=1[{nxt}]")
            cur = nxt
        v_map = "[vout]"
        reencode_v = True

    # --- Audio mix ---
    mode = (music_info or {}).get("audio_mode") or "original"
    a_tracks: List[str] = []

    if mode != "music" or music_idx is None:
        orig_gain = 0.75 if (music_idx is not None and mode == "mix") else 1.0
        if vo_inputs:
            orig_gain *= 0.45  # pod dabingem ztišit původní ruchy z videí
        fc.append(f"[0:a:0]volume={orig_gain:.3f},aresample=48000,apad=whole_dur={total:.3f}[orig_a]")
        a_tracks.append("[orig_a]")

    # Voiceover(y)
    vo_mix_label: Optional[str] = None
    if vo_inputs:
        v_parts: List[str] = []
        for j, (idx, vo) in enumerate(vo_inputs):
            delay_ms = max(0, int(round(float(vo.get("start_sec") or 0.0) * 1000)))
            vol = float(vo.get("volume") if vo.get("volume") is not None else 1.15)
            lbl = f"vo{j}"
            fc.append(
                f"[{idx}:a:0]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={vol:.3f},adelay={delay_ms}|{delay_ms},apad=whole_dur={total:.3f},atrim=0:{total:.3f}[{lbl}]"
            )
            v_parts.append(f"[{lbl}]")
        if len(v_parts) == 1:
            vo_mix_label = v_parts[0]
        else:
            fc.append(f"{''.join(v_parts)}amix=inputs={len(v_parts)}:duration=first:normalize=0[vo_all]")
            vo_mix_label = "[vo_all]"

    # Hudba (+ auto-ducking podle dabingu)
    if music_idx is not None and mode in ("music", "mix"):
        m_vol = max(0.0, min(2.0, float(music_info.get("volume") if music_info and music_info.get("volume") is not None else 1.0)))
        fade_st = max(0.0, total - 1.5)
        fc.append(
            f"[{music_idx}:a:0]atrim=0:{total:.3f},asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,"
            f"volume={m_vol:.3f},afade=t=out:st={fade_st:.3f}:d=1.5,apad=whole_dur={total:.3f}[mus_raw]"
        )
        duck_db = float(settings.get("music_ducking_db") if settings.get("music_ducking_db") is not None else -12.0)
        if vo_mix_label is not None and duck_db < -0.5:
            if _ffmpeg_has(ffmpeg, "filters", "sidechaincompress"):
                ratio = round(_clamp(abs(duck_db) / 2.0, 2.0, 12.0), 1)
                fc.append(f"{vo_mix_label}asplit=2[vo_out][vo_sc]")
                fc.append(
                    f"[mus_raw][vo_sc]sidechaincompress=threshold=0.02:ratio={ratio}:attack=80:release=450:makeup=1[mus_fin]"
                )
                vo_mix_label = "[vo_out]"
            else:
                att = 10 ** (duck_db / 20.0)
                fc.append(f"[mus_raw]volume={att:.3f}[mus_fin]")
            a_tracks.append("[mus_fin]")
        else:
            a_tracks.append("[mus_raw]")

    if vo_mix_label is not None:
        a_tracks.append(vo_mix_label)

    if len(a_tracks) == 1:
        a_map = a_tracks[0]
    else:
        lim = ",alimiter=limit=0.95:level=disabled" if _ffmpeg_has(ffmpeg, "filters", "alimiter") else ""
        fc.append(f"{''.join(a_tracks)}amix=inputs={len(a_tracks)}:duration=first:normalize=0{lim}[aout]")
        a_map = "[aout]"

    if settings.get("normalize_audio") and _ffmpeg_has(ffmpeg, "filters", "loudnorm"):
        fc.append(f"{a_map}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[anorm]")
        a_map = "[anorm]"

    audio_br = "256k" if quality == "final" else "128k"
    if fc:
        cmd += ["-filter_complex", ";".join(fc)]
    cmd += ["-map", v_map, "-map", a_map]
    cmd += [*video_codec_args(ffmpeg, quality), *COLOR_TAGS] if reencode_v else ["-c:v", "copy"]
    cmd += ["-c:a", "aac", "-b:a", audio_br, "-ar", "48000", "-ac", "2", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out_path)]

    res = _run(cmd, cwd=str(tmp), stop=stop)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(_last_err(res, "ffmpeg selhal při míchání zvuku, textů a titulků"))

    return {
        "graphics": "ass" if ass_name else ("png" if png_overlays else None),
        "voiceovers": len(vo_inputs),
        "ducking": bool(vo_inputs and music_idx is not None and mode in ("music", "mix")),
    }


# ==============================================================================
# Hlavní funkce renderu & úloha na pozadí (Preview i Finální render)
# ==============================================================================


def render_project_video(
    config: FindexConfig,
    db: Any,
    project: Dict[str, Any],
    out_path: Path,
    quality: str = "final",
    height: Optional[int] = None,
    subtitles: bool = True,
    music: bool = True,
    voiceover: bool = True,
    overlays: bool = True,
    progress: Optional[Any] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Sestříhá a vyrenderuje celý projekt (náhled nebo finální MP4 v plné kvalitě).
    Využívá více jader CPU (paralelní zpracování záběrů) a GPU NVENC, když je dostupný.
    """
    from findex import subtitles as subs_mod

    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("Nenašel jsem ffmpeg — render videa není dostupný.")
    items = list(project.get("items") or [])
    if not items:
        raise ValueError("Projekt je prázdný.")

    stop_event = stop_event or threading.Event()
    settings = normalize_project_settings(project.get("settings"))
    fps = int(settings["fps"]) if quality == "final" else min(int(settings["fps"]), 30)
    size = resolve_canvas_size(items, settings, quality=quality, height=height)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skipped: List[str] = []
    music_info = project.get("music") if music else None
    if music_info and not Path(str(music_info.get("path") or "")).is_file():
        skipped.append(f"hudba {music_info.get('name')}: soubor nenalezen")
        music_info = None

    vo_list = list(project.get("voiceovers") or []) if voiceover else []
    valid_vos: List[Dict[str, Any]] = []
    for vo in vo_list:
        if vo.get("path") and Path(str(vo["path"])).is_file():
            valid_vos.append(vo)
        else:
            skipped.append(f"dabing {vo.get('name') or 'soubor'}: nenalezen")

    ov_list = list(project.get("overlays") or []) if overlays else []
    sub_cues: List[Dict[str, Any]] = []
    if subtitles and settings.get("subtitle_source") != "none":
        sub_cues = subs_mod.project_cues(db, project, source=str(settings.get("subtitle_source") or "auto"))

    plan = frame_plan(items, fps)
    steps = len(items) + 2
    done = [0]
    lock = threading.Lock()

    def tick(label: str) -> None:
        with lock:
            done[0] += 1
            if progress:
                progress({"done": done[0], "total": steps, "current": label})

    with tempfile.TemporaryDirectory(prefix="findex_render_") as tmp_str:
        tmp = Path(tmp_str)

        def render_one(n: int, it: Dict[str, Any]) -> Tuple[int, Optional[Path], float, Dict[str, Any], Optional[str]]:
            if stop_event.is_set():
                return n, None, 0.0, {}, None
            part = tmp / f"{n:04d}.mov"
            eff = normalize_clip_effects(it.get("effects"))
            frames = plan[n - 1][0]
            length = frames / fps
            cmd, err = _build_slot_command(ffmpeg, config, db, it, settings, str(part), size, fps, quality, frames)
            if cmd is not None and not err:
                res = _run(cmd, stop=stop_event)
                if res.returncode != 0 or not part.is_file() or part.stat().st_size == 0:
                    err = f"{it['filename']}: {_last_err(res, 'ffmpeg selhal')}"
            if err or cmd is None:
                # Černé místo stejné délky: kdyby záběr vypadl úplně, posunou se titulky, texty i střihy do hudby
                res = _run([
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-f", "lavfi", "-i", f"color=c=black:s={size[0]}x{size[1]}:r={fps}",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{length:.4f}",
                    *video_codec_args(ffmpeg, quality), *COLOR_TAGS, "-video_track_timescale", "90000",
                    "-c:a", "pcm_s16le", "-frames:v", str(frames), str(part),
                ], stop=stop_event)
                tick(it["filename"])
                ok = res.returncode == 0 and part.is_file()
                return n, part if ok else None, length, eff, f"#{n} {err or 'nelze zpracovat'}"
            tick(it["filename"])
            if eff["reverse"] and it.get("media_type") == "video" and length > MAX_REVERSE_SEC + 0.05:
                notes.append(f"#{n} {it['filename']}: pozpátku jde nejvýš {MAX_REVERSE_SEC:.0f} s, záběr běží popředu")
            return n, part, length, eff, None

        notes: List[str] = []
        with ThreadPoolExecutor(max_workers=render_workers(quality)) as pool:
            results = sorted(pool.map(lambda a: render_one(*a), enumerate(items, start=1)), key=lambda r: r[0])

        if stop_event.is_set():
            raise InterruptedError("Render byl zastaven.")

        parts: List[Tuple[Path, float, Dict[str, Any]]] = []
        for _n, part, seg_len, eff, err in results:
            if err:
                skipped.append(err)
            if part is not None:
                parts.append((part, seg_len, eff))
        failed = sum(1 for r in results if r[4])
        if failed == len(results) or len(parts) != len(results):
            raise RuntimeError("Žádný záběr se nepodařilo zpracovat: " + "; ".join(skipped))

        need_mix = bool(music_info) or bool(valid_vos) or bool(ov_list) or bool(sub_cues)
        need_mix = need_mix or bool(settings["normalize_audio"])
        # Hotové video se vymění až celé: zastavený nebo nepovedený render nesmí zničit to předchozí
        part_out = out_path.with_name(out_path.stem + ".part.mp4")
        joined = (tmp / "joined.mp4") if need_mix else part_out
        try:
            total = _join_segments(
                ffmpeg, parts, joined, quality=quality, tmp=tmp, overlaps=[ov / fps for _n, ov in plan],
                fade_out=float(settings["fade_out_sec"]), fps=fps, stop=stop_event,
            )
        except BaseException:
            part_out.unlink(missing_ok=True)
            raise
        tick("přechody a spojení")

        mix_meta: Dict[str, Any] = {"graphics": None, "voiceovers": 0, "ducking": False}
        if need_mix:
            try:
                mix_meta = _final_mix_pass(
                    ffmpeg, joined, part_out.resolve(), total, size, settings,
                    music_info, valid_vos, ov_list, sub_cues, quality, tmp, stop=stop_event,
                )
            except BaseException:
                part_out.unlink(missing_ok=True)
                raise
        os.replace(part_out, out_path)
        tick("hotovo")

    split_count = sum(1 for it in items if len((it.get("effects") or {}).get("panels") or []) > 0)
    return {
        "path": str(out_path),
        "quality": quality,
        "duration_sec": round(total, 3),
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "aspect_ratio": settings["aspect_ratio"],
        "clips": len(parts) - failed,
        "split_clips": split_count,
        "skipped": skipped,
        "notes": notes,
        "music": music_info.get("name") if music_info else None,
        "audio_mode": music_info.get("audio_mode") if music_info else "original",
        "voiceovers": mix_meta["voiceovers"],
        "ducking": mix_meta["ducking"],
        "overlays": len(ov_list),
        "subtitles": "vypálené" if (sub_cues and mix_meta["graphics"]) else None,
        "subtitle_count": len(sub_cues),
        "encoder": "NVENC (GPU)" if nvenc_works(ffmpeg) else "x264 (CPU)",
    }


def render_path(config: FindexConfig, project: Dict[str, Any], quality: str = "final") -> Path:
    sub = "renders" if quality == "final" else "previews"
    suffix = "" if quality == "preview" else "_final"
    return config.data_path / "exports" / sub / f"{project['id']:03d}_{safe_filename(project['name'], 60)}{suffix}.mp4"


class RenderJob:
    """Render celého projektu na pozadí (finální MP4 v plné kvalitě i rychlý náhled)."""

    def __init__(self, config: FindexConfig, db: Any, default_quality: str = "final") -> None:
        self.config = config
        self.db = db
        self.default_quality = default_quality
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._state: Dict[str, Any] = self._blank()

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "quality": "final",
            "project_id": None,
            "done": 0,
            "total": 0,
            "current": "",
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def start(
        self,
        project: Dict[str, Any],
        quality: Optional[str] = None,
        height: Optional[int] = None,
        subtitles: bool = True,
        music: bool = True,
        voiceover: bool = True,
        overlays: bool = True,
    ) -> Dict[str, Any]:
        q = quality or self.default_quality
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Jiný render právě běží, počkejte prosím na dokončení.")
            self._state = self._blank()
            self._state.update(
                running=True,
                stage="working",
                quality=q,
                project_id=int(project["id"]),
                total=len(project.get("items") or []) + 2,
                started_at=time.time(),
            )
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run,
                args=(project, q, height, subtitles, music, voiceover, overlays),
                name=f"findex-render-{q}",
                daemon=True,
            )
            self._thread.start()
        return self.status()

    def wait(self, timeout: float = 3600.0) -> Dict[str, Any]:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=10)

    def _progress(self, ev: Dict[str, Any]) -> None:
        with self._lock:
            self._state.update(done=int(ev["done"]), total=int(ev["total"]), current=str(ev.get("current") or ""))

    def _run(
        self,
        project: Dict[str, Any],
        quality: str,
        height: Optional[int],
        subtitles: bool,
        music: bool,
        voiceover: bool,
        overlays: bool,
    ) -> None:
        try:
            out = render_path(self.config, project, quality=quality)
            res = render_project_video(
                self.config,
                self.db,
                project,
                out,
                quality=quality,
                height=height,
                subtitles=subtitles,
                music=music,
                voiceover=voiceover,
                overlays=overlays,
                progress=self._progress,
                stop_event=self._stop,
            )
            ep = "render.mp4" if quality == "final" else "preview.mp4"
            res["url"] = f"/api/projects/{project['id']}/{ep}?v={int(time.time())}"
            with self._lock:
                self._state.update(stage="done", result=res)
        except InterruptedError as exc:
            with self._lock:
                self._state.update(stage="stopped", error=str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Render videa selhal")
            with self._lock:
                self._state.update(stage="error", error=str(exc)[:400])
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["finished_at"] = time.time()


__all__ = [
    "DEFAULT_CLIP_EFFECTS",
    "DEFAULT_PROJECT_SETTINGS",
    "RenderJob",
    "VALID_ASPECT_RATIOS",
    "VALID_COLOR_PRESETS",
    "VALID_FIT_MODES",
    "VALID_FPS",
    "VALID_KEN_BURNS",
    "VALID_OVERLAY_POSITIONS",
    "VALID_OVERLAY_STYLES",
    "VALID_SUBTITLE_SOURCES",
    "VALID_SUBTITLE_STYLES",
    "VALID_TRANSITIONS",
    "build_ass_content",
    "clip_timeline_positions",
    "detect_face_focus",
    "face_crop_position",
    "frame_plan",
    "split_long_cues",
    "detect_face_crop_x",
    "effective_clip_length",
    "effective_project_duration",
    "normalize_clip_effects",
    "normalize_overlay",
    "normalize_panel",
    "normalize_project_settings",
    "normalize_voiceover",
    "nvenc_works",
    "probe_audio_duration",
    "render_path",
    "render_project_video",
    "resolve_canvas_size",
]
