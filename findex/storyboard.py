"""
„Jak to vypadá“ — obrázky a náhledy pro člověka i pro AI agenty (MCP).

- ``frame_image``      — přesný snímek z videa v daném čase (ffmpeg), u odpojeného disku nejbližší náhled.
- ``contact_sheet``    — mřížka snímků s popisky (výsledky hledání, průběh záběru, storyboard projektu).
- ``render_preview``   — rychlý náhledový MP4 složeného střihu v nízkém rozlišení (originály se jen čtou).
"""

from __future__ import annotations

import io
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

from findex.config import FindexConfig, resolve_media_abs_path
from findex.edit_export import resolve_item_path, safe_filename, sequence_size
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable

logger = logging.getLogger("findex.storyboard")

try:  # HEIC fotky z iPhonu
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - volitelné
    pass

MAX_SHEET_TILES = 48
PREVIEW_FPS = 25


def fmt_tc(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m:02d}:{s:04.1f}"


def plural(n: int, one: str, few: str, many: str) -> str:
    """Česky: 1 záběr, 2 záběry, 5 záběrů."""
    word = one if n == 1 else few if 2 <= n <= 4 else many
    return f"{n} {word}"


def _ffmpeg_or_none() -> Optional[str]:
    try:
        return find_ffmpeg_executable()
    except Exception:  # pragma: no cover
        return None


def _nearest_frame_thumb(db: Any, media_id: int, t: float) -> Optional[str]:
    row = db._get_conn().execute(
        """
        SELECT thumb_rel_path FROM video_frames
        WHERE media_id = ? AND thumb_rel_path IS NOT NULL
        ORDER BY ABS(timestamp_sec - ?) ASC LIMIT 1
        """,
        (int(media_id), float(t)),
    ).fetchone()
    return row["thumb_rel_path"] if row else None


def _open_thumb(config: FindexConfig, rel: Optional[str]) -> Optional[Image.Image]:
    if not rel:
        return None
    p = config.thumbs_dir / rel
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            return im.convert("RGB")
    except Exception:
        return None


def _ffmpeg_frame(ffmpeg: str, src: str, t: float, width: int) -> Optional[Image.Image]:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", src,
           "-frames:v", "1", "-vf", f"scale={int(width)}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-"]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
                             creationflags=CREATE_NO_WINDOW)
    except Exception as exc:
        logger.warning("ffmpeg snímek selhal: %s", exc)
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    try:
        return Image.open(io.BytesIO(res.stdout)).convert("RGB")
    except Exception:
        return None


def frame_image(config: FindexConfig, db: Any, media: Dict[str, Any], t: float = 0.0, width: int = 640,
                precise: bool = True) -> Tuple[Optional[Image.Image], str]:
    """
    Snímek média v čase ``t``. Vrací (obrázek, zdroj): "original" = přesně z originálu,
    "thumb" = nejbližší uložený náhled (1 FPS; disk může být odpojený), "" = nic.
    """
    width = max(64, min(int(width or 640), 1920))
    media_id = int(media.get("media_id") or media.get("id"))
    is_video = media.get("media_type") == "video"
    if precise:
        abs_path = resolve_media_abs_path(config, media["rel_path"], media.get("source_id"))
        if abs_path is not None:
            if is_video:
                ffmpeg = _ffmpeg_or_none()
                img = _ffmpeg_frame(ffmpeg, str(abs_path), t, width) if ffmpeg else None
                if img is not None:
                    return img, "original"
            else:
                try:
                    with Image.open(abs_path) as im:
                        im.draft("RGB", (width, width))
                        img = ImageOps.exif_transpose(im).convert("RGB")
                    img.thumbnail((width, width * 2))
                    return img, "original"
                except Exception as exc:
                    logger.debug("Fotku %s nelze otevřít: %s", abs_path, exc)
    rel = _nearest_frame_thumb(db, media_id, t) if is_video else None
    img = _open_thumb(config, rel or media.get("thumb_rel_path"))
    if img is not None:
        if img.width > width:
            img.thumbnail((width, width * 2))
        return img, "thumb"
    return None, ""


def image_to_jpeg(img: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _fit(img: Optional[Image.Image], w: int, h: int) -> Image.Image:
    tile = Image.new("RGB", (w, h), (24, 24, 28))
    if img is None:
        d = ImageDraw.Draw(tile)
        d.text((w // 2, h // 2), "bez náhledu", fill=(120, 120, 130), anchor="mm", font=_font(max(10, h // 10)))
        return tile
    im = img.copy()
    im.thumbnail((w, h))
    tile.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return tile


def contact_sheet(tiles: Sequence[Tuple[Optional[Image.Image], str]], cols: int = 4, tile_w: int = 320,
                  title: str = "") -> Image.Image:
    """Mřížka snímků; pod každým popisek (číslo, soubor, čas…)."""
    tiles = list(tiles)[:MAX_SHEET_TILES]
    cols = max(1, min(int(cols or 4), 8, max(1, len(tiles))))
    tile_w = max(96, min(int(tile_w or 320), 640))
    tile_h = int(tile_w * 9 / 16)
    label_h = max(16, tile_w // 11)
    title_h = label_h + 10 if title else 0
    gap = 6
    rows = max(1, (len(tiles) + cols - 1) // cols)
    W = cols * tile_w + (cols + 1) * gap
    H = title_h + rows * (tile_h + label_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(sheet)
    font = _font(max(10, label_h - 5))
    if title:
        d.text((gap, gap), title, fill=(235, 235, 240), font=_font(max(11, label_h - 2)))
    for i, (img, label) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = gap + c * (tile_w + gap)
        y = title_h + gap + r * (tile_h + label_h + gap)
        if img is None and not label:
            continue  # výplň řádku (např. u fotky ve storyboardu)
        sheet.paste(_fit(img, tile_w, tile_h), (x, y))
        text = str(label)
        while text and d.textlength(text, font=font) > tile_w - 4:
            text = text[:-2] + "…" if len(text) > 2 else ""
        d.text((x + 2, y + tile_h + 2), text, fill=(210, 210, 218), font=font)
    return sheet


def sample_times(start: float, end: float, count: int) -> List[float]:
    count = max(1, min(int(count), MAX_SHEET_TILES))
    if end <= start:
        return [round(max(0.0, start), 3)]
    step = (end - start) / count
    return [round(start + step * (i + 0.5), 3) for i in range(count)]


def project_storyboard(config: FindexConfig, db: Any, project: Dict[str, Any], per_clip: int = 3,
                       tile_w: int = 240, precise: bool = True) -> Image.Image:
    """Každý záběr = jeden řádek: snímky ze začátku, středu a konce (podle in/out)."""
    per_clip = max(1, min(int(per_clip or 3), 6))
    items = project.get("items") or []
    max_items = max(1, MAX_SHEET_TILES // per_clip)
    tiles: List[Tuple[Optional[Image.Image], str]] = []
    for n, it in enumerate(items[:max_items], start=1):
        t_in, t_out = float(it["in_sec"]), float(it["out_sec"])
        if it.get("media_type") == "video" and per_clip > 1:
            edge = min(0.15, (t_out - t_in) / 4)
            times = [t_in + edge + (t_out - t_in - 2 * edge) * k / (per_clip - 1) for k in range(per_clip)]
        else:
            times = [t_in + (t_out - t_in) / 2] * (1 if it.get("media_type") != "video" else per_clip)
        for k, t in enumerate(times):
            img, _src = frame_image(config, db, it, t, tile_w, precise=precise)
            if it.get("media_type") != "video":
                label = f"#{n} {it['filename']} (fotka {float(it['length_sec']):.1f} s)"
            else:
                label = f"#{n} {fmt_tc(t)} {it['filename']}" if k == 0 else fmt_tc(t)
            tiles.append((img, label))
        while it.get("media_type") != "video" and len(tiles) % per_clip:
            tiles.append((None, ""))
    title = f"{project.get('name', '')} — {plural(len(items), 'záběr', 'záběry', 'záběrů')}, {fmt_tc(project.get('total_sec') or 0)}"
    if len(items) > max_items:
        title += f" (zobrazeno prvních {max_items})"
    return contact_sheet(tiles, cols=per_clip, tile_w=tile_w, title=title)


# --- Náhledové video složeného střihu ---


def _has_audio(ffmpeg: str, src: str) -> bool:
    try:
        res = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", src], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=60,
                             creationflags=CREATE_NO_WINDOW)
    except Exception:
        return False
    return " Audio:" in (res.stderr or "")


def preview_size(items: List[Dict[str, Any]], height: int) -> Tuple[int, int]:
    w, h = sequence_size(items)
    height = max(144, min(int(height or 360), 1080))
    if h > w:  # na výšku (Reels / TikTok) — omezit delší stranu
        out_h = height * 16 // 9
        out_w = out_h * w // h
    else:
        out_h = height
        out_w = out_h * w // h
    return out_w // 2 * 2, out_h // 2 * 2


def _segment_command(ffmpeg: str, it: Dict[str, Any], src: str, dst: str, size: Tuple[int, int], audio: bool) -> List[str]:
    w, h = size
    length = max(0.1, float(it["length_sec"]))
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
          f"setsar=1,fps={PREVIEW_FPS},format=yuv420p")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if it.get("media_type") == "photo":
        cmd += ["-loop", "1", "-t", f"{length:.3f}", "-i", src]
    else:
        cmd += ["-ss", f"{float(it['in_sec']):.3f}", "-t", f"{length:.3f}", "-i", src]
    if not audio:
        cmd += ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-map", "0:v:0", "-map", "0:a:0" if audio else "1:a:0", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac", "-b:a", "96k",
            "-ar", "48000", "-ac", "2", "-t", f"{length:.3f}", "-shortest", "-movflags", "+faststart", dst]
    return cmd


def render_preview(config: FindexConfig, project: Dict[str, Any], out_path: Path, height: int = 360) -> Dict[str, Any]:
    """
    Složí všechny záběry projektu za sebou do jednoho MP4 (nízké rozlišení, rychlé).
    Záběry z odpojeného disku vynechá a vrátí je v ``skipped``.
    """
    ffmpeg = _ffmpeg_or_none()
    if not ffmpeg:
        raise RuntimeError("Nenašel jsem ffmpeg — náhled střihu nejde vytvořit.")
    items = list(project.get("items") or [])
    if not items:
        raise ValueError("Projekt je prázdný.")
    size = preview_size(items, height)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skipped: List[str] = []
    total = 0.0
    with tempfile.TemporaryDirectory(prefix="findex_preview_") as tmp:
        parts: List[Path] = []
        for n, it in enumerate(items, start=1):
            src, exists = resolve_item_path(config, it)
            if not exists:
                skipped.append(f"#{n} {it['filename']}: disk není připojený")
                continue
            part = Path(tmp) / f"{n:04d}.mp4"
            audio = it.get("media_type") == "video" and _has_audio(ffmpeg, src)
            res = subprocess.run(_segment_command(ffmpeg, it, src, str(part), size, audio), stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                 timeout=1800, creationflags=CREATE_NO_WINDOW)
            if res.returncode != 0 or not part.is_file() or part.stat().st_size == 0:
                err = (res.stderr or "ffmpeg selhal").strip().splitlines()
                skipped.append(f"#{n} {it['filename']}: {err[-1][:160] if err else 'ffmpeg selhal'}")
                continue
            parts.append(part)
            total += float(it["length_sec"])
        if not parts:
            raise RuntimeError("Žádný záběr se nepodařilo zpracovat: " + "; ".join(skipped))
        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        res = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "concat",
                              "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out_path)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                             errors="replace", timeout=1800, creationflags=CREATE_NO_WINDOW)
        if res.returncode != 0 or not out_path.is_file():
            raise RuntimeError((res.stderr or "ffmpeg selhal při spojování").strip()[-300:])
    return {
        "path": str(out_path),
        "duration_sec": round(total, 3),
        "width": size[0],
        "height": size[1],
        "clips": len(parts),
        "skipped": skipped,
    }


def preview_path(config: FindexConfig, project: Dict[str, Any]) -> Path:
    return config.data_path / "exports" / "previews" / f"{project['id']:03d}_{safe_filename(project['name'], 60)}.mp4"


__all__ = [
    "contact_sheet",
    "fmt_tc",
    "frame_image",
    "image_to_jpeg",
    "preview_path",
    "project_storyboard",
    "render_preview",
    "sample_times",
]
