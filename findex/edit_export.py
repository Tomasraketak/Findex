"""
Export projektu střihu (vybrané záběry s in/out) pro střihové programy.

- ``xmeml`` (Final Cut Pro 7 XML) — otevře Adobe Premiere Pro (Soubor → Importovat) i DaVinci Resolve
  (File → Import → Timeline). Na časové ose jsou záběry za sebou se správnými body in/out, odkazují
  přímo na originály na disku (nic se nekopíruje).
- CSV seznam záběrů (cesta, začátek, konec, poznámka) — pro ruční práci nebo tabulku.
- Vyřezání záběrů do složky pomocí ffmpeg — samostatné soubory, které vezme každý program (i CapCut).
  Originály se jen čtou.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote
from xml.sax.saxutils import escape

from findex.config import FindexConfig, resolve_media_abs_path
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable

logger = logging.getLogger("findex.edit_export")

STANDARD_RATES = (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)
PHOTO_DEFAULT_SEC = 3.0


# --- Pomocné převody ---


def snap_rate(fps: Optional[float]) -> float:
    """
    Změřené fps → přesná frekvence souboru: 25.02 → 25, 29.96 → 29.97, 119.88 → 119.88, 120.1 → 120.
    Zpomalené záběry z mobilu (120/240 fps) zůstanou, aby in/out seděly na snímek.
    """
    if not fps or fps <= 0:
        return 25.0
    f = float(fps)
    near = min(STANDARD_RATES, key=lambda r: abs(r - f))
    if abs(near - f) <= 0.15:
        return near
    for whole in (round(f), round(f * 1001 / 1000)):
        ntsc = whole * 1000 / 1001
        if abs(ntsc - f) <= 0.02 and abs(ntsc - whole) > 0.01:
            return round(ntsc, 3)
    return float(round(f))


def seq_rate_of(fps: float) -> float:
    """Časová osa potřebuje standardní frekvenci (120 fps záběr → osa 60)."""
    if fps <= 60.5:
        near = min(STANDARD_RATES, key=lambda r: abs(r - fps))
        return near if abs(near - fps) <= 1.0 else 25.0
    return 59.94 if abs(fps / 2 - 59.94) < 0.02 or abs(fps / 4 - 59.94) < 0.02 else 60.0


def rate_xml(fps: float) -> Tuple[int, bool]:
    """(timebase, ntsc) podle FCP7 XML: 29.97 → (30, TRUE)."""
    ntsc = abs(fps - round(fps)) > 0.01
    return int(round(fps)), ntsc


def frames(sec: float, fps: float) -> int:
    return int(round(max(0.0, float(sec)) * fps))


def timecode(sec: float, fps: float) -> str:
    base = int(round(fps))
    total = frames(sec, base)
    f = total % base
    s_total = total // base
    return f"{s_total // 3600:02d}:{(s_total // 60) % 60:02d}:{s_total % 60:02d}:{f:02d}"


def path_to_url(path: str) -> str:
    """Cesta → file://localhost/E:/Fotky/a%20b.mp4 (tak ji čte Premiere i Resolve)."""
    p = str(path).replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    return "file://localhost" + quote(p, safe="/:")


def safe_filename(name: str, max_len: int = 80) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return (clean or "zaber")[:max_len]


def resolve_item_path(config: FindexConfig, item: Dict[str, Any]) -> Tuple[str, bool]:
    """Absolutní cesta k originálu; i u odpojeného disku vrátí očekávanou cestu (bool = existuje)."""
    found = resolve_media_abs_path(config, item["rel_path"], item.get("source_id"))
    if found is not None:
        return str(found), True
    src = config.get_source(item.get("source_id")) or {}
    root = str(src.get("root") or "")
    rel = str(item["rel_path"]).replace("/", os.sep)
    return (os.path.join(root, rel) if root else rel), False


def sequence_rate(items: List[Dict[str, Any]]) -> float:
    rates = [snap_rate(it.get("fps")) for it in items if it.get("media_type") == "video" and it.get("fps")]
    if not rates:
        return 25.0
    return seq_rate_of(Counter(rates).most_common(1)[0][0])


def sequence_size(items: List[Dict[str, Any]]) -> Tuple[int, int]:
    sizes = [(int(it["width"]), int(it["height"])) for it in items
             if it.get("media_type") == "video" and it.get("width") and it.get("height")]
    if not sizes:
        return 1920, 1080
    return Counter(sizes).most_common(1)[0][0]


# --- FCP7 XML (Premiere Pro, DaVinci Resolve) ---


def _rate_el(fps: float, indent: str) -> str:
    tb, ntsc = rate_xml(fps)
    return f"{indent}<rate><timebase>{tb}</timebase><ntsc>{'TRUE' if ntsc else 'FALSE'}</ntsc></rate>\n"


def _note_with_speed(it: Dict[str, Any]) -> str:
    """Rychlost se do XML nepřenáší (programy ji čtou různě), tak aspoň napsat, co u záběru nastavit."""
    note = str(it.get("note") or "").strip()
    speed = float((it.get("effects") or {}).get("speed") or 1.0)
    if it.get("media_type") == "photo" or abs(speed - 1.0) < 0.005:
        return note
    return f"{note} · rychlost {speed * 100:.0f} %".strip(" ·")


def build_xmeml(project: Dict[str, Any], config: FindexConfig) -> str:
    items = [it for it in project["items"] if it.get("length_sec", 0) > 0]
    seq_fps = sequence_rate(items)
    seq_w, seq_h = sequence_size(items)
    name = escape(project["name"])

    video_clips: List[str] = []
    audio_clips: List[str] = []
    file_ids: Dict[str, str] = {}
    pos = 0
    for n, it in enumerate(items, start=1):
        path, _ = resolve_item_path(config, it)
        is_photo = it.get("media_type") == "photo"
        clip_fps = seq_fps if is_photo else snap_rate(it.get("fps"))
        length = float(it["length_sec"])
        seq_len = max(1, frames(length, seq_fps))
        start, end = pos, pos + seq_len
        pos = end
        c_in = 0 if is_photo else frames(it["in_sec"], clip_fps)
        c_out = c_in + max(1, frames(length, clip_fps))
        file_dur = c_out if is_photo else max(c_out, frames(it.get("duration_sec") or 0, clip_fps))
        clip_name = escape(it["filename"])

        key = path
        if key in file_ids:
            file_el = f'          <file id="{file_ids[key]}"/>\n'
        else:
            fid = f"file-{len(file_ids) + 1}"
            file_ids[key] = fid
            w = int(it.get("width") or seq_w)
            h = int(it.get("height") or seq_h)
            audio_media = "" if is_photo else (
                "              <audio><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate>"
                "</samplecharacteristics><channelcount>2</channelcount></audio>\n"
            )
            file_el = (
                f'          <file id="{fid}">\n'
                f"            <name>{clip_name}</name>\n"
                f"            <pathurl>{escape(path_to_url(path))}</pathurl>\n"
                + _rate_el(clip_fps, "            ")
                + f"            <duration>{file_dur}</duration>\n"
                "            <media>\n"
                "              <video><samplecharacteristics>\n"
                + _rate_el(clip_fps, "                ")
                + f"                <width>{w}</width><height>{h}</height>\n"
                "                <pixelaspectratio>square</pixelaspectratio>\n"
                "              </samplecharacteristics></video>\n"
                + audio_media
                + "            </media>\n"
                "          </file>\n"
            )
        note = escape(_note_with_speed(it))
        common = (
            f"          <name>{clip_name}</name>\n"
            "          <enabled>TRUE</enabled>\n"
            f"          <duration>{file_dur}</duration>\n"
            + _rate_el(clip_fps, "          ")
            + f"          <start>{start}</start>\n          <end>{end}</end>\n"
            f"          <in>{c_in}</in>\n          <out>{c_out}</out>\n"
        )
        comments = f"          <comments><mastercomment1>{note}</mastercomment1></comments>\n" if note else ""
        video_clips.append(
            f'        <clipitem id="clipitem-v{n}">\n'
            + common
            + ("          <stillframe>TRUE</stillframe>\n" if is_photo else "")
            + file_el
            + comments
            + "        </clipitem>\n"
        )
        if not is_photo:
            audio_clips.append(
                f'        <clipitem id="clipitem-a{n}">\n'
                + common
                + f'          <file id="{file_ids[key]}"/>\n'
                "          <sourcetrack><mediatype>audio</mediatype><trackindex>1</trackindex></sourcetrack>\n"
                "        </clipitem>\n"
            )

    music = project.get("music") or None
    music_track = ""
    if music and music.get("path") and pos > 0:
        an = music.get("analysis") or {}
        m_dur_sec = float(an.get("duration") or 0.0)
        m_off = frames(float(music.get("offset_sec") or 0.0), seq_fps)
        m_total = frames(m_dur_sec, seq_fps) if m_dur_sec else pos + m_off
        m_len = max(1, min(pos, m_total - m_off))
        m_name = escape(str(music.get("name") or "hudba"))
        music_track = (
            "        <track>\n"
            '        <clipitem id="clipitem-music">\n'
            f"          <name>{m_name}</name>\n"
            "          <enabled>TRUE</enabled>\n"
            f"          <duration>{m_total}</duration>\n"
            + _rate_el(seq_fps, "          ")
            + f"          <start>0</start>\n          <end>{m_len}</end>\n"
            f"          <in>{m_off}</in>\n          <out>{m_off + m_len}</out>\n"
            '          <file id="file-music">\n'
            f"            <name>{m_name}</name>\n"
            f"            <pathurl>{escape(path_to_url(str(music['path'])))}</pathurl>\n"
            + _rate_el(seq_fps, "            ")
            + f"            <duration>{m_total}</duration>\n"
            "            <media><audio><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate>"
            "</samplecharacteristics><channelcount>2</channelcount></audio></media>\n"
            "          </file>\n"
            "          <sourcetrack><mediatype>audio</mediatype><trackindex>1</trackindex></sourcetrack>\n"
            "        </clipitem>\n"
            "        </track>\n"
        )
        if str(music.get("audio_mode") or "music") == "music":
            # „Jen hudba“: zvuk záběrů zůstane na ose, ale vypnutý
            audio_clips = [c.replace("<enabled>TRUE</enabled>", "<enabled>FALSE</enabled>", 1) for c in audio_clips]

    tc_rate = _rate_el(seq_fps, "      ")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE xmeml>\n"
        '<xmeml version="4">\n'
        '  <sequence id="sequence-1">\n'
        f"    <name>{name}</name>\n"
        f"    <duration>{pos}</duration>\n"
        + _rate_el(seq_fps, "    ")
        + "    <timecode>\n"
        + tc_rate
        + "      <string>00:00:00:00</string><frame>0</frame><displayformat>NDF</displayformat>\n"
        "    </timecode>\n"
        "    <media>\n"
        "      <video>\n"
        "        <format><samplecharacteristics>\n"
        + _rate_el(seq_fps, "          ")
        + f"          <width>{seq_w}</width><height>{seq_h}</height>\n"
        "          <pixelaspectratio>square</pixelaspectratio>\n"
        "        </samplecharacteristics></format>\n"
        "        <track>\n"
        + "".join(video_clips)
        + "        </track>\n"
        "      </video>\n"
        "      <audio>\n"
        "        <track>\n"
        + "".join(audio_clips)
        + "        </track>\n"
        + music_track
        + "      </audio>\n"
        "    </media>\n"
        "  </sequence>\n"
        "</xmeml>\n"
    )


# --- CSV seznam záběrů ---


def build_csv(project: Dict[str, Any], config: FindexConfig) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(["#", "Soubor", "Cesta", "Začátek (s)", "Konec (s)", "Délka (s)", "Začátek TC", "Konec TC", "Poznámka", "Disk připojen"])
    for n, it in enumerate(project["items"], start=1):
        path, exists = resolve_item_path(config, it)
        fps = snap_rate(it.get("fps"))
        w.writerow([
            n, it["filename"], path,
            f"{it['in_sec']:.2f}".replace(".", ","), f"{it['out_sec']:.2f}".replace(".", ","),
            f"{it['length_sec']:.2f}".replace(".", ","),
            timecode(it["in_sec"], fps), timecode(it["out_sec"], fps),
            _note_with_speed(it), "ano" if exists else "ne",
        ])
    # BOM, aby Excel správně ukázal češtinu
    return "\ufeff" + buf.getvalue()


# --- Vyřezání záběrů pomocí ffmpeg (úloha na pozadí) ---


def ffmpeg_cut_command(ffmpeg: str, src: str, dst: str, t_in: float, length: float, precise: bool) -> List[str]:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{t_in:.3f}", "-i", src, "-t", f"{length:.3f}"]
    if precise:
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-avoid_negative_ts", "make_zero"]
    return cmd + [dst]


class ClipExportJob:
    """Jedna úloha vyřezávání najednou; stav pro UI přes ``status()``."""

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._state: Dict[str, Any] = {"running": False, "done": 0, "total": 0, "errors": [], "out_dir": None,
                                       "current": None, "project_id": None, "finished_at": None}

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            st["errors"] = list(self._state["errors"])
        st["running"] = self.is_running
        st["ffmpeg_available"] = bool(find_ffmpeg_executable())
        return st

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def start(self, project: Dict[str, Any], out_dir: Path, precise: bool,
              on_done: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        if self.is_running:
            raise RuntimeError("Vyřezávání už běží.")
        ffmpeg = find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("Nenašel jsem ffmpeg — vyřezání záběrů není dostupné.")
        out_dir.mkdir(parents=True, exist_ok=True)
        items = list(project["items"])
        self._stop.clear()
        with self._lock:
            self._state = {"running": True, "done": 0, "total": len(items), "errors": [], "out_dir": str(out_dir),
                           "current": None, "project_id": project["id"], "finished_at": None, "precise": precise}

        def _run() -> None:
            for n, it in enumerate(items, start=1):
                if self._stop.is_set():
                    break
                with self._lock:
                    self._state["current"] = it["filename"]
                try:
                    self._cut_one(ffmpeg, it, n, out_dir, precise)
                except Exception as exc:  # noqa: BLE001 — chyba jednoho záběru nesmí zastavit ostatní
                    logger.warning("Vyřezání %s selhalo: %s", it["filename"], exc)
                    with self._lock:
                        self._state["errors"].append(f"{n}. {it['filename']}: {exc}")
                with self._lock:
                    self._state["done"] = n
            with self._lock:
                self._state["current"] = None
                self._state["finished_at"] = time.time()
                self._state["stopped"] = self._stop.is_set()
            if on_done:
                on_done(self.status())

        self._thread = threading.Thread(target=_run, name="findex-clip-export", daemon=True)
        self._thread.start()
        return self.status()

    def _cut_one(self, ffmpeg: str, it: Dict[str, Any], n: int, out_dir: Path, precise: bool) -> None:
        src, exists = resolve_item_path(self.config, it)
        if not exists:
            raise RuntimeError("disk se souborem není připojený")
        stem, ext = os.path.splitext(it["filename"])
        mm, ss = divmod(int(it["in_sec"]), 60)
        base = f"{n:03d}_{safe_filename(stem, 60)}"
        if it.get("media_type") == "photo":
            shutil.copy2(src, out_dir / f"{base}{ext}")
            return
        out_ext = ".mp4" if precise else (ext or ".mp4")
        dst = out_dir / f"{base}_{mm:02d}m{ss:02d}s{out_ext}"
        cmd = ffmpeg_cut_command(ffmpeg, src, str(dst), float(it["in_sec"]),
                                 max(0.1, float(it["out_sec"]) - float(it["in_sec"])), precise)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                             errors="replace", creationflags=CREATE_NO_WINDOW, timeout=3600)
        if res.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError((res.stderr or "ffmpeg selhal").strip().splitlines()[-1][:200])
