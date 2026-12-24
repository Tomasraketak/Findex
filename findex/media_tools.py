"""
Zvuk z videa a stahování z YouTube (převzato z AudioExtracteru).

- ``extract``  — vytáhne zvukovou stopu z videa (z archivu nebo odkudkoli z disku) do MP3, M4A, WAV…
- ``download`` — stáhne video, nebo jen jeho zvuk, z YouTube přes ``yt-dlp``.

Originály se jen čtou a do složek s archivem se nezapisuje. Pracuje se v dočasné podsložce cíle a teprve hotový
soubor se přesune pod konečné jméno: přerušení po sobě nic nenechá a existující soubor se nikdy nepřepíše.
Stahování je jediná část Findexu, která kvůli obsahu sahá na internet — a jen když o ni uživatel (nebo jeho AI) požádá.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from findex.config import FindexConfig, source_statuses
from findex.edit_export import safe_filename
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable

logger = logging.getLogger(__name__)

# Formát → parametry kodeku a jestli u něj dává smysl datový tok
AUDIO_CODECS: Dict[str, Tuple[List[str], bool]] = {
    "mp3": (["-c:a", "libmp3lame"], True),
    "m4a": (["-c:a", "aac"], True),
    "aac": (["-c:a", "aac"], True),
    "wav": (["-c:a", "pcm_s16le"], False),
    "flac": (["-c:a", "flac"], False),
    "ogg": (["-c:a", "libvorbis"], True),
    "opus": (["-c:a", "libopus"], True),
}
AUDIO_FORMATS = tuple(AUDIO_CODECS)
VIDEO_FORMATS = ("mp4", "mov", "mkv", "webm")
YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")

Progress = Callable[[float, str], None]


class MediaToolError(RuntimeError):
    """Chyba s českým textem pro uživatele."""


class ToolBusyError(MediaToolError):
    pass


class _Stopped(Exception):
    pass


# --- Kam ukládat ---


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _in_archive(cfg: FindexConfig, folder: Path) -> bool:
    roots = [r for src, st in source_statuses(cfg) for r in (src.get("root"), st.resolved_path) if r]
    return any(_inside(folder, Path(str(r))) for r in roots)


def default_output_dir(cfg: FindexConfig) -> Path:
    """Naposledy zvolená složka, jinak ``Stažené soubory/Findex``, jinak ``data/exports``."""
    downloads = Path.home() / "Downloads"
    wanted = [Path(cfg.media_tools_dir)] if cfg.media_tools_dir else []
    if downloads.is_dir():
        wanted.append(downloads / "Findex")
    for folder in wanted:
        if folder.is_absolute() and not _in_archive(cfg, folder):
            return folder
    return cfg.data_path / "exports"


def resolve_output_dir(cfg: FindexConfig, raw: str) -> Path:
    raw = (raw or "").strip().strip('"')
    if not raw:
        return default_output_dir(cfg)
    folder = Path(raw)
    if not folder.is_absolute():
        raise MediaToolError("Zadejte celou cestu ke složce (např. D:\\Hudba).")
    if _in_archive(cfg, folder):
        raise MediaToolError("Do složky s archivem Findex nezapisuje — vyberte jinou složku.")
    return folder


def _publish(tmp_file: Path, folder: Path, stem: str) -> Path:
    """Přesune hotový soubor pod volné jméno; stávající soubor nikdy nepřepíše."""
    n = 1
    while True:
        dest = folder / f"{stem}{f' ({n})' if n > 1 else ''}{tmp_file.suffix}"
        try:
            dest.open("xb").close()  # zabrat jméno, ať ho nevezme souběžná úloha
        except FileExistsError:
            n += 1
            continue
        try:
            os.replace(tmp_file, dest)
        except OSError:
            dest.unlink(missing_ok=True)
            raise
        return dest


# --- ffmpeg ---


def _ffmpeg() -> str:
    exe = find_ffmpeg_executable()
    if not exe:
        raise MediaToolError("Nenašel jsem ffmpeg — spusťte setup.bat, doinstaluje ho.")
    return exe


def probe(path: Path) -> Dict[str, Any]:
    """Délka a jestli má soubor zvukovou stopu (přibalený ffmpeg nemá ffprobe)."""
    res = subprocess.run([_ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                         creationflags=CREATE_NO_WINDOW, timeout=60)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    return {"duration_sec": dur, "has_audio": bool(re.search(r"Stream #.*Audio:", res.stderr))}


def audio_command(ffmpeg: str, src: str, dst: str, fmt: str, bitrate: int = 192, start: Optional[float] = None,
                  length: Optional[float] = None, normalize: bool = False) -> List[str]:
    codec, lossy = AUDIO_CODECS[fmt]
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-progress", "pipe:1", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-map", "0:a:0", "-vn", "-sn", "-dn", *codec]
    if lossy:
        cmd += ["-b:a", f"{int(bitrate)}k"]
    if normalize:
        # loudnorm vnitřně převzorkuje na 192 kHz → vrátit běžných 48 kHz
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000"]
    return cmd + [dst]


def _run_ffmpeg(cmd: List[str], total_sec: float, progress: Progress, stop: threading.Event) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", creationflags=CREATE_NO_WINDOW)
    tail: deque = deque(maxlen=8)
    try:
        for line in proc.stdout or ():
            if stop.is_set():
                raise _Stopped()
            key, eq, val = line.strip().partition("=")
            if eq and re.fullmatch(r"[a-z0-9_]+", key):
                if key == "out_time_us" and val.isdigit() and total_sec > 0:
                    progress(min(1.0, int(val) / 1e6 / total_sec), "Ukládám zvuk")
            elif line.strip():
                tail.append(line.strip())
        if proc.wait() != 0:
            raise MediaToolError("Převod zvuku selhal: " + (tail[-1][:300] if tail else f"ffmpeg skončil s kódem {proc.returncode}"))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout:
            proc.stdout.close()


def _check_audio_options(fmt: str, bitrate: int) -> None:
    if fmt not in AUDIO_CODECS:
        raise MediaToolError(f"Formát zvuku musí být jeden z: {', '.join(AUDIO_FORMATS)}.")
    if not 32 <= int(bitrate) <= 320:
        raise MediaToolError("Datový tok zvuku musí být 32 až 320 kb/s.")


# --- YouTube ---


def check_youtube_url(raw: str) -> str:
    """Pustí jen odkazy na YouTube (yt-dlp by jinak otevřel jakoukoli adresu včetně místní sítě)."""
    url = (raw or "").strip()
    if url and "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        parts, host = None, ""
    if not parts or parts.scheme not in ("http", "https") or not any(host == h or host.endswith("." + h) for h in YOUTUBE_HOSTS):
        raise MediaToolError("Tohle není odkaz na YouTube (čekám třeba https://www.youtube.com/watch?v=… nebo https://youtu.be/…).")
    return url


def format_options(fmt: str, max_height: Optional[int]) -> Dict[str, Any]:
    """Výběr stop pro yt-dlp. ``max_height`` je kratší strana, takže 1080 platí i pro Shorts na výšku."""
    if fmt in AUDIO_CODECS:
        return {"format": "bestaudio[ext=m4a]/bestaudio/best" if fmt in ("m4a", "aac") else "bestaudio/best"}
    # Rozlišení má přednost, při shodě H.264 + AAC: to otevře každý střihový program
    opts: Dict[str, Any] = {
        "format": "bv*+ba/b",
        "format_sort": [f"res:{int(max_height)}" if max_height else "res", "fps", "vcodec:h264", "acodec:m4a"],
        "merge_output_format": fmt,
        # Když stopy nebylo potřeba spojovat, dostane soubor správný kontejner tady
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": fmt}],
    }
    if fmt == "mov":  # do MOV jde bez překódování jen H.264 (YouTube ho má do 1080p)
        opts["format"] = "bv*[vcodec^=avc1]+ba[acodec^=mp4a]/b[vcodec^=avc1]"
    elif fmt == "webm":
        opts["format"] = "bv*[ext=webm]+ba[ext=webm]/b[ext=webm]"
        opts["format_sort"] = opts["format_sort"][:2]
    return opts


def _yt_dlp() -> Any:
    try:
        import yt_dlp
    except ImportError as exc:
        raise MediaToolError("Chybí balíček yt-dlp — spusťte setup.bat, doinstaluje ho.") from exc
    return yt_dlp


class _YtLogger:
    """Hlášky yt-dlp jen do logu (nic na konzoli)."""

    def debug(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)

    info = debug

    def warning(self, msg: str) -> None:
        logger.info("yt-dlp: %s", msg)

    error = warning


def _yt_error(exc: Exception) -> MediaToolError:
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip()
    msg = re.sub(r"^ERROR:\s*", "", msg)
    low = msg.lower()
    if "not a bot" in low:
        hint = "YouTube chce ověřit, že nejste robot. Zkuste to později nebo z jiné sítě (bez VPN)."
    elif "private video" in low or "sign in" in low or "members-only" in low:
        hint = "Video je soukromé nebo vyžaduje přihlášení."
    elif "requested format is not available" in low:
        hint = "Video v tomhle formátu na YouTube není — zkuste mp4 nebo mkv."
    elif "video unavailable" in low or "not available" in low:
        hint = "Video na YouTube není dostupné."
    elif "getaddrinfo" in low or "name resolution" in low or "timed out" in low or "failed to resolve" in low:
        hint = "Nejde se připojit k YouTube — zkontrolujte internet."
    else:
        hint = "Stažení z YouTube selhalo. YouTube se často mění; pomáhá aktualizace: .venv\\Scripts\\pip install -U \"yt-dlp[default,deno]\"."
    return MediaToolError(f"{hint} ({msg.splitlines()[0][:220] if msg else type(exc).__name__})")


def _yt_info(ydl: Any, url: str) -> Dict[str, Any]:
    """Nezpracované údaje o jednom videu; playlist, kanál a živé vysílání odmítne dřív, než by se začaly stahovat."""
    info = ydl.extract_info(url, download=False, process=False) or {}
    for _ in range(4):
        if info.get("_type") not in ("url", "url_transparent"):
            break
        info = ydl.extract_info(info["url"], download=False, process=False, ie_key=info.get("ie_key")) or {}
    if info.get("_type", "video") != "video" or not info:
        raise MediaToolError("Odkaz vede na playlist nebo kanál — vložte odkaz na jedno video.")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise MediaToolError("Živé vysílání stáhnout nejde — počkejte, až skončí.")
    return info


def _yt_options(**extra: Any) -> Dict[str, Any]:
    return {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, "logger": _YtLogger(),
            "socket_timeout": 30, "cachedir": False, **extra}


def _info_summary(info: Dict[str, Any]) -> Dict[str, Any]:
    heights = {min(int(f["height"]), int(f.get("width") or f["height"])) for f in info.get("formats") or []
               if f.get("height") and f.get("vcodec") != "none"}
    return {"title": info.get("title") or "video", "uploader": info.get("uploader") or info.get("channel") or "",
            "duration_sec": float(info.get("duration") or 0), "heights": sorted(heights, reverse=True),
            "url": info.get("webpage_url") or ""}


def youtube_info(raw_url: str) -> Dict[str, Any]:
    """Název, kanál, délka a dostupná rozlišení — bez stahování."""
    url = check_youtube_url(raw_url)
    yt = _yt_dlp()
    try:
        with yt.YoutubeDL(_yt_options()) as ydl:
            return _info_summary(_yt_info(ydl, url))
    except MediaToolError:
        raise
    except Exception as exc:  # noqa: BLE001 — yt-dlp hází různé typy podle místa selhání
        raise _yt_error(exc) from exc


# --- Úlohy na pozadí ---


class MediaToolJob:
    """Jedna úloha najednou; stav pro UI i MCP přes ``status()``."""

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._job_id = 0
        self._state: Dict[str, Any] = {"running": False, "stage": "idle", "job_id": 0}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _progress(self, frac: float, text: str) -> None:
        with self._lock:
            self._state.update(done=int(max(0.0, min(1.0, frac)) * 100), current=text)

    def _launch(self, title: str, out_dir: Path, work: Callable[[Path], Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise ToolBusyError("Předchozí úloha ještě běží — počkejte, nebo ji zastavte.")
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                tmp = Path(tempfile.mkdtemp(prefix=".findex_", dir=out_dir))
            except OSError as exc:
                raise MediaToolError(f"Do složky {out_dir} nejde zapisovat: {exc.strerror or exc}") from exc
            self._stop.clear()
            self._job_id += 1
            self._state = {"running": True, "stage": "running", "job_id": self._job_id, "title": title, "done": 0,
                           "total": 100, "current": "Začínám", "out_dir": str(out_dir), "result": None, "error": None}

        def run() -> None:
            end: Dict[str, Any]
            try:
                end = {"stage": "done", "done": 100, "result": work(tmp)}
            except _Stopped:
                end = {"stage": "stopped"}
            except MediaToolError as exc:
                end = {"stage": "error", "error": str(exc)}
            except Exception as exc:  # noqa: BLE001
                logger.exception("Úloha „%s“ selhala", title)
                end = {"stage": "error", "error": str(exc) or type(exc).__name__}
            shutil.rmtree(tmp, ignore_errors=True)
            with self._lock:
                self._state.update(end, running=False, current="", finished_at=time.time())

        self._thread = threading.Thread(target=run, name="findex-media-tool", daemon=True)
        self._thread.start()
        return self.status()

    def _result(self, path: Path, duration: float, **extra: Any) -> Dict[str, Any]:
        return {"path": str(path), "filename": path.name, "size_bytes": path.stat().st_size,
                "duration_sec": round(duration, 2), **extra}

    def extract(self, src: Path, out_dir: Path, fmt: str = "mp3", bitrate: int = 192, start_sec: Optional[float] = None,
                end_sec: Optional[float] = None, normalize: bool = False) -> Dict[str, Any]:
        _check_audio_options(fmt, bitrate)
        ffmpeg = _ffmpeg()
        info = probe(src)
        if not info["has_audio"]:
            raise MediaToolError(f"Soubor {src.name} nemá zvukovou stopu.")
        start = max(0.0, float(start_sec or 0.0))
        total = float(info["duration_sec"])
        end = float(end_sec) if end_sec is not None else None
        if end is not None and end <= start:
            raise MediaToolError("Konec úseku musí být až za začátkem.")
        if total and start >= total:
            raise MediaToolError(f"Začátek úseku je až za koncem souboru (délka {total:.1f} s).")
        if end is not None and total:
            end = min(end, total)
        length = end - start if end is not None else None
        duration = length if length is not None else max(0.0, total - start)
        stem = safe_filename(src.stem, 100)
        if start or end is not None:
            stem += f"_{start:g}-{(end if end is not None else total):g}s"

        def work(tmp: Path) -> Dict[str, Any]:
            part = tmp / f"zvuk.{fmt}"
            _run_ffmpeg(audio_command(ffmpeg, str(src), str(part), fmt, bitrate, start, length, normalize),
                        duration, self._progress, self._stop)
            return self._result(_publish(part, out_dir, stem), duration, source=str(src))

        return self._launch(src.name, out_dir, work)

    def download(self, raw_url: str, out_dir: Path, fmt: str = "mp4", max_height: Optional[int] = 1080,
                 bitrate: int = 192) -> Dict[str, Any]:
        url = check_youtube_url(raw_url)
        if fmt in AUDIO_CODECS:
            _check_audio_options(fmt, bitrate)
        elif fmt not in VIDEO_FORMATS:
            raise MediaToolError(f"Formát musí být jeden z: {', '.join(VIDEO_FORMATS + AUDIO_FORMATS)}.")
        yt = _yt_dlp()
        ffmpeg = _ffmpeg()
        return self._launch(url, out_dir, lambda tmp: self._download(yt, ffmpeg, url, tmp, out_dir, fmt, max_height, bitrate))

    def _download(self, yt: Any, ffmpeg: str, url: str, tmp: Path, out_dir: Path, fmt: str,
                  max_height: Optional[int], bitrate: int) -> Dict[str, Any]:
        audio_only = fmt in AUDIO_CODECS
        finished: set = set()  # video a zvuk se stahují jako dva soubory

        def hook(d: Dict[str, Any]) -> None:
            if self._stop.is_set():
                raise yt.utils.DownloadCancelled("zastaveno")
            if d.get("status") == "finished":
                finished.add(d.get("filename"))
                return
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            frac = (d.get("downloaded_bytes") or 0) / total if total else 0.0
            what = "Stahuji zvuk" if audio_only or finished else "Stahuji video"
            speed = f" ({d['speed'] / 1048576:.1f} MB/s)" if d.get("speed") else ""
            # Video tvoří skoro celý objem: 0–85 %, zvuk k němu 85–95 %, zbytek spojení stop
            self._progress(0.9 * frac if audio_only else 0.85 + 0.1 * frac if finished else 0.85 * frac, what + speed)

        def post_hook(d: Dict[str, Any]) -> None:
            if d.get("status") == "started":
                self._progress(0.96, "Spojuji obraz a zvuk")

        self._progress(0.0, "Zjišťuji informace o videu")
        opts = _yt_options(outtmpl=str(tmp / "stazeno.%(ext)s"), ffmpeg_location=ffmpeg, progress_hooks=[hook],
                           postprocessor_hooks=[post_hook], **format_options(fmt, max_height))
        try:
            with yt.YoutubeDL(opts) as ydl:
                raw = _yt_info(ydl, url)
                info = _info_summary(raw)
                with self._lock:
                    self._state["title"] = info["title"]
                if self._stop.is_set():
                    raise _Stopped()
                done = ydl.process_ie_result(raw, download=True)
        except (MediaToolError, _Stopped):
            raise
        except Exception as exc:  # noqa: BLE001
            if self._stop.is_set():
                raise _Stopped() from exc
            raise _yt_error(exc) from exc
        if self._stop.is_set():
            raise _Stopped()
        files = [Path(f["filepath"]) for f in done.get("requested_downloads") or [] if f.get("filepath")]
        if not files or not files[0].is_file():
            raise MediaToolError("YouTube žádný soubor nevrátil — zkuste jiný formát.")
        got = files[0]
        stem = safe_filename(info["title"], 100)
        extra = {"title": info["title"], "uploader": info["uploader"], "url": info["url"] or url}
        if not audio_only:
            if done.get("width") and done.get("height"):
                extra.update(width=int(done["width"]), height=int(done["height"]))
            return self._result(_publish(got, out_dir, stem), info["duration_sec"], **extra)
        if got.suffix.lower() != f".{fmt}":  # stažené M4A se znovu nekóduje, ať neztratí kvalitu
            part = tmp / f"zvuk.{fmt}"
            _run_ffmpeg(audio_command(ffmpeg, str(got), str(part), fmt, bitrate), info["duration_sec"],
                        lambda f, t: self._progress(0.9 + 0.1 * f, t), self._stop)
            got = part
        return self._result(_publish(got, out_dir, stem), info["duration_sec"], **extra)
