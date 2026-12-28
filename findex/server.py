"""
FastAPI webový server aplikace Findex (100 % lokální & offline, přísně READ-ONLY vůči HDD).

Poskytuje:
- Statické tmavé responzivní UI (HTML/CSS/JS bez Node.js / externích CDN).
- Offline servírování WebP náhledů a výřezů obličejů z lokálního SSD.
- Hybridní vyhledávání (SigLIP 2 + FTS5 + předměty + osoby + časové úseky videí).
- Správu osob (přejmenování, sloučení shluků, skrytí šumu, opětovné shlukování).
- Prohlížení a CSV/TXT export duplicitních fotek (striktně bez mazání!).
- Živý stav připojeného externího HDD + akce „Otevřít originál“ a „Ukázat ve složce“.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import mimetypes
import threading
from contextlib import asynccontextmanager
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from findex import __version__
from findex.config import (
    FindexConfig,
    clear_resolve_cache,
    find_overlapping_sources,
    relative_subpath,
    resolve_archive_root,
    resolve_media_abs_path,
    source_statuses,
)
from findex.db import FindexDB
from findex.duplicates import (
    export_duplicates_content,
    find_duplicates,
    list_duplicate_groups,
)
from findex.env_check import get_gpu_vram_info
from findex.faces import cluster_faces, suggest_person_merges
from findex.ai_text import AiTextEngine
from findex.refresh import OcrRefreshJob
from findex.custom_objects import CustomObjectEngine, CustomObjectError
from findex.edit_export import ClipExportJob, build_csv, build_xmeml, resolve_item_path, safe_filename
from findex import storyboard
from findex.hf_models import ModelUnavailableError
from findex.jobs import AiTextJobManager, AnalysisJobManager, CustomObjectJobManager, IndexJobManager, JobBusyError
from findex import events as events_mod
from findex import geo as geo_mod
from findex import missing as missing_mod
from findex import music as music_mod
from findex import subtitles as subs_mod
from findex.analysis import SHOT_TYPES, SOUND_LABELS, ShotAnalyzer, flag_counts
from findex.shot_info import describe_shot
from findex.folder_picker import FolderPickerError, describe_picked_folder, pick_folder
from findex import phone_import as phone_mod
from findex import mcp_setup as mcp_setup_mod
from findex import media_tools
from findex import project_check, video_render
from findex.search import SearchEngine, SearchQuery
from findex.nl_query import QueryParser
from findex.priority import InteractiveGate
from findex.vectors import VectorStore

logger = logging.getLogger(__name__)

# Pasivní stavové dotazy (polling každou sekundu) ani dlouhé streamy/exporty nesmí brzdit indexaci
_NON_INTERACTIVE_API_PATHS = frozenset(
    {
        "/api/index/status",
        "/api/index/start",
        "/api/index/stop",
        "/api/ai-text/status",
        "/api/analysis/status",
        "/api/geo/status",
        "/api/custom-objects/status",
        "/api/cut/status",
        "/api/export/files/status",
        "/api/import/status",
        "/api/improve",
        "/api/ocr/refresh",
        "/api/preview/status",
        "/api/render/status",
        "/api/media-tools/audio/status",
        "/api/media-tools/youtube/status",
        "/api/ping",
        "/api/shutdown",
        "/api/diagnostics/export",
    }
)


def _is_interactive_api_path(path: str) -> bool:
    if not path.startswith("/api/"):
        return False
    if path in _NON_INTERACTIVE_API_PATHS:
        return False
    if path.startswith("/api/search/export") or path.startswith("/api/export/") or path.startswith("/api/duplicates/export"):
        return False
    if path.endswith(("/original", "/file", "/export.xml", "/export.csv")):
        return False
    return True


class _InteractivePriorityMiddleware:
    """Čistý ASGI middleware: během aktivního požadavku uživatele dá indexeru signál krátce ustoupit."""

    def __init__(self, app: Any, gate: InteractiveGate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not _is_interactive_api_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return
        self.gate.begin_request()
        try:
            await self.app(scope, receive, send)
        finally:
            self.gate.end_request()


def _ids(raw: Optional[str]) -> List[int]:
    return [int(x) for x in (raw or "").split(",") if x.strip().isdigit()]


def _parse_bbox(raw: Optional[str]) -> Optional[tuple]:
    if not raw:
        return None
    try:
        vals = [float(v) for v in raw.split(",")]
    except ValueError:
        raise HTTPException(status_code=400, detail="Neplatná oblast mapy.")
    if len(vals) != 4 or not (-90 <= vals[0] <= 90 and -90 <= vals[2] <= 90):
        raise HTTPException(status_code=400, detail="Neplatná oblast mapy.")
    s, w, n, e = vals
    # Při oddálení přes celý svět Leaflet vrací délky mimo ±180
    if e - w >= 360:
        w, e = -180.0, 180.0
    else:
        w = ((w + 180) % 360) - 180
        e = ((e + 180) % 360) - 180
    return (s, w, n, e)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_DIR = Path(__file__).resolve().parent.parent


def build_id() -> str:
    """Krátký hash aktuálního commitu (bez spouštění gitu), jinak čas změny statických souborů."""
    try:
        head = (REPO_DIR / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1].strip()
            ref_file = REPO_DIR / ".git" / ref
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8").strip()[:7]
            packed = REPO_DIR / ".git" / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        return line[:7]
        elif len(head) >= 7:
            return head[:7]
    except OSError:
        pass
    try:
        newest = max(f.stat().st_mtime for f in STATIC_DIR.iterdir() if f.is_file())
        return f"m{int(newest)}"
    except (OSError, ValueError):
        return "dev"


class _NoCacheStatic(StaticFiles):
    """Prohlížeč si statické soubory vždy ověří (ETag), takže po aktualizaci nikdy nezůstane stará verze."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


class LocationSet(BaseModel):
    lat: Optional[float] = None
    lon: Optional[float] = None
    scope: str = "single"  # single | folder | event | day


class ArchiveConfigUpdate(BaseModel):
    archive_root: str = ""
    archive_volume_label: str = ""
    archive_marker_file: str = ""
    archive_subpath: str = ""


class IndexStartRequest(BaseModel):
    reindex_errors: bool = False
    with_post: bool = True
    source_ids: Optional[List[int]] = None


class SourceCreate(BaseModel):
    root: str
    alias: str = ""
    volume_label: str = ""
    subpath: str = ""
    marker_file: str = ""


class PhoneScanRequest(BaseModel):
    kind: str = "mtp"  # "mtp" (telefon ve Windows) | "fs" (karta, disk, složka)
    device_path: str = ""
    device_name: str = ""
    storage: str = ""
    storage_name: str = ""
    path: str = ""
    camera_expected: bool = False  # uživatel zvolil „Fotoaparát Sony“
    drone_expected: bool = False   # uživatel zvolil „Dron DJI“
    mode: str = ""                 # volitelně "phone" | "camera" | "drone"


class LinkDuplicatesStart(BaseModel):
    plan_id: str
    confirm: bool = False


class PhoneImportStart(BaseModel):
    dest_root: str
    layout: str = "date"
    skip_duplicates: bool = True
    index_after: bool = True
    folders: Optional[List[str]] = None


class PhoneLocations(BaseModel):
    videos: bool = False


class PhoneDuplicatesDelete(BaseModel):
    file_ids: List[int] = Field(default_factory=list)


class SourceUpdate(BaseModel):
    alias: Optional[str] = None
    root: Optional[str] = None
    volume_label: Optional[str] = None
    subpath: Optional[str] = None
    marker_file: Optional[str] = None


class CustomExampleRequest(BaseModel):
    media_id: int
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    name: Optional[str] = None
    object_id: Optional[int] = None
    timestamp_sec: Optional[float] = None
    detection_id: Optional[int] = None
    negative: bool = False


class CustomObjectUpdate(BaseModel):
    name: Optional[str] = None
    sensitivity: Optional[int] = Field(default=None, ge=-2, le=2)


class CustomDecisionRequest(BaseModel):
    decision: str


class CustomScanRequest(BaseModel):
    object_ids: List[int] = Field(default_factory=list)
    thorough: bool = False
    rescore_only: bool = False


class ProjectCreate(BaseModel):
    name: str = Field(default="Nový střih", max_length=120)


class ProjectRename(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ClipItemIn(BaseModel):
    media_id: int
    in_sec: Optional[float] = None
    out_sec: Optional[float] = None
    note: str = ""
    effects: Optional[Dict[str, Any]] = None
    panels: Optional[List[Dict[str, Any]]] = None


class ClipItemsAdd(BaseModel):
    items: List[ClipItemIn] = Field(default_factory=list)
    skip_existing: bool = False


class ClipSplitRequest(BaseModel):
    at_sec: float = Field(gt=0, allow_inf_nan=False)


class ClipItemUpdate(BaseModel):
    in_sec: Optional[float] = None
    out_sec: Optional[float] = None
    note: Optional[str] = None
    effects: Optional[Dict[str, Any]] = None


class ProjectSettingsUpdate(BaseModel):
    aspect_ratio: Optional[str] = None
    fps: Optional[int] = None
    fit_mode: Optional[str] = None
    split_gap: Optional[int] = None
    split_bg: Optional[str] = None
    music_ducking_db: Optional[float] = None
    subtitle_style: Optional[str] = None
    subtitle_source: Optional[str] = None
    subtitle_position: Optional[str] = None
    subtitle_color: Optional[str] = None
    subtitle_highlight: Optional[str] = None
    subtitle_size: Optional[int] = None
    fade_out_sec: Optional[float] = None
    normalize_audio: Optional[bool] = None
    music_loop: Optional[bool] = None


class SplitCombineRequest(BaseModel):
    item_ids: List[int] = Field(min_length=2, max_length=3)


class OverlayIn(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    start_sec: float = Field(default=0.0, ge=0)
    end_sec: float = Field(default=3.0, gt=0)
    position: str = "center"
    style: str = "title"
    font_size: int = 64
    color: str = "#FFFFFF"
    bg_color: str = "#000000"
    bg_opacity: float = 0.55
    outline: int = 3


class OverlayUpdate(BaseModel):
    text: Optional[str] = Field(default=None, max_length=300)
    start_sec: Optional[float] = Field(default=None, ge=0)
    end_sec: Optional[float] = Field(default=None, gt=0)
    position: Optional[str] = None
    style: Optional[str] = None
    font_size: Optional[int] = None
    color: Optional[str] = None
    bg_color: Optional[str] = None
    bg_opacity: Optional[float] = None
    outline: Optional[int] = None


class VoiceoverIn(BaseModel):
    path: str
    name: Optional[str] = None
    start_sec: float = Field(default=0.0, ge=0)
    in_sec: float = Field(default=0.0, ge=0)
    out_sec: Optional[float] = None
    volume: float = Field(default=1.15, ge=0, le=2.5)
    transcribe: bool = True
    transcript: Optional[List[Dict[str, Any]]] = None


class VoiceoverUpdate(BaseModel):
    name: Optional[str] = None
    start_sec: Optional[float] = Field(default=None, ge=0)
    in_sec: Optional[float] = Field(default=None, ge=0)
    out_sec: Optional[float] = None
    volume: Optional[float] = Field(default=None, ge=0, le=2.5)
    transcript: Optional[List[Dict[str, Any]]] = None


class McpSetupRequest(BaseModel):
    targets: Optional[List[str]] = None
    force_create: bool = False


class McpAutoRequest(BaseModel):
    enabled: bool


class AudioExtractRequest(BaseModel):
    media_id: Optional[int] = None  # video z archivu…
    path: str = ""  # …nebo cesta k libovolnému videu na disku
    format: str = "mp3"
    bitrate: int = 192
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    normalize: bool = False
    out_dir: str = ""


class YoutubeRequest(BaseModel):
    url: str
    format: str = "mp4"
    max_height: Optional[int] = Field(default=1080, ge=144, le=4320)  # None = nejvyšší dostupné
    bitrate: int = 192
    out_dir: str = ""


class ReorderRequest(BaseModel):
    item_ids: List[int] = Field(default_factory=list)


class CutRequest(BaseModel):
    out_dir: str = ""
    precise: bool = False


class MusicRequest(BaseModel):
    path: Optional[str] = None            # cesta k hudbě na disku (mp3, wav, m4a…)
    offset_sec: Optional[float] = Field(default=None, ge=0)
    volume: Optional[float] = Field(default=None, ge=0, le=2)
    audio_mode: Optional[str] = None      # music | mix | original


class FitBeatsRequest(BaseModel):
    beats_per_clip: Optional[int] = Field(default=None, ge=1, le=64)
    unit: str = "beats"                   # beats | bars
    min_clip_sec: float = Field(default=0.4, ge=0.1, le=10)


class ShotRef(BaseModel):
    media_id: int
    in_sec: Optional[float] = None
    out_sec: Optional[float] = None


class DescribeRequest(BaseModel):
    shots: List[ShotRef] = Field(default_factory=list)
    project_id: Optional[int] = None


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    note: str = ""


class CollectionUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    note: Optional[str] = None


class CollectionItemIn(BaseModel):
    media_id: int
    in_sec: Optional[float] = None
    out_sec: Optional[float] = None
    note: str = ""


class CollectionItemsAdd(BaseModel):
    items: List[CollectionItemIn] = Field(default_factory=list)


class CollectionMediaRemove(BaseModel):
    media_ids: List[int] = Field(..., min_length=1, max_length=1_000_000)


class CollectionFolderRequest(BaseModel):
    dest_root: str = ""       # nadřazená složka; uvnitř vznikne podsložka s názvem alba
    mode: str = "link"        # link (odkazy, nezabírá místo) | folder (kopie)
    layout: str = "by_type"   # by_type (Fotky/Videa) | flat
    prune: bool = True        # odebrat ze složky, co už v albu není (jen co tam dal Findex)


class SavedSearchCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    params: Dict[str, Any] = Field(default_factory=dict)


class EventRename(BaseModel):
    name: str = Field(min_length=1, max_length=160)


class EventMergeRequest(BaseModel):
    target_id: int
    source_ids: List[int] = Field(min_length=1)
    name: Optional[str] = Field(default=None, max_length=160)


class SheetTile(BaseModel):
    media_id: int
    t: float = 0.0
    label: str = ""


class SheetRequest(BaseModel):
    tiles: List[SheetTile] = Field(default_factory=list)
    cols: int = 4
    tile_w: int = 320
    precise: bool = False
    title: str = ""


class PickFolderRequest(BaseModel):
    initial_dir: str = ""


class PersonUpdateRequest(BaseModel):
    name: Optional[str] = None
    is_hidden: Optional[bool] = None


class PersonMergeRequest(BaseModel):
    target_id: int
    source_ids: List[int] = Field(..., min_length=1)
    new_name: Optional[str] = None


class PersonRemoveMediaRequest(BaseModel):
    media_ids: List[int] = Field(..., min_length=1)


class PersonDissolveRequest(BaseModel):
    person_ids: List[int] = Field(default_factory=list, max_length=5000)
    name: Optional[str] = Field(default=None, max_length=200)


class DiagnosticsExportRequest(BaseModel):
    client: Optional[Dict[str, Any]] = None


class FaceIdsRequest(BaseModel):
    face_ids: List[int] = Field(..., min_length=1, max_length=5000)


class FileExportRequest(BaseModel):
    media_ids: List[int] = Field(..., min_length=1, max_length=1_000_000)
    dest_dir: str = ""
    mode: str = "folder"     # folder | zip
    layout: str = "flat"     # flat | folders (zachovat složky jako v archivu)


class ClusterFacesRequest(BaseModel):
    eps: Optional[float] = None
    min_samples: Optional[int] = None
    reset_unnamed: bool = False


class DuplicateScanRequest(BaseModel):
    verify_hash: bool = True


AUDIO_UPLOAD_EXTS = {
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aif", ".aiff",
    ".mp4", ".m4v", ".mov", ".webm", ".mkv",
}


def _audio_upload_ext(filename: str, default: str) -> str:
    """Přípona nahraného zvuku — jen zvukové/video formáty (žádné .html apod. servírované zpět prohlížeči)."""
    ext = Path(filename or "").suffix.lower()
    if not ext:
        return default
    if ext not in AUDIO_UPLOAD_EXTS:
        raise HTTPException(status_code=400, detail=f"Nepodporovaný formát zvuku ({ext}). Použijte MP3, WAV, M4A, FLAC, OGG…")
    return ext


def _media_file_response(path: str, default_mime: str) -> FileResponse:
    """Zvuk z libovolné cesty na disku — vždy jako audio/video, nikdy jako HTML/skript."""
    mime, _ = mimetypes.guess_type(path)
    if not mime or not mime.startswith(("audio/", "video/")):
        mime = default_mime if default_mime.startswith(("audio/", "video/")) else "application/octet-stream"
    return FileResponse(path, media_type=mime)


def _safe_subpath(base_dir: Path, rel_path: str) -> Path:
    base_resolved = base_dir.resolve()
    clean = (rel_path or "").replace("\\", "/").lstrip("/")
    target = (base_resolved / clean).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Neplatná cesta souboru.") from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Náhled nebyl nalezen.")
    return target


def _path_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _open_file_in_os(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _reveal_file_in_os(path: Path) -> None:
    if os.name == "nt":
        # Explorer neumí parametr ve tvaru "/select,C:\cesta s mezerami" (který by vytvořil
        # list2cmdline) a otevře místo toho Dokumenty — uvozovky musí obalit jen cestu.
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


def create_app(
    config: Optional[FindexConfig] = None,
    mock_ai: bool = False,
) -> FastAPI:
    """Vytvoří a nakonfiguruje instanci FastAPI serveru Findex."""
    cfg = config or FindexConfig.load()
    cfg.ensure_ssd_dirs()
    from findex import diagnostics as diag_mod

    diag_mod.install_logging(cfg.data_dir)

    db = FindexDB(cfg.db_path)
    db.set_source_aliases(cfg.get_sources())
    visual_store = VectorStore(cfg.visual_vectors_path)
    face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name=cfg.face_model)
    search_engine = SearchEngine(cfg, db, visual_store, mock_ai=mock_ai)
    nl_parser = QueryParser(db)

    def _apply_smart(sq: SearchQuery, smart: bool) -> Optional[Dict[str, Any]]:
        """Hledání přirozenou větou: z dotazu vytáhne osoby, místa, data… Filtry zadané v panelu mají přednost."""
        if not smart or not (sq.q or "").strip():
            return None
        u = nl_parser.parse(sq.q)
        if not u.changed:
            return None
        sq.q = u.q
        if u.person_ids:
            sq.person_ids = sorted(set(sq.person_ids) | set(u.person_ids))
        if u.location and not sq.location:
            sq.location = u.location
        if (u.date_from or u.date_to) and not (sq.date_from or sq.date_to):
            sq.date_from, sq.date_to = u.date_from, u.date_to
        if u.months and not sq.months:
            sq.months = list(u.months)
        if u.time_from and not (sq.time_from or sq.time_to):
            sq.time_from, sq.time_to = u.time_from, u.time_to
        if u.media_type and sq.media_type in ("", "all"):
            sq.media_type = u.media_type
        if u.orientation and not sq.orientation:
            sq.orientation = u.orientation
        if u.min_resolution and not sq.min_resolution:
            sq.min_resolution = u.min_resolution
        if u.min_fps and not sq.min_fps:
            sq.min_fps = u.min_fps
        return u.to_dict()

    custom_engine = CustomObjectEngine(cfg, db, visual_store, mock_ai=mock_ai)
    custom_jobs: CustomObjectJobManager
    ai_engine = AiTextEngine(cfg, db, mock_ai=mock_ai, on_vram_pressure=search_engine.release_vram)
    ai_jobs: AiTextJobManager
    analyzer = ShotAnalyzer(cfg, db, visual_store, text_encoder=search_engine._encode_query_text, mock_ai=mock_ai)
    search_engine.sound_search = analyzer.sound_hits
    analyzer.old_photo_count()  # prázdný index si hned poznačí, že měří novým způsobem
    analysis_jobs: AnalysisJobManager

    def _start_analysis() -> None:
        try:
            analysis_jobs.start()
        except Exception:
            logger.debug("Analýzu záběrů nejde spustit", exc_info=True)

    def _start_ai_text() -> None:
        try:
            if not ai_jobs.paused_by_user and ai_engine.pending_count() > 0:
                search_engine.release_vram()
            ai_jobs.start()
        except Exception:
            logger.debug("AI popisy nejde spustit", exc_info=True)
        # Analýza záběrů běží souběžně s AI popisy (hlavně procesor + malý zvukový model),
        # ať se počítač využije naplno; indexaci ale vždy ustoupí.
        _start_analysis()

    def _rebuild_events() -> None:
        try:
            events_mod.rebuild_events(
                db,
                cfg.event_gap_hours,
                cfg.event_max_km,
                same_place_km=cfg.event_same_place_km,
                multiday_min_per_day=cfg.event_multiday_min_per_day,
                home_country=cfg.event_home_country,
                trip_max_gap_days=cfg.event_trip_max_gap_days,
            )
        except Exception:
            logger.exception("Akce se nepodařilo přepočítat")

    def _after_indexing() -> None:
        _rebuild_events()
        # Poloha: dohledat v souborech vedle fotek a dopočítat podle času (jen procesor, krátké)
        try:
            geo_jobs.start()
        except Exception:
            logger.debug("Dohledání polohy nejde spustit", exc_info=True)
        # Nové fotky a videa projít i na vlastní předměty, potom AI popisy a přepisy řeči
        try:
            if custom_engine.object_count() > 0:
                custom_jobs.start()
            else:
                _start_ai_text()
        except Exception:
            pass

    def _gpu_for_index_or_objects(other_running: bool, msg: str) -> Optional[str]:
        """Indexace a hledání předmětů se vylučují; AI popisy, analýza i vyhledávací SigLIP jim uvolní VRAM."""
        if other_running:
            return msg
        ai_jobs.yield_gpu()
        analysis_jobs.yield_gpu()
        search_engine.release_vram()
        return None

    from findex.link_duplicates import LinkDuplicatesJob

    link_job = LinkDuplicatesJob(cfg, db, on_finished=lambda: find_duplicates(db, cfg))
    interactive_gate = InteractiveGate()
    index_jobs = IndexJobManager(
        cfg,
        db,
        visual_store,
        face_store,
        mock_ai=mock_ai,
        on_finished=_after_indexing,
        blocker=lambda: _gpu_for_index_or_objects(
            custom_jobs.is_running or link_job.linking,
            "Právě se slučují duplicity — počkejte na dokončení." if link_job.linking
            else "Právě se hledají vaše předměty — počkejte chvíli nebo hledání zastavte.",
        ),
        interactive_gate=interactive_gate,
    )
    # Během indexace hledání sdílí už načtený SigLIP 2 indexeru (nenačítá se druhá kopie modelu do VRAM)
    search_engine.shared_text_encoder = index_jobs.encode_query_text
    search_engine.is_gpu_busy = lambda: index_jobs.is_gpu_active
    custom_jobs = CustomObjectJobManager(
        custom_engine,
        blocker=lambda: _gpu_for_index_or_objects(
            index_jobs.is_running, "Právě běží indexace — vlastní předměty se prohledají automaticky po jejím dokončení."
        ),
        on_finished=_start_ai_text,
    )
    ai_jobs = AiTextJobManager(ai_engine, busy=lambda: index_jobs.is_running or custom_jobs.is_running,
                               on_finished=_start_analysis)
    analysis_jobs = AnalysisJobManager(analyzer, busy=lambda: index_jobs.is_running or custom_jobs.is_running)
    geo_jobs = geo_mod.GeoJobManager(cfg, db, get_vectors=visual_store.get_vectors,
                                     on_finished=lambda _res: _rebuild_events())
    ocr_refresh = OcrRefreshJob(cfg, db, busy=lambda: index_jobs.is_running or custom_jobs.is_running)
    cut_job = ClipExportJob(cfg)
    from findex.file_export import ExportError, FileExportJob, safe_folder_name

    file_export_job = FileExportJob(cfg, db)
    preview_job = video_render.RenderJob(cfg, db, default_quality="preview")
    render_job = video_render.RenderJob(cfg, db, default_quality="final")
    tool_jobs = {"audio": media_tools.MediaToolJob(cfg), "youtube": media_tools.MediaToolJob(cfg)}

    # --- Import z telefonu ---
    def _source_for_path(path: Path) -> Optional[tuple]:
        """(id zdroje, relativní cesta) pro soubor uvnitř některého připojeného zdroje."""
        try:
            p = Path(os.path.abspath(path))
        except OSError:
            return None
        for src, st in source_statuses(cfg):
            if not (st.connected and st.resolved_path):
                continue
            try:
                rel = p.relative_to(Path(os.path.abspath(st.resolved_path)))
            except ValueError:
                continue
            return int(src["id"]), rel.as_posix()
        return None

    def _ensure_import_source(dest: Path) -> Optional[int]:
        hit = _source_for_path(dest)
        if hit is not None:
            return hit[0]
        info = describe_picked_folder(str(dest))
        base = Path(os.path.abspath(dest)).name or "Z telefonu"
        alias, n = base, 2
        while any(s["alias"].lower() == alias.lower() for s in cfg.get_sources()):
            alias, n = f"{base} {n}", n + 1
        src = cfg.add_source(str(dest), alias=alias, volume_label=info.get("volume_label", ""),
                             subpath=info.get("subpath", ""))
        _sources_changed()
        return int(src["id"])

    def _start_index_after_import(source_id: int) -> bool:
        def attempt() -> bool:
            try:
                index_jobs.start(source_ids=[int(source_id)])
                return True
            except JobBusyError:
                return False

        if attempt():
            return True

        def retry() -> None:  # indexace (nebo učení předmětů) právě běží → zkusit, až skončí
            for _ in range(720):
                threading.Event().wait(10)
                if attempt():
                    return
        threading.Thread(target=retry, daemon=True, name="findex-import-index-retry").start()
        return False

    def _forget_media(path: Path) -> None:
        hit = _source_for_path(path)
        if hit is None:
            return
        _forget_media_rel(hit[0], hit[1])

    def _forget_media_rel(source_id: int, rel_path: str) -> None:
        for rel in db.delete_media_by_path(source_id, rel_path):
            conn = db._get_conn()
            used = conn.execute(
                "SELECT 1 FROM media_files WHERE thumb_rel_path = ? UNION ALL SELECT 1 FROM video_frames WHERE thumb_rel_path = ? LIMIT 1",
                (rel, rel),
            ).fetchone()
            if not used:
                try:
                    (cfg.thumbs_dir / rel).unlink()
                except OSError:
                    pass

    def _import_visibility(paths: List[str]) -> Dict[str, tuple]:
        """Cesta na disku → ("ok" | "unindexed" | "outside", id zdroje)."""
        roots = []
        for src, st in source_statuses(cfg):
            if st.connected and st.resolved_path:
                root_abs = os.path.normcase(os.path.abspath(st.resolved_path))
                prefix = root_abs if root_abs.endswith(os.sep) else root_abs + os.sep
                roots.append((int(src["id"]), root_abs, prefix))
        indexed: Dict[int, set] = {}
        out: Dict[str, tuple] = {}
        for p in paths:
            out[p] = ("outside", None)
            p_norm = os.path.normcase(os.path.abspath(p))
            for sid, root_abs, prefix in roots:
                if p_norm.startswith(prefix):
                    rel = p_norm[len(prefix):]
                elif p_norm == root_abs:
                    rel = ""
                else:
                    continue
                if os.sep != "/":
                    rel = rel.replace(os.sep, "/")
                if sid not in indexed:
                    indexed[sid] = {
                        os.path.normcase(str(r[0])).replace("\\", "/")
                        for r in db._get_conn().execute(
                            "SELECT rel_path FROM media_files WHERE source_id = ?", (sid,)
                        )
                    }
                if rel in indexed[sid]:
                    out[p] = ("ok", sid)
                    break
                out[p] = ("unindexed", sid)
        return out

    def _indexed_disk_info(sizes: Any) -> Dict[str, tuple]:
        """Velikosti → {normcase_abs_path: (file_size, mtime, content_hash_64kb, taken_at_exif)} z media_files."""
        size_list = sorted({int(s) for s in sizes if int(s) > 0})
        if not size_list:
            return {}
        roots = {
            int(src["id"]): os.path.abspath(st.resolved_path)
            for src, st in source_statuses(cfg)
            if st.connected and st.resolved_path
        }
        if not roots:
            return {}
        use_hash = int(cfg.duplicate_partial_hash_kb or 64) == 64
        conn = db._get_conn()
        out: Dict[str, tuple] = {}
        for i in range(0, len(size_list), 900):
            chunk = size_list[i : i + 900]
            ph = ",".join("?" * len(chunk))
            for r in conn.execute(
                f"SELECT source_id, rel_path, file_size, mtime, content_hash, taken_at, taken_at_source "
                f"FROM media_files WHERE status='ok' AND file_size IN ({ph})",
                chunk,
            ):
                root = roots.get(int(r["source_id"]))
                if not root:
                    continue
                abs_p = os.path.normcase(os.path.abspath(os.path.join(root, str(r["rel_path"]).replace("/", os.sep))))
                ch = str(r["content_hash"]) if (use_hash and r["content_hash"]) else None
                ta = str(r["taken_at"]) if (r["taken_at"] and r["taken_at_source"] in ("exif", "video_meta")) else None
                out[abs_p] = (int(r["file_size"]), float(r["mtime"] or 0.0), ch, ta)
        return out

    phone_job = phone_mod.PhoneImportJob(
        db,
        ensure_source=_ensure_import_source,
        start_index=_start_index_after_import,
        skip_paths=lambda: [cfg.data_path],
        thumbs_dir=cfg.thumbs_dir,
        temp_dir=cfg.data_path / "tmp",
        visibility=_import_visibility,
        indexed_disk_info=_indexed_disk_info,
        on_locations=lambda: geo_jobs.start(),  # nové pevné body: dopočítat okolní záběry a kopie
    )
    ai_jobs.paused_by_user = db.get_meta("ai_text_paused", "0") == "1"
    analysis_jobs.paused_by_user = db.get_meta("analysis_paused", "0") == "1"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not mock_ai and (cfg.enable_captions or cfg.enable_transcripts):
            # Dopsat popisy k už zaindexovanému archivu — chvíli po startu, ať se UI načte hned
            timer = threading.Timer(25.0, _start_ai_text)
            timer.daemon = True
            timer.start()
        elif not mock_ai and cfg.enable_shot_analysis:
            timer = threading.Timer(25.0, _start_analysis)
            timer.daemon = True
            timer.start()
        # Do RAM předehřejeme jen visual_store (nejčastěji hledané); face_store a audio_store zůstanou líné (šetří RAM)
        def _warm_vectors() -> None:
            try:
                visual_store.warm()
                search_engine.warm()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Předehřátí vektorů selhalo: %s", exc)
            if not mock_ai and visual_store.count > 0:
                try:  # načíst textový enkodér, ať první dotaz nečeká na model
                    search_engine._encode_query_text("fotka")
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Předehřátí enkodéru selhalo: %s", exc)
        threading.Thread(target=_warm_vectors, name="findex-warm-vectors", daemon=True).start()
        if db.get_meta("series_built", "0") != "1" and visual_store.count > 0:
            # Série fotek k už zaindexovanému archivu — z hotových vektorů, bez nové indexace
            def _build_series() -> None:
                try:
                    from findex.series import find_series

                    find_series(db, visual_store)
                except Exception:  # noqa: BLE001
                    logger.exception("Hledání sérií fotek selhalo")
                finally:
                    db.close()
            threading.Thread(target=_build_series, name="findex-series", daemon=True).start()
        if db.get_meta("events_built", "0") != "3":
            threading.Thread(target=lambda: (_rebuild_events(), db.set_meta("events_built", "3")), daemon=True).start()
        if db.get_meta("transcripts_cleaned", "0") != "1":
            def _clean_old_transcripts() -> None:
                try:
                    from findex.ai_text import clean_existing_transcripts

                    n = clean_existing_transcripts(db)
                    if n:
                        logger.info("Pročištěno %d uložených přepisů od Whisper smyček", n)
                    db.set_meta("transcripts_cleaned", "1")
                except Exception:
                    logger.debug("Pročištění přepisů selhalo", exc_info=True)
                finally:
                    db.close()
            threading.Thread(target=_clean_old_transcripts, name="findex-clean-transcripts", daemon=True).start()
        if not mock_ai and db.get_meta("portrait_video_thumbs_fixed", "0") != "1":
            def _repair_portrait_videos() -> None:
                try:
                    from findex.metadata import repair_portrait_video_thumbnails

                    res = repair_portrait_video_thumbnails(db, cfg)
                    if res.get("repaired"):
                        logger.info("Opraveno %d roztažených náhledů videí na výšku", res["repaired"])
                    if res.get("offline", 0) == 0:
                        db.set_meta("portrait_video_thumbs_fixed", "1")
                except Exception:
                    logger.debug("Oprava náhledů videí na výšku selhala", exc_info=True)
                finally:
                    db.close()
            threading.Thread(target=_repair_portrait_videos, name="findex-repair-portrait-thumbs", daemon=True).start()
        if not mock_ai:
            # Dohledat polohu u už zaindexovaného archivu (nové zdroje polohy, oprava času videí z telefonu)
            geo_timer = threading.Timer(20.0, lambda: geo_jobs.start())
            geo_timer.daemon = True
            geo_timer.start()
        yield
        await run_in_threadpool(geo_jobs.shutdown)
        await run_in_threadpool(ocr_refresh.shutdown)
        # Při vypnutí serveru bezpečně dokončit dávku a uložit rozběhnutou indexaci
        await run_in_threadpool(link_job.shutdown)
        await run_in_threadpool(phone_job.shutdown)
        for tool_job in tool_jobs.values():
            await run_in_threadpool(tool_job.shutdown)
        await run_in_threadpool(render_job.shutdown)
        await run_in_threadpool(preview_job.shutdown)
        await run_in_threadpool(analysis_jobs.shutdown)
        await run_in_threadpool(ai_jobs.shutdown)
        await run_in_threadpool(cut_job.shutdown)
        await run_in_threadpool(file_export_job.shutdown)
        await run_in_threadpool(custom_jobs.shutdown)
        await run_in_threadpool(index_jobs.shutdown)
        await run_in_threadpool(search_engine.release_vram)
        for st in (visual_store, face_store, getattr(analyzer, "audio_store", None), getattr(custom_engine, "region_store", None)):
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass
        await run_in_threadpool(db.checkpoint_and_close)

    app = FastAPI(
        lifespan=lifespan,
        title="Findex — Lokální vyhledávač fotek a videí",
        version=__version__,
        description="100% lokální offline AI vyhledávač archivu (přísně read-only vůči externímu HDD).",
    )
    # Během aktivního požadavku uživatele dá indexeru signál krátce ustoupit (uvnitř ochrany LocalOnly)
    app.add_middleware(_InteractivePriorityMiddleware, gate=interactive_gate)
    # Ochrana proti CSRF a DNS rebindingu (cizí webová stránka v prohlížeči nesmí ovládat Findex)
    from findex.security import LocalOnlyMiddleware

    app.add_middleware(LocalOnlyMiddleware, config_host=str(getattr(cfg, "host", "") or ""))
    # Měření požadavků + čitelná chyba (s ID) místo holého „HTTP 500“; uvnitř ochrany LocalOnly
    app.add_middleware(diag_mod.DiagnosticsMiddleware)
    app.state.config = cfg
    app.state.db = db
    app.state.visual_store = visual_store
    app.state.face_store = face_store
    app.state.search_engine = search_engine
    app.state.index_jobs = index_jobs
    app.state.interactive_gate = interactive_gate
    app.state.custom_engine = custom_engine
    app.state.custom_jobs = custom_jobs
    app.state.ai_engine = ai_engine
    app.state.ai_jobs = ai_jobs
    app.state.analyzer = analyzer
    app.state.analysis_jobs = analysis_jobs
    app.state.geo_jobs = geo_jobs
    app.state.preview_job = preview_job
    app.state.render_job = render_job
    app.state.phone_job = phone_job
    app.state.link_job = link_job

    def _ensure_no_job() -> None:
        if index_jobs.is_running:
            raise HTTPException(status_code=409, detail="Právě běží indexace — počkejte na její dokončení.")

    if STATIC_DIR.is_dir():
        app.mount("/static", _NoCacheStatic(directory=str(STATIC_DIR)), name="static")

    boot_build = build_id()

    @app.get("/", include_in_schema=False)
    def serve_index() -> Response:
        index_html = STATIC_DIR / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="UI soubory (static/index.html) chybí.")
        # Verze v adresách app.js / styles.css — po aktualizaci se vždy načtou nové
        ver = boot_build
        html = index_html.read_text(encoding="utf-8")
        html = html.replace('/static/styles.css"', f'/static/styles.css?v={ver}"')
        html = html.replace('/static/app.js"', f'/static/app.js?v={ver}"')
        html = html.replace('/static/favicon.svg"', f'/static/favicon.svg?v={ver}"')
        html = html.replace('"/favicon.ico"', f'"/favicon.ico?v={ver}"')
        return Response(
            content=html,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> FileResponse:
        ico = STATIC_DIR / "favicon.ico"
        if not ico.is_file():
            ico = STATIC_DIR.parent.parent / "app_icon.ico"
        if not ico.is_file():
            raise HTTPException(status_code=404, detail="Favicon chybí.")
        return FileResponse(
            str(ico),
            media_type="image/x-icon",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/ping", include_in_schema=False)
    def api_ping() -> Dict[str, Any]:
        """Okamžitá kontrola běžící instance bez dotazu do DB, na disk ani na GPU (používá spouštěč)."""
        return {
            "app": "findex",
            "version": __version__,
            "build": boot_build,
            "build_frozen": True,
            "pid": os.getpid(),
            "indexing": index_jobs.is_running,
        }

    @app.post("/api/shutdown", include_in_schema=False)
    def api_shutdown() -> Dict[str, Any]:
        """Ukončí server — volá ho nově spuštěný Findex, když na portu ještě běží starší instance."""
        from findex import gpu_runtime

        def _stop_jobs() -> None:
            jobs = (geo_jobs, analysis_jobs, ai_jobs, custom_jobs, index_jobs)
            # Nejdřív poslat stop všem úlohám najednou, ať se ukončují souběžně místo 5 × 4 s za sebou
            for job in jobs:
                try:
                    if hasattr(job, "stop"):
                        job.stop()
                except Exception:
                    pass
            deadline = time.monotonic() + 5.0
            for job in jobs:
                rem = max(0.1, deadline - time.monotonic())
                try:
                    job.shutdown(timeout=rem)
                except Exception:
                    pass

        gpu_runtime.exit_process_soon(before_exit=_stop_jobs, delay=0.2)
        return {"ok": True, "build": boot_build}

    @app.get("/thumbs/{rel_path:path}", include_in_schema=False)
    def serve_thumbnail(rel_path: str) -> FileResponse:
        target = _safe_subpath(cfg.thumbs_dir, rel_path)
        return FileResponse(
            str(target),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/custom-crops/{rel_path:path}", include_in_schema=False)
    def serve_custom_crop(rel_path: str) -> FileResponse:
        target = _safe_subpath(cfg.custom_objects_dir, rel_path)
        return FileResponse(str(target), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.get("/faces/{rel_path:path}", include_in_schema=False)
    def serve_face_crop(rel_path: str) -> FileResponse:
        target = _safe_subpath(cfg.faces_dir, rel_path)
        return FileResponse(
            str(target),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # --- Stav systému, HDD a konfigurace ---

    @app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        archive = resolve_archive_root(cfg)
        stats = db.get_stats()
        vram = get_gpu_vram_info()
        return {
            "version": __version__,
            "build": boot_build,
            "build_frozen": True,
            "archive": archive.to_dict(),
            "stats": stats,
            "vectors": {
                "visual_count": visual_store.count,
                "visual_dim": visual_store.dim,
                "visual_model": visual_store.model_name or cfg.siglip_model,
                "face_count": face_store.count,
                "face_dim": face_store.dim,
            },
            "hardware": {
                "vram": vram,
                "vram_budget_gb": cfg.vram_budget_gb,
            },
            "sources": _sources_payload(),
            "analysis": analysis_jobs.status(),
            "config": {
                "archive_root": cfg.archive_root,
                "archive_volume_label": cfg.archive_volume_label,
                "archive_marker_file": cfg.archive_marker_file,
                "archive_subpath": cfg.archive_subpath,
                "data_dir": str(cfg.data_path),
                "siglip_model": cfg.siglip_model,
                "yolo_model": cfg.yolo_model,
                "face_model": cfg.face_model,
                "video_fps": cfg.video_fps,
            },
        }

    # --- Zdroje: víc složek / disků s vlastními názvy ---

    def _sources_payload() -> List[Dict[str, Any]]:
        counts = db.source_counts()
        out = []
        for src, st in source_statuses(cfg):
            c = counts.get(int(src["id"]), {})
            out.append(
                {
                    **src,
                    "connected": st.connected,
                    "resolved_path": st.resolved_path,
                    "message": st.message,
                    "files": c.get("files", 0),
                    "photos": c.get("photos", 0),
                    "videos": c.get("videos", 0),
                    "size_human": c.get("size_human", "0 B"),
                    "last_indexed_at": c.get("last_indexed_at"),
                }
            )
        return out

    def _sources_changed() -> None:
        cfg.save()
        clear_resolve_cache()
        db.set_source_aliases(cfg.get_sources())

    def _same_place(a: str, b: str) -> bool:
        try:
            return Path(a).resolve() == Path(b).resolve()
        except OSError:
            return a.strip().lower() == b.strip().lower()

    def _any_write_job_running() -> bool:
        return bool(
            index_jobs.is_running
            or custom_jobs.is_running
            or ai_jobs.is_running
            or analysis_jobs.is_running
        )

    def _adopt_child_sources(
        parent_id: int,
        parent_root: str,
        parent_volume_label: str = "",
        parent_subpath: str = "",
    ) -> Dict[str, Any]:
        """Převede všechny podsložkové zdroje uvnitř ``parent_root`` pod ``parent_id`` bez ztráty AI dat."""
        ov = find_overlapping_sources(
            cfg,
            parent_root,
            exclude_source_id=parent_id,
            candidate_volume_label=parent_volume_label,
            candidate_subpath=parent_subpath,
        )
        children = ov["children"]
        if not children:
            return {"adopted_sources": [], "adopted_source_ids": [], "adopted_files": 0, "deduped_files": 0}
        adopted_names: List[str] = []
        adopted_ids: List[int] = []
        total_moved = 0
        total_deduped = 0
        for child, prefix in children:
            cid = int(child["id"])
            res = db.adopt_source_media(cid, parent_id, prefix)
            total_moved += int(res["moved"])
            total_deduped += int(res["deduped"])
            adopted_names.append(str(child.get("alias") or child.get("root") or f"#{cid}"))
            adopted_ids.append(cid)
            cfg.remove_source(cid)
        _sources_changed()
        return {
            "adopted_sources": adopted_names,
            "adopted_source_ids": adopted_ids,
            "adopted_files": total_moved,
            "deduped_files": total_deduped,
        }

    @app.get("/api/sources")
    def api_sources() -> Dict[str, Any]:
        return {"sources": _sources_payload()}

    @app.post("/api/sources")
    def api_source_add(payload: SourceCreate) -> Dict[str, Any]:
        root = payload.root.strip()
        if not root:
            raise HTTPException(status_code=400, detail="Vyberte složku nebo disk.")
        if not Path(root).is_dir() and not payload.volume_label.strip():
            raise HTTPException(status_code=400, detail=f"Složka „{root}“ neexistuje nebo není dostupná.")
        alias = payload.alias.strip()
        vol = payload.volume_label.strip()
        sub = payload.subpath.strip()

        overlap = find_overlapping_sources(
            cfg, root, candidate_volume_label=vol, candidate_subpath=sub
        )
        if overlap["same"] is not None:
            s = overlap["same"]
            raise HTTPException(status_code=409, detail=f"Tahle složka už je přidaná jako „{s['alias']}“.")
        if overlap["parent"] is not None:
            p = overlap["parent"]
            raise HTTPException(
                status_code=409,
                detail=f"Tato složka už je součástí existujícího zdroje „{p['alias']}“ ({p['root']}). "
                       f"Stačí spustit indexaci zdroje „{p['alias']}“ — hotové soubory se přeskočí.",
            )

        child_ids = {int(c["id"]) for c, _ in overlap["children"]}
        if child_ids and _any_write_job_running():
            raise HTTPException(
                status_code=409,
                detail="Právě běží indexace nebo AI zpracování — před přechodem z podsložek na celý disk úlohu dokončete nebo zastavte.",
            )

        for src in cfg.get_sources():
            if alias and src["alias"].lower() == alias.lower():
                raise HTTPException(status_code=409, detail=f"Název „{alias}“ už má jiný zdroj — zvolte jiný.")

        src = cfg.add_source(
            root, alias=alias, volume_label=vol,
            subpath=sub, marker_file=payload.marker_file.strip(),
        )
        _sources_changed()
        adopted = _adopt_child_sources(int(src["id"]), root, parent_volume_label=vol, parent_subpath=sub)
        sources_now = _sources_payload()
        return {
            "source": next(s for s in sources_now if s["id"] == src["id"]),
            "sources": sources_now,
            **adopted,
        }

    @app.patch("/api/sources/{source_id}")
    def api_source_update(source_id: int, payload: SourceUpdate) -> Dict[str, Any]:
        cur = cfg.get_source(source_id)
        if cur is None:
            raise HTTPException(status_code=404, detail="Zdroj nebyl nalezen.")
        changes = payload.model_dump(exclude_none=True) if hasattr(payload, "model_dump") else payload.dict(exclude_none=True)
        changes = {k: str(v).strip() for k, v in changes.items()}
        new_root = changes.get("root") or str(cur.get("root") or "")
        old_root = str(cur.get("root") or "")
        up_prefix: Optional[str] = None
        overlap = None
        if "root" in changes and changes["root"] and not _same_place(old_root, new_root):
            overlap = find_overlapping_sources(
                cfg,
                new_root,
                exclude_source_id=source_id,
                candidate_volume_label=changes.get("volume_label", str(cur.get("volume_label") or "")),
                candidate_subpath=changes.get("subpath", str(cur.get("subpath") or "")),
            )
            if overlap["same"] is not None:
                raise HTTPException(status_code=409, detail=f"Tahle složka už je přidaná jako „{overlap['same']['alias']}“.")
            if overlap["parent"] is not None:
                p = overlap["parent"]
                raise HTTPException(status_code=409, detail=f"Tato složka už je součástí zdroje „{p['alias']}“.")
            up_prefix = relative_subpath(old_root, new_root)
            if (up_prefix or overlap["children"]) and _any_write_job_running():
                raise HTTPException(
                    status_code=409,
                    detail="Právě běží indexace nebo AI zpracování — před změnou kořene zdroje úlohu dokončete nebo zastavte.",
                )

        child_ids = {int(c["id"]) for c, _ in (overlap["children"] if overlap else [])}
        if "alias" in changes:
            if not changes["alias"]:
                raise HTTPException(status_code=400, detail="Název nesmí být prázdný.")
            if any(
                s["alias"].lower() == changes["alias"].lower()
                and s["id"] != source_id
                and int(s["id"]) not in child_ids
                for s in cfg.get_sources()
            ):
                raise HTTPException(status_code=409, detail=f"Název „{changes['alias']}“ už má jiný zdroj.")

        cfg.update_source(source_id, **changes)
        _sources_changed()
        adopted = {"adopted_sources": [], "adopted_source_ids": [], "adopted_files": 0, "deduped_files": 0}
        if up_prefix:
            res_up = db.adopt_source_media(source_id, source_id, up_prefix)
            adopted["adopted_files"] += int(res_up["moved"])
        if overlap and overlap["children"]:
            sub_res = _adopt_child_sources(
                source_id,
                new_root,
                parent_volume_label=changes.get("volume_label", str(cur.get("volume_label") or "")),
                parent_subpath=changes.get("subpath", str(cur.get("subpath") or "")),
            )
            adopted["adopted_sources"] = sub_res["adopted_sources"]
            adopted["adopted_source_ids"] = sub_res["adopted_source_ids"]
            adopted["adopted_files"] += int(sub_res["adopted_files"])
            adopted["deduped_files"] += int(sub_res["deduped_files"])
        if changes.get("alias") and changes["alias"] != cur["alias"]:
            # Alias je ve fulltextu — přepočítat na pozadí
            threading.Thread(target=db.resync_fts_for_source, args=(source_id,), daemon=True).start()
        return {"sources": _sources_payload(), **adopted}

    @app.delete("/api/sources/{source_id}")
    def api_source_delete(source_id: int, purge: bool = Query(default=True)) -> Dict[str, Any]:
        """Odebere zdroj. S ``purge`` smaže i jeho záznamy z indexu (originály na disku zůstávají vždy)."""
        if cfg.get_source(source_id) is None:
            raise HTTPException(status_code=404, detail="Zdroj nebyl nalezen.")
        if index_jobs.is_running or custom_jobs.is_running:
            raise HTTPException(status_code=409, detail="Právě běží indexace nebo hledání předmětů — počkejte na dokončení.")
        ai_jobs.yield_gpu()
        analysis_jobs.yield_gpu()
        cfg.remove_source(source_id)
        _sources_changed()
        deleted = 0
        if purge:
            res = db.delete_source_media(source_id)
            deleted = res["deleted"]
            conn = db._get_conn()
            for rel in res["thumbs"]:
                used = conn.execute(
                    "SELECT 1 FROM media_files WHERE thumb_rel_path = ? UNION ALL SELECT 1 FROM video_frames WHERE thumb_rel_path = ? LIMIT 1",
                    (rel, rel),
                ).fetchone()
                if not used:
                    try:
                        (cfg.thumbs_dir / rel).unlink()
                    except OSError:
                        pass
        return {"deleted_files": deleted, "sources": _sources_payload()}

    # --- Import z telefonu (kabel, režim Přenos souborů) ---

    def _phone_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except phone_mod.PhoneImportError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/import/devices")
    def api_import_devices() -> Dict[str, Any]:
        return phone_mod.list_devices()

    @app.get("/api/import/config")
    def api_import_config() -> Dict[str, Any]:
        dest = cfg.import_dest_root or ""
        free = None
        if dest and Path(dest).is_dir():
            try:
                free = phone_mod.shutil.disk_usage(dest).free
            except OSError:
                free = None
        return {
            "dest_root": dest,
            "dest_free_human": phone_mod.format_bytes_human(free) if free is not None else None,
            "layout": cfg.import_layout if cfg.import_layout in phone_mod.LAYOUTS else "date",
            "skip_duplicates": bool(cfg.import_skip_duplicates),
            "index_after": bool(cfg.import_index_after),
            "layouts": phone_mod.LAYOUTS,
            **phone_mod.phone_import_available(),
        }

    @app.get("/api/import/status")
    def api_import_status() -> Dict[str, Any]:
        return phone_job.status()

    @app.post("/api/import/scan")
    def api_import_scan(payload: PhoneScanRequest) -> Dict[str, Any]:
        spec = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        if spec["kind"] == "fs" and not (spec["path"] or spec["storage"]):
            raise HTTPException(status_code=400, detail="Vyberte složku nebo kartu.")
        if spec["kind"] == "fs":
            spec["path"] = spec["path"] or spec["storage"]
            spec["device_name"] = spec["device_name"] or Path(spec["path"]).name or spec["path"]
        return _phone_call(phone_job.scan, spec)

    @app.post("/api/import/start")
    def api_import_start(payload: PhoneImportStart) -> Dict[str, Any]:
        dest = payload.dest_root.strip()
        if not dest:
            raise HTTPException(status_code=400, detail="Vyberte cílovou složku.")
        if link_job.linking:
            raise HTTPException(status_code=409, detail="Právě se slučují duplicity — počkejte na dokončení.")
        st = _phone_call(phone_job.start, dest, layout=payload.layout, skip_duplicates=payload.skip_duplicates,
                         folders=payload.folders, index_after=payload.index_after)
        cfg.import_dest_root = dest
        cfg.import_layout = payload.layout if payload.layout in phone_mod.LAYOUTS else "date"
        cfg.import_skip_duplicates = bool(payload.skip_duplicates)
        cfg.import_index_after = bool(payload.index_after)
        cfg.save()
        return st

    @app.post("/api/import/locations")
    def api_import_locations(payload: PhoneLocations) -> Dict[str, Any]:
        """Jen polohy: k fotkám archivu bez polohy ji přečte z originálů v telefonu."""
        return _phone_call(phone_job.start_locations, payload.videos)

    @app.post("/api/import/stop")
    def api_import_stop() -> Dict[str, Any]:
        return phone_job.stop()

    @app.post("/api/import/reset")
    def api_import_reset() -> Dict[str, Any]:
        return phone_job.reset()

    @app.get("/api/import/find")
    def api_import_find(name: str = Query(..., max_length=200)) -> Dict[str, Any]:
        """Kde je fotka z telefonu: nabídl ji telefon, zkopírovala se, je na disku, vidí ji Findex?"""
        return _phone_call(phone_job.find_file, name)

    @app.get("/api/imports")
    def api_imports(limit: int = Query(default=10, ge=1, le=100)) -> Dict[str, Any]:
        return {"imports": phone_mod.list_imports(db, limit=limit)}

    @app.get("/api/imports/{import_id}/duplicates")
    def api_import_duplicates(import_id: int) -> Dict[str, Any]:
        try:
            return phone_mod.import_duplicates(db, import_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Import nebyl nalezen.") from exc

    @app.post("/api/imports/{import_id}/delete-duplicates")
    def api_import_delete_duplicates(import_id: int, payload: PhoneDuplicatesDelete) -> Dict[str, Any]:
        if not payload.file_ids:
            raise HTTPException(status_code=400, detail="Nevybrali jste žádné soubory.")
        if phone_job.busy:
            raise HTTPException(status_code=409, detail="Import ještě běží — počkejte na dokončení.")
        res = phone_mod.delete_import_duplicates(db, import_id, payload.file_ids, forget_media=_forget_media)
        res["duplicates"] = phone_mod.import_duplicates(db, import_id)
        return res

    @app.post("/api/config/archive")
    def api_update_archive_config(payload: ArchiveConfigUpdate) -> Dict[str, Any]:
        """Starší rozhraní (jeden archiv): upraví první zdroj, nebo ho vytvoří."""
        root = payload.archive_root.strip()
        vol = payload.archive_volume_label.strip()
        sub = payload.archive_subpath.strip()
        first = cfg.get_source(None)
        up_prefix: Optional[str] = None
        if first is None:
            if root:
                first = cfg.add_source(
                    root, volume_label=vol,
                    subpath=sub, marker_file=payload.archive_marker_file.strip(),
                )
        else:
            old_root = str(first.get("root") or "")
            new_alias = None
            if root and not _same_place(old_root, root):
                new_alias = Path(root.rstrip("/\\")).name or None
                up_prefix = relative_subpath(old_root, root)
            cfg.update_source(
                first["id"], root=root, alias=new_alias, volume_label=vol,
                subpath=sub, marker_file=payload.archive_marker_file.strip(),
            )
        _sources_changed()
        adopted = {"adopted_sources": [], "adopted_source_ids": [], "adopted_files": 0, "deduped_files": 0}
        if first is not None and root:
            if up_prefix:
                res_up = db.adopt_source_media(int(first["id"]), int(first["id"]), up_prefix)
                adopted["adopted_files"] += int(res_up["moved"])
            sub_res = _adopt_child_sources(int(first["id"]), root, parent_volume_label=vol, parent_subpath=sub)
            adopted["adopted_sources"] = sub_res["adopted_sources"]
            adopted["adopted_source_ids"] = sub_res["adopted_source_ids"]
            adopted["adopted_files"] += int(sub_res["adopted_files"])
            adopted["deduped_files"] += int(sub_res["deduped_files"])
        archive = resolve_archive_root(cfg)
        return {
            "saved": True,
            "archive": archive.to_dict(),
            "config": {
                "archive_root": cfg.archive_root,
                "archive_volume_label": cfg.archive_volume_label,
                "archive_marker_file": cfg.archive_marker_file,
                "archive_subpath": cfg.archive_subpath,
            },
            **adopted,
        }

    @app.post("/api/config/pick-folder")
    def api_pick_folder(payload: PickFolderRequest) -> Dict[str, Any]:
        """Otevře nativní dialog výběru složky (Průzkumník) na počítači, kde Findex běží."""
        try:
            path = pick_folder(payload.initial_dir or cfg.archive_root)
        except FolderPickerError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not path:
            return {"selected": False}
        return {"selected": True, **describe_picked_folder(path)}

    # --- Indexace z webového UI ---

    @app.get("/api/index/status")
    def api_index_status() -> Dict[str, Any]:
        return index_jobs.status()

    @app.post("/api/index/start")
    def api_index_start(payload: IndexStartRequest) -> Dict[str, Any]:
        archive = resolve_archive_root(cfg)
        if not archive.connected:
            raise HTTPException(
                status_code=409,
                detail="Archiv není dostupný — připojte disk nebo vyberte složku v nastavení HDD.",
            )
        try:
            return index_jobs.start(
                reindex_errors=payload.reindex_errors, with_post=payload.with_post, source_ids=payload.source_ids or None
            )
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/hardware")
    def api_hardware(refresh: bool = Query(default=False)) -> Dict[str, Any]:
        """Je GPU skutečně využitá? (PyTorch CUDA + onnxruntime-gpu) a jak to případně opravit."""
        if mock_ai:
            return {"mock": True, "problems": [], "gpu_name": None}
        from findex.gpu_runtime import cached_gpu_diagnosis

        return cached_gpu_diagnosis(refresh=refresh)

    @app.post("/api/hardware/repair")
    def api_hardware_repair() -> Dict[str, Any]:
        """Oprava GPU jedním klikem: server se ukončí, oprava běží v novém okně a Findex se znovu spustí."""
        if mock_ai:
            raise HTTPException(status_code=400, detail="V testovacím režimu (mock AI) se GPU neopravuje.")
        if index_jobs.is_running or custom_jobs.is_running:
            raise HTTPException(
                status_code=409,
                detail="Právě běží indexace nebo hledání předmětů — zastavte je, nebo počkejte na dokončení.",
            )
        from findex import gpu_runtime

        try:
            gpu_runtime.spawn_repair_and_restart(os.getpid())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Opravu se nepodařilo spustit: {exc}")

        def _shutdown_jobs() -> None:
            custom_jobs.shutdown()
            index_jobs.shutdown()

        gpu_runtime.exit_process_soon(before_exit=_shutdown_jobs)
        return {"ok": True}

    # --- Projekty střihu (vybrané záběry → Premiere / DaVinci / složka) ---

    def _project_or_404(project_id: int) -> Dict[str, Any]:
        proj = db.get_clip_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return proj

    def _download(content: str, filename: str, media_type: str) -> Response:
        import unicodedata

        ascii_name = unicodedata.normalize("NFKD", filename).encode("ascii", "ignore").decode()
        ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_name).strip("_") or "export"
        return Response(
            content=content.encode("utf-8"),
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename=\"{ascii_name}\""},
        )

    @app.get("/api/projects")
    def api_projects() -> Dict[str, Any]:
        return {"projects": db.list_clip_projects()}

    @app.post("/api/projects")
    def api_project_create(payload: ProjectCreate) -> Dict[str, Any]:
        pid = db.create_clip_project(payload.name)
        return {"project": db.get_clip_project(pid), "projects": db.list_clip_projects()}

    @app.get("/api/projects/{project_id}")
    def api_project(project_id: int) -> Dict[str, Any]:
        return {"project": _project_or_404(project_id)}

    @app.patch("/api/projects/{project_id}")
    def api_project_rename(project_id: int, payload: ProjectRename) -> Dict[str, Any]:
        if not db.rename_clip_project(project_id, payload.name):
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return {"project": _project_or_404(project_id)}

    @app.delete("/api/projects/{project_id}")
    def api_project_delete(project_id: int) -> Dict[str, Any]:
        if not db.delete_clip_project(project_id):
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return {"projects": db.list_clip_projects()}

    @app.post("/api/projects/{project_id}/items")
    def api_project_add(project_id: int, payload: ClipItemsAdd) -> Dict[str, Any]:
        skipped_ids: List[int] = []
        try:
            added = db.add_clip_items(
                project_id,
                [it.model_dump() for it in payload.items],
                skip_existing=payload.skip_existing,
                skipped_out=skipped_ids,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return {"added": added, "skipped": len(skipped_ids), "project": _project_or_404(project_id)}

    @app.patch("/api/clip-items/{item_id}")
    def api_clip_item_update(item_id: int, payload: ClipItemUpdate) -> Dict[str, Any]:
        try:
            ok = db.update_clip_item(item_id, payload.in_sec, payload.out_sec, payload.note, effects=payload.effects)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not ok:
            raise HTTPException(status_code=404, detail="Záběr nebyl nalezen.")
        return {"ok": True}

    @app.delete("/api/clip-items/{item_id}")
    def api_clip_item_delete(item_id: int) -> Dict[str, Any]:
        if not db.delete_clip_item(item_id):
            raise HTTPException(status_code=404, detail="Záběr nebyl nalezen.")
        return {"ok": True}

    @app.post("/api/clip-items/{item_id}/split")
    def api_clip_item_split(item_id: int, payload: ClipSplitRequest) -> Dict[str, Any]:
        """Rozdělí záběr v daném čase od jeho začátku na časové ose."""
        try:
            ids = db.split_clip_item(item_id, payload.at_sec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if ids is None:
            raise HTTPException(status_code=404, detail="Záběr nebyl nalezen.")
        return {"item_ids": list(ids)}

    @app.post("/api/clip-items/{item_id}/duplicate")
    def api_clip_item_duplicate(item_id: int) -> Dict[str, Any]:
        new_id = db.duplicate_clip_item(item_id)
        if new_id is None:
            raise HTTPException(status_code=404, detail="Záběr nebyl nalezen.")
        return {"item_id": new_id}

    @app.get("/api/projects/{project_id}/check")
    def api_project_check(project_id: int) -> Dict[str, Any]:
        """Kontrola střihu před renderem: chybějící disky, neostré nebo krátké záběry, nečitelné texty…"""
        proj = _project_or_404(project_id)
        return project_check.check_project(db, proj, lambda it: resolve_item_path(cfg, it)[1])

    @app.post("/api/projects/{project_id}/duplicate")
    def api_project_duplicate(project_id: int) -> Dict[str, Any]:
        new_id = db.duplicate_clip_project(project_id)
        if new_id is None:
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return {"project": _project_or_404(new_id), "projects": db.list_clip_projects()}

    @app.post("/api/projects/{project_id}/reorder")
    def api_project_reorder(project_id: int, payload: ReorderRequest) -> Dict[str, Any]:
        _project_or_404(project_id)
        db.reorder_clip_items(project_id, payload.item_ids)
        return {"project": _project_or_404(project_id)}

    @app.patch("/api/projects/{project_id}/settings")
    def api_project_settings(project_id: int, payload: ProjectSettingsUpdate) -> Dict[str, Any]:
        res = db.update_project_settings(project_id, payload.model_dump(exclude_none=True))
        if res is None:
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return {"settings": res, "project": _project_or_404(project_id)}

    @app.post("/api/projects/{project_id}/split-combine")
    def api_project_split_combine(project_id: int, payload: SplitCombineRequest) -> Dict[str, Any]:
        """Spojí 2 nebo 3 záběry do jednoho slotu vedle sebe (např. 2–3 vertikální videa v landscape videu)."""
        _project_or_404(project_id)
        try:
            primary_id = db.combine_clip_items_split(project_id, payload.item_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"item_id": primary_id, "project": _project_or_404(project_id)}

    @app.post("/api/clip-items/{item_id}/unsplit")
    def api_clip_item_unsplit(item_id: int) -> Dict[str, Any]:
        row = db._get_conn().execute("SELECT project_id FROM clip_items WHERE id = ?", (int(item_id),)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Záběr nebyl nalezen.")
        pid = int(row["project_id"])
        ids = db.unsplit_clip_item(item_id)
        return {"item_ids": ids, "project": _project_or_404(pid)}

    # --- Textové vrstvy (nadpisy, popisky) ---

    @app.post("/api/projects/{project_id}/overlays")
    def api_project_overlay_add(project_id: int, payload: OverlayIn) -> Dict[str, Any]:
        try:
            ov = db.add_project_overlay(project_id, payload.model_dump())
        except KeyError:
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"overlay": ov, "project": _project_or_404(project_id)}

    @app.patch("/api/projects/{project_id}/overlays/{overlay_id}")
    def api_project_overlay_update(project_id: int, overlay_id: str, payload: OverlayUpdate) -> Dict[str, Any]:
        try:
            ov = db.update_project_overlay(project_id, overlay_id, payload.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if ov is None:
            raise HTTPException(status_code=404, detail="Textová vrstva nebyla nalezena.")
        return {"overlay": ov, "project": _project_or_404(project_id)}

    @app.delete("/api/projects/{project_id}/overlays/{overlay_id}")
    def api_project_overlay_delete(project_id: int, overlay_id: str) -> Dict[str, Any]:
        if not db.delete_project_overlay(project_id, overlay_id):
            raise HTTPException(status_code=404, detail="Textová vrstva nebyla nalezena.")
        return {"project": _project_or_404(project_id)}

    # --- Dabing / Voiceover (samostatná stopa + Whisper přepis + auto-ducking) ---

    def _voiceover_dir() -> Path:
        d = cfg.data_path / "voiceovers"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _transcribe_audio_file(path: Path) -> List[Dict[str, Any]]:
        try:
            res = ai_engine.transcriber.transcribe(str(path))
            segs = res.get("segments") or []
            out = []
            for s in segs:
                txt = str(s.get("text") or "").strip()
                if txt:
                    out.append({"start": round(float(s.get("start") or 0.0), 3),
                                "end": round(float(s.get("end") or 0.0), 3), "text": txt})
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Přepis dabingu selhal (%s): %s", path.name, exc)
            return []

    def _attach_voiceover(
        project_id: int,
        path: Path,
        name: Optional[str] = None,
        start_sec: float = 0.0,
        in_sec: float = 0.0,
        out_sec: Optional[float] = None,
        volume: float = 1.15,
        transcribe: bool = True,
        transcript: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        dur = video_render.probe_audio_duration(str(path))
        tr = list(transcript) if transcript is not None else (_transcribe_audio_file(path) if transcribe else [])
        vo = db.add_project_voiceover(project_id, {
            "path": str(path),
            "name": name or re.sub(r"^\d{3}_vo_", "", path.name),
            "start_sec": start_sec,
            "in_sec": in_sec,
            "out_sec": out_sec if out_sec is not None else dur,
            "duration_sec": dur,
            "volume": volume,
            "transcript": tr,
        })
        return {"voiceover": vo, "project": _project_or_404(project_id)}

    @app.post("/api/projects/{project_id}/voiceovers")
    def api_project_voiceover_add(project_id: int, payload: VoiceoverIn) -> Dict[str, Any]:
        _project_or_404(project_id)
        path = Path(payload.path.strip().strip('"'))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Soubor s dabingem nebyl nalezen.")
        return _attach_voiceover(
            project_id, path, name=payload.name, start_sec=payload.start_sec, in_sec=payload.in_sec,
            out_sec=payload.out_sec, volume=payload.volume, transcribe=payload.transcribe, transcript=payload.transcript,
        )

    @app.post("/api/projects/{project_id}/voiceovers/upload")
    async def api_project_voiceover_upload(
        project_id: int,
        file: UploadFile = File(...),
        start_sec: float = Query(default=0.0, ge=0),
        transcribe: bool = Query(default=True),
    ) -> Dict[str, Any]:
        _project_or_404(project_id)
        orig_name = file.filename or "dabing.wav"
        stem = safe_filename(Path(orig_name).stem, 60)
        ext = _audio_upload_ext(orig_name, ".wav")
        dest = _voiceover_dir() / f"{project_id:03d}_vo_{int(time.time())}_{stem}{ext}"
        with dest.open("wb") as fh:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        return await run_in_threadpool(
            _attach_voiceover, project_id, dest, orig_name, start_sec, 0.0, None, 1.15, transcribe, None
        )

    @app.patch("/api/projects/{project_id}/voiceovers/{vo_id}")
    def api_project_voiceover_update(project_id: int, vo_id: str, payload: VoiceoverUpdate) -> Dict[str, Any]:
        vo = db.update_project_voiceover(project_id, vo_id, payload.model_dump(exclude_none=True))
        if vo is None:
            raise HTTPException(status_code=404, detail="Dabing nebyl nalezen.")
        return {"voiceover": vo, "project": _project_or_404(project_id)}

    @app.post("/api/projects/{project_id}/voiceovers/{vo_id}/transcribe")
    def api_project_voiceover_transcribe(project_id: int, vo_id: str) -> Dict[str, Any]:
        proj = _project_or_404(project_id)
        hit = next((v for v in (proj.get("voiceovers") or []) if str(v.get("id")) == str(vo_id)), None)
        if not hit:
            raise HTTPException(status_code=404, detail="Dabing nebyl nalezen.")
        p = Path(str(hit.get("path") or ""))
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Soubor s dabingem nebyl nalezen.")
        tr = _transcribe_audio_file(p)
        vo = db.update_project_voiceover(project_id, vo_id, {"transcript": tr})
        return {"voiceover": vo, "segments": len(tr), "project": _project_or_404(project_id)}

    @app.delete("/api/projects/{project_id}/voiceovers/{vo_id}")
    def api_project_voiceover_delete(project_id: int, vo_id: str) -> Dict[str, Any]:
        if not db.delete_project_voiceover(project_id, vo_id):
            raise HTTPException(status_code=404, detail="Dabing nebyl nalezen.")
        return {"project": _project_or_404(project_id)}

    @app.get("/api/projects/{project_id}/voiceovers/{vo_id}/file")
    def api_project_voiceover_file(project_id: int, vo_id: str) -> FileResponse:
        proj = _project_or_404(project_id)
        hit = next((v for v in (proj.get("voiceovers") or []) if str(v.get("id")) == str(vo_id)), None)
        if not hit or not Path(str(hit.get("path") or "")).is_file():
            raise HTTPException(status_code=404, detail="Soubor s dabingem nebyl nalezen.")
        return _media_file_response(hit["path"], "audio/wav")

    @app.get("/api/projects/{project_id}/export.xml")
    def api_project_xml(project_id: int) -> Response:
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        return _download(build_xmeml(proj, cfg), f"{safe_filename(proj['name'])}.xml", "application/xml")

    @app.get("/api/projects/{project_id}/export.csv")
    def api_project_csv(project_id: int) -> Response:
        proj = _project_or_404(project_id)
        return _download(build_csv(proj, cfg), f"{safe_filename(proj['name'])}.csv", "text/csv; charset=utf-8")

    @app.post("/api/projects/{project_id}/cut")
    def api_project_cut(project_id: int, payload: CutRequest) -> Dict[str, Any]:
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        if payload.out_dir.strip():
            out_dir = Path(payload.out_dir.strip())
        else:
            import datetime as _dt

            stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M")
            out_dir = cfg.data_path / "exports" / f"{safe_filename(proj['name'], 60)}_{stamp}"
        # Archiv je jen pro čtení — do zdrojových složek nikdy nezapisovat
        for src in cfg.get_sources():
            root = str(src.get("root") or "")
            if root and _path_inside(out_dir, Path(root)):
                raise HTTPException(status_code=400, detail="Do složky s archivem Findex nezapisuje — vyberte jinou složku.")
        try:
            return cut_job.start(proj, out_dir, payload.precise)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/cut/status")
    def api_cut_status() -> Dict[str, Any]:
        return cut_job.status()

    @app.post("/api/cut/stop")
    def api_cut_stop() -> Dict[str, Any]:
        return cut_job.stop()

    @app.post("/api/cut/open")
    def api_cut_open() -> Dict[str, Any]:
        out = cut_job.status().get("out_dir")
        if not out or not Path(out).is_dir():
            raise HTTPException(status_code=404, detail="Složka s vyřezanými záběry neexistuje.")
        try:
            _open_file_in_os(Path(out))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Složku nelze otevřít: {exc}")
        return {"ok": True, "path": out}

    # --- Snímky, storyboardy a náhled střihu („jak to vypadá“ — UI i MCP pro AI agenty) ---

    def _media_row_or_404(media_id: int) -> Dict[str, Any]:
        row = db._get_conn().execute(
            "SELECT id, media_type, rel_path, source_id, thumb_rel_path, duration_sec, filename "
            "FROM media_files WHERE id = ?",
            (int(media_id),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        return dict(row)

    def _jpeg(img: Any, source: str = "", cache: bool = False) -> Response:
        cc = "private, max-age=300" if cache else "no-store"
        return Response(content=storyboard.image_to_jpeg(img), media_type="image/jpeg",
                        headers={"Cache-Control": cc, "X-Findex-Frame-Source": source})

    @app.get("/api/media/{media_id}/frame.jpg")
    def api_media_frame(
        media_id: int,
        t: float = Query(default=0.0, ge=0),
        w: int = Query(default=640, ge=64, le=1920),
        precise: bool = Query(default=True, description="Přesně z originálu (ffmpeg); jinak nejbližší náhled"),
        cache: bool = Query(default=False, description="Umožní krátkou soukromou cache v prohlížeči pro živý náhled"),
    ) -> Response:
        media = _media_row_or_404(media_id)
        img, source = storyboard.frame_image(cfg, db, media, t, w, precise=precise)
        if img is None:
            raise HTTPException(status_code=404, detail="Snímek není k dispozici (disk odpojený a bez náhledu).")
        return _jpeg(img, source, cache=cache)

    @app.get("/api/media/{media_id}/sheet.jpg")
    def api_media_sheet(
        media_id: int,
        start: float = Query(default=0.0, ge=0),
        end: Optional[float] = Query(default=None, ge=0),
        count: int = Query(default=6, ge=1, le=24),
        cols: int = Query(default=3, ge=1, le=8),
        w: int = Query(default=320, ge=96, le=640),
        precise: bool = Query(default=True),
    ) -> Response:
        """Průběh záběru: ``count`` snímků rovnoměrně mezi start a end."""
        media = _media_row_or_404(media_id)
        dur = float(media.get("duration_sec") or 0.0)
        stop = end if end is not None else (dur if dur > 0 else start)
        if dur > 0:
            stop = min(stop, dur)
        if media["media_type"] != "video":
            count = 1
        tiles = []
        for t in storyboard.sample_times(start, stop, count):
            img, _src = storyboard.frame_image(cfg, db, media, t, w, precise=precise)
            tiles.append((img, storyboard.fmt_tc(t)))
        title = f"{media['filename']}  {storyboard.fmt_tc(start)}–{storyboard.fmt_tc(stop)}"
        return _jpeg(storyboard.contact_sheet(tiles, cols=cols, tile_w=w, title=title))

    @app.post("/api/sheet.jpg")
    def api_sheet(payload: SheetRequest) -> Response:
        """Libovolná mřížka snímků (např. výsledky hledání s čísly pro AI)."""
        if not payload.tiles:
            raise HTTPException(status_code=400, detail="Žádné snímky.")
        tiles = []
        for tile in payload.tiles[: storyboard.MAX_SHEET_TILES]:
            try:
                media = _media_row_or_404(tile.media_id)
            except HTTPException:
                tiles.append((None, tile.label or f"#{tile.media_id} nenalezeno"))
                continue
            img, _src = storyboard.frame_image(cfg, db, media, tile.t, payload.tile_w, precise=payload.precise)
            tiles.append((img, tile.label))
        return _jpeg(storyboard.contact_sheet(tiles, cols=payload.cols, tile_w=payload.tile_w, title=payload.title))

    @app.get("/api/projects/{project_id}/storyboard.jpg")
    def api_project_storyboard(
        project_id: int,
        per_clip: int = Query(default=3, ge=1, le=6),
        w: int = Query(default=240, ge=96, le=480),
        precise: bool = Query(default=True),
    ) -> Response:
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        return _jpeg(storyboard.project_storyboard(cfg, db, proj, per_clip=per_clip, tile_w=w, precise=precise))

    @app.post("/api/projects/{project_id}/preview")
    def api_project_preview(
        project_id: int,
        height: int = Query(default=360, ge=144, le=1080),
        subtitles: bool = Query(default=False, description="Titulky z přepisu řeči / dabingu"),
        music: bool = Query(default=True, description="Přimíchat hudbu projektu"),
        voiceover: bool = Query(default=True, description="Přimíchat dabing projektu"),
        overlays: bool = Query(default=True, description="Vykreslit textové vrstvy"),
        wait: bool = Query(default=True, description="Počkat na dokončení (jinak běží na pozadí)"),
    ) -> Dict[str, Any]:
        """Vyrenderuje náhledové MP4 celého střihu (nízké rozlišení) do data/exports/previews."""
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        try:
            preview_job.start(
                proj, quality="preview", height=height, subtitles=subtitles,
                music=music, voiceover=voiceover, overlays=overlays,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if not wait:
            return preview_job.status()
        st = preview_job.wait()
        if st.get("stage") == "error":
            raise HTTPException(status_code=409, detail=st.get("error") or "Náhled selhal.")
        if st.get("stage") == "stopped":
            raise HTTPException(status_code=409, detail="Náhled byl zastaven.")
        return st.get("result") or {}

    @app.get("/api/preview/status")
    def api_preview_status() -> Dict[str, Any]:
        return preview_job.status()

    @app.post("/api/preview/stop")
    def api_preview_stop() -> Dict[str, Any]:
        return preview_job.stop()

    @app.get("/api/projects/{project_id}/preview.mp4")
    def api_project_preview_file(project_id: int) -> FileResponse:
        proj = _project_or_404(project_id)
        path = video_render.render_path(cfg, proj, quality="preview")
        if not path.is_file():
            path = storyboard.preview_path(cfg, proj)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Náhled ještě nebyl vyrenderován.")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    # --- Finální render v plné kvalitě (CPU + GPU NVENC) ---

    @app.post("/api/projects/{project_id}/render")
    def api_project_render(
        project_id: int,
        height: Optional[int] = Query(default=None, ge=144, le=2160),
        subtitles: bool = Query(default=True, description="Vypálit titulky z dabingu / řeči"),
        music: bool = Query(default=True, description="Přimíchat hudbu projektu"),
        voiceover: bool = Query(default=True, description="Přimíchat dabing projektu"),
        overlays: bool = Query(default=True, description="Vykreslit textové vrstvy"),
        wait: bool = Query(default=False, description="Počkat na dokončení (jinak běží na pozadí)"),
    ) -> Dict[str, Any]:
        """Vyrenderuje finální MP4 celého projektu v plné kvalitě (1080p, NVENC GPU / multi-core CPU)."""
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        try:
            render_job.start(
                proj, quality="final", height=height, subtitles=subtitles,
                music=music, voiceover=voiceover, overlays=overlays,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if not wait:
            return render_job.status()
        st = render_job.wait()
        if st.get("stage") == "error":
            raise HTTPException(status_code=409, detail=st.get("error") or "Finální render selhal.")
        if st.get("stage") == "stopped":
            raise HTTPException(status_code=409, detail="Render byl zastaven.")
        return st.get("result") or {}

    @app.get("/api/render/status")
    def api_render_status() -> Dict[str, Any]:
        return render_job.status()

    @app.post("/api/render/stop")
    def api_render_stop() -> Dict[str, Any]:
        return render_job.stop()

    @app.get("/api/projects/{project_id}/render.mp4")
    def api_project_render_file(project_id: int) -> FileResponse:
        proj = _project_or_404(project_id)
        path = video_render.render_path(cfg, proj, quality="final")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Finální video ještě nebylo vyrenderováno.")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    # --- MCP server — připojení k AI agentům přímo z GUI ---

    @app.get("/api/mcp/status")
    def api_mcp_status() -> Dict[str, Any]:
        return {**mcp_setup_mod.mcp_status(), "auto_connect": bool(cfg.mcp_auto_connect)}

    @app.post("/api/mcp/auto")
    def api_mcp_auto(payload: McpAutoRequest) -> Dict[str, Any]:
        """Zapne / vypne automatické připojení k AI aplikacím při startu (už připojené nechá být)."""
        cfg.mcp_auto_connect = payload.enabled
        cfg.save()
        return {"auto_connect": cfg.mcp_auto_connect}

    @app.post("/api/mcp/setup")
    async def api_mcp_setup(payload: McpSetupRequest = McpSetupRequest()) -> Dict[str, Any]:
        return await run_in_threadpool(mcp_setup_mod.run_setup, payload.targets, None, payload.force_create)

    # --- Zvuk z videa a stahování z YouTube ---

    def _tool_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except media_tools.ToolBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except media_tools.MediaToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _tool_out_dir(raw: str) -> Path:
        out_dir = _tool_call(media_tools.resolve_output_dir, cfg, raw)
        if raw.strip() and str(out_dir) != cfg.media_tools_dir:
            cfg.media_tools_dir = str(out_dir)  # příště nabídnout stejnou složku
            cfg.save()
        return out_dir

    def _tool_job_or_404(kind: str) -> media_tools.MediaToolJob:
        if kind not in tool_jobs:
            raise HTTPException(status_code=404, detail="Neznámá úloha.")
        return tool_jobs[kind]

    @app.get("/api/media-tools")
    def api_media_tools() -> Dict[str, Any]:
        return {"out_dir": str(media_tools.default_output_dir(cfg)), "audio_formats": media_tools.AUDIO_FORMATS,
                "video_formats": media_tools.VIDEO_FORMATS}

    @app.post("/api/media-tools/audio")
    def api_audio_extract(payload: AudioExtractRequest) -> Dict[str, Any]:
        """Vytáhne zvuk z videa (běží na pozadí, průběh v …/audio/status)."""
        if payload.media_id is not None:
            row = _media_row_or_404(payload.media_id)
            if row["media_type"] != "video":
                raise HTTPException(status_code=400, detail="Zvuk jde vytáhnout jen z videa, tohle je fotka.")
            src = resolve_media_abs_path(cfg, row["rel_path"], row["source_id"])
            if src is None:
                raise HTTPException(status_code=409, detail="Disk s videem není připojený.")
        elif payload.path.strip():
            src = Path(payload.path.strip().strip('"'))
            if not src.is_absolute() or not src.is_file():
                raise HTTPException(status_code=404, detail="Soubor s videem nebyl nalezen (zadejte celou cestu).")
        else:
            raise HTTPException(status_code=400, detail="Chybí video — zadejte media_id nebo cestu k souboru.")
        return _tool_call(tool_jobs["audio"].extract, Path(src), _tool_out_dir(payload.out_dir), payload.format,
                          payload.bitrate, payload.start_sec, payload.end_sec, payload.normalize)

    @app.get("/api/media-tools/youtube/info")
    def api_youtube_info(url: str = Query(...)) -> Dict[str, Any]:
        return _tool_call(media_tools.youtube_info, url)

    @app.post("/api/media-tools/youtube")
    def api_youtube_download(payload: YoutubeRequest) -> Dict[str, Any]:
        """Stáhne video nebo jen zvuk z YouTube (běží na pozadí, průběh v …/youtube/status)."""
        return _tool_call(tool_jobs["youtube"].download, payload.url, _tool_out_dir(payload.out_dir), payload.format,
                          payload.max_height, payload.bitrate)

    @app.get("/api/media-tools/{kind}/status")
    def api_tool_status(kind: str) -> Dict[str, Any]:
        return _tool_job_or_404(kind).status()

    @app.post("/api/media-tools/{kind}/stop")
    def api_tool_stop(kind: str) -> Dict[str, Any]:
        return _tool_job_or_404(kind).stop()

    @app.post("/api/media-tools/{kind}/reveal")
    def api_tool_reveal(kind: str) -> Dict[str, Any]:
        path = Path((_tool_job_or_404(kind).status().get("result") or {}).get("path") or "")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Soubor už na místě není.")
        try:
            _reveal_file_in_os(path)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Složku nelze otevřít: {exc}") from exc
        return {"ok": True, "path": str(path)}

    @app.post("/api/projects/{project_id}/export")
    def api_project_export_file(project_id: int, fmt: str = Query(default="xml")) -> Dict[str, Any]:
        """Uloží XML (Premiere / DaVinci) nebo CSV do data/exports a vrátí cestu k souboru."""
        proj = _project_or_404(project_id)
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        if fmt not in ("xml", "csv", "srt", "vtt"):
            raise HTTPException(status_code=400, detail="Formát musí být xml, csv, srt nebo vtt.")
        cues = subs_mod.project_cues(db, proj)
        if fmt in ("srt", "vtt") and not cues:
            raise HTTPException(status_code=400, detail="V záběrech projektu není přepsaná řeč — titulky nejsou z čeho udělat.")
        content = {"xml": lambda: build_xmeml(proj, cfg), "csv": lambda: build_csv(proj, cfg),
                   "srt": lambda: subs_mod.to_srt(cues), "vtt": lambda: subs_mod.to_vtt(cues)}[fmt]()
        out = cfg.data_path / "exports" / f"{safe_filename(proj['name'], 60)}.{fmt}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
        res: Dict[str, Any] = {"path": str(out), "format": fmt, "items": len(proj["items"]), "subtitles": len(cues)}
        if fmt == "xml" and cues:
            # Titulky vedle XML — v Premiere / DaVinci: Import → titulky (SRT) na stopu nad videem
            srt = out.with_suffix(".srt")
            srt.write_text(subs_mod.to_srt(cues), encoding="utf-8")
            res["srt_path"] = str(srt)
        return res

    @app.get("/api/projects/{project_id}/subtitles.{fmt}")
    def api_project_subtitles(project_id: int, fmt: str, download: bool = Query(default=False)) -> Response:
        proj = _project_or_404(project_id)
        if fmt not in ("srt", "vtt"):
            raise HTTPException(status_code=404, detail="Formát titulků je srt nebo vtt.")
        cues = subs_mod.project_cues(db, proj)
        content = subs_mod.to_srt(cues) if fmt == "srt" else subs_mod.to_vtt(cues)
        if download:
            return _download(content, f"{safe_filename(proj['name'])}.{fmt}", "text/plain; charset=utf-8")
        return Response(content=content, media_type="text/vtt; charset=utf-8" if fmt == "vtt" else "text/plain; charset=utf-8",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/projects/{project_id}/subtitles")
    def api_project_subtitle_cues(project_id: int) -> Dict[str, Any]:
        cues = subs_mod.project_cues(db, _project_or_404(project_id))
        return {"cues": cues, "summary": subs_mod.summary(cues)}

    # --- Hudba a střih do rytmu ---

    def _music_dir() -> Path:
        d = cfg.data_path / "music"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _analyze_music_file(path: Path) -> Dict[str, Any]:
        try:
            y = music_mod.load_music(str(path))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return music_mod.analyze_music(y)

    def _music_payload(project_id: int) -> Dict[str, Any]:
        proj = _project_or_404(project_id)
        mus = proj.get("music")
        if mus and mus.get("analysis"):
            an = mus["analysis"]
            mus = {**mus, "tempo": an.get("tempo"), "duration": an.get("duration"),
                   "beats_on_timeline": music_mod.beats_in_range(an, float(mus.get("offset_sec") or 0.0),
                                                                 float(proj.get("total_sec") or 0.0))}
        return {"project": proj, "music": mus}

    def _set_music(project_id: int, path: Path, payload: Optional[MusicRequest] = None) -> Dict[str, Any]:
        analysis = _analyze_music_file(path)
        offset = payload.offset_sec if payload and payload.offset_sec is not None else music_mod.suggest_offset(analysis)
        mode = payload.audio_mode if payload and payload.audio_mode in ("music", "mix", "original") else None
        db.set_project_music(project_id, str(path), analysis, offset_sec=offset,
                             volume=payload.volume if payload else None, audio_mode=mode or "music")
        return _music_payload(project_id)

    @app.post("/api/projects/{project_id}/music")
    def api_project_music_set(project_id: int, payload: MusicRequest) -> Dict[str, Any]:
        """Nastaví hudbu podle cesty na disku a najde v ní tempo a beaty."""
        _project_or_404(project_id)
        if payload.path:
            path = Path(payload.path.strip().strip('"'))
            if not path.is_file():
                raise HTTPException(status_code=404, detail="Soubor s hudbou nebyl nalezen.")
            return _set_music(project_id, path, payload)
        mode = payload.audio_mode if payload.audio_mode in ("music", "mix", "original") else None
        if payload.audio_mode is not None and mode is None:
            raise HTTPException(status_code=400, detail="Režim zvuku je music, mix nebo original.")
        proj = _project_or_404(project_id)
        if not proj.get("music"):
            raise HTTPException(status_code=400, detail="Projekt zatím nemá hudbu — nejdřív ji vyberte.")
        db.set_project_music(project_id, proj["music"]["path"], None, offset_sec=payload.offset_sec,
                             volume=payload.volume, audio_mode=mode)
        return _music_payload(project_id)

    @app.post("/api/projects/{project_id}/music/upload")
    async def api_project_music_upload(project_id: int, file: UploadFile = File(...)) -> Dict[str, Any]:
        """Nahraje hudbu z prohlížeče (uloží se do data/music) a najde v ní beaty."""
        _project_or_404(project_id)
        name = safe_filename(Path(file.filename or "hudba").stem, 60) + _audio_upload_ext(file.filename or "", ".mp3")
        dest = _music_dir() / f"{project_id:03d}_{name}"
        with dest.open("wb") as fh:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        return await run_in_threadpool(_set_music, project_id, dest, None)

    @app.delete("/api/projects/{project_id}/music")
    def api_project_music_delete(project_id: int) -> Dict[str, Any]:
        if not db.set_project_music(project_id, None):
            raise HTTPException(status_code=404, detail="Projekt nebyl nalezen.")
        return _music_payload(project_id)

    @app.get("/api/projects/{project_id}/music")
    def api_project_music(project_id: int) -> Dict[str, Any]:
        return _music_payload(project_id)

    @app.get("/api/projects/{project_id}/music/file")
    def api_project_music_file(project_id: int) -> FileResponse:
        mus = _project_or_404(project_id).get("music")
        if not mus or not Path(mus["path"]).is_file():
            raise HTTPException(status_code=404, detail="Hudba nebyla nalezena.")
        return _media_file_response(mus["path"], "audio/mpeg")

    @app.post("/api/projects/{project_id}/fit-to-beats")
    def api_project_fit_beats(project_id: int, payload: FitBeatsRequest) -> Dict[str, Any]:
        """Upraví délky záběrů tak, aby každý střih padl na beat (nebo začátek taktu) hudby."""
        proj = _project_or_404(project_id)
        mus = proj.get("music")
        if not mus or not mus.get("analysis"):
            raise HTTPException(status_code=400, detail="Projekt nemá hudbu — nejdřív ji vyberte.")
        if not proj["items"]:
            raise HTTPException(status_code=400, detail="Projekt je prázdný.")
        try:
            times, summary = music_mod.fit_clips_to_beats(
                proj["items"], mus["analysis"], float(mus.get("offset_sec") or 0.0),
                beats_per_clip=payload.beats_per_clip, unit="bars" if payload.unit == "bars" else "beats",
                min_clip_sec=payload.min_clip_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        db.set_clip_times(project_id, times, "Střih do hudby")
        out = _music_payload(project_id)
        out["fit"] = summary
        return out

    # --- Historie úprav (Ctrl+Z / Ctrl+Y) ---

    @app.post("/api/projects/{project_id}/undo")
    def api_project_undo(project_id: int) -> Dict[str, Any]:
        _project_or_404(project_id)
        label = db.undo_clip_project(project_id)
        if label is None:
            raise HTTPException(status_code=409, detail="Není co vrátit.")
        return {"undone": label, "project": _project_or_404(project_id)}

    @app.post("/api/projects/{project_id}/redo")
    def api_project_redo(project_id: int) -> Dict[str, Any]:
        _project_or_404(project_id)
        label = db.redo_clip_project(project_id)
        if label is None:
            raise HTTPException(status_code=409, detail="Není co zopakovat.")
        return {"redone": label, "project": _project_or_404(project_id)}

    # --- Analýza záběrů: kvalita, nejlepší momenty, zvuky, popisy pro agenta ---

    def _analysis_payload(st: Dict[str, Any], include_flags: bool = False) -> Dict[str, Any]:
        st["enabled"] = {"analysis": bool(cfg.enable_shot_analysis), "audio": bool(cfg.enable_audio_tags)}
        st["audio_model"] = analyzer.audio_model_name
        if include_flags:
            st["flags"] = flag_counts(db)
        return st

    @app.get("/api/analysis/status")
    def api_analysis_status() -> Dict[str, Any]:
        return _analysis_payload(analysis_jobs.status(), include_flags=True)

    @app.post("/api/analysis/start")
    def api_analysis_start() -> Dict[str, Any]:
        db.set_meta("analysis_paused", "0")
        try:
            return _analysis_payload(analysis_jobs.start(user=True))
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/analysis/stop")
    def api_analysis_stop() -> Dict[str, Any]:
        db.set_meta("analysis_paused", "1")
        return _analysis_payload(analysis_jobs.stop(user=True))

    @app.get("/api/analysis/vocabulary")
    def api_analysis_vocabulary() -> Dict[str, Any]:
        return {"sounds": [cs for cs, _en in SOUND_LABELS if cs != "ticho"], "shot_types": [cs for cs, _en in SHOT_TYPES]}

    @app.get("/api/media/{media_id}/analysis")
    def api_media_analysis(
        media_id: int,
        in_sec: Optional[float] = Query(default=None, ge=0),
        out_sec: Optional[float] = Query(default=None, ge=0),
        seconds: bool = Query(default=False, description="Přidat hodnoty po sekundách (graf)"),
    ) -> Dict[str, Any]:
        _media_row_or_404(media_id)
        out: Dict[str, Any] = {"media_id": media_id, "analysis": analyzer.media_analysis(media_id)}
        if in_sec is not None:
            out["range"] = analyzer.range_quality(media_id, in_sec, out_sec if out_sec is not None else in_sec + 1)
        if seconds:
            out["seconds"] = analyzer.seconds(media_id, in_sec, out_sec)
        return out

    @app.post("/api/media/{media_id}/analyze")
    def api_media_analyze(media_id: int) -> Dict[str, Any]:
        """Analyzovat hned teď (otevřené video)."""
        _media_row_or_404(media_id)
        if index_jobs.is_running:
            raise HTTPException(status_code=409, detail="Právě běží indexace — analýza se doplní potom.")
        try:
            res = analyzer.process_media(media_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Analýza média %s selhala", media_id)
            raise HTTPException(status_code=500, detail=f"Analýza selhala: {exc}")
        if res.get("skipped"):
            raise HTTPException(status_code=503, detail=f"Nejde analyzovat: {res['skipped']}.")
        return {"result": res, "analysis": analyzer.media_analysis(media_id)}

    @app.get("/api/media/{media_id}/highlights")
    def api_media_highlights(
        media_id: int,
        length: float = Query(default=4.0, ge=1.0, le=60.0),
        count: int = Query(default=5, ge=1, le=20),
    ) -> Dict[str, Any]:
        """Nejlepší momenty videa (ostré, stabilní, kde se něco děje / je slyšet / jsou lidé)."""
        media = _media_row_or_404(media_id)
        if media["media_type"] != "video":
            raise HTTPException(status_code=400, detail="Nejlepší momenty jsou jen u videí.")
        hl = analyzer.highlights(media_id, length=length, count=count)
        return {"media_id": media_id, "highlights": hl, "analyzed": analyzer.media_analysis(media_id) is not None}

    @app.post("/api/shots/describe")
    def api_shots_describe(payload: DescribeRequest) -> Dict[str, Any]:
        """Popis záběrů pro agenta v jednom volání (typ, kvalita, děj, kdo/co, řeč, zvuky, nejlepší moment)."""
        refs: List[Dict[str, Any]] = [r.model_dump() for r in payload.shots]
        if payload.project_id is not None:
            proj = _project_or_404(payload.project_id)
            refs += [{"media_id": it["media_id"], "in_sec": it["in_sec"], "out_sec": it["out_sec"], "item_id": it["id"],
                      "position": n} for n, it in enumerate(proj["items"], start=1)]
        if not refs:
            raise HTTPException(status_code=400, detail="Žádné záběry k popsání.")
        out = []
        for ref in refs[:60]:
            try:
                d = describe_shot(db, analyzer, int(ref["media_id"]), ref.get("in_sec"), ref.get("out_sec"))
            except KeyError:
                d = {"media_id": ref["media_id"], "error": "Médium nebylo nalezeno."}
            for k in ("item_id", "position"):
                if k in ref:
                    d[k] = ref[k]
            out.append(d)
        return {"shots": out, "truncated": len(refs) > 60}

    # --- Akce (výlety, oslavy…) ---

    @app.get("/api/events")
    def api_events(q: str = Query(default=""), limit: int = Query(default=500, ge=1, le=5000)) -> Dict[str, Any]:
        return {"events": events_mod.list_events(db, q, limit)}

    @app.get("/api/events/dismissed")
    def api_events_dismissed(q: str = Query(default=""), limit: int = Query(default=500, ge=1, le=5000)) -> Dict[str, Any]:
        return {"events": events_mod.list_events(db, q, limit, dismissed=True)}

    @app.post("/api/events/rebuild")
    def api_events_rebuild() -> Dict[str, Any]:
        res = events_mod.rebuild_events(
            db,
            cfg.event_gap_hours,
            cfg.event_max_km,
            same_place_km=cfg.event_same_place_km,
            multiday_min_per_day=cfg.event_multiday_min_per_day,
            home_country=cfg.event_home_country,
            trip_max_gap_days=cfg.event_trip_max_gap_days,
        )
        return {**res, "events": events_mod.list_events(db)}

    @app.post("/api/events/merge")
    def api_events_merge(payload: EventMergeRequest) -> Dict[str, Any]:
        src = [int(s) for s in payload.source_ids if int(s) != int(payload.target_id)]
        if not src:
            raise HTTPException(status_code=400, detail="Vyberte alespoň dvě různé akce ke sloučení.")
        res = events_mod.merge_events(db, payload.target_id, src, name=payload.name)
        if not res:
            raise HTTPException(status_code=404, detail="Některá z vybraných akcí nebyla nalezena.")
        return {**res, "events": events_mod.list_events(db)}

    @app.get("/api/events/{event_id}")
    def api_event(event_id: int) -> Dict[str, Any]:
        ev = events_mod.get_event(db, event_id)
        if not ev:
            raise HTTPException(status_code=404, detail="Akce nebyla nalezena.")
        return {"event": ev}

    @app.patch("/api/events/{event_id}")
    def api_event_rename(event_id: int, payload: EventRename) -> Dict[str, Any]:
        if not events_mod.rename_event(db, event_id, payload.name):
            raise HTTPException(status_code=404, detail="Akce nebyla nalezena.")
        return {"event": events_mod.get_event(db, event_id)}

    @app.delete("/api/events/{event_id}")
    def api_event_dismiss(event_id: int) -> Dict[str, Any]:
        res = events_mod.dismiss_event(db, event_id)
        if not res:
            raise HTTPException(status_code=404, detail="Akce nebyla nalezena.")
        return {**res, "events": events_mod.list_events(db), "dismissed": events_mod.list_events(db, dismissed=True)}

    @app.post("/api/events/{event_id}/restore")
    def api_event_restore(event_id: int) -> Dict[str, Any]:
        res = events_mod.restore_event(db, event_id)
        if not res:
            raise HTTPException(status_code=404, detail="Zrušená akce nebyla nalezena.")
        return {**res, "events": events_mod.list_events(db), "dismissed": events_mod.list_events(db, dismissed=True)}

    # --- Kolekce (oblíbené, B-roll…) a uložená hledání ---

    def _collection_or_404(cid: int) -> Dict[str, Any]:
        col = db.get_collection(cid)
        if not col:
            raise HTTPException(status_code=404, detail="Kolekce nebyla nalezena.")
        return col

    @app.get("/api/collections")
    def api_collections() -> Dict[str, Any]:
        return {"collections": db.list_collections()}

    @app.post("/api/collections")
    def api_collection_create(payload: CollectionCreate) -> Dict[str, Any]:
        cid = db.create_collection(payload.name.strip(), payload.note)
        return {"collection": _collection_or_404(cid), "collections": db.list_collections()}

    @app.get("/api/collections/{collection_id}")
    def api_collection(collection_id: int) -> Dict[str, Any]:
        return {"collection": _collection_or_404(collection_id)}

    @app.patch("/api/collections/{collection_id}")
    def api_collection_update(collection_id: int, payload: CollectionUpdate) -> Dict[str, Any]:
        col = _collection_or_404(collection_id)
        db.rename_collection(collection_id, (payload.name or col["name"]).strip(),
                             payload.note if payload.note is not None else None)
        return {"collection": _collection_or_404(collection_id)}

    @app.delete("/api/collections/{collection_id}")
    def api_collection_delete(collection_id: int) -> Dict[str, Any]:
        if not db.delete_collection(collection_id):
            raise HTTPException(status_code=404, detail="Kolekce nebyla nalezena.")
        return {"collections": db.list_collections()}

    @app.post("/api/collections/{collection_id}/items")
    def api_collection_add(collection_id: int, payload: CollectionItemsAdd) -> Dict[str, Any]:
        try:
            added = db.add_collection_items(collection_id, [it.model_dump() for it in payload.items])
        except KeyError:
            raise HTTPException(status_code=404, detail="Kolekce nebyla nalezena.")
        return {"added": added, "collection": _collection_or_404(collection_id)}

    @app.post("/api/collections/{collection_id}/remove-media")
    def api_collection_remove_media(collection_id: int, payload: CollectionMediaRemove) -> Dict[str, Any]:
        _collection_or_404(collection_id)
        removed = db.remove_collection_media(collection_id, payload.media_ids)
        return {"removed": removed, "collection": _collection_or_404(collection_id)}

    @app.get("/api/collections/{collection_id}/media-ids")
    def api_collection_media_ids(collection_id: int) -> Dict[str, Any]:
        _collection_or_404(collection_id)
        return {"media_ids": db.collection_media_ids(collection_id)}

    @app.post("/api/collections/{collection_id}/folder")
    def api_collection_folder(collection_id: int, payload: CollectionFolderRequest) -> Dict[str, Any]:
        """Skutečná složka z alba (např. Media Pool pro DaVinci Resolve): odkazy na originály nebo kopie."""
        col = _collection_or_404(collection_id)
        if payload.mode not in ("link", "folder") or payload.layout not in ("by_type", "flat"):
            raise HTTPException(status_code=400, detail="Neznámý způsob vytvoření složky.")
        if not col["items"]:
            raise HTTPException(status_code=409, detail="Album je prázdné.")
        root = payload.dest_root.strip().strip('"')
        root_path = Path(os.path.abspath(os.path.expanduser(root))) if root else cfg.data_path / "alba"
        dest = root_path / safe_folder_name(col["name"])
        items = list(reversed(col["items"]))  # v pořadí přidání
        try:
            return file_export_job.start(
                [it["media_id"] for it in items], str(dest), mode=payload.mode, layout=payload.layout,
                album={"name": col["name"], "items": items, "prune": payload.prune},
            )
        except ExportError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.delete("/api/collection-items/{item_id}")
    def api_collection_item_delete(item_id: int) -> Dict[str, Any]:
        if not db.delete_collection_item(item_id):
            raise HTTPException(status_code=404, detail="Položka nebyla nalezena.")
        return {"ok": True}

    @app.get("/api/saved-searches")
    def api_saved_searches() -> Dict[str, Any]:
        return {"searches": db.list_saved_searches()}

    @app.post("/api/saved-searches")
    def api_saved_search_create(payload: SavedSearchCreate) -> Dict[str, Any]:
        params = {k: v for k, v in payload.params.items() if v not in (None, "", [], False)}
        sid = db.save_search(payload.name.strip(), params)
        return {"id": sid, "searches": db.list_saved_searches()}

    @app.delete("/api/saved-searches/{search_id}")
    def api_saved_search_delete(search_id: int) -> Dict[str, Any]:
        if not db.delete_saved_search(search_id):
            raise HTTPException(status_code=404, detail="Uložené hledání nebylo nalezeno.")
        return {"searches": db.list_saved_searches()}

    @app.post("/api/index/stop")
    def api_index_stop() -> Dict[str, Any]:
        return index_jobs.stop()

    # --- Vlastní předměty („tohle je moje raketa“) ---

    def _co_error(exc: Exception) -> HTTPException:
        return HTTPException(status_code=400, detail=str(exc))

    def _kick_scan(object_ids: Optional[List[int]] = None, rescore_only: bool = False) -> Optional[str]:
        """Spustí (nebo zařadí) hledání; vrátí důvod, proč teď nejde, pokud běží indexace."""
        try:
            custom_jobs.start(object_ids=object_ids, rescore_only=rescore_only)
            return None
        except JobBusyError as exc:
            return str(exc)

    @app.get("/api/custom-objects")
    def api_custom_objects() -> Dict[str, Any]:
        return {"objects": custom_engine.list_objects(), "job": custom_jobs.status()}

    @app.get("/api/custom-objects/status")
    def api_custom_status() -> Dict[str, Any]:
        return {**custom_jobs.status(), "learning": custom_engine.learning_status()}

    @app.post("/api/custom-objects/examples")
    def api_custom_add_example(payload: CustomExampleRequest) -> Dict[str, Any]:
        try:
            obj = custom_engine.add_example(
                payload.media_id,
                payload.bbox,
                name=payload.name,
                object_id=payload.object_id,
                timestamp_sec=payload.timestamp_sec,
                detection_id=payload.detection_id,
                negative=payload.negative,
            )
        except CustomObjectError as exc:
            raise _co_error(exc) from exc
        obj["scan_blocked"] = _kick_scan([obj["id"]])
        return obj

    @app.get("/api/custom-objects/{object_id}")
    def api_custom_get(object_id: int) -> Dict[str, Any]:
        try:
            return custom_engine.get_object(object_id)
        except CustomObjectError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/custom-objects/{object_id}")
    def api_custom_update(object_id: int, payload: CustomObjectUpdate) -> Dict[str, Any]:
        try:
            obj = custom_engine.get_object(object_id)
            if payload.name is not None and payload.name.strip() != obj["name"]:
                obj = custom_engine.rename_object(object_id, payload.name)
            if payload.sensitivity is not None:
                obj = custom_engine.set_sensitivity(object_id, payload.sensitivity)
            return obj
        except CustomObjectError as exc:
            raise _co_error(exc) from exc

    @app.delete("/api/custom-objects/{object_id}")
    def api_custom_delete(object_id: int) -> Dict[str, Any]:
        if custom_jobs.is_running:
            raise HTTPException(status_code=409, detail="Počkejte, až doběhne hledání předmětů.")
        custom_engine.delete_object(object_id)
        return {"ok": True}

    @app.delete("/api/custom-objects/examples/{example_id}")
    def api_custom_delete_example(example_id: int) -> Dict[str, Any]:
        try:
            obj = custom_engine.delete_example(example_id)
        except CustomObjectError as exc:
            raise _co_error(exc) from exc
        obj["scan_blocked"] = _kick_scan([obj["id"]], rescore_only=True)
        return obj

    @app.get("/api/custom-objects/{object_id}/matches")
    def api_custom_matches(
        object_id: int,
        status: str = Query(default="review"),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        try:
            return custom_engine.list_matches(object_id, status=status, limit=limit, offset=offset)
        except CustomObjectError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/custom-objects/matches/{match_id}/decision")
    def api_custom_decide(match_id: int, payload: CustomDecisionRequest) -> Dict[str, Any]:
        try:
            return custom_engine.decide_match(match_id, payload.decision)
        except CustomObjectError as exc:
            raise _co_error(exc) from exc

    @app.post("/api/custom-objects/scan")
    def api_custom_scan(payload: CustomScanRequest) -> Dict[str, Any]:
        if custom_engine.object_count() == 0:
            raise HTTPException(status_code=400, detail="Zatím nemáte žádný vlastní předmět — označte ho na nějaké fotce.")
        try:
            return custom_jobs.start(
                object_ids=payload.object_ids or None,
                thorough=payload.thorough,
                rescore_only=payload.rescore_only,
            )
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/custom-objects/stop")
    def api_custom_stop() -> Dict[str, Any]:
        return custom_jobs.stop()

    # --- Vyhledávání, fasety a Lightbox detail ---

    @app.get("/api/facets")
    def api_facets() -> Dict[str, Any]:
        return db.get_facets()

    def _cams(values: Optional[List[str]]) -> List[str]:
        out: List[str] = []
        for raw in values or []:
            c = str(raw or "").strip()
            if c and c not in out:
                out.append(c)
        return out

    def _csv(raw: Optional[str]) -> List[str]:
        return [x.strip() for x in (raw or "").split(",") if x.strip()]

    @app.get("/api/search")
    def api_search(
        q: str = Query(default=""),
        mode: str = Query(default="all"),
        media_type: str = Query(default="all"),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
        time_from: Optional[str] = Query(default=None),
        time_to: Optional[str] = Query(default=None),
        location: Optional[str] = Query(default=None),
        camera: Optional[List[str]] = Query(default=None),
        objects: Optional[str] = Query(default=None, description="Čárkou oddělené štítky předmětů (EN nebo CZ)"),
        person_ids: Optional[str] = Query(default=None, description="Čárkou oddělená ID osob"),
        custom_object_ids: Optional[str] = Query(default=None, description="Čárkou oddělená ID vlastních předmětů"),
        source_ids: Optional[str] = Query(default=None, description="Čárkou oddělená ID zdrojů (disků/složek)"),
        folder: Optional[str] = Query(default=None),
        bbox: Optional[str] = Query(default=None, description="Oblast na mapě: jih,západ,sever,východ"),
        sort: str = Query(default="relevance"),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        view: str = Query(default="files", description="files | shots (jednotlivé záběry z videí)"),
        min_duration: Optional[float] = Query(default=None, ge=0),
        max_duration: Optional[float] = Query(default=None, ge=0),
        orientation: Optional[str] = Query(default=None),
        min_resolution: Optional[int] = Query(default=None, ge=0),
        min_fps: Optional[float] = Query(default=None, ge=0),
        usable_only: bool = Query(default=False, description="Skrýt rozmazané / roztřesené záběry"),
        sound: str = Query(default="", description="Jen videa s tímto zvukem (potlesk, motor, smích…)"),
        shot_type: Optional[str] = Query(default=None, description="detail | blízký záběr | polocelek | celek | letecký (dron)"),
        event_id: Optional[int] = Query(default=None),
        collection_id: Optional[int] = Query(default=None),
        smart: bool = Query(default=False, description="Hledání přirozenou větou (osoby, místa, data v dotazu)"),
        months: Optional[str] = Query(default=None, description="Čárkou oddělené měsíce 1–12"),
        best_of_series: bool = Query(default=False, description="Ze série podobných fotek jen nejlepší"),
        exclude_origin: Optional[str] = Query(default=None, description="Skrýt: screenshot,chat,social,other,camera"),
        hide_duplicates: bool = Query(default=True, description="Stejnou fotku/video zobrazit jen jednou"),
    ) -> Dict[str, Any]:
        obj_list = [o.strip() for o in (objects or "").split(",") if o.strip()]
        pid_list: List[int] = []
        for raw_pid in (person_ids or "").split(","):
            raw_pid = raw_pid.strip()
            if raw_pid.isdigit():
                pid_list.append(int(raw_pid))

        co_list = [int(x) for x in (custom_object_ids or "").split(",") if x.strip().isdigit()]
        sq = SearchQuery(
            q=q,
            custom_object_ids=co_list,
            source_ids=_ids(source_ids),
            mode=mode,
            media_type=media_type,
            date_from=date_from or None,
            date_to=date_to or None,
            time_from=time_from or None,
            time_to=time_to or None,
            location=location or None,
            cameras=_cams(camera),
            objects=obj_list,
            person_ids=pid_list,
            folder=folder or None,
            bbox=_parse_bbox(bbox),
            sort=sort,
            limit=limit,
            offset=offset,
            view=view,
            min_duration=min_duration,
            max_duration=max_duration,
            orientation=orientation or None,
            min_resolution=min_resolution or None,
            min_fps=min_fps or None,
            usable_only=usable_only,
            sound=sound or "",
            shot_type=shot_type or None,
            event_id=event_id,
            collection_id=collection_id,
            months=_ids(months),
            best_of_series=best_of_series,
            exclude_origins=_csv(exclude_origin),
            hide_duplicates=hide_duplicates,
        )
        understood = _apply_smart(sq, smart)
        res = search_engine.search(sq)
        if understood is not None:
            res["understood"] = understood
        return res

    @app.get("/api/search/export")
    def api_search_export(
        fmt: str = Query(default="csv", description="csv | txt | json"),
        q: str = Query(default=""),
        mode: str = Query(default="all"),
        media_type: str = Query(default="all"),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
        time_from: Optional[str] = Query(default=None),
        time_to: Optional[str] = Query(default=None),
        location: Optional[str] = Query(default=None),
        camera: Optional[List[str]] = Query(default=None),
        objects: Optional[str] = Query(default=None),
        person_ids: Optional[str] = Query(default=None),
        custom_object_ids: Optional[str] = Query(default=None),
        source_ids: Optional[str] = Query(default=None),
        folder: Optional[str] = Query(default=None),
        bbox: Optional[str] = Query(default=None),
        sort: str = Query(default="relevance"),
        view: str = Query(default="files"),
        min_duration: Optional[float] = Query(default=None, ge=0),
        max_duration: Optional[float] = Query(default=None, ge=0),
        orientation: Optional[str] = Query(default=None),
        min_resolution: Optional[int] = Query(default=None, ge=0),
        min_fps: Optional[float] = Query(default=None, ge=0),
        usable_only: bool = Query(default=False),
        sound: str = Query(default=""),
        shot_type: Optional[str] = Query(default=None),
        event_id: Optional[int] = Query(default=None),
        collection_id: Optional[int] = Query(default=None),
        similar_media_id: Optional[int] = Query(default=None),
        similar_t: Optional[float] = Query(default=None, ge=0),
        smart: bool = Query(default=False, description="Hledání přirozenou větou (osoby, místa, data v dotazu)"),
        months: Optional[str] = Query(default=None, description="Čárkou oddělené měsíce 1–12"),
        best_of_series: bool = Query(default=False, description="Ze série podobných fotek jen nejlepší"),
        exclude_origin: Optional[str] = Query(default=None, description="Skrýt: screenshot,chat,social,other,camera"),
        hide_duplicates: bool = Query(default=True, description="Stejnou fotku/video zobrazit jen jednou"),
    ) -> Response:
        """Hromadný export všech vyfiltrovaných výsledků (CSV / TXT / JSON) včetně cest, osob, AI popisů a hodnocení."""
        import datetime as _dt
        from findex.search_export import enrich_export_rows, format_search_export

        obj_list = [o.strip() for o in (objects or "").split(",") if o.strip()]
        pid_list = [int(x) for x in (person_ids or "").split(",") if x.strip().isdigit()]
        co_list = [int(x) for x in (custom_object_ids or "").split(",") if x.strip().isdigit()]
        cam_list = _cams(camera)

        def _make_sq(offset: int, limit: int) -> SearchQuery:
            sq_page = SearchQuery(
                q=q,
                custom_object_ids=co_list,
                source_ids=_ids(source_ids),
                mode=mode,
                media_type=media_type,
                date_from=date_from or None,
                date_to=date_to or None,
                time_from=time_from or None,
                time_to=time_to or None,
                location=location or None,
                cameras=cam_list,
                objects=obj_list,
                person_ids=pid_list,
                folder=folder or None,
                bbox=_parse_bbox(bbox),
                sort=sort,
                limit=limit,
                offset=offset,
                view=view,
                min_duration=min_duration,
                max_duration=max_duration,
                orientation=orientation or None,
                min_resolution=min_resolution,
                min_fps=min_fps,
                usable_only=usable_only,
                sound=sound or "",
                shot_type=shot_type or None,
                event_id=event_id,
                collection_id=collection_id,
                months=_ids(months),
                best_of_series=best_of_series,
                exclude_origins=_csv(exclude_origin),
                hide_duplicates=hide_duplicates,
                detail="ids" if fmt == "ids" else "export",
            )
            _apply_smart(sq_page, smart)
            return sq_page

        # Celý výsledek bez stropu (dřív 50 000 → u velkého archivu by se zbytek potichu nezkopíroval).
        # Metadata se doplňují po stránkách, ať v paměti nezůstávají i karty výsledků.
        rows: List[Dict[str, Any]] = []
        found_ids: Dict[int, None] = {}
        page_size = 1_000_000 if fmt == "ids" else 10_000
        offset = 0
        while True:
            sq = _make_sq(offset, page_size)
            if similar_media_id is not None:
                try:
                    page = search_engine.similar(similar_media_id, similar_t, sq)
                except KeyError:
                    raise HTTPException(status_code=404, detail="Referenční médium nebylo nalezeno.")
            else:
                page = search_engine.search(sq)
            chunk = page.get("items") or []
            if fmt == "ids":
                found_ids.update((int(it["id"]), None) for it in chunk)
            else:
                rows.extend(enrich_export_rows(db, cfg, chunk))
            total = int(page.get("total") or 0)
            offset += len(chunk)
            if not chunk or offset >= total:
                break

        note_parts = []
        if q.strip():
            note_parts.append(f"dotaz: {q.strip()}")
        if media_type and media_type != "all":
            note_parts.append(f"typ: {media_type}")
        if date_from or date_to:
            note_parts.append(f"datum: {date_from or '…'}–{date_to or '…'}")
        if location:
            note_parts.append(f"místo: {location}")
        if cam_list:
            note_parts.append(f"zařízení: {', '.join(cam_list)}")
        if folder:
            note_parts.append(f"složka: {folder}")
        if sound:
            note_parts.append(f"zvuk: {sound}")
        if usable_only:
            note_parts.append("jen použitelné")
        if similar_media_id is not None:
            note_parts.append(f"podobné k #{similar_media_id}")

        if fmt == "ids":  # jen čísla médií (pro kopírování souborů do složky / ZIP)
            return Response(
                content=json.dumps({"ids": list(found_ids)}),
                media_type="application/json",
            )
        payload, media_type_hdr, ext = format_search_export(rows, fmt=fmt, query_note=" · ".join(note_parts))
        stamp = _dt.datetime.now().strftime("%Y-%m-%d")
        return Response(
            content=payload,
            media_type=media_type_hdr,
            headers={"Content-Disposition": f'attachment; filename="findex_export_{stamp}.{ext}"'},
        )

    @app.get("/api/similar")
    def api_similar(
        media_id: int = Query(...),
        t: Optional[float] = Query(default=None, ge=0, description="Čas ve videu (s)"),
        media_type: str = Query(default="all"),
        camera: Optional[List[str]] = Query(default=None),
        source_ids: Optional[str] = Query(default=None),
        view: str = Query(default="files"),
        orientation: Optional[str] = Query(default=None),
        min_resolution: Optional[int] = Query(default=None, ge=0),
        min_fps: Optional[float] = Query(default=None, ge=0),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        exclude_origin: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        """Vizuálně podobné fotky / záběry k fotce nebo k danému místu ve videu."""
        sq = SearchQuery(
            media_type=media_type,
            cameras=_cams(camera),
            source_ids=_ids(source_ids),
            view=view,
            orientation=orientation or None,
            min_resolution=min_resolution or None,
            min_fps=min_fps or None,
            exclude_origins=_csv(exclude_origin),
            limit=limit,
            offset=offset,
        )
        try:
            return search_engine.similar(media_id, t, sq)
        except KeyError:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")

    @app.get("/api/map/points")
    def api_map_points(
        request: Request,
        q: str = Query(default=""),
        mode: str = Query(default="all"),
        media_type: str = Query(default="all"),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
        time_from: Optional[str] = Query(default=None),
        time_to: Optional[str] = Query(default=None),
        location: Optional[str] = Query(default=None),
        camera: Optional[List[str]] = Query(default=None),
        objects: Optional[str] = Query(default=None),
        person_ids: Optional[str] = Query(default=None),
        custom_object_ids: Optional[str] = Query(default=None),
        source_ids: Optional[str] = Query(default=None),
        folder: Optional[str] = Query(default=None),
        min_duration: Optional[float] = Query(default=None, ge=0),
        max_duration: Optional[float] = Query(default=None, ge=0),
        orientation: Optional[str] = Query(default=None),
        min_resolution: Optional[int] = Query(default=None, ge=0),
        min_fps: Optional[float] = Query(default=None, ge=0),
        sound: str = Query(default=""),
        shot_type: Optional[str] = Query(default=None),
        usable_only: bool = Query(default=False),
        event_id: Optional[int] = Query(default=None),
        collection_id: Optional[int] = Query(default=None),
        smart: bool = Query(default=False, description="Hledání přirozenou větou (osoby, místa, data v dotazu)"),
        months: Optional[str] = Query(default=None, description="Čárkou oddělené měsíce 1–12"),
        best_of_series: bool = Query(default=False, description="Ze série podobných fotek jen nejlepší"),
        exclude_origin: Optional[str] = Query(default=None, description="Skrýt: screenshot,chat,social,other,camera"),
        hide_duplicates: bool = Query(default=True, description="Stejnou fotku/video zobrazit jen jednou"),
    ) -> Response:
        """Všechna místa, kde vznikly fotky/videa odpovídající filtrům galerie (kompaktní gzip JSON)."""
        sq = SearchQuery(
            q=q,
            mode=mode,
            media_type=media_type,
            date_from=date_from or None,
            date_to=date_to or None,
            time_from=time_from or None,
            time_to=time_to or None,
            location=location or None,
            cameras=_cams(camera),
            objects=[o.strip() for o in (objects or "").split(",") if o.strip()],
            person_ids=[int(x) for x in (person_ids or "").split(",") if x.strip().isdigit()],
            custom_object_ids=[int(x) for x in (custom_object_ids or "").split(",") if x.strip().isdigit()],
            source_ids=_ids(source_ids),
            folder=folder or None,
            min_duration=min_duration,
            max_duration=max_duration,
            orientation=orientation or None,
            min_resolution=min_resolution or None,
            min_fps=min_fps or None,
            sound=sound or "",
            shot_type=shot_type or None,
            usable_only=usable_only,
            event_id=event_id,
            collection_id=collection_id,
            months=_ids(months),
            best_of_series=best_of_series,
            exclude_origins=_csv(exclude_origin),
            hide_duplicates=hide_duplicates,
        )
        _apply_smart(sq, smart)
        data = search_engine.map_points(sq)
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) >= 4096 and "gzip" in (request.headers.get("accept-encoding") or "").lower():
            return Response(
                content=gzip.compress(raw, compresslevel=4),
                media_type="application/json; charset=utf-8",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return Response(content=raw, media_type="application/json; charset=utf-8")

    @app.get("/api/map/places")
    def api_map_places() -> Dict[str, Any]:
        """Místa, kde jste fotili, pro pole „Najít místo“ na mapě."""
        return {"places": search_engine.map_places()}

    # --- Poloha ---

    @app.get("/api/geo/status")
    def api_geo_status() -> Dict[str, Any]:
        return geo_jobs.status()

    @app.get("/api/geo/diagnosis")
    def api_geo_diagnosis() -> Dict[str, Any]:
        """Proč soubory nemají polohu — podle příčiny a podle přístroje."""
        return geo_mod.location_diagnosis(db)

    @app.post("/api/geo/run")
    def api_geo_run() -> Dict[str, Any]:
        return geo_jobs.start()

    @app.post("/api/geo/stop")
    def api_geo_stop() -> Dict[str, Any]:
        return geo_jobs.stop()

    @app.post("/api/geo/tracks")
    async def api_geo_track_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
        # Celý soubor se čte do paměti, proto limit; historie polohy za roky má stovky MB
        if (file.size or 0) > 1024**3:
            raise HTTPException(status_code=413, detail="Soubor je větší než 1 GB. Rozdělte ho podle let a nahrajte postupně.")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Soubor je prázdný.")
        try:
            info = await run_in_threadpool(geo_mod.import_track, db, file.filename or "trasa", raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 — poškozený soubor
            raise HTTPException(status_code=400, detail=f"Trasu nejde načíst: {exc}")
        geo_jobs.start(probe=False)
        return {"track": info, "status": geo_jobs.status()}

    @app.delete("/api/geo/tracks/{track_id}")
    def api_geo_track_delete(track_id: int) -> Dict[str, Any]:
        if not geo_mod.delete_track(db, track_id):
            raise HTTPException(status_code=404, detail="Trasa nenalezena.")
        geo_jobs.start(probe=False)
        return geo_jobs.status()

    @app.get("/api/media/{media_id}/location-scopes")
    def api_media_location_scopes(media_id: int) -> Dict[str, Any]:
        """Kolik souborů by dostalo stejnou polohu (jen tento / složka / akce / den stejným přístrojem)."""
        try:
            return {s: len(geo_mod.scope_media_ids(db, media_id, s)) for s in ("single", "folder", "event", "day")}
        except KeyError:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")

    @app.post("/api/media/{media_id}/location")
    def api_media_set_location(media_id: int, body: LocationSet) -> Dict[str, Any]:
        """Ruční poloha (lat/lon), nebo smazání ruční polohy (lat = null)."""
        try:
            ids = geo_mod.scope_media_ids(db, media_id, body.scope)
            n = geo_mod.set_manual_location(db, ids, body.lat, body.lon)
        except KeyError:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        geo_jobs.start(probe=False)  # ruční poloha je nový pevný bod pro odhad okolních záběrů
        threading.Thread(target=_rebuild_events, name="findex-events", daemon=True).start()
        return {"updated": n, "media": db.get_media_detail(media_id)}

    @app.get("/api/media/{media_id}")
    def api_media_detail(media_id: int) -> Dict[str, Any]:
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"], detail.get("source_id"))
        detail["hdd_connected"] = abs_path is not None
        detail["abs_path"] = str(abs_path) if abs_path is not None else None
        detail.update(custom_engine.media_annotations(media_id))
        detail["ai"] = ai_engine.media_ai(media_id)
        detail["analysis"] = analyzer.media_analysis(media_id)
        detail["collections"] = db.collections_of_media(media_id)
        ev = db._get_conn().execute("SELECT event_id FROM event_media WHERE media_id = ?", (media_id,)).fetchone()
        detail["event"] = events_mod.get_event(db, int(ev["event_id"])) if ev else None
        return detail

    @app.post("/api/media/{media_id}/describe")
    def api_media_describe(media_id: int, force: bool = Query(default=False)) -> Dict[str, Any]:
        """Popis / přepis hned teď (pro otevřenou fotku nebo video)."""
        if not db.get_media_detail(media_id):
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        if index_jobs.is_running or custom_jobs.is_running:
            raise HTTPException(
                status_code=409,
                detail="Grafická karta je teď obsazená indexací nebo hledáním předmětů — popis se doplní automaticky potom.",
            )
        try:
            return ai_engine.process_media(media_id, force=force)
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    def _ai_text_payload(st: Dict[str, Any]) -> Dict[str, Any]:
        st["models"] = {"caption": ai_engine.caption_model_name, "asr": ai_engine.asr_model_name}
        st["enabled"] = {"captions": bool(cfg.enable_captions), "transcripts": bool(cfg.enable_transcripts)}
        return st

    @app.get("/api/originals/missing")
    def api_media_missing() -> Dict[str, Any]:
        """Které záznamy nemají originál na disku a proč (jen čtení z disku). Jména s jiným zápisem rovnou přepojí."""
        rep = missing_mod.check_originals(db, cfg)
        rep["renamed"] = missing_mod.fix_names(db, rep.pop("_fixes"))
        rep["relinked"] = missing_mod.relink_moved(db, rep.pop("_moves"))
        return rep

    @app.post("/api/originals/missing/remove")
    def api_media_missing_remove() -> Dict[str, Any]:
        """Odebere z indexu záznamy souborů, které na připojeném disku už nejsou (originály se nemažou)."""
        if index_jobs.is_running:
            raise HTTPException(status_code=409, detail="Běží indexace — zkuste to po jejím dokončení.")
        res = missing_mod.remove_missing(db, cfg, _forget_media_rel)
        if res["removed"]:
            threading.Thread(target=_rebuild_events, daemon=True).start()
        return res

    @app.get("/api/ai-text/status")
    def api_ai_text_status() -> Dict[str, Any]:
        return _ai_text_payload(ai_jobs.status())

    @app.post("/api/ai-text/start")
    def api_ai_text_start() -> Dict[str, Any]:
        db.set_meta("ai_text_paused", "0")
        try:
            search_engine.release_vram()
            return _ai_text_payload(ai_jobs.start(user=True))
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/ai-text/stop")
    def api_ai_text_stop() -> Dict[str, Any]:
        db.set_meta("ai_text_paused", "1")
        return _ai_text_payload(ai_jobs.stop(user=True))

    @app.post("/api/ai-text/redo-transcripts")
    def api_ai_text_redo_transcripts() -> Dict[str, Any]:
        """Přepíše znovu řeč ve videích, kde už nějaká je (novější přepis). Do té doby platí ten původní."""
        n = ai_engine.queue_transcripts_again()
        db.set_meta("ai_text_paused", "0")
        started = True
        try:
            st = ai_jobs.start(user=True)
        except JobBusyError:
            st, started = ai_jobs.status(), False  # naváže samo po indexaci
        return {"queued": n, "started": started, "status": _ai_text_payload(st)}

    # --- Zpřesnění starších souborů bez nové indexace ---

    @app.get("/api/improve")
    def api_improve_status() -> Dict[str, Any]:
        """Co z dřívějška jde zpřesnit novějším způsobem a kolika souborů se to týká."""
        n = db._get_conn().execute(
            "SELECT COUNT(*) FROM media_ai_text WHERE transcript_at IS NOT NULL AND COALESCE(transcript, '') != ''"
        ).fetchone()[0]
        return {"ocr": ocr_refresh.status(), "photos": analyzer.old_photo_count(), "transcripts": int(n)}

    @app.post("/api/analysis/redo-photos")
    def api_analysis_redo_photos() -> Dict[str, Any]:
        """Přeměří ostrost fotek jemnějším způsobem."""
        n = analyzer.queue_photos_again()
        db.set_meta("analysis_paused", "0")
        started = True
        try:
            analysis_jobs.start(user=True)
        except JobBusyError:
            started = False  # naváže samo po indexaci
        return {"queued": n, "started": started}

    @app.get("/api/ocr/refresh")
    def api_ocr_refresh_status() -> Dict[str, Any]:
        return ocr_refresh.status()

    @app.post("/api/ocr/refresh")
    def api_ocr_refresh_start() -> Dict[str, Any]:
        try:
            return ocr_refresh.start()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/ocr/refresh/stop")
    def api_ocr_refresh_stop() -> Dict[str, Any]:
        return ocr_refresh.stop()

    @app.get("/api/media/{media_id}/original")
    def api_media_original(media_id: int) -> FileResponse:
        """Přísně read-only streamování originálu (včetně Range pro video), když je HDD připojen."""
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"], detail.get("source_id"))
        if abs_path is None:
            raise HTTPException(
                status_code=503,
                detail="Externí HDD je odpojen nebo soubor na disku neexistuje.",
            )
        mime, _ = mimetypes.guess_type(str(abs_path))
        return FileResponse(str(abs_path), media_type=mime or "application/octet-stream")

    @app.post("/api/media/{media_id}/open")
    def api_media_open(media_id: int) -> Dict[str, Any]:
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"], detail.get("source_id"))
        if abs_path is None:
            raise HTTPException(status_code=503, detail="Externí HDD je odpojen — originál nelze otevřít.")
        try:
            _open_file_in_os(abs_path)
            return {"ok": True, "path": str(abs_path)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Nelze otevřít soubor: {exc}") from exc

    @app.post("/api/media/{media_id}/reveal")
    def api_media_reveal(media_id: int) -> Dict[str, Any]:
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"], detail.get("source_id"))
        if abs_path is None:
            raise HTTPException(status_code=503, detail="Externí HDD je odpojen — složku nelze otevřít.")
        try:
            _reveal_file_in_os(abs_path)
            return {"ok": True, "path": str(abs_path)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Nelze otevřít správce souborů: {exc}") from exc

    # --- Lidé (shlukování, přejmenování, sloučení, návrhy podobných, skrytí šumu) ---

    @app.get("/api/persons")
    def api_list_persons(include_hidden: bool = Query(default=False)) -> Dict[str, Any]:
        persons = db.list_persons(include_hidden=include_hidden)
        return {"total": len(persons), "persons": persons}

    @app.get("/api/persons/suggestions")
    def api_person_suggestions(
        person_id: Optional[int] = Query(default=None),
        min_similarity: float = Query(default=0.42, ge=0.0, le=1.0),
        limit: int = Query(default=24, ge=1, le=100),
    ) -> Dict[str, Any]:
        suggestions = suggest_person_merges(
            db=db,
            face_store=face_store,
            min_similarity=min_similarity,
            limit=limit,
            for_person_id=person_id,
        )
        return {"suggestions": suggestions}

    @app.get("/api/persons/{person_id}/faces")
    def api_person_faces(
        person_id: int,
        limit: int = Query(default=8, ge=1, le=24),
    ) -> Dict[str, Any]:
        faces = db.get_person_faces(person_id, limit=limit)
        return {"person_id": person_id, "faces": faces}

    @app.patch("/api/persons/{person_id}")
    def api_update_person(person_id: int, payload: PersonUpdateRequest) -> Dict[str, Any]:
        changed = False
        if payload.name is not None:
            ok = db.rename_person(person_id, payload.name)
            if not ok:
                raise HTTPException(status_code=404, detail="Osoba nebyla nalezena nebo jméno je prázdné.")
            changed = True
        if payload.is_hidden is not None:
            ok = db.set_person_hidden(person_id, payload.is_hidden)
            if not ok:
                raise HTTPException(status_code=404, detail="Osoba nebyla nalezena.")
            changed = True
        if not changed:
            raise HTTPException(status_code=400, detail="Nebyla zadána žádná změna.")
        return {"ok": True, "person_id": person_id}

    @app.post("/api/persons/merge")
    def api_merge_persons(payload: PersonMergeRequest) -> Dict[str, Any]:
        try:
            res = db.merge_persons(payload.target_id, payload.source_ids, new_name=payload.new_name)
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/persons/{person_id}/remove-media")
    def api_remove_person_from_media(person_id: int, payload: PersonRemoveMediaRequest) -> Dict[str, Any]:
        """Hromadně označí, že daná osoba na vybraných fotkách/videích není (a zapamatuje si to pro shlukování)."""
        try:
            res = db.remove_person_from_media(person_id, payload.media_ids)
            return {"ok": True, **res}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- „Tohle není obličej“ (opravy falešných detekcí + učení) ---

    def _face_learning_kick() -> None:
        from findex import face_quality

        # Víc oprav rychle za sebou = jedno přeučení po krátké pauze (žádná ztracená ani souběžná učení)
        face_quality.schedule_retrain(db, face_store)

    @app.post("/api/faces/not-face")
    def api_faces_not_face(payload: FaceIdsRequest) -> Dict[str, Any]:
        """Označené výřezy nejsou obličeje — schovat je z osob a naučit se poznávat podobné chyby."""
        from findex import face_quality

        res = face_quality.mark_not_face(db, payload.face_ids)
        _face_learning_kick()
        return {"ok": True, **res, "learning": face_quality.stats(db)}

    @app.post("/api/faces/is-face")
    def api_faces_is_face(payload: FaceIdsRequest) -> Dict[str, Any]:
        """Automaticky schovaný výřez JE obličej — vrátit ho (a pamatovat si to pro učení)."""
        from findex import face_quality

        res = face_quality.mark_is_face(db, payload.face_ids)
        _face_learning_kick()
        return {"ok": True, **res, "learning": face_quality.stats(db)}

    @app.post("/api/persons/{person_id}/not-faces")
    def api_person_not_faces(person_id: int) -> Dict[str, Any]:
        """Celá „osoba“ jsou samé nesmysly (kola, sochy, vzory) — všechno jsou příklady chyb."""
        from findex import face_quality

        try:
            res = face_quality.mark_person_not_faces(db, person_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Osoba nebyla nalezena nebo nemá žádné obličeje.")
        _face_learning_kick()
        return {"ok": True, **res, "learning": face_quality.stats(db)}

    @app.post("/api/persons/dissolve")
    def api_dissolve_persons(payload: PersonDissolveRequest) -> Dict[str, Any]:
        """Rozpustí osobu (nebo všechny osoby daného jména): obličeje zůstanou, jen bez přiřazení."""
        ids = list(payload.person_ids or [])
        if payload.name and payload.name.strip():
            ids += [p["id"] for p in db.find_persons_by_name(payload.name)]
        if not ids:
            raise HTTPException(status_code=404, detail="Žádná taková osoba nebyla nalezena.")
        res = db.dissolve_persons(ids)
        search_engine.clear_rank_cache()
        return {"ok": True, **res}

    @app.get("/api/faces/suspects")
    def api_faces_suspects(
        limit: int = Query(default=60, ge=1, le=300), offset: int = Query(default=0, ge=0)
    ) -> Dict[str, Any]:
        """Výřezy, které Findex sám schoval jako pravděpodobně ne-obličeje (ke kontrole)."""
        from findex import face_quality

        return {**face_quality.list_suspects(db, limit=limit, offset=offset), "learning": face_quality.stats(db)}

    @app.post("/api/persons/cluster")
    def api_cluster_faces(payload: ClusterFacesRequest) -> Dict[str, Any]:
        _ensure_no_job()
        res = cluster_faces(
            db=db,
            face_store=face_store,
            config=cfg,
            eps=payload.eps,
            min_samples=payload.min_samples,
            reset_unnamed=payload.reset_unnamed,
        )
        return {"ok": True, **res}

    # --- Diagnostika (export pro hlášení chyb) ---

    @app.post("/api/diagnostics/export")
    def api_diagnostics_export(payload: DiagnosticsExportRequest) -> Response:
        from findex import face_quality

        report = diag_mod.build_report(
            version=__version__,
            build=boot_build,
            db=db,
            config=cfg,
            jobs={
                "index": index_jobs.status,
                "custom_objects": custom_jobs.status,
                "ai_text": ai_jobs.status,
                "analysis": analysis_jobs.status,
            },
            extra={
                "custom_learning": custom_engine.learning_status,
                "face_learning": lambda: {**face_quality.stats(db), **face_quality.retrain_status()},
            },
            client=payload.client or {},
        )
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return Response(
            content=json.dumps(report, ensure_ascii=False, indent=2, default=str),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="findex-diagnostika-{stamp}.json"'},
        )

    # --- Duplicity (hledání a přehled jen čtou) ---

    @app.get("/api/duplicates")
    def api_list_duplicates(
        match_level: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        return list_duplicate_groups(db, match_level=match_level, limit=limit, offset=offset)

    @app.post("/api/duplicates/scan")
    def api_scan_duplicates(payload: DuplicateScanRequest) -> Dict[str, Any]:
        _ensure_no_job()
        summary = find_duplicates(db, cfg, verify_hash=payload.verify_hash)
        return {"ok": True, "summary": summary}

    @app.get("/api/duplicates/hardlink-check")
    def api_duplicates_hardlink_check() -> Dict[str, Any]:
        """Kolik by ušetřilo propojení duplicit pevnými odkazy — jen čte metadata souborů, nic nemění."""
        from findex.hardlink_check import analyze_hardlink_savings

        return analyze_hardlink_savings(db, cfg)

    # --- Sloučení duplicit pevnými odkazy (jediná akce, která na disku nahrazuje soubory; jen po potvrzení) ---

    def _link_call(fn, *args):
        from findex.link_duplicates import LinkError

        _ensure_no_job()
        if phone_job.busy:
            raise HTTPException(status_code=409, detail="Právě běží import — počkejte na jeho dokončení.")
        try:
            return fn(*args)
        except LinkError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/duplicates/link/status")
    def api_link_status() -> Dict[str, Any]:
        return link_job.status()

    @app.post("/api/duplicates/link/analyze")
    def api_link_analyze() -> Dict[str, Any]:
        """Najde na disku kopie, které jdou sloučit. Jen čte."""
        return _link_call(link_job.analyze)

    @app.post("/api/duplicates/link/start")
    def api_link_start(payload: LinkDuplicatesStart) -> Dict[str, Any]:
        if not payload.confirm:
            raise HTTPException(status_code=400, detail="Sloučení je potřeba potvrdit.")
        return _link_call(link_job.link, payload.plan_id)

    @app.post("/api/duplicates/link/stop")
    def api_link_stop() -> Dict[str, Any]:
        return link_job.stop()

    # --- Série a téměř stejné fotky (nejlepší snímek) ---

    @app.get("/api/series")
    def api_series(
        kind: Optional[str] = Query(default=None, description="burst | similar"),
        limit: int = Query(default=40, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        from findex import series as series_mod

        return series_mod.list_series(db, kind=kind, limit=limit, offset=offset)

    @app.post("/api/series/scan")
    def api_series_scan() -> Dict[str, Any]:
        from findex import series as series_mod

        _ensure_no_job()
        res = series_mod.find_series(db, visual_store)
        search_engine.clear_rank_cache()
        return {"ok": True, "summary": res}

    @app.post("/api/series/best/{media_id}")
    def api_series_best(media_id: int) -> Dict[str, Any]:
        from findex import series as series_mod

        if not series_mod.set_best(db, media_id):
            raise HTTPException(status_code=404, detail="Fotka není v žádné sérii.")
        search_engine.clear_rank_cache()
        return {"ok": True}

    @app.get("/api/duplicates/export")
    def api_export_duplicates(fmt: str = Query(default="csv")) -> Response:
        fmt_clean = "txt" if fmt.lower().strip() == "txt" else "csv"
        content = export_duplicates_content(db, fmt=fmt_clean)
        media_type = "text/csv; charset=utf-8" if fmt_clean == "csv" else "text/plain; charset=utf-8"
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="findex_duplicity.{fmt_clean}"'},
        )

    # --- Export výběru jako kopie souborů (složka / ZIP) ---

    @app.post("/api/export/files")
    def api_export_files(payload: FileExportRequest) -> Dict[str, Any]:
        try:
            return file_export_job.start(payload.media_ids, payload.dest_dir, mode=payload.mode, layout=payload.layout)
        except ExportError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/export/files/status")
    def api_export_files_status() -> Dict[str, Any]:
        return file_export_job.status()

    @app.post("/api/export/files/stop")
    def api_export_files_stop() -> Dict[str, Any]:
        return file_export_job.stop()

    @app.post("/api/export/files/open")
    def api_export_files_open() -> Dict[str, Any]:
        out = file_export_job.status().get("out_path")
        if not out or not Path(out).exists():
            raise HTTPException(status_code=404, detail="Export zatím nic nevytvořil.")
        try:
            if Path(out).is_file():
                _reveal_file_in_os(Path(out))
            else:
                _open_file_in_os(Path(out))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Složku nelze otevřít: {exc}")
        return {"ok": True, "path": out}

    @app.get("/api/export/catalog")
    def api_export_catalog(fmt: str = Query(default="txt")) -> PlainTextResponse:
        fmt_clean = "csv" if fmt.lower().strip() == "csv" else "txt"
        # Vlastní dočasný soubor: dva exporty naráz by si jinak přepsaly společný
        with tempfile.TemporaryDirectory(prefix="findex_katalog_") as tmp:
            out_path, _ = db.export_catalog(Path(tmp) / f"findex_katalog.{fmt_clean}", fmt=fmt_clean)
            text = out_path.read_text(encoding="utf-8")
        media_type = "text/csv; charset=utf-8" if fmt_clean == "csv" else "text/plain; charset=utf-8"
        return PlainTextResponse(
            content=text,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="findex_katalog.{fmt_clean}"'},
        )

    return app
