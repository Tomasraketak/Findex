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

import mimetypes
from contextlib import asynccontextmanager
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from findex import __version__
from findex.config import (
    FindexConfig,
    resolve_archive_root,
    resolve_media_abs_path,
)
from findex.db import FindexDB
from findex.duplicates import (
    export_duplicates_content,
    find_duplicates,
    list_duplicate_groups,
)
from findex.env_check import get_gpu_vram_info
from findex.faces import cluster_faces
from findex.jobs import IndexJobManager, JobBusyError
from findex.folder_picker import FolderPickerError, describe_picked_folder, pick_folder
from findex.search import SearchEngine, SearchQuery
from findex.vectors import VectorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ArchiveConfigUpdate(BaseModel):
    archive_root: str = ""
    archive_volume_label: str = ""
    archive_marker_file: str = ""
    archive_subpath: str = ""


class IndexStartRequest(BaseModel):
    reindex_errors: bool = False
    with_post: bool = True


class PickFolderRequest(BaseModel):
    initial_dir: str = ""


class PersonUpdateRequest(BaseModel):
    name: Optional[str] = None
    is_hidden: Optional[bool] = None


class PersonMergeRequest(BaseModel):
    target_id: int
    source_ids: List[int] = Field(..., min_length=1)


class ClusterFacesRequest(BaseModel):
    eps: Optional[float] = None
    min_samples: Optional[int] = None
    reset_unnamed: bool = False


class DuplicateScanRequest(BaseModel):
    verify_hash: bool = True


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

    db = FindexDB(cfg.db_path)
    visual_store = VectorStore(cfg.visual_vectors_path)
    face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name=cfg.face_model)
    search_engine = SearchEngine(cfg, db, visual_store, mock_ai=mock_ai)

    index_jobs = IndexJobManager(cfg, db, visual_store, face_store, mock_ai=mock_ai)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        # Při vypnutí serveru bezpečně dokončit dávku a uložit rozběhnutou indexaci
        await run_in_threadpool(index_jobs.shutdown)

    app = FastAPI(
        lifespan=lifespan,
        title="Findex — Lokální vyhledávač fotek a videí",
        version=__version__,
        description="100% lokální offline AI vyhledávač archivu (přísně read-only vůči externímu HDD).",
    )
    app.state.config = cfg
    app.state.db = db
    app.state.visual_store = visual_store
    app.state.face_store = face_store
    app.state.search_engine = search_engine
    app.state.index_jobs = index_jobs

    def _ensure_no_job() -> None:
        if index_jobs.is_running:
            raise HTTPException(status_code=409, detail="Právě běží indexace — počkejte na její dokončení.")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="UI soubory (static/index.html) chybí.")
        return FileResponse(str(index_html), media_type="text/html; charset=utf-8")

    @app.get("/thumbs/{rel_path:path}", include_in_schema=False)
    def serve_thumbnail(rel_path: str) -> FileResponse:
        target = _safe_subpath(cfg.thumbs_dir, rel_path)
        return FileResponse(
            str(target),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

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

    @app.post("/api/config/archive")
    def api_update_archive_config(payload: ArchiveConfigUpdate) -> Dict[str, Any]:
        cfg.archive_root = payload.archive_root.strip()
        cfg.archive_volume_label = payload.archive_volume_label.strip()
        cfg.archive_marker_file = payload.archive_marker_file.strip()
        cfg.archive_subpath = payload.archive_subpath.strip()
        cfg.save()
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
            return index_jobs.start(reindex_errors=payload.reindex_errors, with_post=payload.with_post)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/hardware")
    def api_hardware(refresh: bool = Query(default=False)) -> Dict[str, Any]:
        """Je GPU skutečně využitá? (PyTorch CUDA + onnxruntime-gpu) a jak to případně opravit."""
        if mock_ai:
            return {"mock": True, "problems": [], "gpu_name": None}
        from findex.gpu_runtime import cached_gpu_diagnosis

        return cached_gpu_diagnosis(refresh=refresh)

    @app.post("/api/index/stop")
    def api_index_stop() -> Dict[str, Any]:
        return index_jobs.stop()

    # --- Vyhledávání, fasety a Lightbox detail ---

    @app.get("/api/facets")
    def api_facets() -> Dict[str, Any]:
        return db.get_facets()

    @app.get("/api/search")
    def api_search(
        q: str = Query(default=""),
        mode: str = Query(default="all"),
        media_type: str = Query(default="all"),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
        location: Optional[str] = Query(default=None),
        objects: Optional[str] = Query(default=None, description="Čárkou oddělené štítky předmětů (EN nebo CZ)"),
        person_ids: Optional[str] = Query(default=None, description="Čárkou oddělená ID osob"),
        folder: Optional[str] = Query(default=None),
        sort: str = Query(default="relevance"),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        obj_list = [o.strip() for o in (objects or "").split(",") if o.strip()]
        pid_list: List[int] = []
        for raw_pid in (person_ids or "").split(","):
            raw_pid = raw_pid.strip()
            if raw_pid.isdigit():
                pid_list.append(int(raw_pid))

        sq = SearchQuery(
            q=q,
            mode=mode,
            media_type=media_type,
            date_from=date_from or None,
            date_to=date_to or None,
            location=location or None,
            objects=obj_list,
            person_ids=pid_list,
            folder=folder or None,
            sort=sort,
            limit=limit,
            offset=offset,
        )
        return search_engine.search(sq)

    @app.get("/api/media/{media_id}")
    def api_media_detail(media_id: int) -> Dict[str, Any]:
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"])
        detail["hdd_connected"] = abs_path is not None
        detail["abs_path"] = str(abs_path) if abs_path is not None else None
        return detail

    @app.get("/api/media/{media_id}/original")
    def api_media_original(media_id: int) -> FileResponse:
        """Přísně read-only streamování originálu (včetně Range pro video), když je HDD připojen."""
        detail = db.get_media_detail(media_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Médium nebylo nalezeno.")
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"])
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
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"])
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
        abs_path = resolve_media_abs_path(cfg, detail["rel_path"])
        if abs_path is None:
            raise HTTPException(status_code=503, detail="Externí HDD je odpojen — složku nelze otevřít.")
        try:
            _reveal_file_in_os(abs_path)
            return {"ok": True, "path": str(abs_path)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Nelze otevřít správce souborů: {exc}") from exc

    # --- Lidé (shlukování, přejmenování, sloučení, skrytí šumu) ---

    @app.get("/api/persons")
    def api_list_persons(include_hidden: bool = Query(default=False)) -> Dict[str, Any]:
        persons = db.list_persons(include_hidden=include_hidden)
        return {"total": len(persons), "persons": persons}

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
            res = db.merge_persons(payload.target_id, payload.source_ids)
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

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

    # --- Duplicity (přísně jen ke čtení — ŽÁDNÉ mazání!) ---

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

    @app.get("/api/export/catalog")
    def api_export_catalog(fmt: str = Query(default="txt")) -> PlainTextResponse:
        fmt_clean = "csv" if fmt.lower().strip() == "csv" else "txt"
        tmp_out = cfg.data_path / f"findex_katalog.{fmt_clean}"
        out_path, _ = db.export_catalog(tmp_out, fmt=fmt_clean)
        text = out_path.read_text(encoding="utf-8")
        media_type = "text/csv; charset=utf-8" if fmt_clean == "csv" else "text/plain; charset=utf-8"
        return PlainTextResponse(
            content=text,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="findex_katalog.{fmt_clean}"'},
        )

    return app
