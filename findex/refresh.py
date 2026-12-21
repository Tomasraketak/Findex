"""
Zpřesnění už zaindexovaných souborů novějším modelem, bez nové indexace.

Zatím umí texty na fotkách a ve videích: starší verze Findexu četly nápisy čínsko-anglickým modelem, který nezná
česká písmena. Úloha projde jen soubory, kde se tehdy nějaký text našel (najít text uměl i starý model, jen ho
špatně přečetl), takže je hotová za zlomek času celé indexace. Originály se jen čtou.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from findex.config import FindexConfig, resolve_media_abs_path, resolve_source_root
from findex.db import FindexDB

logger = logging.getLogger(__name__)

OCR_VERSION = "latin-v5"
_META_DONE = "ocr_refresh_done"        # + _{id zdroje}: odpojený disk se dodělá, až se připojí
_META_VERSION = "ocr_refresh_version"
_META_LIMIT = "ocr_refresh_limit_id"   # nejnovější soubor přečtený ještě starým modelem
_BATCH = 24
VIDEO_OCR_SIDE = 1600


class OcrRefreshJob:
    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        busy: Callable[[], bool] = lambda: False,
        engine_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self._busy = busy
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._st: Dict[str, Any] = {"processed": 0, "changed": 0, "skipped": 0, "current": "", "error": None}

        if db.get_meta(_META_VERSION, "") != OCR_VERSION:
            # První spuštění s novým modelem: co je v indexu teď, četl ten starý; novější soubory už čte nový
            conn = db._get_conn()
            top = conn.execute("SELECT COALESCE(MAX(id), 0) FROM media_files").fetchone()[0]
            with db.transaction() as tx:
                tx.execute("DELETE FROM index_meta WHERE key LIKE ?", (f"{_META_DONE}%",))
            db.set_meta(_META_LIMIT, str(int(top)))
            db.set_meta(_META_VERSION, OCR_VERSION)

    # --- Stav ---

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _int_meta(self, key: str) -> int:
        try:
            return int(self.db.get_meta(key, "0") or 0)
        except ValueError:
            return 0

    def _next_rows(self, source_id: int, limit: int) -> List[Any]:
        return self.db._get_conn().execute(
            "SELECT id, source_id, rel_path, filename, media_type, ocr_text FROM media_files "
            "WHERE status = 'ok' AND source_id = ? AND id > ? AND id <= ? AND COALESCE(ocr_text, '') != '' ORDER BY id LIMIT ?",
            (source_id, self._int_meta(f"{_META_DONE}_{source_id}"), self._int_meta(_META_LIMIT), limit),
        ).fetchall()

    def _sources(self) -> List[int]:
        return [int(r[0]) for r in self.db._get_conn().execute("SELECT DISTINCT source_id FROM media_files WHERE source_id IS NOT NULL")]

    def pending_count(self) -> int:
        limit = self._int_meta(_META_LIMIT)
        if not limit:
            return 0
        conn = self.db._get_conn()
        return sum(int(conn.execute(
            "SELECT COUNT(*) FROM media_files WHERE status = 'ok' AND source_id = ? AND id > ? AND id <= ? AND COALESCE(ocr_text, '') != ''",
            (sid, self._int_meta(f"{_META_DONE}_{sid}"), limit),
        ).fetchone()[0]) for sid in self._sources())

    def status(self) -> Dict[str, Any]:
        from findex.metadata import ocr_installed

        return {**self._st, "running": self.is_running, "pending": self.pending_count(), "installed": ocr_installed()}

    # --- Řízení ---

    def start(self) -> Dict[str, Any]:
        with self._lock:
            if not self.is_running:
                if self._busy():
                    raise RuntimeError("Právě běží indexace nebo hledání předmětů — zkuste to, až skončí.")
                self._stop.clear()
                self._st = {"processed": 0, "changed": 0, "skipped": 0, "current": "", "error": None}
                self._thread = threading.Thread(target=self._run, name="findex-ocr-refresh", daemon=True)
                self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=20)

    # --- Práce ---

    def _engine(self) -> Any:
        if self._engine_factory is not None:
            return self._engine_factory()
        from findex.metadata import OcrEngine

        return OcrEngine(gpu_pool_size=1, models_cache=self.config.models_cache_path)

    def _run(self) -> None:
        eng = None
        try:
            eng = self._engine()
            if not eng.available:
                self._st["error"] = "Čtení textů není nainstalované — spusťte znovu setup.bat."
                return
            for sid in self._sources():
                self._run_source(eng, sid)
        except Exception as exc:  # noqa: BLE001
            self._st["error"] = str(exc)[:300]
            logger.exception("Zpřesnění textů selhalo")
        finally:
            self._st["current"] = ""
            if eng is not None and hasattr(eng, "unload"):
                eng.unload()
            self.db.close()

    def _run_source(self, eng: Any, source_id: int) -> None:
        while not self._stop.is_set():
            if self._busy():
                if self._stop.wait(5.0):
                    return
                continue
            rows = self._next_rows(source_id, _BATCH)
            if not rows:
                return
            src = self.config.get_source(source_id)
            if src is None or not resolve_source_root(src).connected:
                self._st["skipped"] += 1
                self._st["offline"] = True
                return  # disk není připojený: zůstane na příště
            for r in rows:
                if self._stop.is_set() or self._busy():
                    break
                self._st["current"] = str(r["filename"])
                try:
                    self._refresh(eng, r)
                except InterruptedError:
                    return
                except Exception as exc:  # noqa: BLE001 — jeden vadný soubor nesmí zastavit zbytek
                    self._st["skipped"] += 1
                    logger.info("Texty v %s nejde přečíst znovu: %s", r["rel_path"], exc)
                self._st["processed"] += 1
                self.db.set_meta(f"{_META_DONE}_{source_id}", str(int(r["id"])))

    def _refresh(self, eng: Any, row: Any) -> None:
        mid = int(row["id"])
        path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
        if path is None or not path.is_file():
            self._st["skipped"] += 1
            return
        frames: Dict[int, str] = {}
        if row["media_type"] == "photo":
            from findex.indexer import PHOTO_DETAIL_SIDE
            from findex.metadata import open_image_for_indexing

            orig, img, _size = open_image_for_indexing(path.read_bytes(), max_side=PHOTO_DETAIL_SIDE)
            text = eng.extract_text(img)
            orig.close()
        else:
            from findex.custom_objects import extract_video_frame

            for f in self.db._get_conn().execute(
                "SELECT id, timestamp_sec FROM video_frames WHERE media_id = ? AND COALESCE(ocr_text, '') != '' ORDER BY timestamp_sec",
                (mid,),
            ).fetchall():
                if self._stop.is_set():
                    raise InterruptedError("zastaveno")
                img = extract_video_frame(path, float(f["timestamp_sec"]), max_side=VIDEO_OCR_SIDE)
                if img is not None:
                    frames[int(f["id"])] = eng.extract_text(img)
            lines: List[str] = [t.strip() for t in frames.values() if t.strip()]
            text = "\n".join(dict.fromkeys(lines))
        if not text.strip():
            return  # nové čtení nic nenašlo → raději ponechat původní text
        if text != str(row["ocr_text"] or ""):
            self._st["changed"] += 1
        with self.db.transaction() as tx:
            tx.execute("UPDATE media_files SET ocr_text = ? WHERE id = ?", (text, mid))
            for fid, t in frames.items():
                if t.strip():
                    tx.execute("UPDATE video_frames SET ocr_text = ? WHERE id = ?", (t, fid))
            self.db.sync_fts_for_media_ids([mid], conn=tx)

