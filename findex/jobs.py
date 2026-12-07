"""
Indexace spouštěná z webového rozhraní.

Server smí najednou provádět jen jednu dlouhou úlohu (indexace + navazující shlukování
obličejů a detekce duplicit). Úloha běží ve vlákně na pozadí, průběh se ukládá do
sdíleného stavu, který si UI každou chvíli vyzvedává přes ``/api/index/status``.
Zastavení je bezpečné: indexer dokončí aktuální dávku, uloží DB a příště pokračuje.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.duplicates import find_duplicates
from findex.faces import cluster_faces
from findex.indexer import ArchiveIndexer
from findex.vectors import VectorStore

logger = logging.getLogger(__name__)

# Lidsky čitelné názvy fází pro UI
STAGE_LABELS = {
    "starting": "Připravuji AI modely…",
    "scanning": "Procházím disk a hledám nové soubory…",
    "discovered": "Nalezeno, začínám zpracovávat…",
    "photos": "Zpracovávám fotky",
    "videos": "Zpracovávám videa (1 snímek za sekundu)",
    "video_frames": "Zpracovávám videa (1 snímek za sekundu)",
    "faces": "Seskupuji obličeje do osob…",
    "duplicates": "Hledám duplicitní fotky…",
    "stopping": "Zastavuji — dokončuji aktuální dávku a ukládám…",
    "done": "Hotovo",
    "stopped": "Zastaveno — příště se naváže tam, kde skončilo",
    "error": "Indexace selhala",
}


class JobBusyError(RuntimeError):
    pass


class IndexJobManager:
    """Řídí jednu běžící indexaci a drží její stav pro webové UI."""

    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        visual_store: VectorStore,
        face_store: VectorStore,
        mock_ai: bool = False,
        on_finished: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.visual_store = visual_store
        self.face_store = face_store
        self.mock_ai = mock_ai
        self.on_finished = on_finished
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._indexer: Optional[ArchiveIndexer] = None
        self._stop_requested = False
        self._state: Dict[str, Any] = self._blank_state()

    @staticmethod
    def _blank_state() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "",
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "photos_total": 0,
            "photos_done": 0,
            "videos_total": 0,
            "videos_done": 0,
            "video_frames": 0,
            "video_sec": 0.0,
            "video_duration": 0.0,
            "skipped": 0,
            "scanned": 0,
            "errors": 0,
            "current": "",
            "result": None,
            "error": None,
            "accel": None,
        }

    # --- Veřejné API ---

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            indexer = self._indexer
        if indexer is not None:
            try:
                st["accel"] = indexer.accel_report()
            except Exception:
                pass
        if st["running"] and st["started_at"]:
            st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
        return st

    def start(self, reindex_errors: bool = False, with_post: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise JobBusyError("Indexace už běží.")
            self._state = self._blank_state()
            self._state.update(
                running=True,
                stage="starting",
                stage_label=STAGE_LABELS["starting"],
                started_at=time.time(),
            )
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._run,
                args=(reindex_errors, with_post),
                name="findex-web-index",
                daemon=True,
            )
            self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if not self._state["running"]:
                return dict(self._state)
            self._stop_requested = True
            self._state["stage"] = "stopping"
            self._state["stage_label"] = STAGE_LABELS["stopping"]
            indexer = self._indexer
        if indexer is not None:
            indexer.stop_event.set()
        return self.status()

    def shutdown(self, timeout: float = 30.0) -> None:
        """Při vypínání serveru bezpečně ukončit rozběhnutou indexaci."""
        self.stop()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    # --- Vnitřní běh ---

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def _on_progress(self, ev: Dict[str, Any]) -> None:
        stage = str(ev.get("stage") or "")
        upd: Dict[str, Any] = {}
        if ev.get("current"):
            upd["current"] = str(ev["current"])
        if stage == "scanning":
            upd["scanned"] = int(ev.get("scanned") or 0)
        elif stage == "discovered":
            upd.update(
                photos_total=int(ev.get("photos") or 0),
                videos_total=int(ev.get("videos") or 0),
                skipped=int(ev.get("skipped") or 0),
            )
        elif stage == "photos":
            upd.update(photos_done=int(ev.get("done") or 0), errors=int(ev.get("errors") or 0))
        elif stage == "videos":
            upd.update(
                videos_done=int(ev.get("done") or 0),
                video_frames=int(ev.get("frames") or 0),
                video_sec=0.0,
            )
        elif stage == "video_frames":
            upd.update(
                video_sec=float(ev.get("video_sec") or 0.0),
                video_duration=float(ev.get("video_duration") or 0.0),
            )
            stage = "videos"
        with self._lock:
            if not self._stop_requested and stage in STAGE_LABELS:
                upd["stage"] = stage
                upd["stage_label"] = STAGE_LABELS[stage]
            self._state.update(upd)

    def _run(self, reindex_errors: bool, with_post: bool) -> None:
        result: Dict[str, Any] = {}
        try:
            indexer = ArchiveIndexer(
                self.config,
                db=self.db,
                visual_store=self.visual_store,
                face_store=self.face_store,
                mock_ai=self.mock_ai,
                progress_callback=self._on_progress,
            )
            with self._lock:
                self._indexer = indexer
                if self._stop_requested:
                    indexer.stop_event.set()
            self._update(stage="scanning", stage_label=STAGE_LABELS["scanning"])
            result = indexer.run(
                reindex_errors=reindex_errors,
                show_progress=False,
                install_signal_handlers=False,
            )

            if with_post and not result.get("interrupted"):
                self._update(stage="faces", stage_label=STAGE_LABELS["faces"], current="")
                c_res = cluster_faces(self.db, self.face_store, self.config)
                result["new_persons"] = int(c_res.get("new_persons", 0))
                result["total_persons"] = int(c_res.get("total_persons", 0))
                self._update(stage="duplicates", stage_label=STAGE_LABELS["duplicates"])
                d_res = find_duplicates(self.db, self.config)
                result["duplicate_groups"] = int(d_res.get("group_count", 0))

            try:
                self._update(accel=indexer.accel_report())
            except Exception:
                pass
            final = "stopped" if result.get("interrupted") else "done"
            self._update(stage=final, stage_label=STAGE_LABELS[final], result=result, current="")
        except Exception as exc:  # noqa: BLE001 — chyba se musí zobrazit v UI, ne shodit server
            logger.exception("Indexace z webového UI selhala")
            self._update(stage="error", stage_label=STAGE_LABELS["error"], error=str(exc), current="")
        finally:
            with self._lock:
                self._indexer = None
                self._state["running"] = False
                self._state["finished_at"] = time.time()
                if self._state["started_at"]:
                    self._state["elapsed_sec"] = round(time.time() - self._state["started_at"], 1)
            if self.on_finished is not None:
                try:
                    self.on_finished()
                except Exception:
                    logger.debug("on_finished selhal", exc_info=True)
