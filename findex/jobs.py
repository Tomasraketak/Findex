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
from typing import Any, Callable, Dict, List, Optional

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.duplicates import find_duplicates
from findex.faces import cluster_faces
from findex.indexer import ArchiveIndexer
from findex.priority import InteractiveGate, lower_current_thread_priority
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
        blocker: Optional[Callable[[], Optional[str]]] = None,
        interactive_gate: Optional[InteractiveGate] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.visual_store = visual_store
        self.face_store = face_store
        self.mock_ai = mock_ai
        self.on_finished = on_finished
        self.blocker = blocker
        self.interactive_gate = interactive_gate
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._indexer: Optional[ArchiveIndexer] = None
        self._gpu_active: bool = False
        self._stop_requested = False
        self._state: Dict[str, Any] = self._blank_state()
        self._photos_started_at: Optional[float] = None
        self._photos_finished_at: Optional[float] = None
        self._videos_started_at: Optional[float] = None
        self._named_assign_at = 0.0
        self._named_assign_from = 0
        self._named_assign_thread: Optional[threading.Thread] = None

    @staticmethod
    def _blank_state() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "",
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "progress": None,
            "photos_total": 0,
            "photos_done": 0,
            "videos_total": 0,
            "videos_done": 0,
            "videos_bytes_total": 0,
            "videos_bytes_done": 0,
            "video_bytes": 0,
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

    @property
    def is_gpu_active(self) -> bool:
        """True během aktivní GPU fáze indexace (fotky + videa); False v klidu i během CPU dočištění."""
        with self._lock:
            return bool(self._state["running"] and self._gpu_active)

    def encode_query_text(self, query: str) -> Optional[Any]:
        """
        Sdílí už načtený SigLIP 2 z běžící indexace pro vyhledávací dotaz uživatele:
        nenačítá se druhá kopie modelu do VRAM a dotaz má přednost mezi dávkami (~5 ms).
        """
        with self._lock:
            if not (self._state["running"] and self._gpu_active):
                return None
            indexer = self._indexer
        if indexer is None or not self.config.enable_siglip:
            return None
        if self.config.phased_gpu_mode and not indexer.mock_ai:
            siglip = getattr(indexer.vision, "siglip", None)
            if siglip is None or not siglip.is_loaded:
                return None
        try:
            return indexer.vision.encode_text(query)
        except Exception:  # noqa: BLE001
            logger.debug("Sdílený SigLIP 2 enkodér při indexaci selhal", exc_info=True)
            return None

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            st = dict(self._state)
            indexer = self._indexer
            p_start = self._photos_started_at
            p_end = self._photos_finished_at
            v_start = self._videos_started_at
        if indexer is not None:
            try:
                st["accel"] = indexer.accel_report()
            except Exception:
                pass
        if st["running"] and st["started_at"]:
            st["elapsed_sec"] = round(now - st["started_at"], 1)

        photos_total = int(st.get("photos_total") or 0)
        photos_done = int(st.get("photos_done") or 0)
        videos_total = int(st.get("videos_total") or 0)
        videos_done = int(st.get("videos_done") or 0)
        vbytes_total = int(st.get("videos_bytes_total") or 0)
        vbytes_done = int(st.get("videos_bytes_done") or 0)
        vbytes_cur = int(st.get("video_bytes") or 0)
        v_sec = float(st.get("video_sec") or 0.0)
        v_dur = float(st.get("video_duration") or 0.0)

        v_part = min(1.0, max(0.0, v_sec / v_dur)) if (v_dur > 0 and videos_done < videos_total) else 0.0
        eff_vbytes = float(vbytes_done) + float(vbytes_cur) * v_part

        # Vážený postup 0..1 — 1 fotka = 1 jednotka, videa vážená velikostí souboru (~délkou videa)
        mb_to_units = 1.0 / (2.5 * 1024 * 1024)
        if vbytes_total > 0:
            total_units = float(photos_total) + float(vbytes_total) * mb_to_units
            done_units = float(photos_done) + eff_vbytes * mb_to_units
        else:
            total_units = float(photos_total) + float(videos_total) * 20.0
            done_units = float(photos_done) + (float(videos_done) + v_part) * 20.0
        st["progress"] = round(min(1.0, done_units / total_units), 4) if total_units > 0 else None

        # Odhad zbývajícího času zvlášť pro fotky a videa (podle objemu/délky videí)
        eta: Optional[float] = None
        if st["running"] and st.get("stage") in ("photos", "videos"):
            sec_per_photo: Optional[float] = None
            if p_start is not None and photos_done >= 1:
                p_dt = (p_end or now) - p_start
                if p_dt >= 2.0:
                    sec_per_photo = p_dt / photos_done

            sec_per_vbyte: Optional[float] = None
            sec_per_video: Optional[float] = None
            if v_start is not None:
                v_dt = now - v_start
                if v_dt >= 2.0:
                    if vbytes_total > 0 and eff_vbytes > 0:
                        sec_per_vbyte = v_dt / eff_vbytes
                    elif (videos_done + v_part) > 0:
                        sec_per_video = v_dt / (videos_done + v_part)

            rem_photos = max(0, photos_total - photos_done)
            rem_vbytes = max(0.0, float(vbytes_total) - eff_vbytes)
            rem_videos = max(0.0, float(videos_total) - float(videos_done) - v_part)

            photo_eta: Optional[float] = 0.0 if rem_photos == 0 else (rem_photos * sec_per_photo if sec_per_photo is not None else None)
            video_eta: Optional[float] = None
            if rem_videos <= 0.0:
                video_eta = 0.0
            elif sec_per_vbyte is not None:
                video_eta = rem_vbytes * sec_per_vbyte
            elif sec_per_video is not None:
                video_eta = rem_videos * sec_per_video
            elif sec_per_photo is not None:
                # Videa ještě nezačala: hrubý, ale realistický odhad délky z velikosti (~3,5 MB/s)
                est_vsec = (rem_vbytes / (3.5 * 1024 * 1024)) if rem_vbytes > 0 else (rem_videos * 20.0)
                video_eta = est_vsec * max(0.2, sec_per_photo) + rem_videos * 1.5

            if photo_eta is not None and video_eta is not None:
                eta = round(max(0.0, photo_eta + video_eta), 1)
        st["eta_sec"] = eta
        return st

    def start(
        self, reindex_errors: bool = False, with_post: bool = True, source_ids: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        reason = self.blocker() if self.blocker is not None else None
        if reason:
            raise JobBusyError(reason)
        with self._lock:
            if self._state["running"]:
                raise JobBusyError("Indexace už běží.")
            self._state = self._blank_state()
            self._photos_started_at = None
            self._photos_finished_at = None
            self._videos_started_at = None
            self._gpu_active = True
            self._state.update(
                running=True,
                stage="starting",
                stage_label=STAGE_LABELS["starting"],
                started_at=time.time(),
            )
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._run,
                args=(reindex_errors, with_post, source_ids),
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

    def _assign_named_faces(self, force: bool = False) -> None:
        """Během indexace průběžně přiřazuje nové obličeje k pojmenovaným osobám (jde hned hledat podle jména)."""
        now = time.time()
        if not force and now - self._named_assign_at < 90.0:
            return
        self._named_assign_at = now
        if self._named_assign_thread is not None and self._named_assign_thread.is_alive():
            if not force:
                return
            self._named_assign_thread.join(timeout=60)

        def work() -> None:
            lower_current_thread_priority()
            # Vlastní vlákno = vlastní spojení s DB: callback průběhu může přijít uprostřed transakce indexeru
            try:
                from findex.faces import assign_new_faces_to_named

                top = int(self.db._get_conn().execute("SELECT COALESCE(MAX(id), 0) FROM faces").fetchone()[0])
                n = assign_new_faces_to_named(
                    self.db,
                    self.face_store,
                    self.config,
                    min_face_id=self._named_assign_from,
                    interactive_gate=self.interactive_gate,
                )
                # Nepřiřazené obličeje příště znovu nezkoušet (dořeší je shlukování na konci)
                self._named_assign_from = top
                if n:
                    logger.info("Během indexace přiřazeno %d obličejů k pojmenovaným osobám", n)
            except Exception:  # noqa: BLE001
                logger.debug("Průběžné přiřazení obličejů selhalo", exc_info=True)
            finally:
                self.db.close()

        t = threading.Thread(target=work, name="findex-named-faces", daemon=True)
        self._named_assign_thread = t
        t.start()
        if force:
            t.join(timeout=120)

    def _on_progress(self, ev: Dict[str, Any]) -> None:
        now = time.time()
        stage = str(ev.get("stage") or "")
        if stage in ("photos", "videos", "video_frames"):
            self._assign_named_faces()
        upd: Dict[str, Any] = {}
        if ev.get("current"):
            upd["current"] = str(ev["current"])
        if stage == "scanning":
            upd["scanned"] = int(ev.get("scanned") or 0)
        elif stage == "discovered":
            upd.update(
                photos_total=int(ev.get("photos") or 0),
                videos_total=int(ev.get("videos") or 0),
                videos_bytes_total=int(ev.get("videos_bytes") or 0),
                skipped=int(ev.get("skipped") or 0),
            )
        elif stage == "photos":
            upd.update(photos_done=int(ev.get("done") or 0), errors=int(ev.get("errors") or 0))
        elif stage == "videos":
            upd.update(
                videos_done=int(ev.get("done") or 0),
                video_frames=int(ev.get("frames") or 0),
                errors=int(ev.get("errors") or 0),
                video_sec=0.0,
            )
            if "videos_bytes_done" in ev:
                upd["videos_bytes_done"] = int(ev.get("videos_bytes_done") or 0)
            if "video_bytes" in ev:
                upd["video_bytes"] = int(ev.get("video_bytes") or 0)
        elif stage == "video_frames":
            upd.update(
                video_sec=float(ev.get("video_sec") or 0.0),
                video_duration=float(ev.get("video_duration") or 0.0),
            )
            stage = "videos"
        with self._lock:
            if stage == "photos" and self._photos_started_at is None:
                self._photos_started_at = now
            elif stage == "videos":
                if self._photos_started_at is not None and self._photos_finished_at is None:
                    self._photos_finished_at = now
                if self._videos_started_at is None:
                    self._videos_started_at = now
            if not self._stop_requested and stage in STAGE_LABELS:
                upd["stage"] = stage
                upd["stage_label"] = STAGE_LABELS[stage]
            self._state.update(upd)

    def _run(self, reindex_errors: bool, with_post: bool, source_ids: Optional[List[int]] = None) -> None:
        lower_current_thread_priority()
        result: Dict[str, Any] = {}
        try:
            self._named_assign_at = time.time()
            try:
                self._named_assign_from = int(self.db._get_conn().execute("SELECT COALESCE(MAX(id), 0) FROM faces").fetchone()[0])
            except Exception:  # noqa: BLE001
                self._named_assign_from = 0
            indexer = ArchiveIndexer(
                self.config,
                db=self.db,
                visual_store=self.visual_store,
                face_store=self.face_store,
                mock_ai=self.mock_ai,
                progress_callback=self._on_progress,
                interactive_gate=self.interactive_gate,
            )
            with self._lock:
                self._indexer = indexer
                self._gpu_active = True
                if self._stop_requested:
                    indexer.stop_event.set()
            self._update(stage="scanning", stage_label=STAGE_LABELS["scanning"])
            try:
                result = indexer.run(
                    source_ids=source_ids,
                    reindex_errors=reindex_errors,
                    show_progress=False,
                    install_signal_handlers=False,
                )
            finally:
                try:
                    self._update(accel=indexer.accel_report())
                except Exception:
                    pass
                # GPU modely indexeru jsou po indexer.run() uvolněné — hledání může dál používat GPU samo
                with self._lock:
                    self._indexer = None
                    self._gpu_active = False

            if not (with_post and not result.get("interrupted")):
                self._assign_named_faces(force=True)  # i po zastavení: známí lidé na nových fotkách
            if with_post and not result.get("interrupted"):
                self._update(stage="faces", stage_label=STAGE_LABELS["faces"], current="")
                c_res = cluster_faces(
                    self.db, self.face_store, self.config, interactive_gate=self.interactive_gate
                )
                result["new_persons"] = int(c_res.get("new_persons", 0))
                result["total_persons"] = int(c_res.get("total_persons", 0))
                self._update(stage="duplicates", stage_label=STAGE_LABELS["duplicates"])
                d_res = find_duplicates(self.db, self.config)
                result["duplicate_groups"] = int(d_res.get("group_count", 0))
                try:
                    from findex.series import find_series

                    result["photo_series"] = int(find_series(self.db, self.visual_store).get("series", 0))
                except Exception:  # noqa: BLE001
                    logger.exception("Hledání sérií fotek selhalo")

            final = "stopped" if result.get("interrupted") else "done"
            self._update(stage=final, stage_label=STAGE_LABELS[final], result=result, current="")
        except Exception as exc:  # noqa: BLE001 — chyba se musí zobrazit v UI, ne shodit server
            logger.exception("Indexace z webového UI selhala")
            self._update(stage="error", stage_label=STAGE_LABELS["error"], error=str(exc), current="")
        finally:
            self.db.close()
            with self._lock:
                self._indexer = None
                self._gpu_active = False
                self._state["running"] = False
                self._state["finished_at"] = time.time()
                if self._state["started_at"]:
                    self._state["elapsed_sec"] = round(time.time() - self._state["started_at"], 1)
            if self.on_finished is not None:
                try:
                    self.on_finished()
                except Exception:
                    logger.debug("on_finished selhal", exc_info=True)


# ==============================================================================
# Hledání vlastních předmětů na pozadí
# ==============================================================================

CUSTOM_STAGE_LABELS = {
    "starting": "Připravuji…",
    "preparing": "Připravuji příklady…",
    "candidates": "Vybírám fotky a scény, kde by předmět mohl být…",
    "regions": "Prohlížím kandidáty po částech",
    "scoring": "Vyhodnocuji shody…",
    "refining": "Zpřesňuji nadějné nálezy",
    "stopping": "Zastavuji…",
    "done": "Hotovo",
    "stopped": "Zastaveno",
    "error": "Hledání selhalo",
}


class CustomObjectJobManager:
    """Jedna úloha hledání vlastních předmětů najednou; nikdy souběžně s indexací (sdílí GPU)."""

    def __init__(
        self,
        engine: Any,
        blocker: Optional[Callable[[], Optional[str]]] = None,
        on_finished: Optional[Callable[[], None]] = None,
    ) -> None:
        self.engine = engine
        self.blocker = blocker
        self.on_finished = on_finished
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._pending: Optional[Dict[str, Any]] = None
        self._state: Dict[str, Any] = self._blank()

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "",
            "object_ids": [],
            "rescore_only": False,
            "done": 0,
            "total": 0,
            "candidates": 0,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "result": None,
            "error": None,
        }

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            st = dict(self._state)
        if st["running"] and st["started_at"]:
            elapsed = max(0.0, now - st["started_at"])
            st["elapsed_sec"] = round(elapsed, 1)
            done = int(st.get("done") or 0)
            total = int(st.get("total") or 0)
            if total > 0 and done > 0 and done < total and elapsed >= 2.0:
                st["eta_sec"] = round((elapsed / done) * (total - done), 1)
            else:
                st["eta_sec"] = None
        else:
            st["eta_sec"] = None
        return st

    def start(
        self,
        object_ids: Optional[list] = None,
        thorough: bool = False,
        rescore_only: bool = False,
        queue_if_busy: bool = True,
    ) -> Dict[str, Any]:
        reason = self.blocker() if self.blocker is not None else None
        if reason:
            raise JobBusyError(reason)
        req = {"object_ids": list(object_ids or []), "thorough": bool(thorough), "rescore_only": bool(rescore_only)}
        with self._lock:
            if self._state["running"]:
                if not queue_if_busy:
                    raise JobBusyError("Hledání předmětů už běží.")
                # Sloučit s čekajícím požadavkem — po doběhnutí se spustí ještě jednou
                if self._pending is None:
                    self._pending = req
                else:
                    ids = set(self._pending["object_ids"]) if self._pending["object_ids"] else set()
                    if not req["object_ids"] or not self._pending["object_ids"]:
                        self._pending["object_ids"] = []
                    else:
                        self._pending["object_ids"] = sorted(ids | set(req["object_ids"]))
                    self._pending["thorough"] = self._pending["thorough"] or req["thorough"]
                    self._pending["rescore_only"] = self._pending["rescore_only"] and req["rescore_only"]
                st = dict(self._state)
                st["queued"] = True
                return st
            self._launch(req)
        return self.status()

    def _launch(self, req: Dict[str, Any]) -> None:
        self._state = self._blank()
        self._state.update(
            running=True,
            stage="starting",
            stage_label=CUSTOM_STAGE_LABELS["starting"],
            object_ids=req["object_ids"],
            rescore_only=req["rescore_only"],
            started_at=time.time(),
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(req,), name="findex-custom-objects", daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._pending = None
            if self._state["running"]:
                self._state["stage"] = "stopping"
                self._state["stage_label"] = CUSTOM_STAGE_LABELS["stopping"]
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 20.0) -> None:
        self.stop()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _on_progress(self, ev: Dict[str, Any]) -> None:
        stage = str(ev.get("stage") or "")
        with self._lock:
            if self._stop.is_set():
                return
            if stage in CUSTOM_STAGE_LABELS:
                self._state["stage"] = stage
                self._state["stage_label"] = CUSTOM_STAGE_LABELS[stage]
            for k in ("done", "total", "candidates"):
                if k in ev:
                    self._state[k] = int(ev[k] or 0)

    def _run(self, req: Dict[str, Any]) -> None:
        try:
            res = self.engine.scan(
                object_ids=req["object_ids"] or None,
                thorough=req["thorough"],
                rescore_only=req["rescore_only"],
                progress=self._on_progress,
                stop_event=self._stop,
            )
            final = "stopped" if res.get("interrupted") else "done"
            with self._lock:
                self._state.update(stage=final, stage_label=CUSTOM_STAGE_LABELS[final], result=res)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Hledání vlastních předmětů selhalo")
            with self._lock:
                self._state.update(stage="error", stage_label=CUSTOM_STAGE_LABELS["error"], error=str(exc))
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["finished_at"] = time.time()
                if self._state["started_at"]:
                    self._state["elapsed_sec"] = round(time.time() - self._state["started_at"], 1)
                nxt, self._pending = self._pending, None
                launched = False
                if nxt is not None and not self._stop.is_set():
                    blocked = self.blocker() if self.blocker is not None else None
                    if not blocked:
                        self._launch(nxt)
                        launched = True
            if not launched and self.on_finished is not None:
                try:
                    self.on_finished()
                except Exception:
                    logger.debug("on_finished selhalo", exc_info=True)
            eng_db = getattr(self.engine, "db", None)
            if eng_db is not None:
                eng_db.close()


AI_STAGE_LABELS = {
    "starting": "Připravuji AI modely…",
    "working": "Popisuji fotky a přepisuji řeč ve videích",
    "yielding": "Uvolňuji grafickou kartu…",
    "stopping": "Zastavuji…",
    "done": "Hotovo",
    "stopped": "Pozastaveno",
    "error": "AI popisy selhaly",
}


class AiTextJobManager:
    """
    Popisy fotek a přepisy řeči na pozadí. Má nejnižší prioritu: když se spustí indexace nebo
    hledání předmětů, uvolní grafickou kartu (``yield_gpu``) a po nich pokračuje tam, kde skončil.
    """

    labels: Dict[str, str] = AI_STAGE_LABELS
    busy_message = "Grafickou kartu teď používá indexace nebo hledání předmětů — AI popisy navážou po nich."

    def __init__(self, engine: Any, busy: Optional[Callable[[], bool]] = None,
                 on_finished: Optional[Callable[[], None]] = None) -> None:
        self.engine = engine
        self.busy = busy
        self.on_finished = on_finished
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._state: Dict[str, Any] = self._blank()
        self._work_started_at: Optional[float] = None
        self._first_done_at: Optional[float] = None
        self._first_done: int = 0
        self._engine_eta_sec: Optional[float] = None
        self._engine_eta_at: Optional[float] = None
        self._totals_cache: Optional[Dict[str, Any]] = None
        self._totals_at: float = 0.0
        self.paused_by_user = False

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "running": False,
            "stage": "idle",
            "stage_label": "",
            "done": 0,
            "total": 0,
            "photos_done": 0,
            "photos_total": 0,
            "videos_done": 0,
            "videos_total": 0,
            "skipped": 0,
            "errors": 0,
            "work_done": 0.0,
            "work_total": 0.0,
            "current": "",
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "result": None,
            "error": None,
        }

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            st = dict(self._state)
            work_started = self._work_started_at
            first_done_at = self._first_done_at
            first_done = self._first_done
            eng_eta = self._engine_eta_sec
            eng_eta_at = self._engine_eta_at
            cached_totals = self._totals_cache
            cached_at = self._totals_at
        started_at = st.get("started_at")
        if started_at:
            end = now if st["running"] else (st.get("finished_at") or now)
            st["elapsed_sec"] = round(max(0.0, end - started_at), 1)
        else:
            st["elapsed_sec"] = 0.0
        eta: Optional[float] = None
        done = int(st.get("done") or 0)
        total = int(st.get("total") or 0)
        if st["running"] and total > 0 and done < total:
            if eng_eta is not None and eng_eta_at is not None:
                # Plynulý odpočet během dlouhého videa (neklesne na 0 dřív, než video skončí)
                eta = round(max(1.0, eng_eta - max(0.0, now - eng_eta_at)), 1)
            else:
                rem = total - done
                # Preferujeme rychlost až po dokončení první položky (nezkreslí ji načítání modelu)
                if first_done_at is not None and done > first_done:
                    dt = now - first_done_at
                    if dt >= 2.0:
                        eta = round((dt / (done - first_done)) * rem, 1)
                if eta is None and work_started is not None and done >= 1:
                    dt = now - work_started
                    if dt >= 3.0:
                        eta = round((dt / done) * rem, 1)
        st["eta_sec"] = eta
        st["paused_by_user"] = self.paused_by_user
        is_busy = bool(self.busy is not None and self.busy())
        if is_busy and not st["running"] and cached_totals is not None and (now - cached_at) < 5.0:
            st["totals"] = dict(cached_totals)
        else:
            try:
                totals = self.engine.totals()
                st["totals"] = totals
                with self._lock:
                    self._totals_cache = dict(totals) if isinstance(totals, dict) else None
                    self._totals_at = now
            except Exception:
                st["totals"] = None
        return st

    def start(self, user: bool = False) -> Dict[str, Any]:
        """Spustí zpracování (nic nedělá, když už běží, nebo když GPU drží indexace/hledání)."""
        if user:
            self.paused_by_user = False
        elif self.paused_by_user:
            return self.status()
        if self.busy is not None and self.busy():
            if user:
                raise JobBusyError(self.busy_message)
            return self.status()
        with self._lock:
            if self._state["running"]:
                return dict(self._state)
            if not user and self.engine.pending_count() == 0:
                return dict(self._state)
            self._state = self._blank()
            self._work_started_at = None
            self._first_done_at = None
            self._first_done = 0
            self._engine_eta_sec = None
            self._engine_eta_at = None
            self._state.update(running=True, stage="starting", stage_label=self.labels["starting"], started_at=time.time())
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="findex-ai-text", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self, user: bool = False) -> Dict[str, Any]:
        if user:
            self.paused_by_user = True
        with self._lock:
            if self._state["running"]:
                self._state["stage"] = "stopping"
                self._state["stage_label"] = self.labels["stopping"]
        self._stop.set()
        return self.status()

    def yield_gpu(self, timeout: float = 60.0) -> None:
        """Zastaví se a počká, než uvolní VRAM (pro indexaci / hledání předmětů)."""
        if not self.is_running:
            return
        with self._lock:
            self._state["stage"] = "yielding"
            self._state["stage_label"] = self.labels["yielding"]
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def shutdown(self, timeout: float = 20.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _on_progress(self, ev: Dict[str, Any]) -> None:
        now = time.time()
        with self._lock:
            if self._stop.is_set():
                return
            done = int(ev.get("done") or 0)
            if self._work_started_at is None:
                self._work_started_at = now
            if done > 0 and self._first_done_at is None:
                self._first_done_at = now
                self._first_done = done
            if "eta_sec" in ev:
                val = ev.get("eta_sec")
                self._engine_eta_sec = float(val) if val is not None else None
                self._engine_eta_at = now if val is not None else None
            upd: Dict[str, Any] = {
                "stage": "working",
                "stage_label": self.labels["working"],
                "done": done,
                "total": int(ev.get("total") or 0),
                "current": str(ev.get("current") or ""),
            }
            if "work_done" in ev:
                upd["work_done"] = float(ev.get("work_done") or 0.0)
            if "work_total" in ev:
                upd["work_total"] = float(ev.get("work_total") or 0.0)
            for k in ("photos_done", "photos_total", "videos_done", "videos_total", "skipped", "errors"):
                if k in ev:
                    upd[k] = int(ev.get(k) or 0)
            self._state.update(upd)

    def _run(self) -> None:
        try:
            res = self.engine.run_pending(progress=self._on_progress, stop_event=self._stop)
            final = "stopped" if res.get("interrupted") else "done"
            with self._lock:
                self._state.update(stage=final, stage_label=self.labels[final], result=res)
        except Exception as exc:  # noqa: BLE001 — typicky model nejde stáhnout (offline)
            logger.exception("AI popisy selhaly")
            with self._lock:
                self._state.update(stage="error", stage_label=self.labels["error"], error=str(exc)[:400])
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["finished_at"] = time.time()
            if self.on_finished is not None and not self._stop.is_set():
                try:
                    self.on_finished()
                except Exception:
                    logger.debug("on_finished selhal", exc_info=True)
            eng_db = getattr(self.engine, "db", None)
            if eng_db is not None:
                eng_db.close()


ANALYSIS_STAGE_LABELS = {
    "starting": "Připravuji analýzu záběrů…",
    "working": "Hodnotím záběry (ostrost, roztřesení, pohyb, zvuky)",
    "yielding": "Uvolňuji místo indexaci…",
    "stopping": "Zastavuji…",
    "done": "Hotovo",
    "stopped": "Pozastaveno",
    "error": "Analýza záběrů selhala",
}


class AnalysisJobManager(AiTextJobManager):
    """Analýza záběrů na pozadí — běží po AI popisech, ustoupí indexaci."""

    labels = ANALYSIS_STAGE_LABELS
    busy_message = "Právě běží indexace nebo AI popisy — analýza záběrů naváže po nich."
