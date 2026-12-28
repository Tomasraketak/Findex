"""
AI popisy a přepisy řeči.

* Fotka: 2–3 věty popisu (vision-language model, česky).
* Video: popis jednotlivých scén s časem (z reprezentativních snímků scén, které vytvořila
  indexace), přepis mluveného slova s časy (Whisper) a celkové shrnutí videa, které vychází
  ze snímků i z toho, co ve videu zazní.

Všechno se ukládá do SQLite (``media_ai_text``, ``frame_captions``) a jde do fulltextu, takže
jde hledat i podle toho, co je na fotce nebo co kdo ve videu řekl. Běží jako úloha na pozadí
po indexaci (dá se zastavit a příště naváže) a pro otevřenou fotku i hned na požádání.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import re
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, utc_now_iso
from findex.hf_models import (
    ModelUnavailableError,
    RETRYABLE_GPU_ERROR_PATTERNS,
    _release_cuda,
    extract_audio,
    is_retryable_gpu_error,
    recommended_caption_batch_size,
)

logger = logging.getLogger(__name__)

SCENE_FRAMES_FOR_SUMMARY = 6
_UNSET = object()


def _retryable_error_sql(col: str) -> str:
    """SQL podmínka pro chybový sloupec: bez chyby, nebo dočasná CUDA/VRAM chyba (zkusit znovu)."""
    low = f"LOWER(COALESCE({col}, ''))"
    pats = " OR ".join(f"{low} LIKE '%{p}%'" for p in RETRYABLE_GPU_ERROR_PATTERNS)
    return (
        f"({col} IS NULL OR {pats} "
        f"OR ({low} LIKE '%cuda%' AND ({low} LIKE '%memory%' OR {low} LIKE '%alloc%' OR {low} LIKE '%oom%')))"
    )


def _is_error_pending(err: Optional[str]) -> bool:
    return err is None or is_retryable_gpu_error(err)


_GENERIC_FOLDER = re.compile(
    r"^(dcim|\d{3}[a-z_]*|\d{3}apple|camera|fotoapar[aá]t|pictures|obr[aá]zky|photos|fotky|videos?|vide[ai]|"
    r"screenshots?|sn[ií]mky obrazovky|whatsapp.*|download[s]?|stažené soubory|export|import|backup|z[aá]loha|"
    r"\d{4}([-_.]\d{2}){0,2}|new folder|nov[aá] složka)$",
    re.I,
)


def folder_context(folder: Any) -> str:
    """Smysluplné části cesty pro AI popis — bez obecných složek typu DCIM/100APPLE/2024."""
    parts = [p.strip() for p in str(folder or "").replace("\\", "/").split("/") if p.strip()]
    useful = [p for p in parts if not _GENERIC_FOLDER.match(p)]
    return " / ".join(useful[-4:])


def pick_evenly(items: Sequence[Any], n: int) -> List[Any]:
    """Rovnoměrně rozložený výběr ``n`` prvků (zachová první i poslední)."""
    items = list(items)
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return items
    if n == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


class AiTextEngine:
    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        mock_ai: bool = False,
        on_vram_pressure: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.mock_ai = mock_ai
        self.on_vram_pressure = on_vram_pressure
        self._captioner: Any = None
        self._transcriber: Any = None
        self._lock = threading.RLock()
        self.last_model_error: Optional[str] = None
        self.last_item_error: Optional[str] = None  # poslední chyba jednoho souboru (pro UI)
        self.cuda_retry_attempts = 3
        self.cuda_retry_delay_sec = 0.5

    # --- Modely (líně) ---

    @property
    def captioner(self) -> Any:
        if self._captioner is None:
            from findex.hf_models import MockCaptioner, VisionCaptioner

            self._captioner = MockCaptioner() if self.mock_ai else VisionCaptioner(self.config)
        return self._captioner

    @property
    def transcriber(self) -> Any:
        if self._transcriber is None:
            from findex.hf_models import MockTranscriber, SpeechTranscriber

            self._transcriber = MockTranscriber() if self.mock_ai else SpeechTranscriber(self.config)
        return self._transcriber

    def release_vram(self) -> None:
        for m in (self._captioner, self._transcriber):
            if m is not None:
                try:
                    m.unload()
                except Exception:
                    pass

    def _recover_vram(self, keep: Optional[str] = None, full: bool = False) -> None:
        """Uvolní VRAM při chybě CUDA/OOM: shodí konkurenční model (při full=True oba) a vyčistí cache."""
        if full or keep != "transcript":
            if self._transcriber is not None:
                try:
                    self._transcriber.unload()
                except Exception:
                    pass
        if full or keep != "caption":
            if self._captioner is not None:
                try:
                    self._captioner.unload()
                except Exception:
                    pass
        if self.on_vram_pressure is not None:
            try:
                self.on_vram_pressure()
            except Exception:
                pass
        _release_cuda()

    def _call_with_cuda_retry(
        self,
        kind: str,
        fn: Callable[[], Any],
        label: str = "",
        stop_event: Optional[threading.Event] = None,
    ) -> Any:
        """Spustí GPU operaci; při CUDA/OOM uvolní VRAM (včetně druhého modelu) a zkusí znovu."""
        max_attempts = max(1, int(self.cuda_retry_attempts))
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except ModelUnavailableError:
                raise
            except Exception as exc:
                if not is_retryable_gpu_error(exc) or attempt >= max_attempts:
                    raise
                if stop_event is not None and stop_event.is_set():
                    raise
                full = attempt >= 2
                logger.warning(
                    "CUDA/VRAM chyba u %s (pokus %d/%d): %s — uvolňuji VRAM a zkouším znovu",
                    label or kind,
                    attempt,
                    max_attempts,
                    str(exc)[:180],
                )
                self._recover_vram(keep=kind, full=full)
                delay = float(self.cuda_retry_delay_sec) * attempt
                if delay > 0:
                    if stop_event is not None:
                        if stop_event.wait(delay):
                            raise
                    else:
                        time.sleep(delay)

    @property
    def caption_model_name(self) -> str:
        return "mock-captioner" if self.mock_ai else self.config.caption_model

    @property
    def asr_model_name(self) -> str:
        return "mock-whisper" if self.mock_ai else self.config.whisper_model

    # --- Co je potřeba udělat ---

    def _pending_sql(self) -> Tuple[str, List[Any]]:
        conds: List[str] = []
        if self.config.enable_captions:
            conds.append(f"(a.caption_at IS NULL AND {_retryable_error_sql('a.caption_error')})")
        if self.config.enable_transcripts:
            conds.append(
                f"(m.media_type = 'video' AND a.transcript_at IS NULL AND {_retryable_error_sql('a.transcript_error')})"
            )
        if not conds:
            return "", []
        where = f"m.status = 'ok' AND ({' OR '.join(conds)})"
        return where, []

    def pending_count(self) -> int:
        where, params = self._pending_sql()
        if not where:
            return 0
        return int(
            self.db._get_conn()
            .execute(f"SELECT COUNT(*) FROM media_files m LEFT JOIN media_ai_text a ON a.media_id = m.id WHERE {where}", params)
            .fetchone()[0]
        )

    def pending_workload(self) -> Dict[str, float]:
        """Vrátí zbývající zátěž zvlášť pro fotky a videa (včetně celkové délky videí v sekundách)."""
        where, params = self._pending_sql()
        if not where:
            return {"photos": 0, "videos": 0, "video_sec": 0.0}
        r = self.db._get_conn().execute(
            f"""
            SELECT
                SUM(CASE WHEN m.media_type = 'video' THEN 0 ELSE 1 END) AS photos,
                SUM(CASE WHEN m.media_type = 'video' THEN 1 ELSE 0 END) AS videos,
                SUM(CASE WHEN m.media_type = 'video' THEN MAX(1.0, COALESCE(m.duration_sec, 10.0)) ELSE 0.0 END) AS video_sec
            FROM media_files m LEFT JOIN media_ai_text a ON a.media_id = m.id
            WHERE {where}
            """,
            params,
        ).fetchone()
        return {
            "photos": int(r["photos"] or 0),
            "videos": int(r["videos"] or 0),
            "video_sec": float(r["video_sec"] or 0.0),
        }

    def pending_ids(self, limit: Optional[int] = 200) -> List[int]:
        """ID čekajících souborů (nejnovější první); ``limit=None`` = všechny."""
        where, params = self._pending_sql()
        if not where:
            return []
        rows = self.db._get_conn().execute(
            f"""
            SELECT m.id FROM media_files m LEFT JOIN media_ai_text a ON a.media_id = m.id
            WHERE {where}
            ORDER BY COALESCE(m.taken_at, '') DESC, m.id DESC
            LIMIT ?
            """,
            params + [-1 if limit is None else int(limit)],
        ).fetchall()
        return [int(r["id"]) for r in rows]

    def totals(self) -> Dict[str, int]:
        conn = self.db._get_conn()
        r = conn.execute(
            """
            SELECT COUNT(*) AS media,
                   SUM(CASE WHEN a.caption_at IS NOT NULL THEN 1 ELSE 0 END) AS captioned,
                   SUM(CASE WHEN m.media_type = 'video' THEN 1 ELSE 0 END) AS videos,
                   SUM(CASE WHEN a.transcript_at IS NOT NULL THEN 1 ELSE 0 END) AS transcribed,
                   SUM(CASE WHEN a.transcript != '' THEN 1 ELSE 0 END) AS with_speech
            FROM media_files m LEFT JOIN media_ai_text a ON a.media_id = m.id
            WHERE m.status = 'ok'
            """
        ).fetchone()
        return {k: int(r[k] or 0) for k in ("media", "captioned", "videos", "transcribed", "with_speech")} | {
            "pending": self.pending_count()
        }

    # --- Načtení obrazu ---

    def _photo_image(self, row: Any) -> Optional[Image.Image]:
        abs_path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
        if abs_path is not None:
            try:
                from findex.metadata import open_image_from_bytes

                _, rgb = open_image_from_bytes(abs_path.read_bytes())
                if max(rgb.size) > 1600:
                    rgb = rgb.copy()
                    rgb.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
                return rgb
            except Exception:
                logger.debug("Originál nejde načíst: %s", row["rel_path"], exc_info=True)
        return self._thumb(row["thumb_rel_path"])

    def _thumb(self, rel: Optional[str]) -> Optional[Image.Image]:
        if not rel:
            return None
        p = self.config.thumbs_dir / str(rel)
        if not p.is_file():
            return None
        try:
            with Image.open(p) as im:
                return ImageOps.exif_transpose(im).convert("RGB")
        except Exception:
            return None

    def _scene_image(self, row: Any, frame: Any) -> Optional[Image.Image]:
        abs_path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
        if abs_path is not None:
            from findex.custom_objects import extract_video_frame

            ts = (float(frame["timestamp_sec"]) + float(frame["end_timestamp_sec"] or frame["timestamp_sec"])) / 2.0
            img = extract_video_frame(abs_path, ts, max_side=896)
            if img is not None:
                return img
        return self._thumb(frame["thumb_rel_path"])

    # --- Zpracování jednoho souboru ---

    def _upsert(self, media_id: int, **fields: Any) -> None:
        cols = ", ".join(fields)
        ph = ", ".join("?" for _ in fields)
        upd = ", ".join(f"{k} = excluded.{k}" for k in fields)
        with self.db.transaction() as tx:
            tx.execute(
                f"INSERT INTO media_ai_text(media_id, {cols}) VALUES (?, {ph}) ON CONFLICT(media_id) DO UPDATE SET {upd}",
                (int(media_id), *fields.values()),
            )

    def process_media(self, media_id: int, force: bool = False, stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        """Vytvoří chybějící popis / přepis. ``ModelUnavailableError`` propadne volajícímu (zastaví úlohu)."""
        conn = self.db._get_conn()
        row = conn.execute("SELECT * FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        if row is None:
            raise KeyError(media_id)
        ai = conn.execute("SELECT * FROM media_ai_text WHERE media_id = ?", (int(media_id),)).fetchone()
        with self._lock:
            if row["media_type"] == "photo":
                if self.config.enable_captions and (force or ai is None or ai["caption_at"] is None):
                    self._caption_photo(row, stop_event=stop_event)
            else:
                transcript_text = str(ai["transcript"] or "") if ai is not None else ""
                if self.config.enable_transcripts and (force or ai is None or ai["transcript_at"] is None):
                    transcript_text, _ = self._transcribe(row, stop_event=stop_event)
                if stop_event is not None and stop_event.is_set():
                    return self.media_ai(media_id)
                if self.config.enable_captions and (force or ai is None or ai["caption_at"] is None):
                    self._caption_video(row, transcript_text, stop_event)
        self.db.sync_fts_for_media_ids([int(media_id)])
        return self.media_ai(media_id)

    def _caption_photo(
        self,
        row: Any,
        preloaded_img: Any = _UNSET,
        stop_event: Optional[threading.Event] = None,
        cuda_failed: Optional[List[int]] = None,
    ) -> bool:
        img = self._photo_image(row) if preloaded_img is _UNSET else preloaded_img
        mid = int(row["id"])
        if img is None:
            self._upsert(mid, caption_error="Obrázek nejde načíst (odpojený disk a chybí náhled).")
            return False
        ctx = folder_context(row["folder"])
        try:
            text = self._call_with_cuda_retry(
                "caption",
                lambda: self.captioner.describe_photo(img, context=ctx),
                label=str(row["filename"]),
                stop_event=stop_event,
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Popis fotky %s selhal: %s", row["rel_path"], exc)
            self.last_item_error = f"{row['filename']}: {exc}"[:300]
            self._upsert(mid, caption_error=str(exc)[:300])
            if cuda_failed is not None and is_retryable_gpu_error(exc):
                cuda_failed.append(mid)
            return False
        self._upsert(mid, caption=text, caption_model=self.caption_model_name, caption_at=utc_now_iso(), caption_error=None)
        return True

    def _caption_photo_batch(
        self,
        rows: Sequence[Dict[str, Any]],
        preloaded_imgs: Sequence[Optional[Image.Image]],
        stop_event: Optional[threading.Event] = None,
        cuda_failed: Optional[List[int]] = None,
    ) -> int:
        """Popíše dávku fotek v jednom průchodu na GPU a uloží najednou. Vrací počet chyb."""
        valid: List[Tuple[Dict[str, Any], Image.Image, str]] = []
        missing_ids: List[int] = []
        for row, img in zip(rows, preloaded_imgs):
            if img is None:
                missing_ids.append(int(row["id"]))
            else:
                valid.append((row, img, folder_context(row["folder"])))

        for mid in missing_ids:
            self._upsert(mid, caption_error="Obrázek nejde načíst (odpojený disk a chybí náhled).")

        failed = len(missing_ids)
        if not valid:
            return failed

        batch_fn = getattr(self.captioner, "describe_photos_batch", None)
        texts: Optional[List[str]] = None
        if batch_fn is not None and len(valid) > 1:
            try:
                texts = batch_fn([(img, ctx) for _row, img, ctx in valid])
            except ModelUnavailableError:
                raise
            except Exception as exc:
                logger.warning("Dávkový popis fotek selhal (%s) — zkouším po jedné", exc)
                if is_retryable_gpu_error(exc):
                    self._recover_vram(keep="caption", full=False)
                texts = None

        now = utc_now_iso()
        ok_ids: List[int] = []
        if texts is not None and len(texts) == len(valid):
            with self.db.transaction() as tx:
                for (row, _img, _ctx), text in zip(valid, texts):
                    mid = int(row["id"])
                    tx.execute(
                        """
                        INSERT INTO media_ai_text(media_id, caption, caption_model, caption_at, caption_error)
                        VALUES (?, ?, ?, ?, NULL)
                        ON CONFLICT(media_id) DO UPDATE SET
                            caption = excluded.caption,
                            caption_model = excluded.caption_model,
                            caption_at = excluded.caption_at,
                            caption_error = NULL
                        """,
                        (mid, text, self.caption_model_name, now),
                    )
                    ok_ids.append(mid)
            if ok_ids:
                self.db.sync_fts_for_media_ids(ok_ids)
            return failed

        # Fallback po jedné fotce (při chybě jedné fotky nespadne celá dávka)
        for row, img, ctx in valid:
            if stop_event is not None and stop_event.is_set():
                break
            mid = int(row["id"])
            try:
                text = self._call_with_cuda_retry(
                    "caption",
                    lambda im=img, c=ctx: self.captioner.describe_photo(im, context=c),
                    label=str(row["filename"]),
                    stop_event=stop_event,
                )
                self._upsert(mid, caption=text, caption_model=self.caption_model_name, caption_at=utc_now_iso(), caption_error=None)
                ok_ids.append(mid)
            except ModelUnavailableError:
                raise
            except Exception as exc:
                failed += 1
                logger.warning("Popis fotky %s selhal: %s", row["rel_path"], exc)
                self.last_item_error = f"{row['filename']}: {exc}"[:300]
                self._upsert(mid, caption_error=str(exc)[:300])
                if cuda_failed is not None and is_retryable_gpu_error(exc):
                    cuda_failed.append(mid)
        if ok_ids:
            self.db.sync_fts_for_media_ids(ok_ids)
        return failed

    def _transcribe(
        self,
        row: Any,
        preloaded_audio: Any = _UNSET,
        stop_event: Optional[threading.Event] = None,
        cuda_failed: Optional[List[int]] = None,
    ) -> Tuple[str, bool]:
        abs_path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
        if abs_path is None and preloaded_audio is _UNSET:
            return "", True  # přepis potřebuje originál — zkusí se příště, až bude disk připojený
        mid = int(row["id"])
        try:
            transcribe_audio = getattr(self.transcriber, "transcribe_audio", None)
            if preloaded_audio is not _UNSET and transcribe_audio is not None:
                res = self._call_with_cuda_retry(
                    "transcript",
                    lambda: self.transcriber.transcribe_audio(preloaded_audio),
                    label=f"{row['filename']} (přepis)",
                    stop_event=stop_event,
                )
            else:
                if abs_path is None:
                    return "", True
                res = self._call_with_cuda_retry(
                    "transcript",
                    lambda: self.transcriber.transcribe(str(abs_path)),
                    label=f"{row['filename']} (přepis)",
                    stop_event=stop_event,
                )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Přepis videa %s selhal: %s", row["rel_path"], exc, exc_info=True)
            self.last_item_error = f"{row['filename']}: přepis řeči: {exc}"[:300]
            self._upsert(mid, transcript_error=str(exc)[:300])
            if cuda_failed is not None and is_retryable_gpu_error(exc):
                cuda_failed.append(mid)
            return "", False
        self._upsert(
            mid,
            transcript=res.get("text") or "",
            transcript_json=json.dumps(res.get("segments") or [], ensure_ascii=False),
            transcript_model=self.asr_model_name,
            transcript_at=utc_now_iso(),
            transcript_error=None,
            has_audio=1 if res.get("has_audio") else 0,
        )
        return str(res.get("text") or ""), True

    def queue_transcripts_again(self) -> int:
        """Zařadí videa s rozpoznanou řečí k novému přepisu (původní text zůstane, dokud nevznikne nový)."""
        with self.db.transaction() as tx:
            return int(tx.execute(
                "UPDATE media_ai_text SET transcript_at = NULL, transcript_error = NULL "
                "WHERE transcript_at IS NOT NULL AND COALESCE(transcript, '') != ''"
            ).rowcount)

    def _video_scene_frames(self, media_id: int) -> List[Dict[str, Any]]:
        rows = self.db._get_conn().execute(
            """
            SELECT id, timestamp_sec, end_timestamp_sec, thumb_rel_path FROM video_frames
            WHERE media_id = ? AND (scene_rep_frame_id IS NULL OR scene_rep_frame_id = id) ORDER BY timestamp_sec
            """,
            (int(media_id),),
        ).fetchall()
        chosen = pick_evenly(rows, max(1, int(self.config.caption_max_video_scenes)))
        return [dict(r) for r in chosen]

    def _load_video_scenes(
        self,
        row: Dict[str, Any],
        chosen: Sequence[Dict[str, Any]],
        stop_event: Optional[threading.Event] = None,
    ) -> List[Tuple[Dict[str, Any], Image.Image]]:
        loaded: List[Tuple[Dict[str, Any], Image.Image]] = []
        for fr in chosen:
            if stop_event is not None and stop_event.is_set():
                return loaded
            img = self._scene_image(row, fr)
            if img is not None:
                loaded.append((fr, img))
        return loaded

    def _caption_video(
        self,
        row: Any,
        transcript: str,
        stop_event: Optional[threading.Event],
        preloaded_scenes: Optional[Sequence[Tuple[Dict[str, Any], Image.Image]]] = None,
        cuda_failed: Optional[List[int]] = None,
    ) -> bool:
        mid = int(row["id"])
        if preloaded_scenes is not None:
            loaded = list(preloaded_scenes)
        else:
            chosen = self._video_scene_frames(mid)
            loaded = self._load_video_scenes(dict(row), chosen, stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            return True
        images = [img for _fr, img in loaded]
        if not images:
            self._upsert(mid, caption_error="Snímky videa nejdou načíst (odpojený disk a chybí náhledy).")
            return False
        scene_rows: List[Tuple[int, float, Optional[float], str]] = []
        try:
            batch_scenes = getattr(self.captioner, "describe_scenes_batch", None)
            caps: Optional[List[str]] = None
            if batch_scenes is not None and len(images) > 1:
                try:
                    caps = self._call_with_cuda_retry(
                        "caption",
                        lambda: self.captioner.describe_scenes_batch(images),
                        label=f"{row['filename']} (scény)",
                        stop_event=stop_event,
                    )
                except ModelUnavailableError:
                    raise
                except Exception as exc:
                    logger.warning("Dávkový popis scén videa %s selhal (%s) — zkouším po jednom snímku", row["rel_path"], exc)
                    if is_retryable_gpu_error(exc):
                        self._recover_vram(keep="caption", full=False)
                    caps = None
            if caps is None or len(caps) != len(images):
                caps = []
                for img in images:
                    if stop_event is not None and stop_event.is_set():
                        return True
                    caps.append(
                        self._call_with_cuda_retry(
                            "caption",
                            lambda im=img: self.captioner.describe_scene(im),
                            label=f"{row['filename']} (snímek)",
                            stop_event=stop_event,
                        )
                    )
            for (fr, _img), cap in zip(loaded, caps):
                scene_rows.append((int(fr["id"]), float(fr["timestamp_sec"]), fr["end_timestamp_sec"], cap))
            summary = ""
            frames_for_summary = pick_evenly(images, SCENE_FRAMES_FOR_SUMMARY)
            if frames_for_summary:
                ctx = folder_context(row["folder"])
                summary = self._call_with_cuda_retry(
                    "caption",
                    lambda: self.captioner.describe_video(frames_for_summary, transcript, context=ctx),
                    label=str(row["filename"]),
                    stop_event=stop_event,
                )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Popis videa %s selhal: %s", row["rel_path"], exc, exc_info=True)
            self.last_item_error = f"{row['filename']}: {exc}"[:300]
            self._upsert(mid, caption_error=str(exc)[:300])
            if cuda_failed is not None and is_retryable_gpu_error(exc):
                cuda_failed.append(mid)
            return False
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM frame_captions WHERE media_id = ?", (mid,))
            tx.executemany(
                """
                INSERT OR REPLACE INTO frame_captions(frame_id, media_id, timestamp_sec, end_timestamp_sec, caption, model)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(fid, mid, ts, te, cap, self.caption_model_name) for fid, ts, te, cap in scene_rows if cap],
            )
        self._upsert(mid, caption=summary, caption_model=self.caption_model_name, caption_at=utc_now_iso(), caption_error=None)
        return True

    # --- Pro UI ---

    def media_ai(self, media_id: int) -> Dict[str, Any]:
        conn = self.db._get_conn()
        a = conn.execute("SELECT * FROM media_ai_text WHERE media_id = ?", (int(media_id),)).fetchone()
        scenes = [
            {"timestamp_sec": float(r["timestamp_sec"]), "end_timestamp_sec": r["end_timestamp_sec"], "caption": r["caption"]}
            for r in conn.execute(
                "SELECT timestamp_sec, end_timestamp_sec, caption FROM frame_captions WHERE media_id = ? ORDER BY timestamp_sec",
                (int(media_id),),
            ).fetchall()
        ]
        try:
            segments = json.loads(a["transcript_json"] or "[]") if a is not None else []
        except Exception:
            segments = []
        cap_err = a["caption_error"] if a is not None else None
        tr_err = a["transcript_error"] if a is not None else None
        return {
            "caption": str(a["caption"] or "") if a is not None else "",
            "caption_done": bool(a is not None and a["caption_at"]),
            "caption_error": cap_err,
            "caption_model": a["caption_model"] if a is not None else None,
            "scenes": scenes,
            "transcript": segments,
            "transcript_done": bool(a is not None and a["transcript_at"]),
            "transcript_error": tr_err,
            "error_retryable": bool(is_retryable_gpu_error(cap_err) or is_retryable_gpu_error(tr_err)),
            "has_audio": (bool(a["has_audio"]) if a is not None and a["has_audio"] is not None else None),
            "enabled": {"captions": bool(self.config.enable_captions), "transcripts": bool(self.config.enable_transcripts)},
        }

    def _prefetch_unit(
        self,
        unit: Tuple[str, Any],
        stop_event: threading.Event,
    ) -> Any:
        """Běží na CPU vlákně, zatímco GPU zpracovává předchozí dávku / video."""
        kind, payload = unit
        if kind == "photos":
            return [self._photo_image(r) if not stop_event.is_set() else None for r in payload]
        row, need_asr, need_cap, frames = payload
        audio: Any = _UNSET
        if need_asr and not stop_event.is_set() and hasattr(self.transcriber, "transcribe_audio"):
            abs_path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
            if abs_path is not None:
                audio = extract_audio(str(abs_path))
        scenes: Optional[List[Tuple[Dict[str, Any], Image.Image]]] = None
        if need_cap and not stop_event.is_set():
            scenes = self._load_video_scenes(row, frames, stop_event=stop_event)
        return audio, scenes

    def _fetch_pending_rows(self, ids: Sequence[int]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        by_id: Dict[int, Dict[str, Any]] = {}
        conn = self.db._get_conn()
        clean = [int(i) for i in ids]
        for start in range(0, len(clean), 500):
            chunk = clean[start : start + 500]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT m.id, m.filename, m.rel_path, m.source_id, m.folder, m.thumb_rel_path,
                       m.media_type, m.duration_sec,
                       a.caption_at, a.caption_error, a.transcript_at, a.transcript_error, a.transcript
                FROM media_files m LEFT JOIN media_ai_text a ON a.media_id = m.id
                WHERE m.id IN ({ph})
                """,
                chunk,
            ).fetchall()
            for r in rows:
                by_id[int(r["id"])] = dict(r)
        return [by_id[i] for i in clean if i in by_id]

    def run_pending(
        self,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Projde všechno, co ještě nemá popis / přepis (s GPU dávkováním a CPU přednačítáním)."""
        stop_event = stop_event or threading.Event()
        wl = self.pending_workload()
        photos_total = int(wl["photos"])
        videos_total = int(wl["videos"])
        video_sec_total = float(wl["video_sec"])
        total = photos_total + videos_total
        video_work_total = 2.0 * videos_total + video_sec_total
        work_total = float(photos_total) + 0.35 * video_work_total
        photo_bs = max(1, recommended_caption_batch_size(self.config))

        done = 0
        failed = 0
        skipped = 0  # originál není k dispozici (přesunutý/smazaný soubor nebo odpojený disk)
        last_error: Optional[str] = None
        self.last_item_error = None
        photos_done = 0
        videos_done = 0
        video_sec_done = 0.0
        video_work_done = 0.0
        photo_time = 0.0
        photo_samples = 0
        video_time = 0.0
        video_work_sampled = 0.0
        first_photo_rate: Optional[float] = None
        first_video_rate: Optional[float] = None
        seen: set = set()
        cuda_retry_ids: List[int] = []
        cuda_retry_set: set = set()

        def _queue_cuda_retry(ids: Sequence[int]) -> None:
            for mid in ids:
                if mid not in cuda_retry_set:
                    cuda_retry_set.add(mid)
                    cuda_retry_ids.append(mid)

        def _estimate_eta() -> Optional[float]:
            rem_photos = max(0, photos_total - photos_done)
            rem_vwork = max(0.0, video_work_total - video_work_done)
            if rem_photos == 0 and rem_vwork <= 0.0:
                return 0.0
            if photo_samples == 0 and video_work_sampled <= 0.0 and first_photo_rate is None and first_video_rate is None:
                return None
            if photo_samples > 0:
                sec_per_photo = photo_time / photo_samples
            elif first_photo_rate is not None:
                sec_per_photo = first_photo_rate
            else:
                sec_per_photo = 0.6
            if video_work_sampled > 0.0:
                sec_per_vunit = video_time / video_work_sampled
            elif first_video_rate is not None:
                sec_per_vunit = first_video_rate
            else:
                sec_per_vunit = 0.25
            return round(rem_photos * sec_per_photo + rem_vwork * sec_per_vunit, 1)

        def _emit(current: str) -> None:
            if not progress:
                return
            work_done = float(photos_done) + 0.35 * video_work_done
            progress({
                "done": done,
                "total": max(total, done),
                "current": current,
                "photos_done": photos_done,
                "photos_total": max(photos_total, photos_done),
                "videos_done": videos_done,
                "videos_total": max(videos_total, videos_done),
                "skipped": skipped,
                "errors": failed,
                "work_done": round(work_done, 2),
                "work_total": round(max(work_total, work_done), 2),
                "eta_sec": _estimate_eta(),
            })

        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="findex-ai-prep") as prep_pool:
                while not stop_event.is_set():
                    # Vždy celá fronta bez už zkusených souborů: co nejde zpracovat (chybí originál, chyba),
                    # zůstává čekat na příští běh, ale nesmí zablokovat zbytek fronty.
                    batch_ids = [i for i in self.pending_ids(None) if i not in seen][:100]
                    if not batch_ids:
                        break
                    for i in batch_ids:
                        seen.add(i)
                    rows = self._fetch_pending_rows(batch_ids)
                    if not rows:
                        break

                    # Seskupit fotky do GPU dávek (např. 6 fotek najednou) a videa do připravených úloh
                    units: List[Tuple[str, Any]] = []
                    photo_buf: List[Dict[str, Any]] = []
                    video_units: List[Tuple[str, Any]] = []
                    for r in rows:
                        if r["media_type"] == "photo":
                            if self.config.enable_captions and r.get("caption_at") is None and _is_error_pending(r.get("caption_error")):
                                photo_buf.append(r)
                                if len(photo_buf) >= photo_bs:
                                    units.append(("photos", photo_buf))
                                    photo_buf = []
                        else:
                            need_asr = bool(
                                self.config.enable_transcripts
                                and r.get("transcript_at") is None
                                and _is_error_pending(r.get("transcript_error"))
                            )
                            need_cap = bool(
                                self.config.enable_captions
                                and r.get("caption_at") is None
                                and _is_error_pending(r.get("caption_error"))
                            )
                            if not need_asr and not need_cap:
                                continue
                            frames = self._video_scene_frames(int(r["id"])) if need_cap else []
                            video_units.append(("video", (r, need_asr, need_cap, frames)))
                    if photo_buf:
                        units.append(("photos", photo_buf))
                    units.extend(video_units)
                    if not units:
                        break

                    # 1-krokové přednačítání na CPU, zatímco GPU běží předchozí dávku / video
                    next_fut: Optional[Future[Any]] = prep_pool.submit(self._prefetch_unit, units[0], stop_event)
                    for idx, unit in enumerate(units):
                        if stop_event.is_set():
                            if next_fut is not None:
                                next_fut.cancel()
                            break
                        cur_fut = next_fut
                        if idx + 1 < len(units):
                            next_fut = prep_pool.submit(self._prefetch_unit, units[idx + 1], stop_event)
                        else:
                            next_fut = None

                        kind, payload = unit
                        if kind == "photos":
                            p_rows: List[Dict[str, Any]] = payload
                            label = (
                                f"{p_rows[0]['filename']} (+{len(p_rows) - 1})"
                                if len(p_rows) > 1
                                else p_rows[0]["filename"]
                            )
                            _emit(label)
                            try:
                                preloaded_imgs = cur_fut.result() if cur_fut is not None else [self._photo_image(r) for r in p_rows]
                            except Exception as exc:  # noqa: BLE001 — jedna vadná fotka nesmí zastavit celou úlohu
                                logger.warning("Načtení fotek pro AI popis selhalo: %s", exc, exc_info=True)
                                preloaded_imgs = [None] * len(p_rows)
                            if stop_event.is_set():
                                break
                            had_cap = self.captioner.is_loaded
                            t0 = time.monotonic()
                            batch_cuda_failed: List[int] = []
                            try:
                                with self._lock:
                                    err_n = self._caption_photo_batch(
                                        p_rows, preloaded_imgs, stop_event=stop_event, cuda_failed=batch_cuda_failed
                                    )
                            except ModelUnavailableError:
                                raise
                            except Exception as exc:  # noqa: BLE001
                                err_n = len(p_rows)
                                last_error = f"{p_rows[0]['filename']}: {exc}"[:300]
                                if is_retryable_gpu_error(exc):
                                    batch_cuda_failed.extend(int(r["id"]) for r in p_rows)
                                logger.exception("AI popis dávky fotek selhal")
                            _queue_cuda_retry(batch_cuda_failed)
                            dt = max(0.01, time.monotonic() - t0)
                            failed += err_n
                            done += len(p_rows)
                            photos_done += len(p_rows)
                            if had_cap or not self.config.enable_captions:
                                photo_time += dt
                                photo_samples += len(p_rows)
                            elif first_photo_rate is None:
                                first_photo_rate = min(5.0, max(0.1, dt / max(1, len(p_rows))))
                        else:
                            v_row, need_asr, need_cap, _frames = payload
                            dur = max(1.0, float(v_row.get("duration_sec") or 10.0))
                            _emit(str(v_row["filename"] or ""))
                            try:
                                pre_audio, pre_scenes = cur_fut.result() if cur_fut is not None else (_UNSET, None)
                            except Exception as exc:  # noqa: BLE001 — vadné video nesmí zastavit celou úlohu
                                logger.warning("Příprava videa %s selhala: %s", v_row["filename"], exc, exc_info=True)
                                pre_audio, pre_scenes = _UNSET, None
                            if stop_event.is_set():
                                break
                            was_skipped = False
                            if need_asr and pre_audio is _UNSET and resolve_media_abs_path(
                                self.config, str(v_row["rel_path"]), v_row["source_id"]
                            ) is None:
                                # Přepis řeči potřebuje originál — zkusí se znovu, až bude soubor k dispozici
                                skipped += 1
                                was_skipped = True
                                need_asr = False
                            had_cap = self.captioner.is_loaded
                            had_asr = self.transcriber.is_loaded
                            t0 = time.monotonic()
                            vid_cuda_failed: List[int] = []
                            vid_ok = True
                            try:
                                with self._lock:
                                    transcript_text = str(v_row.get("transcript") or "")
                                    if need_asr:
                                        transcript_text, asr_ok = self._transcribe(
                                            v_row, preloaded_audio=pre_audio, stop_event=stop_event, cuda_failed=vid_cuda_failed
                                        )
                                        vid_ok = vid_ok and asr_ok
                                    if not stop_event.is_set() and need_cap:
                                        cap_ok = self._caption_video(
                                            v_row,
                                            transcript_text,
                                            stop_event,
                                            preloaded_scenes=pre_scenes,
                                            cuda_failed=vid_cuda_failed,
                                        )
                                        vid_ok = vid_ok and cap_ok
                                self.db.sync_fts_for_media_ids([int(v_row["id"])])
                            except ModelUnavailableError:
                                raise
                            except Exception as exc:  # noqa: BLE001
                                vid_ok = False
                                last_error = f"{v_row['filename']}: {exc}"[:300]
                                if is_retryable_gpu_error(exc):
                                    vid_cuda_failed.append(int(v_row["id"]))
                                logger.exception("AI popis %s selhal", v_row["id"])
                            if not vid_ok and not was_skipped:
                                failed += 1
                            _queue_cuda_retry(vid_cuda_failed)
                            dt = max(0.01, time.monotonic() - t0)
                            done += 1
                            videos_done += 1
                            video_sec_done += dur
                            w_vid = 2.0 + dur
                            video_work_done += w_vid
                            if (had_asr or not self.config.enable_transcripts) and (had_cap or not self.config.enable_captions):
                                video_time += dt
                                video_work_sampled += w_vid
                            elif first_video_rate is None:
                                first_video_rate = min(2.0, max(0.05, dt / w_vid))
                    _emit("")

            # Závěrečný opakovací průchod po úplném uvolnění VRAM pro soubory, které narazily na CUDA/OOM
            if cuda_retry_ids and not stop_event.is_set():
                logger.info("Opakuji %d souborů po dočasné chybě CUDA/VRAM", len(cuda_retry_ids))
                with self._lock:
                    self._recover_vram(full=True)
                if self.cuda_retry_delay_sec > 0:
                    stop_event.wait(float(self.cuda_retry_delay_sec) * 2.0)
                consec_cuda_fail = 0
                for mid in cuda_retry_ids:
                    if stop_event.is_set():
                        break
                    retry_rows = self._fetch_pending_rows([mid])
                    if not retry_rows:
                        continue
                    r = retry_rows[0]
                    _emit(f"Opakuji: {r['filename']}")
                    retry_cuda_fail: List[int] = []
                    ok = True
                    try:
                        with self._lock:
                            if r["media_type"] == "photo":
                                if (
                                    self.config.enable_captions
                                    and r.get("caption_at") is None
                                    and _is_error_pending(r.get("caption_error"))
                                ):
                                    ok = self._caption_photo(r, stop_event=stop_event, cuda_failed=retry_cuda_fail)
                            else:
                                need_asr = bool(
                                    self.config.enable_transcripts
                                    and r.get("transcript_at") is None
                                    and _is_error_pending(r.get("transcript_error"))
                                )
                                need_cap = bool(
                                    self.config.enable_captions
                                    and r.get("caption_at") is None
                                    and _is_error_pending(r.get("caption_error"))
                                )
                                transcript_text = str(r.get("transcript") or "")
                                if need_asr:
                                    transcript_text, asr_ok = self._transcribe(
                                        r, stop_event=stop_event, cuda_failed=retry_cuda_fail
                                    )
                                    ok = ok and asr_ok
                                if not stop_event.is_set() and need_cap:
                                    cap_ok = self._caption_video(
                                        r, transcript_text, stop_event, cuda_failed=retry_cuda_fail
                                    )
                                    ok = ok and cap_ok
                        if ok and not stop_event.is_set():
                            self.db.sync_fts_for_media_ids([mid])
                    except ModelUnavailableError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        ok = False
                        last_error = f"{r['filename']}: {exc}"[:300]
                        if is_retryable_gpu_error(exc):
                            retry_cuda_fail.append(mid)
                        logger.exception("Opakovaný AI popis %s selhal", mid)
                    if ok:
                        failed = max(0, failed - 1)
                        consec_cuda_fail = 0
                    elif retry_cuda_fail:
                        consec_cuda_fail += 1
                        if consec_cuda_fail >= 5:
                            logger.warning(
                                "VRAM je stále obsazená (%d po sobě jdoucích chyb CUDA) — zbývající soubory se zkusí příště",
                                consec_cuda_fail,
                            )
                            break
                    else:
                        consec_cuda_fail = 0
                if failed == 0:
                    last_error = None
                    self.last_item_error = None
                _emit("")
        finally:
            self.release_vram()
        return {
            "processed": done,
            "failed": failed,
            "skipped": skipped,
            "last_error": last_error or self.last_item_error,
            "interrupted": stop_event.is_set(),
        }


def clean_existing_transcripts(db: FindexDB) -> int:
    """Pročistí už uložené přepisy řeči v DB od zacyklených Whisper halucinací (rychlé, bez AI)."""
    from findex.hf_models import clean_segments

    conn = db._get_conn()
    rows = conn.execute(
        "SELECT media_id, transcript, transcript_json FROM media_ai_text WHERE transcript IS NOT NULL AND transcript != ''"
    ).fetchall()
    updated_ids: List[int] = []
    updates: List[Tuple[str, str, int]] = []
    for r in rows:
        mid = int(r["media_id"])
        old_text = str(r["transcript"] or "")
        try:
            segs = json.loads(r["transcript_json"] or "[]")
        except Exception:
            segs = []
        if not isinstance(segs, list):
            continue
        cleaned = clean_segments(segs, None)
        new_text = " ".join(s["text"] for s in cleaned)
        if new_text != old_text or len(cleaned) != len(segs):
            updates.append((new_text, json.dumps(cleaned, ensure_ascii=False), mid))
            updated_ids.append(mid)
    if updates:
        with db.transaction() as tx:
            tx.executemany(
                "UPDATE media_ai_text SET transcript = ?, transcript_json = ? WHERE media_id = ?",
                updates,
            )
        db.sync_fts_for_media_ids(updated_ids)
    return len(updated_ids)
