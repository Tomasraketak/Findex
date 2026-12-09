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

import json
import re
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, utc_now_iso
from findex.hf_models import ModelUnavailableError

logger = logging.getLogger(__name__)

SCENE_FRAMES_FOR_SUMMARY = 6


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
    def __init__(self, config: FindexConfig, db: FindexDB, mock_ai: bool = False) -> None:
        self.config = config
        self.db = db
        self.mock_ai = mock_ai
        self._captioner: Any = None
        self._transcriber: Any = None
        self._lock = threading.RLock()
        self.last_model_error: Optional[str] = None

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
            conds.append("(a.caption_at IS NULL AND a.caption_error IS NULL)")
        if self.config.enable_transcripts:
            conds.append("(m.media_type = 'video' AND a.transcript_at IS NULL AND a.transcript_error IS NULL)")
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

    def pending_ids(self, limit: int = 200) -> List[int]:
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
            params + [int(limit)],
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
                    self._caption_photo(row)
            else:
                transcript_text = str(ai["transcript"] or "") if ai is not None else ""
                if self.config.enable_transcripts and (force or ai is None or ai["transcript_at"] is None):
                    transcript_text = self._transcribe(row)
                if stop_event is not None and stop_event.is_set():
                    return self.media_ai(media_id)
                if self.config.enable_captions and (force or ai is None or ai["caption_at"] is None):
                    self._caption_video(row, transcript_text, stop_event)
        self.db.sync_fts_for_media_ids([int(media_id)])
        return self.media_ai(media_id)

    def _caption_photo(self, row: Any) -> None:
        img = self._photo_image(row)
        if img is None:
            self._upsert(int(row["id"]), caption_error="Obrázek nejde načíst (odpojený disk a chybí náhled).")
            return
        try:
            text = self.captioner.describe_photo(img, context=folder_context(row["folder"]))
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Popis fotky %s selhal: %s", row["rel_path"], exc)
            self._upsert(int(row["id"]), caption_error=str(exc)[:300])
            return
        self._upsert(int(row["id"]), caption=text, caption_model=self.caption_model_name, caption_at=utc_now_iso(), caption_error=None)

    def _transcribe(self, row: Any) -> str:
        abs_path = resolve_media_abs_path(self.config, str(row["rel_path"]), row["source_id"])
        if abs_path is None:
            return ""  # přepis potřebuje originál — zkusí se příště, až bude disk připojený
        try:
            res = self.transcriber.transcribe(str(abs_path))
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Přepis videa %s selhal: %s", row["rel_path"], exc)
            self._upsert(int(row["id"]), transcript_error=str(exc)[:300])
            return ""
        self._upsert(
            int(row["id"]),
            transcript=res.get("text") or "",
            transcript_json=json.dumps(res.get("segments") or [], ensure_ascii=False),
            transcript_model=self.asr_model_name,
            transcript_at=utc_now_iso(),
            transcript_error=None,
            has_audio=1 if res.get("has_audio") else 0,
        )
        return str(res.get("text") or "")

    def _caption_video(self, row: Any, transcript: str, stop_event: Optional[threading.Event]) -> None:
        conn = self.db._get_conn()
        frames = conn.execute(
            """
            SELECT id, timestamp_sec, end_timestamp_sec, thumb_rel_path FROM video_frames
            WHERE media_id = ? AND (scene_rep_frame_id IS NULL OR scene_rep_frame_id = id) ORDER BY timestamp_sec
            """,
            (int(row["id"]),),
        ).fetchall()
        chosen = pick_evenly(frames, max(1, int(self.config.caption_max_video_scenes)))
        images: List[Image.Image] = []
        scene_rows: List[Tuple[int, float, Optional[float], str]] = []
        try:
            for fr in chosen:
                if stop_event is not None and stop_event.is_set():
                    return
                img = self._scene_image(row, fr)
                if img is None:
                    continue
                images.append(img)
                scene_rows.append((int(fr["id"]), float(fr["timestamp_sec"]), fr["end_timestamp_sec"], self.captioner.describe_scene(img)))
            summary = ""
            if images or transcript:
                frames_for_summary = pick_evenly(images, SCENE_FRAMES_FOR_SUMMARY)
                if frames_for_summary:
                    summary = self.captioner.describe_video(frames_for_summary, transcript, context=folder_context(row["folder"]))
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("Popis videa %s selhal: %s", row["rel_path"], exc)
            self._upsert(int(row["id"]), caption_error=str(exc)[:300])
            return
        if not images:
            self._upsert(int(row["id"]), caption_error="Snímky videa nejdou načíst (odpojený disk a chybí náhledy).")
            return
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM frame_captions WHERE media_id = ?", (int(row["id"]),))
            tx.executemany(
                """
                INSERT OR REPLACE INTO frame_captions(frame_id, media_id, timestamp_sec, end_timestamp_sec, caption, model)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(fid, int(row["id"]), ts, te, cap, self.caption_model_name) for fid, ts, te, cap in scene_rows if cap],
            )
        self._upsert(int(row["id"]), caption=summary, caption_model=self.caption_model_name, caption_at=utc_now_iso(), caption_error=None)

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
        return {
            "caption": str(a["caption"] or "") if a is not None else "",
            "caption_done": bool(a is not None and a["caption_at"]),
            "caption_error": a["caption_error"] if a is not None else None,
            "caption_model": a["caption_model"] if a is not None else None,
            "scenes": scenes,
            "transcript": segments,
            "transcript_done": bool(a is not None and a["transcript_at"]),
            "transcript_error": a["transcript_error"] if a is not None else None,
            "has_audio": (bool(a["has_audio"]) if a is not None and a["has_audio"] is not None else None),
            "enabled": {"captions": bool(self.config.enable_captions), "transcripts": bool(self.config.enable_transcripts)},
        }

    def run_pending(
        self,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Projde všechno, co ještě nemá popis / přepis (nejnovější fotky první)."""
        stop_event = stop_event or threading.Event()
        wl = self.pending_workload()
        photos_total = int(wl["photos"])
        videos_total = int(wl["videos"])
        video_sec_total = float(wl["video_sec"])
        total = photos_total + videos_total
        video_work_total = 2.0 * videos_total + video_sec_total
        work_total = float(photos_total) + 0.35 * video_work_total

        done = 0
        failed = 0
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
                "skipped": 0,
                "errors": failed,
                "work_done": round(work_done, 2),
                "work_total": round(max(work_total, work_done), 2),
                "eta_sec": _estimate_eta(),
            })

        try:
            while not stop_event.is_set():
                batch = [i for i in self.pending_ids(100) if i not in seen]
                if not batch:
                    break
                for mid in batch:
                    if stop_event.is_set():
                        break
                    seen.add(mid)
                    row = self.db._get_conn().execute(
                        "SELECT filename, media_type, duration_sec FROM media_files WHERE id = ?",
                        (mid,),
                    ).fetchone()
                    fname = row["filename"] if row else ""
                    is_video = bool(row and row["media_type"] == "video")
                    dur = max(1.0, float((row["duration_sec"] if row else None) or 10.0)) if is_video else 0.0
                    _emit(fname)
                    had_cap = self.captioner.is_loaded
                    had_asr = self.transcriber.is_loaded
                    t0 = time.monotonic()
                    try:
                        self.process_media(mid, stop_event=stop_event)
                    except ModelUnavailableError:
                        raise
                    except Exception:
                        failed += 1
                        logger.exception("AI popis %s selhal", mid)
                    dt = max(0.01, time.monotonic() - t0)
                    done += 1
                    if is_video:
                        videos_done += 1
                        video_sec_done += dur
                        w_vid = 2.0 + dur
                        video_work_done += w_vid
                        if (had_asr or not self.config.enable_transcripts) and (had_cap or not self.config.enable_captions):
                            video_time += dt
                            video_work_sampled += w_vid
                        elif first_video_rate is None:
                            first_video_rate = min(2.0, max(0.05, dt / w_vid))
                    else:
                        photos_done += 1
                        if had_cap or not self.config.enable_captions:
                            photo_time += dt
                            photo_samples += 1
                        elif first_photo_rate is None:
                            first_photo_rate = min(5.0, max(0.1, dt))
                _emit("")
        finally:
            self.release_vram()
        return {"processed": done, "failed": failed, "interrupted": stop_event.is_set()}
