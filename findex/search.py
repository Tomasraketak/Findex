"""
Hybridní offline vyhledávač Findex:
- Režimy: ``all`` (Hybrid: SigLIP 2 + FTS5 + COCO objekty + jména osob), ``visual`` (čisté AI), ``ocr`` (čistý OCR text).
- Kombinovatelné filtry: typ média, rozsah dat, město/stát, detekované předměty (CZ/EN), osoby (vč. kombinací např. „Osoba A + pes“), složka.
- Chytré časové seskupování 1FPS snímků videa do souvislých úseků (např. ``00:14 – 00:22``),
  takže výsledky nezaplaví 10 stejných sekund za sebou.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from findex.coco_cz import match_query_to_coco_labels, strip_diacritics
from findex.analysis import (
    UNUSABLE_SQL,
    media_quality_map,
    range_summary,
    seconds_map,
    segment_hits_as_timestamps,
    sound_hits_by_label,
    sound_labels_in,
)
from findex.config import FindexConfig
from findex.db import ACTIVE_MATCH_SQL, FindexDB, build_safe_fts_query, format_bytes_human, format_time_mmss
from findex.vectors import VectorStore
from findex.vision import VisionPipeline


def _fold(text: str) -> str:
    """Malá písmena bez diakritiky — „Raketa“ najde i „raketu“ částečně, „řeka“ i „reka“."""
    return strip_diacritics(str(text or "")).lower()

logger = logging.getLogger(__name__)


@dataclass
class SearchQuery:
    q: str = ""
    mode: str = "all"  # "all" | "visual" | "ocr"
    media_type: str = "all"  # "all" | "photo" | "video"
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    time_from: Optional[str] = None  # "HH:MM" (denní doba od)
    time_to: Optional[str] = None    # "HH:MM" (denní doba do; při time_from > time_to přes půlnoc)
    location: Optional[str] = None
    camera: Optional[str] = None     # název zařízení / fotoaparátu nebo "__unknown__" (zpětná kompatibilita)
    cameras: List[str] = field(default_factory=list)  # vybraná zařízení / fotoaparáty (OR)
    objects: List[str] = field(default_factory=list)
    person_ids: List[int] = field(default_factory=list)
    custom_object_ids: List[int] = field(default_factory=list)
    source_ids: List[int] = field(default_factory=list)
    folder: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # (jih, západ, sever, východ) — oblast na mapě
    sort: str = "relevance"  # "relevance" | "newest" | "oldest" | "largest"
    limit: int = 60
    offset: int = 0
    # --- Filtry pro střih videa ---
    min_duration: Optional[float] = None   # sekundy (jen videa)
    max_duration: Optional[float] = None
    orientation: Optional[str] = None      # "landscape" | "portrait" | "square"
    min_resolution: Optional[int] = None   # delší strana v px (1920 = Full HD, 3840 = 4K)
    min_fps: Optional[float] = None        # 50+ = zpomalené záběry
    view: str = "files"                    # "files" | "shots" (jednotlivé záběry z videí)
    # --- Analýza záběrů, akce a kolekce ---
    usable_only: bool = False              # skrýt rozmazané / roztřesené / nekvalitní záběry
    sound: str = ""                        # jen videa s tímto zvukem („potlesk“, „motor“, volný popis)
    shot_type: Optional[str] = None        # detail | blízký záběr | polocelek | celek | letecký (dron)
    event_id: Optional[int] = None         # jen z jedné akce (výlet, oslava…)
    collection_id: Optional[int] = None    # jen z jedné kolekce (oblíbené, B-roll…)
    months: List[int] = field(default_factory=list)  # jen tyto měsíce (léto = 6, 7, 8) v libovolném roce
    best_of_series: bool = False           # ze série podobných fotek jen nejlepší snímek


# Kolik přidat před a za nalezený úsek (1FPS vzorky → skutečný záběr je o kousek delší)
SHOT_PAD_BEFORE = 1.0
SHOT_PAD_AFTER = 1.5
SHOT_MIN_LEN = 2.0
SHOTS_PER_VIDEO = 12


def make_shot(seg: Dict[str, Any], duration: Optional[float]) -> Dict[str, Any]:
    """Z nalezeného úseku udělá záběr pro střih: přidá okraje (in/out) a ořízne na délku videa."""
    start = float(seg["start_sec"])
    end = float(seg["end_sec"])
    dur = float(duration) if duration else None
    t_in = max(0.0, start - SHOT_PAD_BEFORE)
    t_out = end + SHOT_PAD_AFTER
    if t_out - t_in < SHOT_MIN_LEN:
        t_out = t_in + SHOT_MIN_LEN
    if dur:
        t_out = min(t_out, dur)
        if t_out - t_in < SHOT_MIN_LEN:
            t_in = max(0.0, t_out - SHOT_MIN_LEN)
    return {
        "start_sec": round(start, 2),
        "end_sec": round(end, 2),
        "in_sec": round(t_in, 2),
        "out_sec": round(max(t_out, t_in), 2),
        "time_range": seg.get("time_range") or format_time_mmss(start),
        "best_timestamp_sec": seg.get("best_timestamp_sec", start),
        "thumb_rel_path": seg.get("thumb_rel_path"),
        "score": seg.get("score", 0.0),
        "frame_count": seg.get("frame_count", 1),
        "whole": bool(seg.get("whole")),
        "highlight": seg.get("highlight"),
    }


def _normalize_hhmm(raw: Optional[str]) -> Optional[str]:
    """Ověří a normalizuje čas dne do tvaru ``HH:MM`` (00:00–23:59), jinak vrátí ``None``."""
    if not raw:
        return None
    parts = raw.strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return f"{hh:02d}:{mm:02d}"


def group_video_timestamps(
    hits: Sequence[Dict[str, Any]],
    max_gap_sec: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    Seskupí po sobě jdoucí nalezené 1FPS sekundy téhož videa do souvislých časových úseků
    (např. ``00:14 – 00:22``). Každý úsek drží nejlepší snímek (nejvyšší skóre a jeho WebP náhled).
    """
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: float(h["timestamp_sec"]))
    segments: List[Dict[str, Any]] = []

    cur_start = float(ordered[0]["timestamp_sec"])
    cur_end = float(ordered[0]["timestamp_sec"])
    best = ordered[0]
    count = 1

    for h in ordered[1:]:
        ts = float(h["timestamp_sec"])
        if ts - cur_end <= max_gap_sec + 1e-6:
            cur_end = max(cur_end, ts)
            count += 1
            if float(h.get("score", 0.0)) > float(best.get("score", 0.0)):
                best = h
        else:
            segments.append(_finalize_segment(cur_start, cur_end, best, count))
            cur_start = ts
            cur_end = ts
            best = h
            count = 1

    segments.append(_finalize_segment(cur_start, cur_end, best, count))
    segments.sort(key=lambda s: float(s["score"]), reverse=True)
    return segments


def _finalize_segment(start_s: float, end_s: float, best_hit: Dict[str, Any], frame_count: int) -> Dict[str, Any]:
    if abs(end_s - start_s) < 0.5:
        label = format_time_mmss(start_s)
    else:
        label = f"{format_time_mmss(start_s)} – {format_time_mmss(end_s)}"
    return {
        "start_sec": round(start_s, 2),
        "end_sec": round(end_s, 2),
        "time_range": label,
        "best_timestamp_sec": round(float(best_hit["timestamp_sec"]), 2),
        "thumb_rel_path": best_hit.get("thumb_rel_path"),
        "score": round(float(best_hit.get("score", 0.0)), 4),
        "frame_count": frame_count,
    }


def _person_name_matches(name_words: Sequence[str], query_words: Sequence[str]) -> bool:
    """Jméno osoby odpovídá, pokud se všechna jeho slova objeví v dotazu, nebo dotaz
    (min. 3 znaky) tvoří začátek některého slova jména (např. „tom“ → „Tomáš“)."""
    if not name_words or not query_words:
        return False
    q_set = set(query_words)
    if all(w in q_set for w in name_words):
        return True
    q_joined = " ".join(query_words)
    return len(q_joined) >= 3 and any(w.startswith(q_joined) for w in name_words)


class SearchEngine:
    """Offline hybridní vyhledávač spojující SQLite FTS5, filtry a float16 vektorový index."""

    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        visual_store: VectorStore,
        mock_ai: bool = False,
    ) -> None:
        self.config = config
        self.db = db
        self.visual_store = visual_store
        self.mock_ai = mock_ai
        self._vision: Optional[VisionPipeline] = None
        self._vision_lock = threading.Lock()
        self._text_cache: Dict[str, np.ndarray] = {}
        # Seřazené výsledky posledních dotazů pro další stránky (nekonečné posouvání galerie, hromadný export):
        # bez ní se při každé stránce znovu počítal celý fulltext, AI popisy, přepisy i vektory všech snímků.
        # První stránka (offset 0) se počítá vždy znovu, takže nové hledání vidí vždy aktuální data.
        self._rank_cache: "OrderedDict[str, Tuple[float, Tuple[Any, ...]]]" = OrderedDict()
        self._rank_lock = threading.Lock()
        # Hledání podle zvuku (CLAP) — nastaví server, když je k dispozici analýza záběrů
        self.sound_search: Optional[Any] = None

    def _get_vision(self) -> VisionPipeline:
        if self._vision is None:
            with self._vision_lock:
                if self._vision is None:
                    use_mock = self.mock_ai or (self.visual_store.model_name == "mock-vision-64d")
                    self._vision = VisionPipeline(self.config, mock_ai=use_mock)
        return self._vision

    def release_vram(self) -> None:
        """Uvolní textový SigLIP 2 enkodér z VRAM (před indexací/AI popisy nebo při vypnutí serveru)."""
        with self._vision_lock:
            vis = self._vision
            self._vision = None
        if vis is not None:
            try:
                vis.release_vram()
            except Exception:
                pass

    def _encode_query_text(self, query: str) -> Optional[np.ndarray]:
        clean = (query or "").strip()
        if not clean or self.visual_store.count <= 0:
            return None
        cached = self._text_cache.get(clean.lower())
        if cached is not None:
            return cached
        try:
            vec = self._get_vision().encode_text(clean)
            if vec is not None:
                if len(self._text_cache) > 256:
                    self._text_cache.clear()
                self._text_cache[clean.lower()] = vec
            return vec
        except Exception as exc:
            logger.warning("Vizuální enkodér není dostupný pro dotaz '%s' (%s) — používám textové/objektové hledání.", clean, exc)
            return None

    def _build_filter_where(
        self, sq: SearchQuery
    ) -> Tuple[str, List[Any], List[str], List[int], List[int]]:
        """Sestaví SQL podmínku ``WHERE`` pro strukturované filtry postranního panelu."""
        clauses = ["m.status = 'ok'"]
        params: List[Any] = []

        if sq.media_type in ("photo", "video"):
            clauses.append("m.media_type = ?")
            params.append(sq.media_type)

        if sq.date_from:
            clauses.append("substr(m.taken_at, 1, 10) >= ?")
            params.append(sq.date_from.strip()[:10])

        if sq.date_to:
            clauses.append("substr(m.taken_at, 1, 10) <= ?")
            params.append(sq.date_to.strip()[:10])

        clean_months = sorted({int(m) for m in sq.months if 1 <= int(m) <= 12})
        if clean_months:
            clauses.append(f"CAST(substr(m.taken_at, 6, 2) AS INTEGER) IN ({','.join('?' for _ in clean_months)})")
            params.extend(clean_months)

        t_from = _normalize_hhmm(sq.time_from)
        t_to = _normalize_hhmm(sq.time_to)
        if t_from and t_to:
            if t_from <= t_to:
                clauses.append("length(COALESCE(m.taken_at, '')) >= 16 AND substr(m.taken_at, 12, 5) >= ? AND substr(m.taken_at, 12, 5) <= ?")
                params.extend([t_from, t_to])
            else:
                # Přes půlnoc (např. 22:00 – 04:59 pro noční fotky)
                clauses.append("length(COALESCE(m.taken_at, '')) >= 16 AND (substr(m.taken_at, 12, 5) >= ? OR substr(m.taken_at, 12, 5) <= ?)")
                params.extend([t_from, t_to])
        elif t_from:
            clauses.append("length(COALESCE(m.taken_at, '')) >= 16 AND substr(m.taken_at, 12, 5) >= ?")
            params.append(t_from)
        elif t_to:
            clauses.append("length(COALESCE(m.taken_at, '')) >= 16 AND substr(m.taken_at, 12, 5) <= ?")
            params.append(t_to)

        if sq.location:
            loc = sq.location.strip()
            if "," in loc:
                city_part, country_part = [p.strip() for p in loc.split(",", 1)]
                if city_part:
                    clauses.append("LOWER(COALESCE(m.city, '')) LIKE LOWER(?)")
                    params.append(f"%{city_part}%")
                if country_part:
                    clauses.append("LOWER(COALESCE(m.country, '')) LIKE LOWER(?)")
                    params.append(f"%{country_part}%")
            else:
                clauses.append("(LOWER(COALESCE(m.city, '')) LIKE LOWER(?) OR LOWER(COALESCE(m.country, '')) LIKE LOWER(?))")
                params.extend([f"%{loc}%", f"%{loc}%"])

        cam_list: List[str] = []
        if sq.camera and sq.camera.strip():
            cam_list.append(sq.camera.strip())
        for c in sq.cameras or []:
            c_clean = str(c).strip()
            if c_clean and c_clean not in cam_list:
                cam_list.append(c_clean)
        if cam_list:
            want_unknown = "__unknown__" in cam_list
            named = [c for c in cam_list if c != "__unknown__"]
            sub_clauses: List[str] = []
            if want_unknown:
                sub_clauses.append("COALESCE(m.camera_model, '') = ''")
            if named:
                ph = ",".join("?" for _ in named)
                sub_clauses.append(f"LOWER(COALESCE(m.camera_model, '')) IN ({ph})")
                params.extend([c.lower() for c in named])
            clauses.append(f"({' OR '.join(sub_clauses)})" if len(sub_clauses) > 1 else sub_clauses[0])

        # Délka / snímková frekvence se týkají jen videí
        if sq.min_duration is not None or sq.max_duration is not None or sq.min_fps:
            clauses.append("m.media_type = 'video'")
        if sq.min_duration is not None:
            clauses.append("COALESCE(m.duration_sec, 0) >= ?")
            params.append(float(sq.min_duration))
        if sq.max_duration is not None:
            clauses.append("COALESCE(m.duration_sec, 0) <= ?")
            params.append(float(sq.max_duration))
        if sq.min_fps:
            clauses.append("COALESCE(m.fps, 0) >= ?")
            params.append(float(sq.min_fps) - 0.5)  # 59.94 ≈ 60, 29.97 ≈ 30
        orient = (sq.orientation or "").strip().lower()
        if orient == "landscape":
            clauses.append("m.width > m.height * 1.05")
        elif orient == "portrait":
            clauses.append("m.height > m.width * 1.05")
        elif orient == "square":
            clauses.append("m.width > 0 AND ABS(m.width - m.height) <= m.width * 0.05")
        if sq.min_resolution:
            clauses.append("MAX(COALESCE(m.width, 0), COALESCE(m.height, 0)) >= ?")
            params.append(int(sq.min_resolution))

        clean_sids = sorted({int(x) for x in sq.source_ids})
        if clean_sids:
            clauses.append(f"m.source_id IN ({','.join('?' for _ in clean_sids)})")
            params.extend(clean_sids)

        if sq.bbox:
            south, west, north, east = (float(v) for v in sq.bbox)
            clauses.append("m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL AND m.gps_lat BETWEEN ? AND ?")
            params.extend([min(south, north), max(south, north)])
            if west <= east:
                clauses.append("m.gps_lon BETWEEN ? AND ?")
                params.extend([west, east])
            else:  # oblast přes 180. poledník
                clauses.append("(m.gps_lon >= ? OR m.gps_lon <= ?)")
                params.extend([west, east])

        if sq.folder:
            fld = sq.folder.strip().replace("\\", "/").strip("/")
            fld_like = fld.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(m.folder = ? OR m.folder LIKE ? ESCAPE '\\')")
            params.extend([fld, f"{fld_like}/%"])

        # Filtr podle jednoho či více detekovaných předmětů (AND kombinace) — nekorelovaný IN nad indexy
        clean_objects = [o.strip().lower() for o in sq.objects if o and o.strip()]
        for obj in clean_objects:
            clauses.append(
                """
                m.id IN (
                    SELECT d.media_id FROM detections d
                    WHERE d.label_en = ? COLLATE NOCASE
                      AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
                    UNION
                    SELECT d.media_id FROM detections d
                    WHERE d.label_cs = ? COLLATE NOCASE
                      AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
                )
                """
            )
            params.extend([obj, obj])

        # Filtr podle jedné či více osob (AND kombinace) — nekorelovaný IN přes pokrývající index (person_id, media_id)
        clean_pids = sorted({int(pid) for pid in sq.person_ids})
        for pid in clean_pids:
            clauses.append(
                "m.id IN (SELECT media_id FROM faces WHERE person_id = ?)"
            )
            params.append(pid)

        # Filtr podle vlastních (uživatelem naučených) předmětů — nekorelovaný IN
        clean_coids = sorted({int(c) for c in sq.custom_object_ids})
        for coid in clean_coids:
            clauses.append(
                f"""
                m.id IN (
                    SELECT cm.media_id FROM custom_object_matches cm
                    JOIN custom_objects o ON o.id = cm.object_id
                    WHERE cm.object_id = ? AND {ACTIVE_MATCH_SQL}
                )
                """
            )
            params.append(coid)

        if sq.best_of_series:
            clauses.append("m.id NOT IN (SELECT media_id FROM photo_series_items WHERE is_best = 0)")
        if sq.usable_only:
            clauses.append(f"NOT {UNUSABLE_SQL}")
        if sq.shot_type:
            clauses.append("m.id IN (SELECT media_id FROM media_analysis WHERE shot_type = ?)")
            params.append(sq.shot_type.strip())
        if sq.event_id:
            clauses.append("m.id IN (SELECT media_id FROM event_media WHERE event_id = ?)")
            params.append(int(sq.event_id))
        if sq.collection_id:
            clauses.append("m.id IN (SELECT media_id FROM collection_items WHERE collection_id = ?)")
            params.append(int(sq.collection_id))

        where_sql = " AND ".join(clauses)
        return where_sql, params, clean_objects, clean_pids, clean_coids

    def _collect_filter_video_hits(
        self,
        conn: Any,
        media_ids: Sequence[int],
        sq: SearchQuery,
        clean_objects: Sequence[str],
        clean_pids: Sequence[int],
        clean_coids: Sequence[int],
    ) -> Dict[int, List[Dict[str, Any]]]:
        """Posbírá časové výskyty ve videích jen pro předaná ``media_ids``."""
        filter_video_hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        if not media_ids:
            return filter_video_hits
        if sq.collection_id:
            allowed = set(media_ids)
            for cr in conn.execute(
                "SELECT media_id, in_sec, out_sec FROM collection_items WHERE collection_id = ? AND in_sec IS NOT NULL",
                (int(sq.collection_id),),
            ).fetchall():
                if int(cr["media_id"]) in allowed:
                    end = float(cr["out_sec"]) if cr["out_sec"] is not None else float(cr["in_sec"]) + 3.0
                    filter_video_hits[int(cr["media_id"])].extend(segment_hits_as_timestamps(
                        [{"start_sec": float(cr["in_sec"]) + SHOT_PAD_BEFORE,
                          "end_sec": max(float(cr["in_sec"]) + SHOT_PAD_BEFORE + 0.5, end - SHOT_PAD_AFTER + 1.0),
                          "score": 1.0}]))
        if clean_coids:
            for mid, hits in self._custom_object_video_hits(clean_coids, set(media_ids)).items():
                filter_video_hits[mid].extend(hits)
        if clean_objects or clean_pids:
            ph_p = ",".join("?" for _ in clean_pids) if clean_pids else ""
            ph_o = ",".join("?" for _ in clean_objects) if clean_objects else ""
            for i in range(0, len(media_ids), 500):
                chunk_m = media_ids[i : i + 500]
                ph_m = ",".join("?" for _ in chunk_m)
                if clean_pids:
                    f_rows = conn.execute(
                        f"""
                        SELECT f.media_id, f.timestamp_sec, vf.thumb_rel_path, MAX(f.det_score) AS sc
                        FROM faces f
                        LEFT JOIN video_frames vf ON vf.id = f.frame_id
                        WHERE f.media_id IN ({ph_m})
                          AND f.timestamp_sec IS NOT NULL
                          AND f.person_id IN ({ph_p})
                        GROUP BY f.media_id, f.timestamp_sec
                        """,
                        tuple(chunk_m) + tuple(clean_pids),
                    ).fetchall()
                    for fr in f_rows:
                        filter_video_hits[int(fr["media_id"])].append(
                            {
                                "timestamp_sec": float(fr["timestamp_sec"]),
                                "thumb_rel_path": fr["thumb_rel_path"],
                                "score": float(fr["sc"] or 0.8),
                            }
                        )
                if clean_objects:
                    d_rows = conn.execute(
                        f"""
                        SELECT d.media_id, d.timestamp_sec, vf.thumb_rel_path, MAX(d.confidence) AS sc
                        FROM detections d
                        LEFT JOIN video_frames vf ON vf.id = d.frame_id
                        WHERE d.media_id IN ({ph_m})
                          AND d.timestamp_sec IS NOT NULL
                          AND (d.label_en COLLATE NOCASE IN ({ph_o}) OR d.label_cs COLLATE NOCASE IN ({ph_o}))
                          AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
                        GROUP BY d.media_id, d.timestamp_sec
                        """,
                        tuple(chunk_m) + tuple(clean_objects) + tuple(clean_objects),
                    ).fetchall()
                    for dr in d_rows:
                        filter_video_hits[int(dr["media_id"])].append(
                            {
                                "timestamp_sec": float(dr["timestamp_sec"]),
                                "thumb_rel_path": dr["thumb_rel_path"],
                                "score": float(dr["sc"] or 0.7),
                            }
                        )
        return filter_video_hits

    def _filter_candidate_media_ids(
        self, sq: SearchQuery, collect_video_hits: bool = True
    ) -> Tuple[List[int], Dict[int, List[Dict[str, Any]]]]:
        """
        Aplikuje všechny strukturované filtry postranního panelu a vrátí:
        - seznam povolených ``media_id``
        - u videí filtrovaných podle osoby/předmětu rovnou odpovídající časové výskyty pro seskupení!
        """
        conn = self.db._get_conn()
        where_sql, params, clean_objects, clean_pids, clean_coids = self._build_filter_where(sq)
        rows = conn.execute(
            f"SELECT m.id FROM media_files m WHERE {where_sql}", tuple(params)
        ).fetchall()
        media_ids = [int(r["id"]) for r in rows]
        if not collect_video_hits or not media_ids:
            return media_ids, defaultdict(list)
        filter_video_hits = self._collect_filter_video_hits(
            conn, media_ids, sq, clean_objects, clean_pids, clean_coids
        )
        return media_ids, filter_video_hits

    @staticmethod
    def _embedding_map(conn: Any, candidate_ids: Sequence[int]) -> Dict[int, Tuple[int, Optional[float], Optional[str]]]:
        """embedding_idx -> (media_id, čas snímku videa nebo None, náhled) pro povolená média."""
        emb_map: Dict[int, Tuple[int, Optional[float], Optional[str]]] = {}
        ids = list(candidate_ids)
        for i in range(0, len(ids), 900):
            sub = ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for pr in conn.execute(
                f"SELECT id, embedding_idx, thumb_rel_path FROM media_files WHERE id IN ({ph}) AND embedding_idx IS NOT NULL",
                tuple(sub),
            ).fetchall():
                emb_map[int(pr["embedding_idx"])] = (int(pr["id"]), None, pr["thumb_rel_path"])
            for vr in conn.execute(
                f"SELECT media_id, timestamp_sec, embedding_idx, thumb_rel_path FROM video_frames WHERE media_id IN ({ph}) AND embedding_idx IS NOT NULL",
                tuple(sub),
            ).fetchall():
                emb_map[int(vr["embedding_idx"])] = (int(vr["media_id"]), float(vr["timestamp_sec"]), vr["thumb_rel_path"])
        return emb_map

    def _custom_object_video_hits(self, object_ids: Sequence[int], allowed: set) -> Dict[int, List[Dict[str, Any]]]:
        conn = self.db._get_conn()
        out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        if not object_ids:
            return out
        ph = ",".join("?" for _ in object_ids)
        for r in conn.execute(
            f"""
            SELECT cm.media_id, cm.timestamp_sec, cm.end_timestamp_sec, cm.score, vf.thumb_rel_path
            FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            LEFT JOIN video_frames vf ON vf.id = cm.frame_id
            WHERE cm.object_id IN ({ph}) AND cm.timestamp_sec IS NOT NULL AND {ACTIVE_MATCH_SQL}
            """,
            tuple(object_ids),
        ).fetchall():
            mid = int(r["media_id"])
            if mid not in allowed:
                continue
            start = float(r["timestamp_sec"])
            end = float(r["end_timestamp_sec"] if r["end_timestamp_sec"] is not None else start)
            # Shoda platí pro celou scénu — rozepsat po sekundách, aby šla správně seskupit
            t = start
            while t <= end + 1e-6:
                out[mid].append({"timestamp_sec": round(t, 3), "thumb_rel_path": r["thumb_rel_path"], "score": 0.92})
                t += 1.0
        return out

    def matching_custom_objects(self, query_text: str) -> List[int]:
        """ID vlastních předmětů, jejichž název odpovídá dotazu (celá slova, bez diakritiky)."""
        q_words = strip_diacritics(query_text).split()
        if not q_words:
            return []
        rows = self.db._get_conn().execute("SELECT id, name FROM custom_objects").fetchall()
        return [
            int(r["id"])
            for r in rows
            if _person_name_matches(strip_diacritics(str(r["name"])).split(), q_words)
        ]

    @staticmethod
    def _is_unfiltered_map_query(sq: SearchQuery) -> bool:
        return not (
            (sq.q or "").strip()
            or (sq.media_type and sq.media_type != "all")
            or sq.date_from
            or sq.date_to
            or sq.time_from
            or sq.time_to
            or sq.location
            or sq.camera
            or sq.cameras
            or sq.objects
            or sq.person_ids
            or sq.custom_object_ids
            or sq.source_ids
            or sq.folder
            or sq.bbox
            or sq.min_duration is not None
            or sq.max_duration is not None
            or sq.orientation
            or sq.min_resolution is not None
            or sq.min_fps is not None
            or sq.usable_only
            or (sq.sound or "").strip()
            or sq.shot_type
            or sq.event_id is not None
            or sq.collection_id is not None
            or sq.months
            or sq.best_of_series
        )

    def map_points(self, sq: SearchQuery, max_points: int = 100000) -> Dict[str, Any]:
        """Fotky a videa s GPS pro mapu — se stejnými filtry jako galerie (rychlá přímá cesta bez filtrů)."""
        conn = self.db._get_conn()
        points: List[List[Any]] = []
        total_gps = 0
        approx = 0

        if self._is_unfiltered_map_query(sq):
            # Rychlá cesta: 1 indexovaný SQL dotaz místo načítání všech ID a 30+ dotazů IN (...)
            total_all = int(conn.execute("SELECT COUNT(*) FROM media_files WHERE status = 'ok'").fetchone()[0])
            cur = conn.execute(
                """
                SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m
                FROM media_files
                WHERE status = 'ok' AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL
                  AND NOT (gps_lat = 0 AND gps_lon = 0)
                ORDER BY taken_at DESC
                """
            )
            for r in cur:
                total_gps += 1
                est = r["gps_source"] in ("nearby", "area", "track")
                if est:
                    approx += 1
                if len(points) < max_points:
                    points.append(
                        [int(r["id"]), round(float(r["gps_lat"]), 6), round(float(r["gps_lon"]), 6),
                         "v" if r["media_type"] == "video" else "p", (r["taken_at"] or "")[:10], r["thumb_rel_path"],
                         int(r["gps_accuracy_m"] or 1) if est else 0]
                    )
            return {
                "points": points,
                "total": total_gps,
                "without_gps": max(0, total_all - total_gps),
                "approx": approx,
                "fields": ["id", "lat", "lon", "type", "date", "thumb", "approx_m"],
            }

        if (sq.q or "").strip():
            big = SearchQuery(**{**sq.__dict__, "limit": 5000, "offset": 0, "sort": "relevance"})
            ids = [int(it["id"]) for it in self.search(big)["items"]]
        else:
            ids, _ = self._filter_candidate_media_ids(sq, collect_video_hits=False)
        for i in range(0, len(ids), 900):
            chunk = ids[i : i + 900]
            ph = ",".join("?" for _ in chunk)
            for r in conn.execute(
                f"""
                SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m
                FROM media_files WHERE id IN ({ph}) AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL
                  AND NOT (gps_lat = 0 AND gps_lon = 0)
                """,
                chunk,
            ):
                total_gps += 1
                # Odvozená poloha (podle času / trasy / oblasti) → přesnost v metrech, jinak 0
                est = r["gps_source"] in ("nearby", "area", "track")
                if est:
                    approx += 1
                if len(points) < max_points:
                    points.append(
                        [int(r["id"]), round(float(r["gps_lat"]), 6), round(float(r["gps_lon"]), 6),
                         "v" if r["media_type"] == "video" else "p", (r["taken_at"] or "")[:10], r["thumb_rel_path"],
                         int(r["gps_accuracy_m"] or 1) if est else 0]
                    )
        points.sort(key=lambda p: p[4] or "", reverse=True)
        return {"points": points, "total": total_gps, "without_gps": max(0, len(ids) - total_gps),
                "approx": approx, "fields": ["id", "lat", "lon", "type", "date", "thumb", "approx_m"]}

    def _path_boost(
        self,
        conn: Any,
        query_text: str,
        cand_set: set,
        scores: Dict[int, float],
        match_reasons: Dict[int, set],
    ) -> None:
        """
        Názvy složek často říkají přesně to, co hledáte. Všechna slova dotazu v cestě → silná shoda;
        část slov v cestě (zbytek najde AI v obraze) → bonus k vizuálnímu skóre.
        """
        tokens = [t for t in re.findall(r"\w+", query_text or "", flags=re.UNICODE) if t.strip("_")][:8]
        if not tokens:
            return
        hits_per_mid: Dict[int, int] = defaultdict(int)
        for tok in tokens:
            fq = build_safe_fts_query(tok, columns=["path_words"])
            if not fq:
                continue
            try:
                rows = conn.execute("SELECT media_id FROM media_fts WHERE media_fts MATCH ? LIMIT 20000", (fq,)).fetchall()
            except Exception as exc:
                logger.debug("FTS path (%s)", exc)
                continue
            for r in rows:
                mid = int(r["media_id"])
                if mid in cand_set:
                    hits_per_mid[mid] += 1
        n = len(tokens)
        for mid, k in hits_per_mid.items():
            frac = k / n
            if frac >= 1.0:
                scores[mid] = max(scores.get(mid, 0.0), 0.9)
                match_reasons[mid].add("Složka")
            elif mid in scores and frac >= 0.34:
                # Např. „zážeh kouř“: „zážeh“ je ve složce, kouř najde AI v obraze
                scores[mid] = min(1.0, scores[mid] + 0.12 * frac)
                match_reasons[mid].add("Složka")

    def _ai_text_hits(
        self,
        conn: Any,
        query_text: str,
        cand_set: set,
        scores: Dict[int, float],
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
    ) -> None:
        """Shody v AI popisu (důvod „AI popis“) a v čase videa: popis scény / mluvené slovo."""
        tokens = [t for t in _fold(query_text).split() if len(t) >= 2]
        if not tokens:
            return
        try:
            fts_q = build_safe_fts_query(query_text, columns=["ai_text"])
            if fts_q:
                for fr in conn.execute("SELECT media_id FROM media_fts WHERE media_fts MATCH ? LIMIT 2000", (fts_q,)):
                    mid = int(fr["media_id"])
                    if mid in cand_set:
                        match_reasons[mid].add("AI popis")
        except Exception as exc:
            logger.debug("FTS ai_text (%s)", exc)

        if getattr(self.db, "segment_fts", False):
            self._segment_hits(conn, query_text, cand_set, scores, match_reasons, video_hits)
            return

        def hit(text: str) -> bool:
            f = _fold(text)
            return all(t in f for t in tokens)

        try:
            rows = conn.execute(
                """
                SELECT fc.media_id, fc.timestamp_sec, fc.caption, vf.thumb_rel_path
                FROM frame_captions fc LEFT JOIN video_frames vf ON vf.id = fc.frame_id
                """
            ).fetchall()
            for r in rows:
                mid = int(r["media_id"])
                if mid in cand_set and hit(r["caption"] or ""):
                    scores[mid] = max(scores.get(mid, 0.0), 0.8)
                    match_reasons[mid].add("AI popis")
                    video_hits[mid].append(
                        {"timestamp_sec": float(r["timestamp_sec"]), "thumb_rel_path": r["thumb_rel_path"], "score": 0.8}
                    )
            rows = conn.execute(
                "SELECT media_id, transcript_json FROM media_ai_text WHERE transcript IS NOT NULL AND transcript != ''"
            ).fetchall()
            for r in rows:
                mid = int(r["media_id"])
                if mid not in cand_set:
                    continue
                try:
                    segs = json.loads(r["transcript_json"] or "[]")
                except Exception:
                    continue
                for sg in segs:
                    if hit(str(sg.get("text") or "")):
                        scores[mid] = max(scores.get(mid, 0.0), 0.86)
                        match_reasons[mid].add("Řeč ve videu")
                        video_hits[mid].append(
                            {"timestamp_sec": float(sg.get("start") or 0.0), "thumb_rel_path": None, "score": 0.86}
                        )
        except Exception as exc:
            logger.debug("AI text hits (%s)", exc)

    def _segment_hits(
        self,
        conn: Any,
        query_text: str,
        cand_set: set,
        scores: Dict[int, float],
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
    ) -> None:
        """Popisy scén a věty řeči přes FTS5 (``segment_fts``) — s časem ve videu, bez procházení všech přepisů."""
        fts_q = build_safe_fts_query(query_text, columns=["text"])
        if not fts_q:
            return
        try:
            rows = conn.execute(
                """
                SELECT s.rowid AS rid, s.media_id, s.kind, s.start_sec, bm25(segment_fts) AS rank_val
                FROM segment_fts s
                WHERE segment_fts MATCH ?
                ORDER BY rank_val
                LIMIT 50000
                """,
                (fts_q,),
            ).fetchall()
        except Exception as exc:  # noqa: BLE001
            logger.debug("FTS úseků (%s)", exc)
            return
        frame_ids = [int(r["rid"]) for r in rows if r["kind"] == "c" and int(r["media_id"]) in cand_set]
        thumbs: Dict[int, Optional[str]] = {}
        for i in range(0, len(frame_ids), 900):
            sub = frame_ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for fr in conn.execute(f"SELECT id, thumb_rel_path FROM video_frames WHERE id IN ({ph})", tuple(sub)):
                thumbs[int(fr["id"])] = fr["thumb_rel_path"]
        for r in rows:
            mid = int(r["media_id"])
            if mid not in cand_set:
                continue
            bm = abs(float(r["rank_val"] or 0.0))
            bonus = 0.04 / (1.0 + bm * 0.25)  # lepší shoda (víc slov, vzácná slova) o kousek výš
            if r["kind"] == "c":
                sc = 0.8 + bonus
                reason = "AI popis"
                thumb = thumbs.get(int(r["rid"]))
            else:
                sc = 0.86 + bonus
                reason = "Řeč ve videu"
                thumb = None
            scores[mid] = max(scores.get(mid, 0.0), sc)
            match_reasons[mid].add(reason)
            video_hits[mid].append({"timestamp_sec": float(r["start_sec"] or 0.0), "thumb_rel_path": thumb, "score": sc})

    def search(self, sq: SearchQuery) -> Dict[str, Any]:
        """Provede hybridní, vizuální nebo OCR vyhledávání a vrátí stránkované výsledky pro UI/CLI."""
        conn = self.db._get_conn()
        query_text = (sq.q or "").strip()
        sound_text = (sq.sound or "").strip()
        mode = (sq.mode or "all").lower().strip()
        if mode not in ("all", "visual", "ocr"):
            mode = "all"
        view = "shots" if (sq.view or "").lower() == "shots" else "files"

        # Rychlá cesta pro čisté filtry (osoba, předmět, místo, datum, zařízení… bez textového dotazu):
        # řazení i LIMIT/OFFSET běží přímo v SQLite, z DB se načítá jen aktuální stránka (např. 60 řádků)
        # místo stahování a třídění desítek tisíc řádků v Pythonu!
        if not query_text and not sound_text and view == "files":
            return self._fast_filtered_search(conn, sq, mode)

        rank_key = self._rank_key(sq)
        if sq.offset > 0:
            cached = self._rank_cache_get(rank_key)
            if cached is not None:
                scores_c, reasons_c, hits_c, mode_c, query_c, visual_c = cached
                return self._build_results(sq, conn, scores_c, reasons_c, hits_c, mode_c, query_c, visual_c)

        candidate_ids, filter_video_hits = self._filter_candidate_media_ids(sq)
        if not candidate_ids:
            return {
                "total": 0,
                "limit": sq.limit,
                "offset": sq.offset,
                "mode": mode,
                "query": sq.q,
                "visual_active": False,
                "view": view,
                "items": [],
            }

        cand_set = set(candidate_ids)

        scores: Dict[int, float] = {}
        match_reasons: Dict[int, set[str]] = defaultdict(set)
        video_hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        visual_active = False

        # --- Zvuk jako filtr („jen videa, kde je slyšet potlesk / motor“) ---
        sound_text = (sq.sound or "").strip()
        sound_filter: Optional[Dict[int, List[Dict[str, Any]]]] = None
        if sound_text:
            sound_filter, why = self._sound_hits(sound_text, cand_set)
            if not sound_filter:
                return {"total": 0, "limit": sq.limit, "offset": sq.offset, "mode": mode, "query": query_text,
                        "visual_active": False, "view": sq.view, "items": []}
            candidate_ids = [m for m in candidate_ids if m in sound_filter]
            cand_set = set(candidate_ids)
            for mid, segs in sound_filter.items():
                filter_video_hits[mid] = segment_hits_as_timestamps(segs) + [
                    h for h in filter_video_hits.get(mid, [])]
                match_reasons[mid].add(f"Zvuk: {why}")

        if not query_text:
            # Procházení bez textového dotazu (čisté filtry + třídění)
            for mid in candidate_ids:
                scores[mid] = 1.0
            for mid, hits in filter_video_hits.items():
                video_hits[mid].extend(hits)
        else:
            # --- 1. SQLite FTS5 (OCR nebo hybridní text + lokace + objekty + osoby) ---
            if mode in ("all", "ocr"):
                fts_cols = ["ocr_text"] if mode == "ocr" else None
                fts_q = build_safe_fts_query(query_text, columns=fts_cols)
                if fts_q:
                    try:
                        fts_rows = conn.execute(
                            """
                            SELECT media_id, bm25(media_fts) AS rank_val
                            FROM media_fts
                            WHERE media_fts MATCH ?
                            ORDER BY rank_val ASC
                            LIMIT 2000
                            """,
                            (fts_q,),
                        ).fetchall()
                        for fr in fts_rows:
                            mid = int(fr["media_id"])
                            if mid not in cand_set:
                                continue
                            # bm25 je záporné číslo (čím menší, tím lepší) -> přemapovat na ~0.55..1.0
                            bm = abs(float(fr["rank_val"] or 0.0))
                            norm_sc = 0.60 + 0.40 * (1.0 / (1.0 + bm * 0.25))
                            scores[mid] = max(scores.get(mid, 0.0), norm_sc)
                            match_reasons[mid].add("OCR" if mode == "ocr" else "Text / Metadata")
                    except Exception as exc:
                        logger.debug("FTS5 fallback (%s)", exc)

                # V režimu OCR také prohledat video_frames.ocr_text pro časové úseky videa
                if mode == "ocr":
                    like_pat = f"%{query_text}%"
                    vf_rows = conn.execute(
                        """
                        SELECT media_id, timestamp_sec, thumb_rel_path
                        FROM video_frames
                        WHERE ocr_text LIKE ?
                        """,
                        (like_pat,),
                    ).fetchall()
                    for vfr in vf_rows:
                        mid = int(vfr["media_id"])
                        if mid in cand_set:
                            scores[mid] = max(scores.get(mid, 0.0), 0.85)
                            match_reasons[mid].add("OCR ve videu")
                            video_hits[mid].append(
                                {
                                    "timestamp_sec": float(vfr["timestamp_sec"]),
                                    "thumb_rel_path": vfr["thumb_rel_path"],
                                    "score": 0.85,
                                }
                            )

            # --- 1b. AI popisy, popisy scén a přepis řeči (s časy ve videu) ---
            if mode == "all":
                self._ai_text_hits(conn, query_text, cand_set, scores, match_reasons, video_hits)

            # --- 2. Přesná shoda na COCO objekty (CZ/EN) a jména osob v režimu `all` ---
            if mode == "all":
                matched_coco = match_query_to_coco_labels(query_text)
                if matched_coco:
                    ph_o = ",".join("?" for _ in matched_coco)
                    det_rows = conn.execute(
                        f"""
                        SELECT d.media_id, d.timestamp_sec, vf.thumb_rel_path, MAX(d.confidence) AS conf
                        FROM detections d
                        LEFT JOIN video_frames vf ON vf.id = d.frame_id
                        WHERE d.label_en IN ({ph_o})
                          AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
                        GROUP BY d.media_id, d.timestamp_sec
                        """,
                        tuple(matched_coco),
                    ).fetchall()
                    for dr in det_rows:
                        mid = int(dr["media_id"])
                        if mid not in cand_set:
                            continue
                        boost = 0.72 + 0.25 * float(dr["conf"] or 0.5)
                        scores[mid] = max(scores.get(mid, 0.0), boost)
                        match_reasons[mid].add("Předmět")
                        if dr["timestamp_sec"] is not None:
                            video_hits[mid].append(
                                {
                                    "timestamp_sec": float(dr["timestamp_sec"]),
                                    "thumb_rel_path": dr["thumb_rel_path"],
                                    "score": boost,
                                }
                            )

                # Vlastní předměty podle názvu („raketa“, „trisense“)
                co_ids = self.matching_custom_objects(query_text)
                if co_ids:
                    ph_c = ",".join("?" for _ in co_ids)
                    for cr in conn.execute(
                        f"""
                        SELECT DISTINCT cm.media_id FROM custom_object_matches cm
                        JOIN custom_objects o ON o.id = cm.object_id
                        WHERE cm.object_id IN ({ph_c}) AND {ACTIVE_MATCH_SQL}
                        """,
                        tuple(co_ids),
                    ).fetchall():
                        mid = int(cr["media_id"])
                        if mid in cand_set:
                            scores[mid] = max(scores.get(mid, 0.0), 0.93)
                            match_reasons[mid].add("Můj předmět")
                    for mid, hits in self._custom_object_video_hits(co_ids, cand_set).items():
                        video_hits[mid].extend(hits)

                # Shoda na jméno osoby (diakriticky tolerantní)
                # Jen pojmenované osoby a shoda po celých slovech (dotaz „a“ nebo „osoba“
                # nesmí trefit každé jméno / každý nepojmenovaný shluk „Osoba #N“).
                q_words = strip_diacritics(query_text).split()
                p_rows = conn.execute(
                    "SELECT id, name FROM persons WHERE is_hidden = 0 AND is_named = 1"
                ).fetchall()
                matched_pids = [
                    int(pr["id"])
                    for pr in p_rows
                    if _person_name_matches(strip_diacritics(str(pr["name"])).split(), q_words)
                ]
                if matched_pids:
                    ph_p = ",".join("?" for _ in matched_pids)
                    f_rows = conn.execute(
                        f"""
                        SELECT f.media_id, f.timestamp_sec, vf.thumb_rel_path, MAX(f.det_score) AS sc
                        FROM faces f
                        LEFT JOIN video_frames vf ON vf.id = f.frame_id
                        WHERE f.person_id IN ({ph_p})
                        GROUP BY f.media_id, f.timestamp_sec
                        """,
                        tuple(matched_pids),
                    ).fetchall()
                    for fr in f_rows:
                        mid = int(fr["media_id"])
                        if mid not in cand_set:
                            continue
                        boost = 0.88
                        scores[mid] = max(scores.get(mid, 0.0), boost)
                        match_reasons[mid].add("Osoba")
                        if fr["timestamp_sec"] is not None:
                            video_hits[mid].append(
                                {
                                    "timestamp_sec": float(fr["timestamp_sec"]),
                                    "thumb_rel_path": fr["thumb_rel_path"],
                                    "score": boost,
                                }
                            )

            # --- 3. Vizuální AI vyhledávání (SigLIP 2 nad fotkami i 1FPS snímky videí) ---
            if mode in ("all", "visual"):
                q_vec = self._encode_query_text(query_text)
                if q_vec is not None:
                    visual_active = True
                    # Mapování embedding_idx -> (media_id, timestamp_sec, thumb_rel_path)
                    # pro všechny povolené kandidáty (fotky i 1FPS video snímky)
                    emb_map = self._embedding_map(conn, candidate_ids)

                    if emb_map:
                        allowed_idx = np.fromiter(emb_map.keys(), dtype=np.int64)
                        min_sim = 0.04 if self.visual_store.model_name != "mock-vision-64d" else 0.10
                        hit_indices, hit_scores = self.visual_store.search(
                            q_vec,
                            allowed_indices=allowed_idx,
                            top_k=min(3000, len(emb_map)),
                            min_score=min_sim,
                        )
                        if hit_scores.size > 0:
                            # Relativní normalizace skóre pro čisté slučování s FTS5
                            max_s = float(hit_scores[0])
                            # Nejlepší vizuální skóre na médium — video s mnoha 1FPS snímky
                            # se nesmí „nasčítat“ až na 1.0 a přebít všechny fotky.
                            best_vis: Dict[int, float] = {}
                            for e_idx, raw_s in zip(hit_indices.tolist(), hit_scores.tolist()):
                                info = emb_map.get(int(e_idx))
                                if not info:
                                    continue
                                mid, ts, thumb = info
                                # SigLIP 2 kosinové podobnosti text<->image jsou typicky 0.05..0.30
                                # Zobrazujeme jak surové skóre, tak kombinované hybridní pořadí
                                norm_vis = float(raw_s) / max(0.20, max_s) if mode == "all" else float(raw_s)
                                vis_score = min(0.95, norm_vis * 0.85) if mode == "all" else float(raw_s)
                                best_vis[mid] = max(best_vis.get(mid, 0.0), vis_score)
                                if ts is not None:
                                    video_hits[mid].append(
                                        {
                                            "timestamp_sec": ts,
                                            "thumb_rel_path": thumb,
                                            "score": float(raw_s),
                                        }
                                    )
                            for mid, vis_score in best_vis.items():
                                if mid in scores and mode == "all":
                                    scores[mid] = min(1.0, scores[mid] + vis_score * 0.35)
                                else:
                                    scores[mid] = max(scores.get(mid, 0.0), vis_score)
                                match_reasons[mid].add("Vizuální AI")

            # --- 4. Cesta k souboru („rakety/daidalos/motor/zážeh 1“) ---
            if mode == "all":
                self._path_boost(conn, query_text, cand_set, scores, match_reasons)

            # --- 5. Rozpoznané zvuky („potlesk“, „smích“, „motor“) ---
            if mode == "all":
                labels = sound_labels_in(query_text)
                if labels:
                    for mid, segs in sound_hits_by_label(conn, labels, cand_set).items():
                        scores[mid] = max(scores.get(mid, 0.0), 0.75)
                        match_reasons[mid].add("Zvuk: " + ", ".join(sorted({s["label"] for s in segs})))
                        video_hits[mid].extend(segment_hits_as_timestamps(segs))

            if sound_filter is not None:
                # dotaz + zvuk: jen videa, kde je zvuk slyšet; časy zvuku mají přednost
                scores = {m: v for m, v in scores.items() if m in sound_filter}
                for mid in scores:
                    video_hits[mid] = list(filter_video_hits.get(mid) or video_hits.get(mid) or [])

            # Přidat i filtrační video hity, pokud video už bylo nalezeno dotazem
            for mid, hits in filter_video_hits.items():
                if mid in scores and not video_hits.get(mid):
                    video_hits[mid].extend(hits)

        if not scores:
            return {
                "total": 0,
                "limit": sq.limit,
                "offset": sq.offset,
                "mode": mode,
                "query": query_text,
                "visual_active": visual_active,
                "view": sq.view,
                "items": [],
            }
        self._rank_cache_put(rank_key, (scores, match_reasons, video_hits, mode, query_text, visual_active))
        return self._build_results(sq, conn, scores, match_reasons, video_hits, mode, query_text, visual_active)

    RANK_CACHE_TTL_SEC = 180.0
    RANK_CACHE_MAX = 8

    def _rank_key(self, sq: SearchQuery) -> str:
        # Stránka (limit/offset) do klíče nepatří; počet vektorů ano — po indexaci se počítá znovu
        return repr((replace(sq, limit=0, offset=0), self.visual_store.count))

    def _rank_cache_get(self, key: str) -> Optional[Tuple[Any, ...]]:
        with self._rank_lock:
            hit = self._rank_cache.get(key)
            if hit is None:
                return None
            if time.monotonic() - hit[0] > self.RANK_CACHE_TTL_SEC:
                self._rank_cache.pop(key, None)
                return None
            self._rank_cache.move_to_end(key)
            return hit[1]

    def _rank_cache_put(self, key: str, value: Tuple[Any, ...]) -> None:
        with self._rank_lock:
            self._rank_cache[key] = (time.monotonic(), value)
            self._rank_cache.move_to_end(key)
            while len(self._rank_cache) > self.RANK_CACHE_MAX:
                self._rank_cache.popitem(last=False)

    def clear_rank_cache(self) -> None:
        with self._rank_lock:
            self._rank_cache.clear()

    @staticmethod
    def _nearest_thumb(conn: Any, media_id: int, t: float) -> Optional[str]:
        row = conn.execute(
            "SELECT thumb_rel_path FROM video_frames WHERE media_id = ? AND thumb_rel_path IS NOT NULL "
            "ORDER BY ABS(timestamp_sec - ?) LIMIT 1",
            (int(media_id), float(t)),
        ).fetchone()
        return row["thumb_rel_path"] if row else None

    def _sound_hits(self, text: str, cand_set: set) -> Tuple[Dict[int, List[Dict[str, Any]]], str]:
        if self.sound_search is not None:
            try:
                return self.sound_search(text, cand_set)
            except Exception:
                logger.debug("Hledání zvuku selhalo", exc_info=True)
        labels = sound_labels_in(text)
        return sound_hits_by_label(self.db._get_conn(), labels, cand_set), ", ".join(labels) or text

    # --- Sestavení výsledků (soubory nebo jednotlivé záběry) ---

    def _video_segments(self, raw_hits: List[Dict[str, Any]], semantic: bool) -> List[Dict[str, Any]]:
        if semantic and len(raw_hits) > 1:
            top_s = max(float(h["score"]) for h in raw_hits)
            cut = top_s * 0.78
            raw_hits = [h for h in raw_hits if float(h["score"]) >= cut]
        return group_video_timestamps(raw_hits, max_gap_sec=2.0)

    def _build_results(
        self,
        sq: SearchQuery,
        conn: Any,
        scores: Dict[int, float],
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
        mode: str,
        query_text: str,
        visual_active: bool,
        semantic: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if semantic is None:
            semantic = bool(query_text) and mode in ("all", "visual")
        view = "shots" if (sq.view or "").lower() == "shots" else "files"

        matched_ids = list(scores.keys())
        meta_rows: Dict[int, Any] = {}
        for i in range(0, len(matched_ids), 900):
            sub = matched_ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for r in conn.execute(
                f"""
                SELECT
                    id, source_id, rel_path, folder, filename, media_type, file_size,
                    width, height, duration_sec, fps, taken_at, camera_model,
                    city, country, ocr_text, thumb_rel_path
                FROM media_files
                WHERE id IN ({ph})
                """,
                tuple(sub),
            ).fetchall():
                meta_rows[int(r["id"])] = r

        sort_mode = (sq.sort or "relevance").lower().strip()
        if not query_text and sort_mode == "relevance":
            sort_mode = "newest"

        def _sort_key(mid: int) -> Any:
            r = meta_rows[mid]
            taken = str(r["taken_at"] or "")
            if sort_mode == "newest":
                return (taken, mid)
            if sort_mode == "oldest":
                return (taken or "9999-99-99", mid)
            if sort_mode == "largest":
                return (int(r["file_size"]), taken)
            return (round(scores.get(mid, 0.0), 5), taken)

        reverse = sort_mode != "oldest"
        ordered_ids = sorted(meta_rows.keys(), key=_sort_key, reverse=reverse)

        # Stránka položek: (media_id, záběr nebo None)
        entries: List[Tuple[int, Optional[Dict[str, Any]], float]] = []
        segments_by_mid: Dict[int, List[Dict[str, Any]]] = {}
        quality = media_quality_map(conn, matched_ids) if view == "shots" else {}
        if view == "shots":
            for mid in ordered_ids:
                r = meta_rows[mid]
                if r["media_type"] != "video":
                    continue
                segs = self._video_segments(video_hits[mid], semantic) if video_hits.get(mid) else []
                hl = (quality.get(mid) or {}).get("highlights") or []
                if not segs and hl:
                    # Video odpovídá jako celek — nabídnout jeho nejlepší momenty (analýza záběrů)
                    for h in hl[:3]:
                        segs.append({
                            "start_sec": float(h["in_sec"]) + SHOT_PAD_BEFORE,
                            "end_sec": max(float(h["in_sec"]) + SHOT_PAD_BEFORE, float(h["out_sec"]) - SHOT_PAD_AFTER),
                            "time_range": f"{format_time_mmss(h['in_sec'])} – {format_time_mmss(h['out_sec'])}",
                            "best_timestamp_sec": (float(h["in_sec"]) + float(h["out_sec"])) / 2,
                            "thumb_rel_path": None, "score": float(h.get("score") or 0.5), "frame_count": 0,
                            "highlight": h.get("reason") or "nejlepší moment",
                        })
                if not segs:
                    # Video odpovídá jako celek (cesta, popis, filtr) — nabídnout ho celé
                    dur = float(r["duration_sec"] or 0.0)
                    segs = [{
                        "start_sec": 0.0, "end_sec": max(0.0, dur - SHOT_PAD_AFTER), "time_range": format_time_mmss(0) + (f" – {format_time_mmss(dur)}" if dur else ""),
                        "best_timestamp_sec": 0.0, "thumb_rel_path": r["thumb_rel_path"], "score": 0.0, "frame_count": 0, "whole": True,
                    }]
                top = max(float(sg["score"]) for sg in segs) or 1.0
                base = scores.get(mid, 0.0)
                for sg in segs[:SHOTS_PER_VIDEO]:
                    rel = float(sg["score"]) / top if top > 0 else 0.0
                    sc = base * (0.7 + 0.3 * rel) if not sg.get("whole") else base * 0.65
                    entries.append((mid, make_shot(sg, r["duration_sec"]), sc))
            if sq.usable_only and entries:
                # Záběr po záběru: vyhodit úseky, které jsou rozmazané / roztřesené (i když zbytek videa je OK)
                secs = seconds_map(conn, sorted({e[0] for e in entries}))
                kept = []
                for mid, shot, sc in entries:
                    rq = range_summary(secs.get(mid) or [], shot["in_sec"], shot["out_sec"]) if secs.get(mid) else None
                    if rq is not None and not rq["usable"]:
                        continue
                    kept.append((mid, shot, sc))
                entries = kept
            if sort_mode == "relevance":
                entries.sort(key=lambda e: e[2], reverse=True)
            # Při řazení podle data zůstává pořadí videí a v rámci videa podle času
            elif sort_mode in ("newest", "oldest", "largest"):
                order = {mid: i for i, mid in enumerate(ordered_ids)}
                entries.sort(key=lambda e: (order[e[0]], e[1]["in_sec"]))
        else:
            for mid in ordered_ids:
                entries.append((mid, None, scores.get(mid, 0.0)))

        total_count = len(entries)
        page = entries[sq.offset : sq.offset + sq.limit]
        return self._hydrate_page_items(
            sq=sq,
            conn=conn,
            view=view,
            mode=mode,
            query_text=query_text,
            visual_active=visual_active,
            semantic=semantic,
            total_count=total_count,
            page=page,
            meta_rows=meta_rows,
            match_reasons=match_reasons,
            video_hits=video_hits,
            segments_by_mid=segments_by_mid,
            quality=quality,
        )

    def _fast_filtered_search(self, conn: Any, sq: SearchQuery, mode: str) -> Dict[str, Any]:
        """Přímý SQL dotaz s COUNT(*) + ORDER BY + LIMIT/OFFSET pro čisté filtry (osoby, předměty, místo, čas…)."""
        where_sql, params, clean_objects, clean_pids, clean_coids = self._build_filter_where(sq)
        total_count = int(
            conn.execute(f"SELECT COUNT(*) FROM media_files m WHERE {where_sql}", tuple(params)).fetchone()[0]
        )
        if total_count == 0:
            return {
                "total": 0,
                "limit": sq.limit,
                "offset": sq.offset,
                "mode": mode,
                "query": "",
                "visual_active": False,
                "view": "files",
                "items": [],
            }

        sort_mode = (sq.sort or "relevance").lower().strip()
        if sort_mode == "oldest":
            order_sql = "CASE WHEN m.taken_at IS NULL OR m.taken_at = '' THEN '9999-99-99' ELSE m.taken_at END ASC, m.id ASC"
        elif sort_mode == "largest":
            order_sql = "m.file_size DESC, COALESCE(m.taken_at, '') DESC, m.id DESC"
        else:
            order_sql = "COALESCE(m.taken_at, '') DESC, m.id DESC"

        rows = conn.execute(
            f"""
            SELECT
                m.id, m.source_id, m.rel_path, m.folder, m.filename, m.media_type, m.file_size,
                m.width, m.height, m.duration_sec, m.fps, m.taken_at, m.camera_model,
                m.city, m.country, m.ocr_text, m.thumb_rel_path
            FROM media_files m
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,
            tuple(params) + (int(sq.limit), int(sq.offset)),
        ).fetchall()

        meta_rows: Dict[int, Any] = {}
        page: List[Tuple[int, Optional[Dict[str, Any]], float]] = []
        video_page_ids: List[int] = []
        for r in rows:
            mid = int(r["id"])
            meta_rows[mid] = r
            page.append((mid, None, 1.0))
            if r["media_type"] == "video":
                video_page_ids.append(mid)

        # Časové výskyty ve videích načítáme JEN pro videa na aktuální stránce (typicky 0–15 místo stovek!)
        video_hits = (
            self._collect_filter_video_hits(conn, video_page_ids, sq, clean_objects, clean_pids, clean_coids)
            if video_page_ids
            else defaultdict(list)
        )
        return self._hydrate_page_items(
            sq=sq,
            conn=conn,
            view="files",
            mode=mode,
            query_text="",
            visual_active=False,
            semantic=False,
            total_count=total_count,
            page=page,
            meta_rows=meta_rows,
            match_reasons=defaultdict(set),
            video_hits=video_hits,
            segments_by_mid={},
            quality={},
        )

    def _hydrate_page_items(
        self,
        sq: SearchQuery,
        conn: Any,
        view: str,
        mode: str,
        query_text: str,
        visual_active: bool,
        semantic: bool,
        total_count: int,
        page: List[Tuple[int, Optional[Dict[str, Any]], float]],
        meta_rows: Dict[int, Any],
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
        segments_by_mid: Dict[int, List[Dict[str, Any]]],
        quality: Dict[int, Dict[str, Any]],
    ) -> Dict[str, Any]:
        page_ids = sorted({e[0] for e in page})

        page_objects: Dict[int, List[str]] = defaultdict(list)
        page_persons: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        if view != "shots":
            quality = media_quality_map(conn, page_ids)
        shot_secs = seconds_map(conn, sorted({e[0] for e in page if e[1] is not None})) if view == "shots" else {}
        if page_ids:
            for start in range(0, len(page_ids), 500):
                sub_ids = page_ids[start : start + 500]
                ph = ",".join("?" for _ in sub_ids)
                for dr in conn.execute(
                    f"""
                    SELECT media_id, label_cs, MAX(confidence) AS conf
                    FROM detections
                    WHERE media_id IN ({ph})
                    GROUP BY media_id, label_cs
                    ORDER BY conf DESC
                    """,
                    tuple(sub_ids),
                ).fetchall():
                    lst = page_objects[int(dr["media_id"])]
                    if len(lst) < 6:
                        lst.append(str(dr["label_cs"]))

                for pr in conn.execute(
                    f"""
                    SELECT DISTINCT f.media_id, p.id AS person_id, p.name
                    FROM faces f
                    JOIN persons p ON p.id = f.person_id
                    WHERE f.media_id IN ({ph}) AND p.is_hidden = 0
                    """,
                    tuple(sub_ids),
                ).fetchall():
                    page_persons[int(pr["media_id"])].append(
                        {"id": int(pr["person_id"]), "name": str(pr["name"])}
                    )

        items_out: List[Dict[str, Any]] = []
        for mid, shot, sc in page:
            r = meta_rows[mid]
            display_thumb = r["thumb_rel_path"]
            primary_segment: Optional[Dict[str, Any]] = None
            segments: List[Dict[str, Any]] = []
            if shot is not None:
                if not shot.get("thumb_rel_path"):
                    shot["thumb_rel_path"] = self._nearest_thumb(conn, mid, shot.get("best_timestamp_sec") or shot["in_sec"])
                if shot.get("thumb_rel_path"):
                    display_thumb = shot["thumb_rel_path"]
                if shot_secs.get(mid):
                    shot["quality"] = range_summary(shot_secs[mid], shot["in_sec"], shot["out_sec"])
                primary_segment = shot
                segments = [shot]
            elif r["media_type"] == "video" and video_hits.get(mid):
                if mid not in segments_by_mid:
                    segments_by_mid[mid] = self._video_segments(video_hits[mid], semantic)
                segments = segments_by_mid[mid]
                if segments:
                    primary_segment = segments[0]
                    if primary_segment.get("thumb_rel_path"):
                        display_thumb = primary_segment["thumb_rel_path"]

            ocr_snippet = " ".join((r["ocr_text"] or "").split())[:160]
            items_out.append(
                {
                    "id": mid,
                    "rel_path": str(r["rel_path"]),
                    "source_id": int(r["source_id"] or 1),
                    "source_alias": self.db.source_aliases.get(int(r["source_id"] or 1), ""),
                    "folder": str(r["folder"]),
                    "filename": str(r["filename"]),
                    "media_type": str(r["media_type"]),
                    "file_size": int(r["file_size"]),
                    "file_size_human": format_bytes_human(int(r["file_size"])),
                    "width": r["width"],
                    "height": r["height"],
                    "fps": r["fps"],
                    "duration_sec": r["duration_sec"],
                    "duration_str": format_time_mmss(r["duration_sec"]) if r["duration_sec"] is not None else None,
                    "taken_at": r["taken_at"],
                    "camera_model": r["camera_model"],
                    "city": r["city"],
                    "country": r["country"],
                    "location": ", ".join(p for p in (r["city"], r["country"]) if p),
                    "thumb_rel_path": display_thumb,
                    "score": round(float(sc), 4) if (query_text or shot is not None) else None,
                    "match_reasons": sorted(match_reasons.get(mid, set())),
                    "objects": page_objects.get(mid, []),
                    "persons": page_persons.get(mid, []),
                    "ocr_snippet": ocr_snippet,
                    "matched_segment": primary_segment,
                    "matched_segments": segments[:8],
                    "shot": shot,
                    "quality": {k: v for k, v in (quality.get(mid) or {}).items() if k != "highlights"} or None,
                }
            )

        return {
            "total": total_count,
            "limit": sq.limit,
            "offset": sq.offset,
            "mode": mode,
            "query": query_text,
            "visual_active": visual_active,
            "view": view,
            "items": items_out,
        }

    # --- Podobné záběry („najdi mi další takové“) ---

    def similar(self, media_id: int, at_sec: Optional[float], sq: SearchQuery) -> Dict[str, Any]:
        """
        Vizuálně podobné fotky a záběry k fotce nebo ke konkrétnímu místu ve videu.
        Hodí se na hledání B-rollu: „ukaž mi všechny podobné západy slunce / starty raket“.
        """
        conn = self.db._get_conn()
        src = conn.execute("SELECT id, media_type, embedding_idx FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        if not src:
            raise KeyError(media_id)
        q_idx: Optional[int] = None
        ref_ts: Optional[float] = None
        if src["media_type"] == "video":
            t = float(at_sec or 0.0)
            fr = conn.execute(
                """
                SELECT embedding_idx, timestamp_sec FROM video_frames
                WHERE media_id = ? AND embedding_idx IS NOT NULL
                ORDER BY ABS(timestamp_sec - ?) ASC LIMIT 1
                """,
                (int(media_id), t),
            ).fetchone()
            if fr:
                q_idx = int(fr["embedding_idx"])
                ref_ts = float(fr["timestamp_sec"])
        if q_idx is None and src["embedding_idx"] is not None:
            q_idx = int(src["embedding_idx"])
        empty = {"total": 0, "limit": sq.limit, "offset": sq.offset, "mode": "similar", "query": "",
                 "visual_active": False, "view": sq.view, "items": [], "reference": {"media_id": media_id, "at_sec": ref_ts}}
        if q_idx is None or q_idx >= self.visual_store.count:
            return empty
        q_vec = self.visual_store.get_vectors([q_idx])[0].astype(np.float32)

        candidate_ids, _ = self._filter_candidate_media_ids(sq)
        emb_map = self._embedding_map(conn, candidate_ids)
        if not emb_map:
            return empty
        allowed = np.fromiter(emb_map.keys(), dtype=np.int64)
        idx, sc = self.visual_store.search(q_vec, allowed_indices=allowed, top_k=min(4000, len(emb_map)), min_score=-1.0)
        if sc.size == 0:
            return empty
        # Práh relativně k nejlepší shodě (bez samotného referenčního snímku)
        scores: Dict[int, float] = {}
        reasons: Dict[int, set] = defaultdict(set)
        video_hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        own_window = 6.0
        kept = 0
        for e_idx, raw in zip(idx.tolist(), sc.tolist()):
            mid, ts, thumb = emb_map[int(e_idx)]
            if mid == int(media_id) and (ts is None or ref_ts is None or abs(ts - ref_ts) <= own_window):
                continue  # samotná předloha a její okolí
            if raw < 0.5 * float(sc[0]) and kept >= 40:
                break
            kept += 1
            scores[mid] = max(scores.get(mid, 0.0), float(raw))
            reasons[mid].add("Podobný záběr")
            if ts is not None:
                video_hits[mid].append({"timestamp_sec": ts, "thumb_rel_path": thumb, "score": float(raw)})
        if not scores:
            return empty
        sq.sort = "relevance"
        res = self._build_results(sq, conn, scores, reasons, video_hits, "similar", "podobné", True, semantic=True)
        res["query"] = ""
        res["reference"] = {"media_id": int(media_id), "at_sec": ref_ts}
        return res
