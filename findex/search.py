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

from findex.origin import CAMERA, ORIGINS
from findex.coco_cz import strip_diacritics
from findex.czech import fold, fts_variants, match_coco_spans, name_in_query, query_tokens, to_english, word_matches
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
from findex.db import (
    ACTIVE_MATCH_SQL,
    DEDUP_KEY_SQL,
    DEDUP_REP_ORDER_SQL,
    STOPWORDS,
    FindexDB,
    build_safe_fts_query,
    format_bytes_human,
    format_time_mmss,
    fts_terms,
)
from findex.place_names import location_clause, place_labels
from findex.vectors import VectorStore
from findex.vision import VisionPipeline


def _fold(text: str) -> str:
    """Malá písmena bez diakritiky — „Raketa“ najde i „raketu“ částečně, „řeka“ i „reka“."""
    return strip_diacritics(str(text or "")).lower()

logger = logging.getLogger(__name__)


ORIGIN_SQL = "media_origin(m.filename, m.folder, m.camera_model, m.media_type)"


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
    exclude_origins: List[str] = field(default_factory=list)  # skryté původy (screenshot, chat…), viz origin.py
    hide_duplicates: bool = True           # totožnou fotku/video ve více složkách zobrazit jen jednou
    detail: str = "full"                   # "full" (karty) | "export" (bez osob a předmětů) | "ids" (jen čísla médií)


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


# Váhy sloupců fulltextu (pořadí jako v ``media_fts``): jméno osoby nebo předmět řekne víc než úsek cesty
FTS_WEIGHTS = {
    "media_id": 0.0, "filename": 3.0, "rel_path": 0.5, "folder": 1.0, "city": 4.0, "country": 2.0, "camera_model": 1.0,
    "ocr_text": 2.0, "objects_text": 3.0, "persons_text": 5.0, "ai_text": 3.0, "path_words": 3.0,
}
_BM25 = f"bm25(media_fts, {', '.join(str(w) for w in FTS_WEIGHTS.values())})"

# Obrazová shoda: pod touto částí nejlepší shody už jsou výsledky skoro jen šum (viz docs/AUDIT.md, měření na COCO)
VISUAL_REL_CUT = 0.4
VISUAL_MIN_SIM = 0.04
VISUAL_MAX_FRAMES = 6000


@dataclass
class _FrameIndex:
    """Komu patří který vektor: řádek ``i`` = embedding_idx ``i`` (médium, čas ve videu, id snímku)."""

    key: Tuple[Any, ...]
    media: np.ndarray   # int64, -1 = vektor už nikomu nepatří
    ts: np.ndarray      # float64, nan = fotka
    frame: np.ndarray   # int64, -1 = fotka
    _buf_media: np.ndarray
    _buf_ts: np.ndarray
    _buf_frame: np.ndarray
    photo_count: int = 0
    photo_max_id: int = 0
    photo_emb_total: float = 0.0
    vf_count: int = 0
    vf_max_id: int = 0
    vf_emb_total: float = 0.0


@dataclass
class _Evidence:
    """
    Důkazy pro jednotlivá slova dotazu. ``strength[slovo, médium]`` je síla nejlepšího důkazu (0–1), takže fotka,
    která splňuje „pes“ i „kolo“, předběhne fotku, kde je jen jedno z toho.
    """

    tokens: List[str]
    strength: np.ndarray            # (počet slov, max media_id + 1)
    whole: np.ndarray               # shoda celého dotazu (popis scény, věta v řeči…)
    include: np.ndarray             # stačí na zařazení do výsledků i bez obrazové shody

    @classmethod
    def empty(cls, tokens: List[str], size: int) -> "_Evidence":
        return cls(tokens, np.zeros((max(1, len(tokens)), size), dtype=np.float32), np.zeros(size, dtype=np.float32),
                   np.zeros(size, dtype=bool))

    def add(self, token_ids: Sequence[int], mid: int, value: float, include: bool = True) -> None:
        for t in token_ids:
            if value > self.strength[t, mid]:
                self.strength[t, mid] = value
        if include:
            self.include[mid] = True

    def add_whole(self, mid: int, value: float) -> None:
        if value > self.whole[mid]:
            self.whole[mid] = value
        self.include[mid] = True

    def total(self) -> np.ndarray:
        return np.maximum(self.strength.mean(axis=0), self.whole)


def _text_has_all(text: str, tokens: Sequence[str]) -> bool:
    """Obsahuje text všechna slova (bez diakritiky, i skloňovaná, i jako začátek slova)?"""
    words = query_tokens(text or "")
    if not words:
        return False
    vocab = set(words)
    for tok in tokens:
        prefixes, exact = fts_variants(tok)
        if any(e in vocab for e in exact):
            continue
        if not any(w.startswith(p) for p in prefixes for w in vocab):
            return False
    return True


def _content_tokens(query: str) -> List[str]:
    toks = query_tokens(query)[:16]
    return [t for t in toks if t not in STOPWORDS] or toks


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
        self._frame_index: Optional[_FrameIndex] = None
        self._frame_index_lock = threading.Lock()
        # Hledání podle zvuku (CLAP) — nastaví server, když je k dispozici analýza záběrů
        self.sound_search: Optional[Any] = None
        # Sdílení už načteného SigLIP 2 enkodéru během běžící indexace (šetří VRAM a nebrzdí hledání)
        self.shared_text_encoder: Optional[Any] = None
        self.is_gpu_busy: Optional[Any] = None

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
            encode_fn = None
            if self.shared_text_encoder is not None:
                vec = self.shared_text_encoder(clean)
                if vec is not None:
                    encode_fn = self.shared_text_encoder
                elif self.is_gpu_busy is not None and self.is_gpu_busy():
                    # GPU právě drží indexace bez dostupného SigLIP — nenačítat druhou kopii modelu
                    return None
            if encode_fn is None:
                vision = self._get_vision()
                encode_fn = vision.encode_text
                vec = encode_fn(clean)
            english = to_english(clean) if vec is not None and self.visual_store.model_name != "mock-vision-64d" else None
            if english:
                en_vec = encode_fn(english)
                if en_vec is not None:
                    # Průměr českého a anglického dotazu: na COCO mAP 0,625 → 0,695
                    both = np.asarray(vec, dtype=np.float32) + np.asarray(en_vec, dtype=np.float32)
                    vec = both / max(1e-12, float(np.linalg.norm(both)))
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
            loc_sql, loc_params = location_clause(sq.location)
            clauses.append(loc_sql)
            params.extend(loc_params)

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
                "m.id IN (SELECT media_id FROM faces WHERE person_id = ? AND not_face = 0)"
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

        excluded = sorted({o for o in sq.exclude_origins if o in ORIGINS})
        if excluded:
            clauses.append(f"{ORIGIN_SQL} NOT IN ({','.join('?' for _ in excluded)})")
            params.extend(excluded)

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

    def _frames(self, conn: Any) -> _FrameIndex:
        """
        Mapa vektor → médium v RAM. Dřív se skládala z databáze při každém dotazu (u 300 tisíc snímků sekundy);
        teď se načte jednou a během indexace se jen přírůstkově doplňuje (``WHERE id > ?``) bez plného skenu.
        """
        n = self.visual_store.count
        a = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(id), 0), TOTAL(embedding_idx) FROM media_files WHERE embedding_idx IS NOT NULL"
        ).fetchone()
        b = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(id), 0), TOTAL(embedding_idx) FROM video_frames WHERE embedding_idx IS NOT NULL"
        ).fetchone()
        p_cnt, p_max, p_tot = int(a[0]), int(a[1]), float(a[2])
        vf_cnt, vf_max, vf_tot = int(b[0]), int(b[1]), float(b[2])
        key = (n, p_cnt, p_max, p_tot, vf_cnt, vf_max, vf_tot)
        cur = self._frame_index
        if cur is not None and cur.key == key:
            return cur
        with self._frame_index_lock:
            cur = self._frame_index
            if cur is not None and cur.key == key:
                return cur

            # Přírůstková cesta (typická během indexace): přibyly nové řádky s id > max_id, nic se nemazalo
            if (
                cur is not None
                and n >= cur.media.shape[0]
                and p_cnt >= cur.photo_count
                and p_max >= cur.photo_max_id
                and vf_cnt >= cur.vf_count
                and vf_max >= cur.vf_max_id
            ):
                new_p = (
                    conn.execute(
                        "SELECT embedding_idx, id FROM media_files WHERE embedding_idx IS NOT NULL AND id > ?",
                        (cur.photo_max_id,),
                    ).fetchall()
                    if p_max > cur.photo_max_id
                    else []
                )
                new_vf = (
                    conn.execute(
                        "SELECT embedding_idx, media_id, id, timestamp_sec FROM video_frames WHERE embedding_idx IS NOT NULL AND id > ?",
                        (cur.vf_max_id,),
                    ).fetchall()
                    if vf_max > cur.vf_max_id
                    else []
                )
                delta_p_tot = sum(float(r[0]) for r in new_p)
                delta_vf_tot = sum(float(r[0]) for r in new_vf)
                if (
                    cur.photo_count + len(new_p) == p_cnt
                    and abs((cur.photo_emb_total + delta_p_tot) - p_tot) < 0.5
                    and cur.vf_count + len(new_vf) == vf_cnt
                    and abs((cur.vf_emb_total + delta_vf_tot) - vf_tot) < 0.5
                ):
                    prev_n = int(cur.media.shape[0])
                    can_reuse = (
                        n <= cur._buf_media.shape[0]
                        and all(int(r[0]) >= prev_n for r in new_p if 0 <= int(r[0]) < n)
                        and all(int(r[0]) >= prev_n for r in new_vf if 0 <= int(r[0]) < n)
                    )
                    if can_reuse:
                        buf_m, buf_t, buf_f = cur._buf_media, cur._buf_ts, cur._buf_frame
                        if n > prev_n:
                            buf_m[prev_n:n] = -1
                            buf_t[prev_n:n] = np.nan
                            buf_f[prev_n:n] = -1
                    else:
                        cap = max(n + max(n // 4, 256), 1024) if n > 0 else 0
                        buf_m = np.full(cap, -1, dtype=np.int64)
                        buf_t = np.full(cap, np.nan, dtype=np.float64)
                        buf_f = np.full(cap, -1, dtype=np.int64)
                        if prev_n > 0:
                            buf_m[:prev_n] = cur.media
                            buf_t[:prev_n] = cur.ts
                            buf_f[:prev_n] = cur.frame
                    if new_p:
                        arr = np.array([tuple(r) for r in new_p], dtype=np.int64)
                        arr = arr[(arr[:, 0] >= 0) & (arr[:, 0] < n)]
                        if arr.size:
                            buf_m[arr[:, 0]] = arr[:, 1]
                    if new_vf:
                        arr = np.array([tuple(r)[:3] for r in new_vf], dtype=np.int64)
                        tsv = np.array([r[3] for r in new_vf], dtype=np.float64)
                        ok = (arr[:, 0] >= 0) & (arr[:, 0] < n)
                        arr, tsv = arr[ok], tsv[ok]
                        if arr.size:
                            buf_m[arr[:, 0]] = arr[:, 1]
                            buf_f[arr[:, 0]] = arr[:, 2]
                            buf_t[arr[:, 0]] = tsv
                    self._frame_index = _FrameIndex(
                        key=key,
                        media=buf_m[:n],
                        ts=buf_t[:n],
                        frame=buf_f[:n],
                        _buf_media=buf_m,
                        _buf_ts=buf_t,
                        _buf_frame=buf_f,
                        photo_count=p_cnt,
                        photo_max_id=p_max,
                        photo_emb_total=p_tot,
                        vf_count=vf_cnt,
                        vf_max_id=vf_max,
                        vf_emb_total=vf_tot,
                    )
                    return self._frame_index

            # Plné sestavení (první spuštění, smazání zdroje nebo přeindexování existujících souborů)
            cap = max(n + max(n // 4, 256), 1024) if n > 0 else 0
            buf_m = np.full(cap, -1, dtype=np.int64)
            buf_t = np.full(cap, np.nan, dtype=np.float64)
            buf_f = np.full(cap, -1, dtype=np.int64)
            rows = conn.execute("SELECT embedding_idx, id FROM media_files WHERE embedding_idx IS NOT NULL").fetchall()
            if rows:
                arr = np.array([tuple(r) for r in rows], dtype=np.int64)
                arr = arr[(arr[:, 0] >= 0) & (arr[:, 0] < n)]
                if arr.size:
                    buf_m[arr[:, 0]] = arr[:, 1]
            rows = conn.execute(
                "SELECT embedding_idx, media_id, id, timestamp_sec FROM video_frames WHERE embedding_idx IS NOT NULL"
            ).fetchall()
            if rows:
                arr = np.array([tuple(r)[:3] for r in rows], dtype=np.int64)
                tsv = np.array([r[3] for r in rows], dtype=np.float64)
                ok = (arr[:, 0] >= 0) & (arr[:, 0] < n)
                arr, tsv = arr[ok], tsv[ok]
                if arr.size:
                    buf_m[arr[:, 0]] = arr[:, 1]
                    buf_f[arr[:, 0]] = arr[:, 2]
                    buf_t[arr[:, 0]] = tsv
            self._frame_index = _FrameIndex(
                key=key,
                media=buf_m[:n],
                ts=buf_t[:n],
                frame=buf_f[:n],
                _buf_media=buf_m,
                _buf_ts=buf_t,
                _buf_frame=buf_f,
                photo_count=p_cnt,
                photo_max_id=p_max,
                photo_emb_total=p_tot,
                vf_count=vf_cnt,
                vf_max_id=vf_max,
                vf_emb_total=vf_tot,
            )
            return self._frame_index

    def warm(self) -> None:
        """Na pozadí po startu: první hledání pak nečeká na načtení mapy snímků."""
        self._frames(self.db._get_conn())

    @staticmethod
    def _thumbs_for_frames(conn: Any, frame_ids: Sequence[int]) -> Dict[int, Optional[str]]:
        out: Dict[int, Optional[str]] = {}
        ids = [int(f) for f in frame_ids if f >= 0]
        for i in range(0, len(ids), 900):
            sub = ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for r in conn.execute(f"SELECT id, thumb_rel_path FROM video_frames WHERE id IN ({ph})", tuple(sub)):
                out[int(r["id"])] = r["thumb_rel_path"]
        return out

    def _visual_hits(
        self,
        conn: Any,
        q_vec: np.ndarray,
        candidate_ids: Sequence[int],
        min_sim: float,
        rel_cut: float,
        max_frames: int = VISUAL_MAX_FRAMES,
    ) -> Tuple[Dict[int, float], Dict[int, List[Dict[str, Any]]]]:
        """Nejlepší obrazová podobnost pro každé médium + časy odpovídajících snímků videí."""
        best: Dict[int, float] = {}
        hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        fi = self._frames(conn)
        if not fi.media.size or not len(candidate_ids):
            return best, hits
        ids = np.asarray(candidate_ids, dtype=np.int64)
        ok = np.zeros(int(max(ids.max(), fi.media.max())) + 2, dtype=bool)
        ok[ids] = True
        ok[-1] = False  # media == -1 (opuštěný vektor)
        allowed = np.flatnonzero(ok[fi.media])
        if not allowed.size:
            return best, hits
        idx, sc = self.visual_store.search(q_vec, allowed_indices=allowed, top_k=int(allowed.size), min_score=min_sim)
        if not sc.size:
            return best, hits
        keep = sc >= rel_cut * float(sc[0])
        idx, sc = idx[keep], sc[keep]
        mids = fi.media[idx]
        # Výsledky jsou sestupně → první výskyt média je jeho nejlepší snímek. Limit snímků nesmí vyhodit
        # média: dlouhé video dřív dokázalo zabrat všech 3000 míst samo.
        uniq, first = np.unique(mids, return_index=True)
        for m, k in zip(uniq.tolist(), first.tolist()):
            best[m] = float(sc[k])
        take = np.unique(np.concatenate([np.arange(min(max_frames, idx.size)), first]))
        take = take[fi.frame[idx[take]] >= 0]
        thumbs = self._thumbs_for_frames(conn, fi.frame[idx[take]].tolist())
        for k in take.tolist():
            e = int(idx[k])
            hits[int(mids[k])].append({
                "timestamp_sec": float(fi.ts[e]), "thumb_rel_path": thumbs.get(int(fi.frame[e])), "score": float(sc[k]),
            })
        return best, hits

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
        q_words = query_tokens(query_text)
        if not q_words:
            return []
        rows = self.db._get_conn().execute("SELECT id, name FROM custom_objects").fetchall()
        return [int(r["id"]) for r in rows if name_in_query(query_tokens(str(r["name"])), q_words)]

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
            or sq.exclude_origins
        )

    def _dedup_ranked(
        self,
        conn: Any,
        scores: Dict[int, float],
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
    ) -> Tuple[Dict[int, float], Dict[int, set], Dict[int, List[Dict[str, Any]]]]:
        """Z duplicitních kopií stejného souboru ve výsledcích ponechá jedinou nejlepší (podle skóre a kvality metadat)."""
        if len(scores) <= 1:
            return scores, match_reasons, video_hits
        mids = list(scores.keys())
        by_key: Dict[str, List[Tuple[Tuple[Any, ...], int]]] = defaultdict(list)
        for i in range(0, len(mids), 900):
            chunk = mids[i : i + 900]
            ph = ",".join("?" for _ in chunk)
            for r in conn.execute(
                f"""
                SELECT m.id, {DEDUP_KEY_SQL} AS dkey, {ORIGIN_SQL} AS origin,
                       m.gps_lat, m.gps_lon, m.gps_source, m.thumb_rel_path
                FROM media_files m
                WHERE m.id IN ({ph})
                """,
                tuple(chunk),
            ):
                mid = int(r["id"])
                has_gps = int(
                    r["gps_lat"] is not None
                    and r["gps_lon"] is not None
                    and not (r["gps_lat"] == 0 and r["gps_lon"] == 0)
                )
                exact_gps = int(str(r["gps_source"] or "") in ("exif", "sidecar", "gopro", "phone", "manual"))
                rank = (
                    round(scores.get(mid, 0.0), 5),
                    int(r["origin"] == CAMERA),
                    has_gps,
                    exact_gps,
                    int(bool(r["thumb_rel_path"])),
                    -mid,
                )
                by_key[str(r["dkey"])].append((rank, mid))
        new_scores: Dict[int, float] = {}
        new_reasons: Dict[int, set] = defaultdict(set)
        new_hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for group in by_key.values():
            if len(group) == 1:
                win = group[0][1]
                new_scores[win] = scores[win]
                if win in match_reasons:
                    new_reasons[win] = match_reasons[win]
                if win in video_hits:
                    new_hits[win] = video_hits[win]
                continue
            max_sc = max(scores[mid] for _, mid in group)
            # Mezi téměř rovnocennými skóre (např. délková normalizace BM25) má přednost originál s EXIF/GPS
            near = [(meta_rank, mid) for (_, *meta_rank), mid in group if scores[mid] >= max_sc - 0.05]
            near.sort(key=lambda x: x[0], reverse=True)
            win = near[0][1]
            new_scores[win] = max_sc
            merged_reasons: set = set()
            for _, mid in group:
                if mid in match_reasons:
                    merged_reasons.update(match_reasons[mid])
            if merged_reasons:
                new_reasons[win] = merged_reasons
            if video_hits.get(win):
                new_hits[win] = video_hits[win]
            else:
                for _, mid in group:
                    if video_hits.get(mid):
                        new_hits[win] = video_hits[mid]
                        break
        return new_scores, new_reasons, new_hits

    def matching_ids(self, sq: SearchQuery) -> List[int]:
        """Všechna média odpovídající dotazu a filtrům, seřazená podle shody."""
        rank_key = self._rank_key(sq)
        self.search(replace(sq, limit=1, offset=0))
        cached = self._rank_cache_get(rank_key)
        if cached is None:  # bez textového dotazu, nebo nic nenalezeno
            if (sq.q or "").strip() or (sq.sound or "").strip():
                return []
            if sq.hide_duplicates:
                conn = self.db._get_conn()
                where_sql, params, _, _, _ = self._build_filter_where(sq)
                rows = conn.execute(
                    f"""
                    WITH dedup AS (
                        SELECT m.id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY {DEDUP_KEY_SQL}
                                   ORDER BY {DEDUP_REP_ORDER_SQL}
                               ) AS _rn
                        FROM media_files m
                        WHERE {where_sql}
                    )
                    SELECT id FROM dedup WHERE _rn = 1
                    """,
                    tuple(params),
                ).fetchall()
                return [int(r["id"]) for r in rows]
            return self._filter_candidate_media_ids(sq, collect_video_hits=False)[0]
        scores = cached[0]
        return sorted(scores, key=lambda m: -scores[m])

    def map_points(self, sq: SearchQuery, max_points: int = 1_000_000) -> Dict[str, Any]:
        """Fotky a videa s GPS pro mapu — se stejnými filtry jako galerie (rychlá přímá cesta bez filtrů)."""
        conn = self.db._get_conn()
        points: List[List[Any]] = []
        total_gps = 0
        approx = 0

        if self._is_unfiltered_map_query(sq):
            if sq.hide_duplicates:
                total_all = int(
                    conn.execute(f"SELECT COUNT(DISTINCT {DEDUP_KEY_SQL}) FROM media_files m WHERE m.status = 'ok'").fetchone()[0]
                )
                cur = conn.execute(
                    f"""
                    WITH dedup AS (
                        SELECT m.id, m.gps_lat, m.gps_lon, m.media_type, m.taken_at, m.thumb_rel_path,
                               m.gps_source, m.gps_accuracy_m, {ORIGIN_SQL} AS origin,
                               ROW_NUMBER() OVER (
                                   PARTITION BY {DEDUP_KEY_SQL}
                                   ORDER BY {DEDUP_REP_ORDER_SQL}
                               ) AS _rn
                        FROM media_files m
                        WHERE m.status = 'ok' AND m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL
                          AND NOT (m.gps_lat = 0 AND m.gps_lon = 0)
                    )
                    SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m, origin
                    FROM dedup
                    WHERE _rn = 1
                    ORDER BY taken_at DESC
                    """
                )
            else:
                total_all = int(conn.execute("SELECT COUNT(*) FROM media_files WHERE status = 'ok'").fetchone()[0])
                cur = conn.execute(
                    f"""
                    SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m,
                           {ORIGIN_SQL} AS origin
                    FROM media_files m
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
                         int(r["gps_accuracy_m"] or 1) if est else 0,
                         int(r["origin"] != CAMERA)]
                    )
            return {
                "points": points,
                "total": total_gps,
                "without_gps": max(0, total_all - total_gps),
                "approx": approx,
                "fields": ["id", "lat", "lon", "type", "date", "thumb", "approx_m", "foreign"],
            }

        if not (sq.q or "").strip() and not (sq.sound or "").strip() and sq.hide_duplicates:
            where_sql, params, _, _, _ = self._build_filter_where(sq)
            total_all = int(
                conn.execute(f"SELECT COUNT(DISTINCT {DEDUP_KEY_SQL}) FROM media_files m WHERE {where_sql}", tuple(params)).fetchone()[0]
            )
            cur = conn.execute(
                f"""
                WITH dedup AS (
                    SELECT m.id, m.gps_lat, m.gps_lon, m.media_type, m.taken_at, m.thumb_rel_path,
                           m.gps_source, m.gps_accuracy_m, {ORIGIN_SQL} AS origin,
                           ROW_NUMBER() OVER (
                               PARTITION BY {DEDUP_KEY_SQL}
                               ORDER BY {DEDUP_REP_ORDER_SQL}
                           ) AS _rn
                    FROM media_files m
                    WHERE {where_sql} AND m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL
                      AND NOT (m.gps_lat = 0 AND m.gps_lon = 0)
                )
                SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m, origin
                FROM dedup
                WHERE _rn = 1
                ORDER BY taken_at DESC
                """,
                tuple(params),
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
                         int(r["gps_accuracy_m"] or 1) if est else 0,
                         int(r["origin"] != CAMERA)]
                    )
            return {
                "points": points,
                "total": total_gps,
                "without_gps": max(0, total_all - total_gps),
                "approx": approx,
                "fields": ["id", "lat", "lon", "type", "date", "thumb", "approx_m", "foreign"],
            }

        if (sq.q or "").strip() or (sq.sound or "").strip():
            # Stačí ID: karty výsledků (náhledy, osoby, předměty) mapa nepotřebuje a jejich skládání trvalo sekundy
            ids = self.matching_ids(replace(sq, view="files"))
        else:
            ids, _ = self._filter_candidate_media_ids(sq, collect_video_hits=False)
        times: List[str] = []
        for i in range(0, len(ids), 900):
            chunk = ids[i : i + 900]
            ph = ",".join("?" for _ in chunk)
            for r in conn.execute(
                f"""
                SELECT id, gps_lat, gps_lon, media_type, taken_at, thumb_rel_path, gps_source, gps_accuracy_m,
                       {ORIGIN_SQL} AS origin
                FROM media_files m WHERE id IN ({ph}) AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL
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
                    times.append(r["taken_at"] or "")
                    points.append(
                        [int(r["id"]), round(float(r["gps_lat"]), 6), round(float(r["gps_lon"]), 6),
                         "v" if r["media_type"] == "video" else "p", (r["taken_at"] or "")[:10], r["thumb_rel_path"],
                         int(r["gps_accuracy_m"] or 1) if est else 0,
                         int(r["origin"] != CAMERA)]
                    )
        # Podle celého času, ne jen data: na pořadí v rámci dne stojí spojnice cesty
        points = [points[i] for i in sorted(range(len(points)), key=times.__getitem__, reverse=True)]
        return {"points": points, "total": total_gps, "without_gps": max(0, len(ids) - total_gps),
                "approx": approx, "fields": ["id", "lat", "lon", "type", "date", "thumb", "approx_m", "foreign"]}

    def map_places(self, limit: int = 2000) -> List[Dict[str, Any]]:
        """Města a státy z indexu s ohraničením na mapě — pro skok na místo i bez internetu."""
        rows = self.db._get_conn().execute(
            f"""
            WITH dedup AS (
                SELECT m.city, m.admin1, m.country, m.gps_lat, m.gps_lon,
                       ROW_NUMBER() OVER (
                           PARTITION BY {DEDUP_KEY_SQL}
                           ORDER BY {DEDUP_REP_ORDER_SQL}
                       ) AS _rn
                FROM media_files m
                WHERE m.status = 'ok' AND m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL
                  AND NOT (m.gps_lat = 0 AND m.gps_lon = 0)
            )
            SELECT city, admin1, country, COUNT(*) AS n, MIN(gps_lat) AS s, MIN(gps_lon) AS w,
                   MAX(gps_lat) AS nn, MAX(gps_lon) AS e
            FROM dedup
            WHERE _rn = 1
            GROUP BY city, admin1, country
            """
        ).fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            country = str(r["country"] or "").strip()
            names = [*place_labels(r["city"], r["admin1"], country), *([country] if country else [])]
            for name in dict.fromkeys(names):
                box = [float(r["s"]), float(r["w"]), float(r["nn"]), float(r["e"])]
                hit = out.get(name)
                if hit is None:
                    out[name] = {"name": name, "count": int(r["n"]), "bounds": box}
                else:
                    b = hit["bounds"]
                    hit["count"] += int(r["n"])
                    hit["bounds"] = [min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3])]
        return sorted(out.values(), key=lambda x: -x["count"])[:limit]

    @staticmethod
    def _fts_token_hits(conn: Any, token: str, columns: Optional[Sequence[str]] = None) -> List[Tuple[int, float]]:
        """``(media_id, relevance 0–1)`` pro jedno slovo dotazu; 1 = nejlepší shoda podle BM25."""
        fq = build_safe_fts_query(token, columns=columns)
        if not fq:
            return []
        try:
            rows = conn.execute(f"SELECT media_id, {_BM25} AS r FROM media_fts WHERE media_fts MATCH ?", (fq,)).fetchall()
        except Exception as exc:  # noqa: BLE001
            logger.debug("FTS „%s“ (%s)", token, exc)
            return []
        # bm25() vrací záporná čísla, menší = lepší
        top = max((-float(r["r"] or 0.0) for r in rows), default=0.0)
        return [(int(r["media_id"]), max(0.0, -float(r["r"] or 0.0) / top) if top > 1e-9 else 0.5) for r in rows]

    def _text_evidence(
        self, conn: Any, query_text: str, ev: _Evidence, allowed: np.ndarray, match_reasons: Dict[int, set]
    ) -> None:
        """Fulltext slovo po slovu: metadata, OCR, popisy, předměty, osoby a zvlášť cesta k souboru."""
        n = len(ev.tokens)
        meta = np.zeros(allowed.size, dtype=np.int16)
        path = np.zeros(allowed.size, dtype=np.int16)
        for t, tok in enumerate(ev.tokens):
            for mid, rel in self._fts_token_hits(conn, tok):
                if mid < allowed.size and allowed[mid]:
                    ev.add([t], mid, 0.60 + 0.28 * rel, include=False)
                    meta[mid] += 1
            for mid, _rel in self._fts_token_hits(conn, tok, columns=["path_words"]):
                if mid < allowed.size and allowed[mid]:
                    ev.add([t], mid, 0.90, include=False)
                    path[mid] += 1
        # Jen v textu: samostatně se ukáže soubor, který splňuje víc než polovinu slov
        ev.include |= meta * 2 > n
        for mid in np.flatnonzero(meta >= n).tolist():
            match_reasons[mid].add("Text / Metadata")
        for mid in np.flatnonzero(path * 3 >= n).tolist():
            if path[mid]:
                match_reasons[mid].add("Složka")

    def _ai_text_hits(
        self,
        conn: Any,
        query_text: str,
        allowed: np.ndarray,
        ev: _Evidence,
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
    ) -> None:
        """Shody v AI popisu (důvod „AI popis“) a v čase videa: popis scény / mluvené slovo."""
        try:
            fts_q = build_safe_fts_query(query_text, columns=["ai_text"])
            if fts_q:
                for fr in conn.execute("SELECT media_id FROM media_fts WHERE media_fts MATCH ?", (fts_q,)):
                    mid = int(fr["media_id"])
                    if mid < allowed.size and allowed[mid]:
                        match_reasons[mid].add("AI popis")
        except Exception as exc:
            logger.debug("FTS ai_text (%s)", exc)

        if getattr(self.db, "segment_fts", False):
            self._segment_hits(conn, query_text, allowed, ev, match_reasons, video_hits)
            return

        def hit(text: str) -> bool:
            return _text_has_all(text, ev.tokens)

        try:
            rows = conn.execute(
                """
                SELECT fc.media_id, fc.timestamp_sec, fc.caption, vf.thumb_rel_path
                FROM frame_captions fc LEFT JOIN video_frames vf ON vf.id = fc.frame_id
                """
            ).fetchall()
            for r in rows:
                mid = int(r["media_id"])
                if mid < allowed.size and allowed[mid] and hit(r["caption"] or ""):
                    ev.add_whole(mid, 0.8)
                    match_reasons[mid].add("AI popis")
                    video_hits[mid].append(
                        {"timestamp_sec": float(r["timestamp_sec"]), "thumb_rel_path": r["thumb_rel_path"], "score": 0.8}
                    )
            rows = conn.execute(
                "SELECT media_id, transcript_json FROM media_ai_text WHERE transcript IS NOT NULL AND transcript != ''"
            ).fetchall()
            for r in rows:
                mid = int(r["media_id"])
                if mid >= allowed.size or not allowed[mid]:
                    continue
                try:
                    segs = json.loads(r["transcript_json"] or "[]")
                except Exception:
                    continue
                for sg in segs:
                    if hit(str(sg.get("text") or "")):
                        ev.add_whole(mid, 0.86)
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
        allowed: np.ndarray,
        ev: _Evidence,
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
                """,
                (fts_q,),
            ).fetchall()
        except Exception as exc:  # noqa: BLE001
            logger.debug("FTS úseků (%s)", exc)
            return
        rows = [r for r in rows if int(r["media_id"]) < allowed.size and allowed[int(r["media_id"])]]
        thumbs = self._thumbs_for_frames(conn, [int(r["rid"]) for r in rows if r["kind"] == "c"])
        top = max((-float(r["rank_val"] or 0.0) for r in rows), default=0.0)
        for r in rows:
            mid = int(r["media_id"])
            # Lepší shoda (víc výskytů, kratší věta) o kousek výš; bm25 je záporné, menší = lepší
            bonus = 0.04 * (max(0.0, -float(r["rank_val"] or 0.0)) / top if top > 1e-9 else 0.5)
            if r["kind"] == "c":
                sc, reason, thumb = 0.8 + bonus, "AI popis", thumbs.get(int(r["rid"]))
            else:
                sc, reason, thumb = 0.86 + bonus, "Řeč ve videu", None
            ev.add_whole(mid, sc)
            match_reasons[mid].add(reason)
            video_hits[mid].append({"timestamp_sec": float(r["start_sec"] or 0.0), "thumb_rel_path": thumb, "score": sc})

    def _ocr_frame_hits(
        self, conn: Any, tokens: Sequence[str], media_ids: Sequence[int], video_hits: Dict[int, List[Dict[str, Any]]]
    ) -> None:
        """Kde ve videu je hledaný nápis vidět. Prochází jen videa, která už našel fulltext."""
        ids = list(media_ids)
        for i in range(0, len(ids), 900):
            sub = ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for r in conn.execute(
                f"SELECT media_id, timestamp_sec, thumb_rel_path, ocr_text FROM video_frames "
                f"WHERE media_id IN ({ph}) AND ocr_text != ''",
                tuple(sub),
            ):
                if _text_has_all(r["ocr_text"], tokens):
                    video_hits[int(r["media_id"])].append({
                        "timestamp_sec": float(r["timestamp_sec"]), "thumb_rel_path": r["thumb_rel_path"], "score": 0.85,
                    })

    def _entity_evidence(
        self,
        conn: Any,
        query_text: str,
        ev: _Evidence,
        allowed: np.ndarray,
        match_reasons: Dict[int, set],
        video_hits: Dict[int, List[Dict[str, Any]]],
    ) -> None:
        """Rozpoznané předměty, vlastní předměty a osoby — každý důkaz platí jen pro slova, která ho v dotazu vyvolala."""
        n_all = range(len(ev.tokens))

        def ok(mid: int) -> bool:
            return mid < allowed.size and bool(allowed[mid])

        # Předměty (COCO), i skloňované: „se psem na kole“
        raw_tokens = query_tokens(query_text)
        pos_of = {tok: t for t, tok in enumerate(ev.tokens)}
        label_tokens: Dict[str, List[int]] = defaultdict(list)
        for i, j, label in match_coco_spans(query_text):
            label_tokens[label].extend(pos_of[t] for t in raw_tokens[i:j] if t in pos_of)
        if label_tokens:
            ph_o = ",".join("?" for _ in label_tokens)
            for dr in conn.execute(
                f"""
                SELECT d.media_id, d.timestamp_sec, d.label_en, vf.thumb_rel_path, MAX(d.confidence) AS conf
                FROM detections d
                LEFT JOIN video_frames vf ON vf.id = d.frame_id
                WHERE d.label_en IN ({ph_o})
                  AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
                GROUP BY d.media_id, d.timestamp_sec, d.label_en
                """,
                tuple(label_tokens),
            ).fetchall():
                mid = int(dr["media_id"])
                if not ok(mid):
                    continue
                boost = 0.72 + 0.25 * float(dr["conf"] or 0.5)
                ev.add(label_tokens[str(dr["label_en"])] or n_all, mid, boost)
                match_reasons[mid].add("Předmět")
                if dr["timestamp_sec"] is not None:
                    video_hits[mid].append({"timestamp_sec": float(dr["timestamp_sec"]), "thumb_rel_path": dr["thumb_rel_path"],
                                            "score": boost})

        def tokens_of(name: str) -> List[int]:
            words = query_tokens(name)
            hit = [t for t, tok in enumerate(ev.tokens) if any(word_matches(w, tok) or w.startswith(tok) for w in words)]
            return hit or list(n_all)

        # Vlastní předměty podle názvu („raketa“, „trisense“)
        co_ids = self.matching_custom_objects(query_text)
        if co_ids:
            ph_c = ",".join("?" for _ in co_ids)
            for cr in conn.execute(
                f"""
                SELECT DISTINCT cm.media_id, o.name FROM custom_object_matches cm
                JOIN custom_objects o ON o.id = cm.object_id
                WHERE cm.object_id IN ({ph_c}) AND {ACTIVE_MATCH_SQL}
                """,
                tuple(co_ids),
            ).fetchall():
                mid = int(cr["media_id"])
                if ok(mid):
                    ev.add(tokens_of(str(cr["name"])), mid, 0.95)
                    match_reasons[mid].add("Můj předmět")
            allowed_set = set(np.flatnonzero(allowed).tolist())
            for mid, hits in self._custom_object_video_hits(co_ids, allowed_set).items():
                video_hits[mid].extend(hits)

        # Jen pojmenované osoby a shoda po celých slovech (dotaz „a“ nebo „osoba“ nesmí trefit každé jméno /
        # každý nepojmenovaný shluk „Osoba #N“).
        q_words = query_tokens(query_text)
        persons = {
            int(pr["id"]): str(pr["name"])
            for pr in conn.execute("SELECT id, name FROM persons WHERE is_hidden = 0 AND is_named = 1")
            if name_in_query(query_tokens(str(pr["name"])), q_words)
        }
        if persons:
            ph_p = ",".join("?" for _ in persons)
            person_tokens = {pid: tokens_of(name) for pid, name in persons.items()}
            for fr in conn.execute(
                f"""
                SELECT f.media_id, f.timestamp_sec, f.person_id, vf.thumb_rel_path, MAX(f.det_score) AS sc
                FROM faces f
                LEFT JOIN video_frames vf ON vf.id = f.frame_id
                WHERE f.person_id IN ({ph_p})
                GROUP BY f.media_id, f.timestamp_sec, f.person_id
                """,
                tuple(persons),
            ).fetchall():
                mid = int(fr["media_id"])
                if not ok(mid):
                    continue
                ev.add(person_tokens[int(fr["person_id"])], mid, 0.92)
                match_reasons[mid].add("Osoba")
                if fr["timestamp_sec"] is not None:
                    video_hits[mid].append({"timestamp_sec": float(fr["timestamp_sec"]), "thumb_rel_path": fr["thumb_rel_path"],
                                            "score": 0.92})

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
            allowed = np.zeros(max(candidate_ids) + 1, dtype=bool)
            allowed[np.asarray(candidate_ids, dtype=np.int64)] = True
            tokens = _content_tokens(query_text)
            ev = _Evidence.empty(tokens, allowed.size)

            # --- 1. Jen OCR ---
            if mode == "ocr":
                for t, tok in enumerate(tokens):
                    for mid, rel in self._fts_token_hits(conn, tok, columns=["ocr_text"]):
                        if mid < allowed.size and allowed[mid]:
                            ev.add([t], mid, 0.60 + 0.35 * rel, include=False)
                found = np.flatnonzero((ev.strength > 0).all(axis=0)).tolist()
                total = ev.total()
                for mid in found:
                    scores[mid] = float(total[mid])
                    match_reasons[mid].add("OCR")
                self._ocr_frame_hits(conn, tokens, found, video_hits)
                for mid in found:
                    if video_hits.get(mid):
                        match_reasons[mid].add("OCR ve videu")

            # --- 1. Fulltext, cesta, AI popisy a přepis řeči (s časy ve videu) ---
            if mode == "all":
                self._text_evidence(conn, query_text, ev, allowed, match_reasons)
                self._ai_text_hits(conn, query_text, allowed, ev, match_reasons, video_hits)
                self._entity_evidence(conn, query_text, ev, allowed, match_reasons, video_hits)
                # Rozpoznané zvuky („potlesk“, „smích“, „motor“)
                labels = sound_labels_in(query_text)
                if labels:
                    for mid, segs in sound_hits_by_label(conn, labels, cand_set).items():
                        ev.add_whole(mid, 0.75)
                        match_reasons[mid].add("Zvuk: " + ", ".join(sorted({s["label"] for s in segs})))
                        video_hits[mid].extend(segment_hits_as_timestamps(segs))

            # --- 2. Vizuální AI vyhledávání (SigLIP 2 nad fotkami i 1FPS snímky videí) ---
            best_vis: Dict[int, float] = {}
            if mode in ("all", "visual"):
                q_vec = self._encode_query_text(query_text)
                if q_vec is not None:
                    visual_active = True
                    mock = self.visual_store.model_name == "mock-vision-64d"
                    best_vis, vis_hits = self._visual_hits(
                        conn, q_vec, candidate_ids, min_sim=0.10 if mock else VISUAL_MIN_SIM,
                        rel_cut=0.0 if mock else VISUAL_REL_CUT,
                    )
                    for mid, hits in vis_hits.items():
                        video_hits[mid].extend(hits)
                    for mid in best_vis:
                        match_reasons[mid].add("Vizuální AI")
                    if mode == "visual":
                        scores.update(best_vis)

            # --- 3. Spojení: textové důkazy + obraz. Bez stropu 1,0, aby nejlepší shody neskončily remízou ---
            if mode == "all":
                total = ev.total()
                top = max(0.20, max(best_vis.values(), default=0.0))
                for mid in set(np.flatnonzero(ev.include & (total > 0)).tolist()) | set(best_vis):
                    vis = min(0.95, 0.85 * best_vis.get(mid, 0.0) / top)
                    txt = float(total[mid])
                    scores[mid] = max(txt + 0.35 * vis, vis + 0.35 * txt)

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
        if sq.hide_duplicates:
            scores, match_reasons, video_hits = self._dedup_ranked(conn, scores, match_reasons, video_hits)
        self._rank_cache_put(rank_key, (scores, match_reasons, video_hits, mode, query_text, visual_active))
        return self._build_results(sq, conn, scores, match_reasons, video_hits, mode, query_text, visual_active)

    RANK_CACHE_TTL_SEC = 180.0
    RANK_CACHE_MAX = 8

    def _rank_key(self, sq: SearchQuery) -> str:
        # Stránka (limit/offset) ani průběžně rostoucí počet vektorů do klíče nepatří:
        # první stránka (offset=0) se vždy počítá čerstvě a posouvání stránky (offset>0) během indexace zůstane plynulé.
        return repr(replace(sq, limit=0, offset=0))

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
        sort_mode = (sq.sort or "relevance").lower().strip()
        if sq.hide_duplicates:
            if sort_mode == "oldest":
                order_sql = "CASE WHEN taken_at IS NULL OR taken_at = '' THEN '9999-99-99' ELSE taken_at END ASC, id ASC"
            elif sort_mode == "largest":
                order_sql = "file_size DESC, COALESCE(taken_at, '') DESC, id DESC"
            else:
                order_sql = "COALESCE(taken_at, '') DESC, id DESC"

            rows = conn.execute(
                f"""
                WITH dedup AS (
                    SELECT
                        m.id, m.source_id, m.rel_path, m.folder, m.filename, m.media_type, m.file_size,
                        m.width, m.height, m.duration_sec, m.fps, m.taken_at, m.camera_model,
                        m.city, m.country, m.ocr_text, m.thumb_rel_path,
                        ROW_NUMBER() OVER (
                            PARTITION BY {DEDUP_KEY_SQL}
                            ORDER BY {DEDUP_REP_ORDER_SQL}
                        ) AS _rn
                    FROM media_files m
                    WHERE {where_sql}
                )
                SELECT
                    id, source_id, rel_path, folder, filename, media_type, file_size,
                    width, height, duration_sec, fps, taken_at, camera_model,
                    city, country, ocr_text, thumb_rel_path,
                    COUNT(*) OVER () AS _total_count
                FROM dedup
                WHERE _rn = 1
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                tuple(params) + (int(sq.limit), int(sq.offset)),
            ).fetchall()
            if rows:
                total_count = int(rows[0]["_total_count"])
            elif sq.offset > 0:
                total_count = int(
                    conn.execute(
                        f"SELECT COUNT(DISTINCT {DEDUP_KEY_SQL}) FROM media_files m WHERE {where_sql}",
                        tuple(params),
                    ).fetchone()[0]
                )
            else:
                total_count = 0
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
        else:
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
            if video_page_ids and sq.detail != "ids"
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
        if sq.detail == "ids":
            return {
                "total": total_count, "limit": sq.limit, "offset": sq.offset, "mode": mode, "query": query_text,
                "visual_active": visual_active, "view": view, "items": [{"id": e[0]} for e in page],
            }

        page_objects: Dict[int, List[str]] = defaultdict(list)
        page_persons: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        if view != "shots":
            quality = media_quality_map(conn, page_ids)
        shot_secs = seconds_map(conn, sorted({e[0] for e in page if e[1] is not None})) if view == "shots" else {}
        if page_ids and sq.detail == "full":
            for start in range(0, len(page_ids), 500):
                sub_ids = page_ids[start : start + 500]
                ph = ",".join("?" for _ in sub_ids)
                for dr in conn.execute(
                    f"""
                    SELECT media_id, label_cs, MAX(confidence) AS conf
                    FROM detections d
                    WHERE media_id IN ({ph})
                      AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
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
                    "score": round(min(1.0, float(sc)), 4) if (query_text or shot is not None) else None,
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
        fi = self._frames(conn)
        ids = np.asarray(candidate_ids, dtype=np.int64)
        if not ids.size or not fi.media.size:
            return empty
        ok = np.zeros(int(max(ids.max(), fi.media.max())) + 2, dtype=bool)
        ok[ids] = True
        ok[-1] = False
        # Bez samotné předlohy a jejího okolí (ani duplicitních kopií téhož souboru)
        if sq.hide_duplicates:
            own_ids = self.db._dup_media_ids(conn, [int(media_id)])
            own = np.isin(fi.media, list(own_ids)) if len(own_ids) > 1 else (fi.media == int(media_id))
        else:
            own = fi.media == int(media_id)
        if ref_ts is not None:
            own &= np.isnan(fi.ts) | (np.abs(fi.ts - ref_ts) <= 6.0)
        allowed = np.flatnonzero(ok[fi.media] & ~own)
        idx, sc = self.visual_store.search(q_vec, allowed_indices=allowed, top_k=4000, min_score=-1.0)
        if sc.size == 0:
            return empty
        # Práh relativně k nejlepší shodě
        n_keep = max(40, int(np.count_nonzero(sc >= 0.5 * float(sc[0]))))
        idx, sc = idx[:n_keep], sc[:n_keep]
        thumbs = self._thumbs_for_frames(conn, fi.frame[idx].tolist())
        scores: Dict[int, float] = {}
        reasons: Dict[int, set] = defaultdict(set)
        video_hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for e_idx, raw in zip(idx.tolist(), sc.tolist()):
            mid, frame_id = int(fi.media[e_idx]), int(fi.frame[e_idx])
            scores[mid] = max(scores.get(mid, 0.0), float(raw))
            reasons[mid].add("Podobný záběr")
            if frame_id >= 0:
                video_hits[mid].append({"timestamp_sec": float(fi.ts[e_idx]), "thumb_rel_path": thumbs.get(frame_id),
                                        "score": float(raw)})
        if not scores:
            return empty
        if sq.hide_duplicates:
            scores, reasons, video_hits = self._dedup_ranked(conn, scores, reasons, video_hits)
        sq.sort = "relevance"
        res = self._build_results(sq, conn, scores, reasons, video_hits, "similar", "podobné", True, semantic=True)
        res["query"] = ""
        res["reference"] = {"media_id": int(media_id), "at_sec": ref_ts}
        return res
