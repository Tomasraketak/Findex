"""
Lokální SQLite (+ FTS5) databáze pro Findex na interním SSD.

Uchovává:
- ``media_files``: soubory (výhradně relativní cesty, velikost, mtime, rozlišení, EXIF, GPS, město/stát, OCR, WebP náhled)
- ``video_frames``: 1FPS snímky videí s přesným časem, sdíleným náhledem scény a indexem vektoru
- ``detections``: rozpoznané objekty/štítky (EN + CZ + confidence + bbox) na fotkách i 1FPS snímcích
- ``persons`` & ``faces``: detekované obličeje, WebP výřezy, 512D embedding index a shluky osob
- ``duplicate_groups`` & ``duplicate_items``: read-only skupiny duplicitních fotek pro offline prohlížení
- ``media_fts``: SQLite FTS5 fulltextový index (diakriticky tolerantní ``unicode61 remove_diacritics 2``)
"""

from __future__ import annotations

import csv
import datetime
import json
import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from findex.czech import fold, fts_variants
from findex.origin import ORIGINS, register_sql as register_origin_sql
from findex.place_names import place_labels

SCHEMA_VERSION = 1

logger = logging.getLogger(__name__)

# Shoda vlastního předmětu je „aktivní“ (hledatelná), když ji uživatel potvrdil,
# nebo ji model našel s jistotou nad automatickým prahem a uživatel ji neodmítl.
# Očekává aliasy ``cm`` (custom_object_matches) a ``o`` (custom_objects).
ACTIVE_MATCH_SQL = (
    "(cm.decision = 'confirmed' OR (cm.decision IS NULL AND o.thr_auto IS NOT NULL AND cm.score >= o.thr_auto))"
)

# Klíč totožného obsahu pro skrytí duplicit ve vyhledávání, na mapě a v albech (alias tabulky ``media_files`` je ``m``):
# 1) částečný BLAKE2b hash (velikost + začátek a konec souboru),
# 2) stejný pevný odkaz (file_key),
# 3) stejná skupina z tabulky duplicate_items (i u starších videí bez hashe),
# 4) jinak samotné ID (unikátní soubor).
DEDUP_KEY_SQL = (
    "COALESCE("
    "NULLIF(m.content_hash, ''), "
    "CASE WHEN m.file_key IS NOT NULL AND m.file_key != '' THEN 'k:' || m.file_key END, "
    "(SELECT 'g:' || MIN(di.group_id) FROM duplicate_items di WHERE di.media_id = m.id), "
    "'id:' || m.id"
    ")"
)

# Pořadí výběru nejlepší kopie ze skupiny duplicit:
# vlastní záběr z foťáku/telefonu před přijatým/staženým → přesná GPS → jakákoli GPS → existující náhled → nejnižší ID.
DEDUP_REP_ORDER_SQL = (
    "(media_origin(m.filename, m.folder, m.camera_model, m.media_type) = 'camera') DESC, "
    "(m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL AND NOT (m.gps_lat = 0 AND m.gps_lon = 0)) DESC, "
    "(COALESCE(m.gps_source, '') IN ('exif', 'sidecar', 'gopro', 'phone', 'manual')) DESC, "
    "(m.thumb_rel_path IS NOT NULL AND m.thumb_rel_path != '') DESC, "
    "m.id ASC"
)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL DEFAULT 1,
    rel_path TEXT NOT NULL,
    folder TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK(media_type IN ('photo', 'video')),
    file_size INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0,
    width INTEGER,
    height INTEGER,
    duration_sec REAL,
    fps REAL,
    taken_at TEXT,
    taken_at_source TEXT,
    camera_make TEXT,
    camera_model TEXT,
    gps_lat REAL,
    gps_lon REAL,
    city TEXT,
    admin1 TEXT,
    country_code TEXT,
    country TEXT,
    ocr_text TEXT NOT NULL DEFAULT '',
    exif_json TEXT NOT NULL DEFAULT '{}',
    thumb_rel_path TEXT,
    content_hash TEXT,
    embedding_idx INTEGER,
    indexed_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    error_msg TEXT,
    gps_source TEXT,
    gps_accuracy_m REAL,
    gps_note TEXT,
    tz_offset_min INTEGER,
    UNIQUE(source_id, rel_path)
);

CREATE INDEX IF NOT EXISTS idx_media_type ON media_files(media_type);
CREATE INDEX IF NOT EXISTS idx_media_taken_at ON media_files(taken_at);
CREATE INDEX IF NOT EXISTS idx_media_folder ON media_files(folder);
CREATE INDEX IF NOT EXISTS idx_media_file_size ON media_files(file_size);
CREATE INDEX IF NOT EXISTS idx_media_city ON media_files(city);
CREATE INDEX IF NOT EXISTS idx_media_country ON media_files(country);
CREATE INDEX IF NOT EXISTS idx_media_camera ON media_files(camera_model);
CREATE INDEX IF NOT EXISTS idx_media_embedding ON media_files(embedding_idx);
CREATE INDEX IF NOT EXISTS idx_media_dup_key ON media_files(media_type, file_size, width, height);
CREATE INDEX IF NOT EXISTS idx_media_hash ON media_files(content_hash);
CREATE INDEX IF NOT EXISTS idx_media_status ON media_files(status);
CREATE INDEX IF NOT EXISTS idx_media_status_taken ON media_files(status, taken_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_media_gps ON media_files(status, taken_at DESC) WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL;

CREATE TABLE IF NOT EXISTS video_frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL,
    end_timestamp_sec REAL NOT NULL,
    thumb_rel_path TEXT,
    scene_rep_frame_id INTEGER,
    embedding_idx INTEGER,
    ocr_text TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_vframes_media ON video_frames(media_id, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_vframes_embedding ON video_frames(embedding_idx);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    frame_id INTEGER REFERENCES video_frames(id) ON DELETE CASCADE,
    timestamp_sec REAL,
    label_en TEXT NOT NULL,
    label_cs TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_det_media ON detections(media_id);
CREATE INDEX IF NOT EXISTS idx_det_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_det_label_en ON detections(label_en);
CREATE INDEX IF NOT EXISTS idx_det_label_cs ON detections(label_cs);
CREATE INDEX IF NOT EXISTS idx_det_label_en_nc_media ON detections(label_en COLLATE NOCASE, media_id);
CREATE INDEX IF NOT EXISTS idx_det_label_cs_nc_media ON detections(label_cs COLLATE NOCASE, media_id);

CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    is_named INTEGER NOT NULL DEFAULT 0,
    is_hidden INTEGER NOT NULL DEFAULT 0,
    cover_face_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_persons_hidden ON persons(is_hidden);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    frame_id INTEGER REFERENCES video_frames(id) ON DELETE CASCADE,
    timestamp_sec REAL,
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    det_score REAL NOT NULL DEFAULT 0.0,
    bbox_json TEXT NOT NULL DEFAULT '[]',
    crop_rel_path TEXT,
    embedding_idx INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_faces_media ON faces(media_id);
CREATE INDEX IF NOT EXISTS idx_faces_frame ON faces(frame_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_person_media ON faces(person_id, media_id);
CREATE INDEX IF NOT EXISTS idx_faces_media_person ON faces(media_id, person_id);
CREATE INDEX IF NOT EXISTS idx_faces_embedding ON faces(embedding_idx);

-- Ruční opravy: uživatel označil, že na daném obličeji konkrétní osoba NENÍ (příští shlukování ji tam nevrátí)
CREATE TABLE IF NOT EXISTS face_rejections (
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (face_id, person_id)
);

CREATE INDEX IF NOT EXISTS idx_face_rej_person ON face_rejections(person_id);

CREATE TABLE IF NOT EXISTS duplicate_groups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_key TEXT NOT NULL,
    match_level TEXT NOT NULL CHECK(match_level IN ('exact_binary', 'metadata_size')),
    file_size INTEGER NOT NULL,
    item_count INTEGER NOT NULL,
    wasted_bytes INTEGER NOT NULL,
    taken_at TEXT,
    width INTEGER,
    height INTEGER,
    camera_model TEXT,
    content_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dupg_wasted ON duplicate_groups(wasted_bytes DESC);
CREATE INDEX IF NOT EXISTS idx_dupg_level ON duplicate_groups(match_level);

CREATE TABLE IF NOT EXISTS duplicate_items (
    group_id INTEGER NOT NULL REFERENCES duplicate_groups(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    PRIMARY KEY (group_id, media_id)
);

CREATE INDEX IF NOT EXISTS idx_dupi_media ON duplicate_items(media_id);

-- Vlastní předměty naučené uživatelem („tohle je moje raketa“)
CREATE TABLE IF NOT EXISTS custom_objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL,
    sensitivity INTEGER NOT NULL DEFAULT 0,
    bg_median REAL,
    bg_mad REAL,
    loo_score REAL,
    thr_auto REAL,
    thr_review REAL,
    last_scan_at TEXT,
    scanned_units INTEGER NOT NULL DEFAULT 0,
    needs_scan INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS custom_object_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER NOT NULL REFERENCES custom_objects(id) ON DELETE CASCADE,
    media_id INTEGER REFERENCES media_files(id) ON DELETE SET NULL,
    frame_id INTEGER REFERENCES video_frames(id) ON DELETE SET NULL,
    timestamp_sec REAL,
    bbox_json TEXT NOT NULL,
    is_negative INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'manual',
    seen_as TEXT NOT NULL DEFAULT '',
    aspect REAL,
    crop_rel_path TEXT,
    model_name TEXT NOT NULL DEFAULT '',
    vectors BLOB,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_coex_object ON custom_object_examples(object_id, is_negative);

CREATE TABLE IF NOT EXISTS custom_object_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER NOT NULL REFERENCES custom_objects(id) ON DELETE CASCADE,
    unit_key TEXT NOT NULL,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    frame_id INTEGER REFERENCES video_frames(id) ON DELETE CASCADE,
    timestamp_sec REAL,
    end_timestamp_sec REAL,
    bbox_json TEXT NOT NULL DEFAULT '[]',
    score REAL NOT NULL,
    decision TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(object_id, unit_key)
);

CREATE INDEX IF NOT EXISTS idx_comatch_obj_score ON custom_object_matches(object_id, score DESC);
CREATE INDEX IF NOT EXISTS idx_comatch_media ON custom_object_matches(media_id);

-- YOLO detekce, které uživatel opravil (např. „ovladač“ je ve skutečnosti senzor)
CREATE TABLE IF NOT EXISTS custom_detection_overrides (
    detection_id INTEGER PRIMARY KEY REFERENCES detections(id) ON DELETE CASCADE,
    object_id INTEGER NOT NULL REFERENCES custom_objects(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_codo_object ON custom_detection_overrides(object_id);

-- Mezipaměť vektorů výřezů (oblastí) fotek a scén videí pro hledání vlastních předmětů
CREATE TABLE IF NOT EXISTS region_units (
    unit_key TEXT PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    frame_id INTEGER REFERENCES video_frames(id) ON DELETE CASCADE,
    media_sig TEXT NOT NULL,
    from_original INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS region_vectors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_key TEXT NOT NULL REFERENCES region_units(unit_key) ON DELETE CASCADE,
    bbox_json TEXT NOT NULL,
    embedding_idx INTEGER NOT NULL,
    -- NULL = společná mřížka; jinak jemné výřezy dohledané pro konkrétní předmět
    object_id INTEGER REFERENCES custom_objects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_regvec_unit ON region_vectors(unit_key);

CREATE TABLE IF NOT EXISTS media_ai_text (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    caption TEXT NOT NULL DEFAULT '',
    caption_model TEXT,
    caption_at TEXT,
    caption_error TEXT,
    transcript TEXT NOT NULL DEFAULT '',
    transcript_json TEXT NOT NULL DEFAULT '[]',
    transcript_model TEXT,
    transcript_at TEXT,
    transcript_error TEXT,
    has_audio INTEGER
);

CREATE TABLE IF NOT EXISTS frame_captions (
    frame_id INTEGER PRIMARY KEY REFERENCES video_frames(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    timestamp_sec REAL NOT NULL,
    end_timestamp_sec REAL,
    caption TEXT NOT NULL,
    model TEXT
);

CREATE INDEX IF NOT EXISTS idx_fcap_media ON frame_captions(media_id, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_media_latlon ON media_files(gps_lat, gps_lon);

-- Projekty střihu: vybrané záběry (video + in/out) v pořadí, export do střihového programu
CREATE TABLE IF NOT EXISTS clip_projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clip_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES clip_projects(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    in_sec REAL NOT NULL DEFAULT 0,
    out_sec REAL,
    position INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clip_items_project ON clip_items(project_id, position);

-- Historie úprav projektu (Ctrl+Z / Ctrl+Y): snímek stavu před změnou
CREATE TABLE IF NOT EXISTS clip_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES clip_projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL DEFAULT 'undo',
    label TEXT NOT NULL DEFAULT '',
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clip_history ON clip_history(project_id, kind, id);

-- Analýza záběrů: kvalita (ostrost, expozice, stabilita), pohyb a nejlepší momenty
CREATE TABLE IF NOT EXISTS media_analysis (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    quality REAL,
    sharpness REAL,
    exposure REAL,
    stability REAL,
    activity REAL,
    flags TEXT NOT NULL DEFAULT '',
    shot_type TEXT,
    highlights_json TEXT,
    audio_done INTEGER NOT NULL DEFAULT 0,
    audio_model TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    analyzed_at TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_analysis_quality ON media_analysis(quality);

-- Hodnoty po sekundách videa (pro nejlepší momenty a kvalitu konkrétního záběru)
CREATE TABLE IF NOT EXISTS video_seconds (
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    t_sec REAL NOT NULL,
    sharpness REAL,
    brightness REAL,
    clip_hi REAL,
    clip_lo REAL,
    motion REAL,
    shake REAL,
    loudness REAL,
    PRIMARY KEY (media_id, t_sec)
) WITHOUT ROWID;

-- Zvuk ve videích: úseky s vektorem (CLAP) a rozpoznanými zvuky
CREATE TABLE IF NOT EXISTS audio_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    loudness_db REAL,
    embedding_idx INTEGER,
    labels TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audio_seg_media ON audio_segments(media_id, start_sec);

-- Poloha: importované trasy (GPX, historie polohy Google, KML) — body v UTC (unix sekundy)
CREATE TABLE IF NOT EXISTS geo_tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    imported_at TEXT NOT NULL,
    point_count INTEGER NOT NULL DEFAULT 0,
    t_from REAL,
    t_to REAL
);
CREATE TABLE IF NOT EXISTS geo_track_points (
    track_id INTEGER NOT NULL REFERENCES geo_tracks(id) ON DELETE CASCADE,
    t_utc REAL NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    acc_m REAL
);
CREATE INDEX IF NOT EXISTS idx_geo_track_points_t ON geo_track_points(t_utc);
-- Poloha: co už bylo u souboru dohledáno navíc (sidecar .xmp/.srt/.xml, GoPro telemetrie, čas videa)
CREATE TABLE IF NOT EXISTS media_geo_probe (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    mtime REAL,
    probed_at TEXT NOT NULL,
    gps_state TEXT  -- proč soubor polohu nemá: found / wiped / empty / none / error
);

-- Akce: automaticky seskupené fotky a videa podle času a místa
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    custom_name INTEGER NOT NULL DEFAULT 0,
    manual_merged INTEGER NOT NULL DEFAULT 0,
    dismissed INTEGER NOT NULL DEFAULT 0,
    start_at TEXT,
    end_at TEXT,
    city TEXT,
    country TEXT,
    cover_media_id INTEGER,
    media_count INTEGER NOT NULL DEFAULT 0,
    photo_count INTEGER NOT NULL DEFAULT 0,
    video_count INTEGER NOT NULL DEFAULT 0,
    video_sec REAL NOT NULL DEFAULT 0,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS event_media (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_event_media_event ON event_media(event_id);
CREATE TABLE IF NOT EXISTS event_dismissed_media (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    event_id INTEGER REFERENCES events(id) ON DELETE CASCADE,
    dismissed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_dismissed_event ON event_dismissed_media(event_id);

-- Kolekce (oblíbené, B-roll knihovna…) — celé soubory nebo jen úsek videa
CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS collection_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
    in_sec REAL,
    out_sec REAL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_collection_items ON collection_items(collection_id, id);
CREATE INDEX IF NOT EXISTS idx_collection_items_media ON collection_items(media_id);

-- Uložená hledání (parametry hledání jako JSON)
CREATE TABLE IF NOT EXISTS saved_searches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    params_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS media_fts USING fts5(
    media_id UNINDEXED,
    filename,
    rel_path,
    folder,
    city,
    country,
    camera_model,
    ocr_text,
    objects_text,
    persons_text,
    ai_text,
    path_words,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


STOPWORDS = frozenset(
    "a i o u v ve na do z ze s se k ke po pod nad pro při pri za od je jsou byl byla to ten ta ty tu tam "
    "kde jak co který která které ktery ktera ktere nebo ale než nez mezi před pred přes pres u "
    "the of in on at and with a an to from by".split()
)


def build_safe_fts_query(raw_query: str, columns: Optional[Sequence[str]] = None, stem: bool = True) -> str:
    """
    Bezpečně převede uživatelský text na FTS5 dotaz s prefixovým vyhledáváním,
    který nikdy nespadne na speciálních znacích (uvozovky, lomítka, pomlčky, dvojtečky).
    """
    tokens = re.findall(r"[\w]+", raw_query or "", flags=re.UNICODE)
    tokens = [t.strip("_") for t in tokens if t.strip("_")]
    if not tokens:
        return ""
    # „pes NA pláži“: předložky a spojky by jako povinná slova (AND) shodu jen kazily
    content = [t for t in tokens if t.lower() not in STOPWORDS]
    if content:
        tokens = content
    # Prefix match (`token*`) u slov >= 2 znaky umožňuje hledat i začátky slov; skloňování řeší varianty kmene
    expr_parts: List[str] = []
    for tok in tokens[:16]:
        terms = fts_terms(tok, stem=stem)
        if not terms:
            continue
        expr = terms[0] if len(terms) == 1 else f"({' OR '.join(terms)})"
        if columns:
            expr = f"{{{' '.join(columns)}}} : {expr}"
        expr_parts.append(f"({expr})" if columns else expr)
    return " AND ".join(expr_parts)


def fts_terms(token: str, stem: bool = True) -> List[str]:
    """Jedno slovo dotazu jako výrazy FTS5 (varianty se spojují přes OR)."""
    tok = (token or "").replace('"', "")
    if not tok:
        return []
    if not stem:
        return [f'"{tok}"*' if len(tok) >= 2 else f'"{tok}"']
    prefixes, exact = fts_variants(tok)
    return [f'"{p}"*' for p in prefixes] + [f'"{e}"' for e in exact]


def _split_word(seg: str) -> str:
    """camelCase a čísla přilepená ke slovům → mezery (Unicode, i s diakritikou)."""
    out: List[str] = []
    prev = ""
    for ch in seg:
        if prev and (
            (prev.islower() and ch.isupper())
            or (prev.isalpha() and ch.isdigit())
            or (prev.isdigit() and ch.isalpha())
        ):
            out.append(" ")
        out.append(ch)
        prev = ch
    return "".join(out)


def path_words(alias: str, folder: str, filename: str) -> str:
    """
    Slova z cesty pro hledání: ``Rakety/Daidalos/Motor/Zážeh_1/IMG_0042.jpg`` →
    „Rakety Daidalos Motor Zážeh 1 IMG 0042“ (+ alias zdroje). Rozdělí lomítka, podtržítka,
    pomlčky, tečky, camelCase („StatickyTest“) i čísla přilepená ke slovům („zazeh2“).
    """
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    parts: List[str] = []
    for chunk in (alias, folder.replace("\\", "/"), stem):
        for seg in re.split(r"[/\\_\-.,;+()\[\]{}]+", chunk or ""):
            seg = seg.strip()
            if not seg:
                continue
            seg = _split_word(seg)
            parts.append(seg)
    return " ".join(parts)


def format_bytes_human(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def format_time_mmss(seconds: Optional[float]) -> str:
    if seconds is None:
        return "00:00"
    total = max(0, int(round(float(seconds))))
    s = total % 60
    m = (total // 60) % 60
    h = total // 3600
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@lru_cache(maxsize=8192)
def _fold_sql(text: Any) -> str:
    return fold(str(text)) if text is not None else ""


class FindexDB:
    """Vláknově bezpečný wrapper nad SQLite + FTS5 databází Findexu."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        # Aliasy zdrojů (z configu) — jdou do fulltextu, aby šlo hledat i podle názvu disku
        self.source_aliases: Dict[int, str] = {}
        self.segment_fts = False
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA wal_autocheckpoint = 2000;")
            # Rychlé čtení při nízké RAM: 16 MB na vlákno + 1 GB sdílený mmap přes OS page cache
            conn.execute("PRAGMA cache_size = -16384;")
            conn.execute("PRAGMA mmap_size = 1073741824;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            # LOWER() v SQLite umí jen ASCII: „česko“ ani „cesko“ by nenašlo „Česko“
            conn.create_function("fold", 1, _fold_sql, deterministic=True)
            register_origin_sql(conn)
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def checkpoint_and_close(self) -> None:
        """Při čistém vypnutí serveru sloučí WAL žurnál do hlavní DB (zmenší -wal na SSD) a zavře spojení."""
        try:
            with self._write_lock:
                conn = self._get_conn()
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        self.close()

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._get_conn()
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT OR IGNORE INTO index_meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.commit()
            self._migrate(conn)

    @staticmethod
    def _columns(conn: sqlite3.Connection, table: str) -> List[str]:
        return [str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]

    def _rebuild_media_files_with_source(self, conn: sqlite3.Connection) -> None:
        """
        Starší databáze měla ``rel_path UNIQUE`` (jeden archiv). Pro víc zdrojů musí být unikátní
        dvojice (zdroj, cesta) — SQLite neumí změnit omezení, tabulka se proto bezpečně přestaví.
        Id souborů zůstávají, takže všechny navázané tabulky (snímky, obličeje, předměty…) sedí dál.
        """
        m = re.search(r"CREATE TABLE IF NOT EXISTS media_files \((.*?)\n\);", SCHEMA_SQL, flags=re.S)
        assert m is not None
        old_cols = self._columns(conn, "media_files")
        conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            conn.execute("BEGIN")
            conn.execute("DROP TABLE IF EXISTS media_files__new")
            conn.execute(f"CREATE TABLE media_files__new ({m.group(1)}\n)")
            new_cols = set(self._columns(conn, "media_files__new"))
            cols = ", ".join(c for c in old_cols if c in new_cols)
            conn.execute(f"INSERT INTO media_files__new ({cols}, source_id) SELECT {cols}, 1 FROM media_files")
            conn.execute("DROP TABLE media_files")
            conn.execute("ALTER TABLE media_files__new RENAME TO media_files")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)  # znovu indexy nad media_files
        conn.commit()

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Doplní sloupce, které přibyly v novějších verzích (databáze uživatele se nemaže)."""
        if "source_id" not in self._columns(conn, "media_files"):
            self._rebuild_media_files_with_source(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_media_source ON media_files(source_id, folder)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_media_status_taken ON media_files(status, taken_at DESC, id DESC)")
        # Starší databáze měly pod stejným jménem obyčejný index (gps_lat, gps_lon) — CREATE … IF NOT EXISTS
        # by ho nechal a částečný index pro mapu (jen fotky s polohou, řazené podle data) by nikdy nevznikl.
        gps_idx = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_media_gps'").fetchone()
        if gps_idx is not None and "WHERE" not in str(gps_idx[0] or "").upper():
            conn.execute("DROP INDEX idx_media_gps")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_media_gps ON media_files(status, taken_at DESC) "
            "WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_media_latlon ON media_files(gps_lat, gps_lon)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_person_media ON faces(person_id, media_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_media_person ON faces(media_id, person_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_det_label_en_nc_media ON detections(label_en COLLATE NOCASE, media_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_det_label_cs_nc_media ON detections(label_cs COLLATE NOCASE, media_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_comatch_obj_media ON custom_object_matches(object_id, media_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_shot_type ON media_analysis(shot_type, media_id) WHERE shot_type IS NOT NULL")
        added = {
            "custom_object_examples": [("vec_dim", "INTEGER")],
            "media_files": [("gps_source", "TEXT"), ("gps_accuracy_m", "REAL"), ("gps_note", "TEXT"),
                            ("tz_offset_min", "INTEGER"),
                            ("file_key", "TEXT")],  # disk:číslo souboru — stejné = propojené pevným odkazem
            "media_geo_probe": [("gps_state", "TEXT")],
            "custom_objects": [("learn_json", "TEXT")],
            "clip_projects": [("music_path", "TEXT"), ("music_offset", "REAL"), ("music_volume", "REAL"),
                              ("audio_mode", "TEXT"), ("music_beats_json", "TEXT"),
                              ("settings_json", "TEXT"), ("overlays_json", "TEXT"), ("voiceovers_json", "TEXT")],
            "clip_items": [("effects_json", "TEXT")],
            "events": [("manual_merged", "INTEGER NOT NULL DEFAULT 0"), ("dismissed", "INTEGER NOT NULL DEFAULT 0")],
        }
        for table, cols in added.items():
            have = self._columns(conn, table)
            for name, decl in cols:
                if name not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        # Poloha přečtená ze souboru (starší databáze zdroj polohy neukládaly)
        conn.execute(
            "UPDATE media_files SET gps_source = 'exif' WHERE gps_source IS NULL AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL"
        )
        conn.commit()
        if "path_words" not in self._columns(conn, "media_fts"):
            # Fulltext dostal nové sloupce (AI popisy, slova z cesty) — vytvořit znovu a naplnit
            conn.execute("DROP TABLE IF EXISTS media_fts")
            conn.executescript(SCHEMA_SQL)
            conn.commit()
            self.rebuild_all_fts()
        self._align_fts_rowids(conn)
        # „Tohle není obličej“ — sloupec a tabulky pro ruční opravy a učení (okamžité, bez přepisu tabulky)
        from findex.face_quality import ensure_schema as _ensure_face_quality

        _ensure_face_quality(self)
        # Série a téměř stejné fotky (počítají se z hotových vektorů)
        from findex.series import ensure_schema as _ensure_series

        _ensure_series(conn)
        # Fulltext úseků videí (popisy scén, věty řeči) — naplní se z hotových dat, nic se nepřeindexovává
        from findex.segments import ensure_segment_index

        try:
            self.segment_fts = ensure_segment_index(conn, self.get_meta, self.set_meta)
        except sqlite3.Error:
            logger.exception("Fulltext úseků videí nejde připravit")
            conn.rollback()
            self.segment_fts = False


    @staticmethod
    def _align_fts_rowids(conn: sqlite3.Connection) -> None:
        """
        Řádky fulltextu mají ``rowid`` = id média. ``media_id`` ve FTS5 nemá index, takže mazání podle něj
        procházelo pro každý soubor celou tabulku. Starší databáze se tu jednou přerovnají (bez nové indexace).
        """
        if conn.execute("SELECT 1 FROM media_fts WHERE rowid <> media_id LIMIT 1").fetchone() is None:
            return
        cols = ("media_id, filename, rel_path, folder, city, country, camera_model, ocr_text, objects_text, "
                "persons_text, ai_text, path_words")
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(f"CREATE TEMP TABLE _fts_copy AS SELECT {cols} FROM media_fts GROUP BY media_id")
            conn.execute("DELETE FROM media_fts")
            conn.execute(f"INSERT INTO media_fts(rowid, {cols}) SELECT media_id, {cols} FROM _fts_copy")
            conn.execute("DROP TABLE _fts_copy")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._get_conn()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    # --- Metadata klíče ---

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO index_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._get_conn().execute(
            "SELECT value FROM index_meta WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else default

    # --- Inkrementální indexace ---

    def get_indexed_signature_map(self, source_id: int = 1) -> Dict[str, Tuple[int, int, float, str]]:
        """Vrátí mapu ``rel_path -> (id, file_size, mtime, status)`` jednoho zdroje pro přeskočení nezměněných souborů."""
        rows = self._get_conn().execute(
            "SELECT id, rel_path, file_size, mtime, status FROM media_files WHERE source_id = ?", (int(source_id),)
        ).fetchall()
        return {
            str(r["rel_path"]): (int(r["id"]), int(r["file_size"]), float(r["mtime"]), str(r["status"]))
            for r in rows
        }

    def relink_media(self, media_id: int, rel_path: str, folder: str, filename: str, mtime: float) -> None:
        """Soubor se jen přesunul / přejmenoval — přepsat cestu, AI výsledky zůstávají (žádná nová indexace)."""
        self.relink_media_batch([(int(media_id), rel_path, folder, filename, float(mtime))])

    def relink_media_batch(self, updates: Sequence[Tuple[int, str, str, str, float]]) -> int:
        """Dávkově přepojí přesunuté soubory v jedné transakci (rychlé a bezpečné i pro tisíce souborů)."""
        if not updates:
            return 0
        mids: List[int] = []
        with self.transaction() as conn:
            for mid, rel_path, folder, filename, mtime in updates:
                conn.execute(
                    "UPDATE media_files SET rel_path = ?, folder = ?, filename = ?, mtime = ? WHERE id = ?",
                    (rel_path, folder, filename, float(mtime), int(mid)),
                )
                mids.append(int(mid))
        for i in range(0, len(mids), 500):
            self.sync_fts_for_media_ids(mids[i : i + 500])
        return len(mids)

    @staticmethod
    def _media_richness(conn: sqlite3.Connection, media_id: int) -> Tuple[int, int, int, int, int]:
        """Skóre „bohatosti“ záznamu při řešení kolize překrytých zdrojů (přednost má hotový popis/přepis/analýza)."""
        row = conn.execute("SELECT status FROM media_files WHERE id = ?", (media_id,)).fetchone()
        is_ok = 1 if (row and row["status"] == "ok") else 0
        ai = conn.execute(
            "SELECT caption, transcript FROM media_ai_text WHERE media_id = ?", (media_id,)
        ).fetchone()
        has_cap = 1 if (ai and str(ai["caption"] or "").strip()) else 0
        has_tr = 1 if (ai and str(ai["transcript"] or "").strip()) else 0
        an = conn.execute(
            "SELECT 1 FROM media_analysis WHERE media_id = ? AND analyzed_at IS NOT NULL", (media_id,)
        ).fetchone()
        has_an = 1 if an else 0
        faces_n = int(conn.execute("SELECT COUNT(*) FROM faces WHERE media_id = ?", (media_id,)).fetchone()[0])
        return (is_ok, has_cap + has_tr, has_an, faces_n, -int(media_id))

    def adopt_source_media(
        self,
        from_source_id: int,
        to_source_id: int,
        prefix: str,
    ) -> Dict[str, int]:
        """
        Převede již zaindexovaná média ze zdroje ``from_source_id`` pod nadřazený zdroj ``to_source_id``
        předřazením relativního prefixu ``prefix`` (např. ``"Fotky/2024"``).

        Zachová všechna ``media_files.id``, tedy beze ztráty zůstanou:
        AI popisy, přepisy řeči (Whisper), hodnocení záběrů, obličeje/osoby, předměty,
        akce, kolekce, vlastní objekty, náhledy i embeddingy.
        """
        src_id = int(from_source_id)
        dst_id = int(to_source_id)
        clean_prefix = str(prefix or "").replace("\\", "/").strip("/")
        if src_id == dst_id and not clean_prefix:
            return {"moved": 0, "deduped": 0}

        moved_ids: List[int] = []
        deduped = 0

        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT id, rel_path, folder FROM media_files WHERE source_id = ? ORDER BY id ASC",
                (src_id,),
            ).fetchall()
            if not rows:
                if src_id != dst_id:
                    try:
                        conn.execute(
                            "UPDATE phone_imports SET source_id = ? WHERE source_id = ?",
                            (dst_id, src_id),
                        )
                    except sqlite3.OperationalError:
                        pass
                return {"moved": 0, "deduped": 0}

            existing_dst: Dict[str, int] = {}
            if src_id != dst_id:
                for er in conn.execute(
                    "SELECT id, rel_path FROM media_files WHERE source_id = ?",
                    (dst_id,),
                ).fetchall():
                    existing_dst[str(er["rel_path"])] = int(er["id"])

            plan: List[Tuple[int, str, str]] = []
            for r in rows:
                mid = int(r["id"])
                old_rel = str(r["rel_path"] or "").replace("\\", "/").lstrip("/")
                old_folder = str(r["folder"] or "").replace("\\", "/").strip("/")
                new_rel = f"{clean_prefix}/{old_rel}" if clean_prefix else old_rel
                new_folder = (
                    f"{clean_prefix}/{old_folder}"
                    if (clean_prefix and old_folder)
                    else (clean_prefix or old_folder)
                )

                if src_id != dst_id and new_rel in existing_dst:
                    other_id = existing_dst[new_rel]
                    if self._media_richness(conn, mid) > self._media_richness(conn, other_id):
                        conn.execute("DELETE FROM media_fts WHERE rowid = ?", (other_id,))
                        conn.execute("DELETE FROM media_files WHERE id = ?", (other_id,))
                        existing_dst[new_rel] = mid
                        plan.append((mid, new_rel, new_folder))
                    else:
                        conn.execute("DELETE FROM media_fts WHERE rowid = ?", (mid,))
                        conn.execute("DELETE FROM media_files WHERE id = ?", (mid,))
                    deduped += 1
                    continue

                plan.append((mid, new_rel, new_folder))

            if src_id == dst_id and plan:
                # Dvoukrokový přesun brání dočasné kolizi UNIQUE(source_id, rel_path) u vnořených cest
                conn.executemany(
                    "UPDATE media_files SET rel_path = ? WHERE id = ?",
                    [(f"__findex_mig_{mid}__/{new_rel}", mid) for mid, new_rel, _ in plan],
                )
                conn.executemany(
                    "UPDATE media_files SET rel_path = ?, folder = ? WHERE id = ?",
                    [(new_rel, new_folder, mid) for mid, new_rel, new_folder in plan],
                )
            elif plan:
                conn.executemany(
                    "UPDATE media_files SET source_id = ?, rel_path = ?, folder = ? WHERE id = ?",
                    [(dst_id, new_rel, new_folder, mid) for mid, new_rel, new_folder in plan],
                )

            moved_ids = [mid for mid, _, _ in plan]

            if src_id != dst_id:
                try:
                    conn.execute(
                        "UPDATE phone_imports SET source_id = ? WHERE source_id = ?",
                        (dst_id, src_id),
                    )
                except sqlite3.OperationalError:
                    pass

        for i in range(0, len(moved_ids), 500):
            self.sync_fts_for_media_ids(moved_ids[i : i + 500])

        return {"moved": len(moved_ids), "deduped": deduped}

    def set_source_aliases(self, sources: Iterable[Dict[str, Any]]) -> None:
        self.source_aliases = {int(s["id"]): str(s.get("alias") or "") for s in sources}

    def resync_fts_for_source(self, source_id: int) -> int:
        """Po přejmenování zdroje (alias je ve fulltextu)."""
        ids = [int(r[0]) for r in self._get_conn().execute(
            "SELECT id FROM media_files WHERE source_id = ? AND status = 'ok'", (int(source_id),)
        )]
        for i in range(0, len(ids), 500):
            self.sync_fts_for_media_ids(ids[i : i + 500])
        return len(ids)

    def source_counts(self) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for r in self._get_conn().execute(
            """
            SELECT source_id, COUNT(*) AS n,
                   SUM(CASE WHEN media_type = 'photo' THEN 1 ELSE 0 END) AS photos,
                   SUM(CASE WHEN media_type = 'video' THEN 1 ELSE 0 END) AS videos,
                   COALESCE(SUM(file_size), 0) AS bytes, MAX(indexed_at) AS last
            FROM media_files WHERE status = 'ok' GROUP BY source_id
            """
        ):
            out[int(r["source_id"])] = {
                "files": int(r["n"]), "photos": int(r["photos"] or 0), "videos": int(r["videos"] or 0),
                "size_human": format_bytes_human(int(r["bytes"] or 0)), "last_indexed_at": r["last"],
            }
        return out

    def delete_source_media(self, source_id: int) -> Dict[str, Any]:
        """Smaže z indexu všechno ze zdroje (originály na disku se nikdy nemažou). Vrátí náhledy k úklidu."""
        conn = self._get_conn()
        ids = [int(r["id"]) for r in conn.execute("SELECT id FROM media_files WHERE source_id = ?", (int(source_id),))]
        thumbs: List[str] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            thumbs += [str(r[0]) for r in conn.execute(f"SELECT thumb_rel_path FROM media_files WHERE id IN ({ph}) AND thumb_rel_path IS NOT NULL", chunk)]
            thumbs += [str(r[0]) for r in conn.execute(f"SELECT thumb_rel_path FROM video_frames WHERE media_id IN ({ph}) AND thumb_rel_path IS NOT NULL", chunk)]
        with self.transaction() as tx:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                tx.execute(f"DELETE FROM media_fts WHERE rowid IN ({ph})", chunk)
                tx.execute(f"DELETE FROM media_files WHERE id IN ({ph})", chunk)
        return {"deleted": len(ids), "thumbs": sorted(set(thumbs))}

    def delete_media_by_path(self, source_id: int, rel_path: str) -> List[str]:
        """Odebere z indexu jeden soubor (na disku nic nemaže). Vrátí jeho náhledy k úklidu."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT id, thumb_rel_path FROM media_files WHERE source_id = ? AND rel_path = ?", (int(source_id), rel_path)
        ).fetchone()
        if row is None:
            return []
        mid = int(row["id"])
        thumbs = [str(row["thumb_rel_path"])] if row["thumb_rel_path"] else []
        thumbs += [str(r[0]) for r in conn.execute(
            "SELECT thumb_rel_path FROM video_frames WHERE media_id = ? AND thumb_rel_path IS NOT NULL", (mid,))]
        with self.transaction() as tx:
            tx.execute("DELETE FROM media_fts WHERE rowid = ?", (mid,))
            tx.execute("DELETE FROM media_files WHERE id = ?", (mid,))
        return sorted(set(thumbs))

    def upsert_media(self, record: Dict[str, Any], conn: Optional[sqlite3.Connection] = None) -> int:
        """
        Vloží nebo aktualizuje záznam v ``media_files``.
        Pokud již soubor existoval (změněný soubor), vymaže jeho staré snímky/detekce/obličeje.
        """
        own_tx = conn is None
        if own_tx:
            with self.transaction() as tx_conn:
                return self.upsert_media(record, conn=tx_conn)

        assert conn is not None
        rel_path = str(record["rel_path"])
        source_id = int(record.get("source_id") or 1)
        existing = conn.execute(
            "SELECT id, gps_lat, gps_lon, gps_source, gps_accuracy_m, gps_note, city, admin1, country_code, country "
            "FROM media_files WHERE source_id = ? AND rel_path = ?",
            (source_id, rel_path),
        ).fetchone()
        has_gps = record.get("gps_lat") is not None and record.get("gps_lon") is not None
        if existing is not None and not has_gps and existing["gps_source"] in ("manual", "phone"):
            # Poloha zadaná ručně nebo převzatá z telefonu přežije přeindexování změněného souboru (pokud soubor sám polohu nemá)
            record = {
                **record,
                **{k: existing[k] for k in ("gps_lat", "gps_lon", "city", "admin1", "country_code", "country")},
            }
            geo_extra = (existing["gps_source"], existing["gps_accuracy_m"], existing["gps_note"])
        else:
            geo_extra = ((record.get("gps_source") or "exif") if has_gps else None,
                         record.get("gps_accuracy_m") if has_gps else None,
                         record.get("gps_note") if has_gps else None)
        tz_off = record.get("tz_offset_min")
        tz_off = int(tz_off) if tz_off is not None else None

        now_iso = record.get("indexed_at") or utc_now_iso()
        exif_raw = record.get("exif_json", "{}")
        if not isinstance(exif_raw, str):
            exif_raw = json.dumps(exif_raw, ensure_ascii=False)

        params = (
            rel_path,
            str(record.get("folder", "")),
            str(record["filename"]),
            str(record["media_type"]),
            int(record.get("file_size", 0)),
            float(record.get("mtime", 0.0)),
            record.get("width"),
            record.get("height"),
            record.get("duration_sec"),
            record.get("fps"),
            record.get("taken_at"),
            record.get("taken_at_source"),
            record.get("camera_make"),
            record.get("camera_model"),
            record.get("gps_lat"),
            record.get("gps_lon"),
            record.get("city"),
            record.get("admin1"),
            record.get("country_code"),
            record.get("country"),
            str(record.get("ocr_text") or ""),
            exif_raw,
            record.get("thumb_rel_path"),
            record.get("content_hash"),
            record.get("embedding_idx"),
            now_iso,
            str(record.get("status", "ok")),
            record.get("error_msg"),
        )

        if existing:
            media_id = int(existing["id"])
            conn.execute("DELETE FROM video_frames WHERE media_id = ?", (media_id,))
            conn.execute("DELETE FROM detections WHERE media_id = ?", (media_id,))
            conn.execute("DELETE FROM faces WHERE media_id = ?", (media_id,))
            conn.execute("DELETE FROM media_ai_text WHERE media_id = ?", (media_id,))
            conn.execute(
                """
                UPDATE media_files SET
                    rel_path=?, folder=?, filename=?, media_type=?, file_size=?, mtime=?,
                    width=?, height=?, duration_sec=?, fps=?, taken_at=?, taken_at_source=?,
                    camera_make=?, camera_model=?, gps_lat=?, gps_lon=?, city=?, admin1=?,
                    country_code=?, country=?, ocr_text=?, exif_json=?, thumb_rel_path=?,
                    content_hash=?, embedding_idx=?, indexed_at=?, status=?, error_msg=?,
                    gps_source=?, gps_accuracy_m=?, gps_note=?, tz_offset_min=?
                WHERE id=?
                """,
                params + geo_extra + (tz_off, media_id),
            )
            return media_id

        cur = conn.execute(
            """
            INSERT INTO media_files (
                rel_path, folder, filename, media_type, file_size, mtime,
                width, height, duration_sec, fps, taken_at, taken_at_source,
                camera_make, camera_model, gps_lat, gps_lon, city, admin1,
                country_code, country, ocr_text, exif_json, thumb_rel_path,
                content_hash, embedding_idx, indexed_at, status, error_msg, source_id,
                gps_source, gps_accuracy_m, gps_note, tz_offset_min
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?
            )
            """,
            params + (source_id,) + geo_extra + (tz_off,),
        )
        return int(cur.lastrowid)

    def insert_video_frame(
        self,
        media_id: int,
        timestamp_sec: float,
        end_timestamp_sec: float,
        thumb_rel_path: Optional[str],
        embedding_idx: Optional[int],
        scene_rep_frame_id: Optional[int] = None,
        ocr_text: str = "",
        conn: Optional[sqlite3.Connection] = None,
    ) -> int:
        if conn is None:
            with self.transaction() as tx_conn:
                return self.insert_video_frame(
                    media_id, timestamp_sec, end_timestamp_sec, thumb_rel_path,
                    embedding_idx, scene_rep_frame_id, ocr_text, conn=tx_conn
                )
        cur = conn.execute(
            """
            INSERT INTO video_frames (
                media_id, timestamp_sec, end_timestamp_sec, thumb_rel_path,
                scene_rep_frame_id, embedding_idx, ocr_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                media_id,
                float(timestamp_sec),
                float(end_timestamp_sec),
                thumb_rel_path,
                scene_rep_frame_id,
                embedding_idx,
                ocr_text or "",
            ),
        )
        frame_id = int(cur.lastrowid)
        if scene_rep_frame_id is None:
            conn.execute(
                "UPDATE video_frames SET scene_rep_frame_id = ? WHERE id = ?",
                (frame_id, frame_id),
            )
        return frame_id

    def insert_detections(
        self,
        media_id: int,
        detections: Sequence[Dict[str, Any]],
        frame_id: Optional[int] = None,
        timestamp_sec: Optional[float] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        if not detections:
            return
        if conn is None:
            with self.transaction() as tx_conn:
                self.insert_detections(media_id, detections, frame_id, timestamp_sec, conn=tx_conn)
                return
        rows = [
            (
                media_id,
                frame_id,
                timestamp_sec,
                str(d["label_en"]),
                str(d["label_cs"]),
                float(d["confidence"]),
                json.dumps(d.get("bbox", []), ensure_ascii=False),
            )
            for d in detections
        ]
        conn.executemany(
            """
            INSERT INTO detections (
                media_id, frame_id, timestamp_sec, label_en, label_cs, confidence, bbox_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def insert_faces(
        self,
        media_id: int,
        faces: Sequence[Dict[str, Any]],
        frame_id: Optional[int] = None,
        timestamp_sec: Optional[float] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        if not faces:
            return
        if conn is None:
            with self.transaction() as tx_conn:
                self.insert_faces(media_id, faces, frame_id, timestamp_sec, conn=tx_conn)
                return
        rows = [
            (
                media_id,
                frame_id,
                timestamp_sec,
                f.get("person_id"),
                float(f.get("det_score", 0.0)),
                json.dumps(f.get("bbox", []), ensure_ascii=False),
                f.get("crop_rel_path"),
                int(f["embedding_idx"]),
            )
            for f in faces
        ]
        conn.executemany(
            """
            INSERT INTO faces (
                media_id, frame_id, timestamp_sec, person_id, det_score, bbox_json, crop_rel_path, embedding_idx
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    # --- Synchronizace FTS5 ---

    def sync_fts_for_media_ids(
        self,
        media_ids: Iterable[int],
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        ids = sorted({int(i) for i in media_ids})
        if not ids:
            return
        if conn is None:
            with self.transaction() as tx_conn:
                self.sync_fts_for_media_ids(ids, conn=tx_conn)
                return

        for mid in ids:
            conn.execute("DELETE FROM media_fts WHERE rowid = ?", (mid,))
            row = conn.execute(
                """
                SELECT id, source_id, filename, rel_path, folder, city, country, camera_model, ocr_text, status
                FROM media_files WHERE id = ?
                """,
                (mid,),
            ).fetchone()
            if not row or row["status"] != "ok":
                continue

            det_rows = conn.execute(
                """
                SELECT DISTINCT label_en, label_cs FROM detections d
                WHERE d.media_id = ?
                  AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
                """,
                (mid,),
            ).fetchall()
            objects_tokens: List[str] = []
            for dr in det_rows:
                objects_tokens.append(str(dr["label_cs"]))
                objects_tokens.append(str(dr["label_en"]))
            for cr in conn.execute(
                f"""
                SELECT DISTINCT o.name FROM custom_object_matches cm
                JOIN custom_objects o ON o.id = cm.object_id
                WHERE cm.media_id = ? AND {ACTIVE_MATCH_SQL}
                """,
                (mid,),
            ).fetchall():
                objects_tokens.append(str(cr["name"]))

            person_rows = conn.execute(
                """
                SELECT DISTINCT p.name
                FROM faces f
                JOIN persons p ON p.id = f.person_id
                WHERE f.media_id = ? AND p.is_hidden = 0
                """,
                (mid,),
            ).fetchall()
            persons_text = " ".join(str(pr["name"]) for pr in person_rows)

            frame_ocr_rows = conn.execute(
                "SELECT DISTINCT ocr_text FROM video_frames WHERE media_id = ? AND ocr_text != ''",
                (mid,),
            ).fetchall()
            ocr_parts = [str(row["ocr_text"] or "")] + [str(fr["ocr_text"]) for fr in frame_ocr_rows]
            combined_ocr = " ".join(p.strip() for p in ocr_parts if p and p.strip())

            ai_parts: List[str] = []
            ai_row = conn.execute("SELECT caption, transcript FROM media_ai_text WHERE media_id = ?", (mid,)).fetchone()
            if ai_row is not None:
                ai_parts += [str(ai_row["caption"] or ""), str(ai_row["transcript"] or "")]
            ai_parts += [
                str(fc["caption"]) for fc in conn.execute("SELECT caption FROM frame_captions WHERE media_id = ?", (mid,)).fetchall()
            ]
            ai_text = " ".join(p.strip() for p in ai_parts if p and p.strip())

            conn.execute(
                """
                INSERT INTO media_fts (
                    rowid, media_id, filename, rel_path, folder, city, country,
                    camera_model, ocr_text, objects_text, persons_text, ai_text, path_words
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    mid,
                    str(row["filename"] or ""),
                    str(row["rel_path"] or ""),
                    str(row["folder"] or ""),
                    str(row["city"] or ""),
                    str(row["country"] or ""),
                    str(row["camera_model"] or ""),
                    combined_ocr,
                    " ".join(objects_tokens),
                    persons_text,
                    ai_text,
                    path_words(
                        self.source_aliases.get(int(row["source_id"] or 1), ""),
                        str(row["folder"] or ""),
                        str(row["filename"] or ""),
                    ),
                ),
            )

    def rebuild_all_fts(self) -> int:
        with self.transaction() as conn:
            conn.execute("DELETE FROM media_fts")
            ids = [int(r["id"]) for r in conn.execute("SELECT id FROM media_files WHERE status='ok'").fetchall()]
            self.sync_fts_for_media_ids(ids, conn=conn)
            return len(ids)

    # --- Správa osob ---

    def list_persons(self, include_hidden: bool = False) -> List[Dict[str, Any]]:
        where = "" if include_hidden else "WHERE p.is_hidden = 0"
        rows = self._get_conn().execute(
            f"""
            WITH pf AS (
                SELECT f.person_id, f.media_id, COUNT(*) AS fc
                FROM faces f
                WHERE f.person_id IS NOT NULL AND f.not_face = 0
                GROUP BY f.person_id, f.media_id
            ),
            pm AS (
                SELECT
                    pf.person_id,
                    pf.fc,
                    m.media_type,
                    {DEDUP_KEY_SQL} AS dkey
                FROM pf
                JOIN media_files m ON m.id = pf.media_id AND m.status = 'ok'
            )
            SELECT
                p.id,
                p.name,
                p.is_named,
                p.is_hidden,
                p.cover_face_id,
                cf.crop_rel_path AS cover_crop,
                COALESCE(SUM(pm.fc), 0) AS face_count,
                COUNT(DISTINCT CASE WHEN pm.media_type = 'photo' THEN pm.dkey END) AS photo_count,
                COUNT(DISTINCT CASE WHEN pm.media_type = 'video' THEN pm.dkey END) AS video_count,
                COUNT(DISTINCT pm.dkey) AS media_count
            FROM persons p
            LEFT JOIN pm ON pm.person_id = p.id
            LEFT JOIN faces cf ON cf.id = p.cover_face_id
            {where}
            GROUP BY p.id
            HAVING face_count > 0 OR p.is_named = 1
            ORDER BY p.is_named DESC, media_count DESC, face_count DESC, p.id ASC
            """
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            cover_crop = r["cover_crop"]
            if not cover_crop:
                fallback = self._get_conn().execute(
                    "SELECT f.crop_rel_path FROM faces f JOIN media_files m ON m.id = f.media_id AND m.status = 'ok' "
                    "WHERE f.person_id = ? AND f.not_face = 0 AND f.crop_rel_path IS NOT NULL ORDER BY f.det_score DESC LIMIT 1",
                    (r["id"],),
                ).fetchone()
                cover_crop = fallback["crop_rel_path"] if fallback else None
            results.append(
                {
                    "id": int(r["id"]),
                    "name": str(r["name"]),
                    "is_named": bool(r["is_named"]),
                    "is_hidden": bool(r["is_hidden"]),
                    "cover_crop": cover_crop,
                    "face_count": int(r["face_count"]),
                    "photo_count": int(r["photo_count"]),
                    "video_count": int(r["video_count"]),
                    "media_count": int(r["media_count"]),
                }
            )
        return results

    def rename_person(self, person_id: int, new_name: str) -> bool:
        clean = (new_name or "").strip()
        if not clean:
            return False
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE persons SET name = ?, is_named = 1, is_hidden = 0, updated_at = ? WHERE id = ?",
                (clean, utc_now_iso(), person_id),
            )
            if cur.rowcount == 0:
                return False
            affected = [
                int(r["media_id"])
                for r in conn.execute("SELECT DISTINCT media_id FROM faces WHERE person_id = ?", (person_id,)).fetchall()
            ]
            self.sync_fts_for_media_ids(affected, conn=conn)
            return True

    def set_person_hidden(self, person_id: int, hidden: bool) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE persons SET is_hidden = ?, updated_at = ? WHERE id = ?",
                (1 if hidden else 0, utc_now_iso(), person_id),
            )
            if cur.rowcount == 0:
                return False
            affected = [
                int(r["media_id"])
                for r in conn.execute("SELECT DISTINCT media_id FROM faces WHERE person_id = ?", (person_id,)).fetchall()
            ]
            self.sync_fts_for_media_ids(affected, conn=conn)
            return True

    def find_persons_by_name(self, name: str) -> List[Dict[str, Any]]:
        """Osoby se stejným jménem (bez ohledu na velikost písmen, diakritiku a mezery navíc)."""
        from findex.coco_cz import strip_diacritics

        def norm(t: str) -> str:
            return " ".join(strip_diacritics(str(t or "")).lower().split())

        want = norm(name)
        if not want:
            return []
        rows = self._get_conn().execute("SELECT id, name, is_named FROM persons").fetchall()
        return [
            {"id": int(r["id"]), "name": str(r["name"]), "is_named": bool(r["is_named"])}
            for r in rows
            if norm(r["name"]) == want
        ]

    def dissolve_persons(self, person_ids: Sequence[int]) -> Dict[str, Any]:
        """
        Rozpustí osoby: smaže je a jejich obličeje nechá bez přiřazení (obličeje ani fotky se nemažou).
        Při příštím shlukování se obličeje rozdělí znovu — k jiným pojmenovaným osobám, nebo do nových skupin.
        """
        ids = sorted({int(p) for p in person_ids})
        if not ids:
            return {"dissolved": 0, "faces_released": 0, "names": []}
        media: set = set()
        released = 0
        names: List[str] = []
        with self.transaction() as conn:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                ph = ",".join("?" for _ in chunk)
                names += [str(r[0]) for r in conn.execute(f"SELECT name FROM persons WHERE id IN ({ph})", tuple(chunk))]
                media |= {
                    int(r[0])
                    for r in conn.execute(f"SELECT DISTINCT media_id FROM faces WHERE person_id IN ({ph})", tuple(chunk))
                }
                released += conn.execute(
                    f"UPDATE faces SET person_id = NULL WHERE person_id IN ({ph})", tuple(chunk)
                ).rowcount
                conn.execute(f"DELETE FROM face_rejections WHERE person_id IN ({ph})", tuple(chunk))
                conn.execute(f"DELETE FROM persons WHERE id IN ({ph})", tuple(chunk))
            if media:
                self.sync_fts_for_media_ids(media, conn=conn)
        return {"dissolved": len(names), "faces_released": int(released), "media": len(media), "names": names}

    def merge_persons(
        self,
        target_person_id: int,
        source_person_ids: Sequence[int],
        new_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Sloučí jeden nebo více shluků osob do cílové osoby ``target_person_id``."""
        sources = sorted({int(pid) for pid in source_person_ids if int(pid) != int(target_person_id)})
        if not sources:
            return {"merged": 0, "target_id": target_person_id}

        with self.transaction() as conn:
            target = conn.execute(
                "SELECT id, name, is_named, is_hidden, cover_face_id FROM persons WHERE id = ?",
                (target_person_id,),
            ).fetchone()
            if not target:
                raise ValueError(f"Cílová osoba #{target_person_id} neexistuje.")

            placeholders = ",".join("?" for _ in sources)
            source_rows = conn.execute(
                f"SELECT id, name, is_named FROM persons WHERE id IN ({placeholders})",
                tuple(sources),
            ).fetchall()

            final_name = str(target["name"])
            final_named = int(target["is_named"] or 0)
            clean_new = (new_name or "").strip()
            if clean_new:
                final_name = clean_new
                final_named = 1
            elif not final_named:
                # Pokud cílový shluk nebyl pojmenován, ale některý slučovaný ano, převezmeme jeho jméno
                for sr in source_rows:
                    if int(sr["is_named"] or 0) and str(sr["name"] or "").strip():
                        final_name = str(sr["name"]).strip()
                        final_named = 1
                        break

            # Fotky cílové osoby mají ve fulltextu její jméno už teď: přepisují se, jen když se mění jméno nebo skrytí
            # (jinak by každé sloučení do osoby s tisíci fotkami trvalo vteřiny)
            changed = [*sources]
            if final_name != str(target["name"]) or target["is_hidden"]:
                changed.append(int(target_person_id))
            affected = [
                int(r["media_id"])
                for r in conn.execute(
                    f"SELECT DISTINCT media_id FROM faces WHERE person_id IN ({','.join('?' for _ in changed)})",
                    tuple(changed),
                ).fetchall()
            ]

            conn.execute(
                f"""
                INSERT OR IGNORE INTO face_rejections(face_id, person_id, created_at)
                SELECT face_id, ?, created_at FROM face_rejections WHERE person_id IN ({placeholders})
                """,
                (target_person_id,) + tuple(sources),
            )
            conn.execute(
                f"UPDATE faces SET person_id = ? WHERE person_id IN ({placeholders})",
                (target_person_id,) + tuple(sources),
            )
            conn.execute(
                f"DELETE FROM persons WHERE id IN ({placeholders})",
                tuple(sources),
            )

            cover_face_id = target["cover_face_id"]
            if not cover_face_id:
                best = conn.execute(
                    "SELECT id FROM faces WHERE person_id = ? ORDER BY det_score DESC LIMIT 1",
                    (target_person_id,),
                ).fetchone()
                if best:
                    cover_face_id = int(best["id"])

            conn.execute(
                """
                UPDATE persons
                SET name = ?, is_named = ?, is_hidden = 0, cover_face_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (final_name, final_named, cover_face_id, utc_now_iso(), target_person_id),
            )

            self.sync_fts_for_media_ids(affected, conn=conn)
            return {
                "merged": len(sources),
                "target_id": int(target_person_id),
                "target_name": final_name,
                "affected_media": len(affected),
            }

    def remove_person_from_media(
        self,
        person_id: int,
        media_ids: Sequence[int],
    ) -> Dict[str, Any]:
        """
        Hromadně odebere chybně přiřazenou osobu ``person_id`` ze zadaných ``media_ids``
        a uloží zamítnutí do ``face_rejections``, aby ji příští shlukování znovu nepřiřadilo.
        """
        pid = int(person_id)
        clean_mids = sorted({int(m) for m in media_ids if int(m) > 0})
        if not clean_mids:
            return {"person_id": pid, "removed_faces": 0, "affected_media": 0}

        now = utc_now_iso()
        affected_mids: List[int] = []
        removed_face_ids: List[int] = []

        with self.transaction() as conn:
            person = conn.execute(
                "SELECT id, name, cover_face_id FROM persons WHERE id = ?",
                (pid,),
            ).fetchone()
            if not person:
                raise KeyError(f"Osoba #{pid} neexistuje.")

            face_rows: List[Tuple[int, int]] = []
            for start in range(0, len(clean_mids), 500):
                chunk = clean_mids[start : start + 500]
                ph = ",".join("?" for _ in chunk)
                for r in conn.execute(
                    f"SELECT id, media_id FROM faces WHERE person_id = ? AND media_id IN ({ph})",
                    (pid,) + tuple(chunk),
                ).fetchall():
                    face_rows.append((int(r["id"]), int(r["media_id"])))

            if not face_rows:
                return {
                    "person_id": pid,
                    "person_name": str(person["name"]),
                    "removed_faces": 0,
                    "affected_media": 0,
                }

            removed_face_ids = [fid for fid, _ in face_rows]
            affected_mids = sorted({mid for _, mid in face_rows})

            conn.executemany(
                "INSERT OR IGNORE INTO face_rejections(face_id, person_id, created_at) VALUES (?, ?, ?)",
                [(fid, pid, now) for fid in removed_face_ids],
            )
            for start in range(0, len(removed_face_ids), 500):
                f_chunk = removed_face_ids[start : start + 500]
                f_ph = ",".join("?" for _ in f_chunk)
                conn.execute(
                    f"UPDATE faces SET person_id = NULL WHERE id IN ({f_ph})",
                    tuple(f_chunk),
                )

            # Pokud byl odebraný obličej úvodní fotkou osoby, vybrat jiný nejlepší
            old_cover = person["cover_face_id"]
            if old_cover is not None and int(old_cover) in set(removed_face_ids):
                best = conn.execute(
                    "SELECT id FROM faces WHERE person_id = ? ORDER BY det_score DESC LIMIT 1",
                    (pid,),
                ).fetchone()
                new_cover = int(best["id"]) if best else None
                conn.execute(
                    "UPDATE persons SET cover_face_id = ?, updated_at = ? WHERE id = ?",
                    (new_cover, now, pid),
                )
            else:
                conn.execute("UPDATE persons SET updated_at = ? WHERE id = ?", (now, pid))

        for start in range(0, len(affected_mids), 500):
            self.sync_fts_for_media_ids(affected_mids[start : start + 500])

        return {
            "person_id": pid,
            "person_name": str(person["name"]),
            "removed_faces": len(removed_face_ids),
            "affected_media": len(affected_mids),
        }

    # --- Statistiky a fasety pro UI ---

    def get_stats(self) -> Dict[str, Any]:
        conn = self._get_conn()
        media_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_files,
                SUM(CASE WHEN media_type = 'photo' AND status = 'ok' THEN 1 ELSE 0 END) AS photos,
                SUM(CASE WHEN media_type = 'video' AND status = 'ok' THEN 1 ELSE 0 END) AS videos,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors,
                COALESCE(SUM(CASE WHEN status = 'ok' THEN file_size ELSE 0 END), 0) AS total_bytes,
                COALESCE(SUM(CASE WHEN media_type = 'video' AND status = 'ok' THEN duration_sec ELSE 0 END), 0) AS total_video_sec
            FROM media_files
            """
        ).fetchone()
        frame_count = int(conn.execute("SELECT COUNT(*) FROM video_frames").fetchone()[0])
        det_count = int(conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0])
        face_count = int(conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
        person_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_persons,
                SUM(CASE WHEN is_named = 1 THEN 1 ELSE 0 END) AS named_persons
            FROM persons WHERE is_hidden = 0
            """
        ).fetchone()
        dup_row = conn.execute(
            """
            SELECT
                COUNT(*) AS dup_groups,
                COALESCE(SUM(item_count), 0) AS dup_files,
                COALESCE(SUM(wasted_bytes), 0) AS wasted_bytes
            FROM duplicate_groups WHERE wasted_bytes > 0
            """
        ).fetchone()

        geo_count = int(
            conn.execute(
                f"SELECT COUNT(DISTINCT {DEDUP_KEY_SQL}) FROM media_files m "
                "WHERE m.status = 'ok' AND m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL AND NOT (m.gps_lat = 0 AND m.gps_lon = 0)"
            ).fetchone()[0]
        )
        own_geo_count = int(
            conn.execute(
                f"SELECT COUNT(DISTINCT {DEDUP_KEY_SQL}) FROM media_files m "
                "WHERE m.status = 'ok' AND m.gps_lat IS NOT NULL AND m.gps_lon IS NOT NULL "
                "AND NOT (m.gps_lat = 0 AND m.gps_lon = 0) AND media_origin(m.filename, m.folder, m.camera_model, m.media_type) = 'camera'"
            ).fetchone()[0]
        )
        return {
            "with_gps": geo_count,
            "with_gps_own": own_geo_count,
            "total_files": int(media_row["total_files"] or 0),
            "photos": int(media_row["photos"] or 0),
            "videos": int(media_row["videos"] or 0),
            "errors": int(media_row["errors"] or 0),
            "total_bytes": int(media_row["total_bytes"] or 0),
            "total_size_human": format_bytes_human(int(media_row["total_bytes"] or 0)),
            "total_video_sec": round(float(media_row["total_video_sec"] or 0.0), 1),
            "video_frames": frame_count,
            "detections": det_count,
            "faces": face_count,
            "persons": int(person_row["total_persons"] or 0),
            "named_persons": int(person_row["named_persons"] or 0),
            "duplicate_groups": int(dup_row["dup_groups"] or 0),
            "duplicate_files": int(dup_row["dup_files"] or 0),
            "duplicate_wasted_bytes": int(dup_row["wasted_bytes"] or 0),
            "duplicate_wasted_human": format_bytes_human(int(dup_row["wasted_bytes"] or 0)),
            "last_indexed_at": self.get_meta("last_indexed_at"),
            "embedding_model": self.get_meta("embedding_model"),
        }

    def get_facets(self) -> Dict[str, Any]:
        """Vrátí agregované filtry pro postranní panel UI (předměty, osoby, lokace, státy, zařízení, roky, složky)."""
        conn = self._get_conn()

        objects = [
            {
                "label_en": str(r["label_en"]),
                "label_cs": str(r["label_cs"]),
                "count": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT d.label_en, d.label_cs, COUNT(DISTINCT d.media_id) AS cnt
                FROM detections d
                JOIN media_files m ON m.id = d.media_id AND m.status = 'ok'
                WHERE NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
                GROUP BY d.label_en, d.label_cs
                ORDER BY cnt DESC, d.label_cs ASC
                LIMIT 100
                """
            ).fetchall()
        ]

        by_place: Dict[str, Dict[str, Any]] = {}
        for r in conn.execute(
            """
            SELECT city, admin1, country, COUNT(*) AS cnt
            FROM media_files
            WHERE status = 'ok' AND COALESCE(city, '') != ''
            GROUP BY city, admin1, country
            """
        ).fetchall():
            for label in place_labels(r["city"], r["admin1"], r["country"]):
                hit = by_place.setdefault(
                    label, {"city": label.split(",")[0], "country": str(r["country"] or ""), "label": label, "count": 0}
                )
                hit["count"] += int(r["cnt"])
        locations = sorted(by_place.values(), key=lambda x: (-x["count"], x["label"]))[:120]

        countries = [
            {
                "country": str(r["country"]),
                "count": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT country, COUNT(*) AS cnt
                FROM media_files
                WHERE status = 'ok' AND COALESCE(country, '') != ''
                GROUP BY country
                ORDER BY cnt DESC, country ASC
                LIMIT 100
                """
            ).fetchall()
        ]

        cameras = [
            {
                "camera": str(r["camera_model"]),
                "count": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT camera_model, COUNT(*) AS cnt
                FROM media_files
                WHERE status = 'ok' AND COALESCE(camera_model, '') != ''
                GROUP BY camera_model
                ORDER BY cnt DESC, camera_model ASC
                LIMIT 150
                """
            ).fetchall()
        ]

        unknown_camera_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM media_files WHERE status = 'ok' AND COALESCE(camera_model, '') = ''"
            ).fetchone()[0]
        )

        origin_counts = {
            str(r[0]): int(r[1])
            for r in conn.execute(
                "SELECT media_origin(filename, folder, camera_model, media_type) AS o, COUNT(*) "
                "FROM media_files WHERE status = 'ok' GROUP BY o"
            )
        }
        origins = [{"id": k, "label": v, "count": origin_counts.get(k, 0)} for k, v in ORIGINS.items()]

        years = [
            {
                "year": str(r["yr"]),
                "count": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT substr(taken_at, 1, 4) AS yr, COUNT(*) AS cnt
                FROM media_files
                WHERE status = 'ok' AND taken_at IS NOT NULL AND length(taken_at) >= 4
                  AND substr(taken_at, 1, 4) GLOB '[0-9][0-9][0-9][0-9]'
                GROUP BY yr
                ORDER BY yr DESC
                """
            ).fetchall()
        ]

        folders = [
            {
                "folder": str(r["folder"]),
                "count": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT folder, COUNT(*) AS cnt
                FROM media_files
                WHERE status = 'ok' AND folder != ''
                GROUP BY folder
                ORDER BY folder ASC
                LIMIT 20000
                """
            ).fetchall()
        ]
        sources = [
            {"id": int(r["source_id"]), "alias": self.source_aliases.get(int(r["source_id"]), ""), "count": int(r["cnt"])}
            for r in conn.execute(
                "SELECT source_id, COUNT(*) AS cnt FROM media_files WHERE status = 'ok' GROUP BY source_id ORDER BY source_id"
            ).fetchall()
        ]

        date_row = conn.execute(
            """
            SELECT MIN(substr(taken_at, 1, 10)) AS min_date, MAX(substr(taken_at, 1, 10)) AS max_date
            FROM media_files
            WHERE status = 'ok' AND taken_at IS NOT NULL AND taken_at != ''
            """
        ).fetchone()

        persons = self.list_persons(include_hidden=False)

        return {
            "objects": objects,
            "persons": persons,
            "locations": locations,
            "countries": countries,
            "cameras": cameras,
            "unknown_camera_count": unknown_camera_count,
            "origins": origins,
            "years": years,
            "folders": folders,
            "sources": sources,
            "date_min": date_row["min_date"] if date_row else None,
            "date_max": date_row["max_date"] if date_row else None,
        }

    # --- Detail média pro Lightbox ---

    def get_media_detail(self, media_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM media_files WHERE id = ?", (media_id,)).fetchone()
        if not row:
            return None

        try:
            exif_dict = json.loads(row["exif_json"] or "{}")
        except Exception:
            exif_dict = {}

        # Souhrn objektů pro toto médium
        det_summary = [
            {
                "label_en": str(r["label_en"]),
                "label_cs": str(r["label_cs"]),
                "max_confidence": round(float(r["max_conf"]), 3),
                "occurrences": int(r["cnt"]),
            }
            for r in conn.execute(
                """
                SELECT label_en, label_cs, MAX(confidence) AS max_conf, COUNT(*) AS cnt
                FROM detections d
                WHERE media_id = ?
                  AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
                GROUP BY label_en, label_cs
                ORDER BY max_conf DESC, cnt DESC
                """,
                (media_id,),
            ).fetchall()
        ]

        # Souhrn osob
        person_rows = conn.execute(
            """
            SELECT
                p.id AS person_id,
                p.name,
                p.is_named,
                MIN(f.timestamp_sec) AS first_sec,
                MAX(f.timestamp_sec) AS last_sec,
                COUNT(f.id) AS face_count,
                MAX(f.crop_rel_path) AS crop_rel_path
            FROM faces f
            LEFT JOIN persons p ON p.id = f.person_id
            WHERE f.media_id = ? AND f.not_face = 0 AND (p.id IS NULL OR p.is_hidden = 0)
            GROUP BY p.id
            ORDER BY face_count DESC
            """,
            (media_id,),
        ).fetchall()
        persons_list = [
            {
                "person_id": int(r["person_id"]) if r["person_id"] is not None else None,
                "name": str(r["name"]) if r["name"] else "Nepřiřazený obličej",
                "is_named": bool(r["is_named"]) if r["person_id"] is not None else False,
                "face_count": int(r["face_count"]),
                "crop_rel_path": r["crop_rel_path"],
                "first_sec": r["first_sec"],
                "last_sec": r["last_sec"],
            }
            for r in person_rows
        ]

        # Video časová osa (reprezentativní scény + detekce a osoby v nich)
        timeline: List[Dict[str, Any]] = []
        if row["media_type"] == "video":
            frames = conn.execute(
                """
                SELECT id, timestamp_sec, end_timestamp_sec, thumb_rel_path, scene_rep_frame_id, ocr_text
                FROM video_frames
                WHERE media_id = ?
                ORDER BY timestamp_sec ASC
                """,
                (media_id,),
            ).fetchall()

            frame_dets: Dict[int, List[str]] = {}
            for dr in conn.execute(
                """
                SELECT frame_id, label_cs FROM detections d
                WHERE media_id = ? AND frame_id IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides o WHERE o.detection_id = d.id)
                """,
                (media_id,),
            ).fetchall():
                frame_dets.setdefault(int(dr["frame_id"]), []).append(str(dr["label_cs"]))
            # Vlastní předměty nalezené ve scéně (shoda je vázaná na reprezentativní snímek)
            for cr in conn.execute(
                f"""
                SELECT cm.frame_id, o.name FROM custom_object_matches cm
                JOIN custom_objects o ON o.id = cm.object_id
                WHERE cm.media_id = ? AND cm.frame_id IS NOT NULL AND {ACTIVE_MATCH_SQL}
                """,
                (media_id,),
            ).fetchall():
                frame_dets.setdefault(int(cr["frame_id"]), []).append(str(cr["name"]))

            frame_persons: Dict[int, List[str]] = {}
            for pr in conn.execute(
                """
                SELECT f.frame_id, COALESCE(p.name, 'Obličej') AS pname
                FROM faces f
                LEFT JOIN persons p ON p.id = f.person_id
                WHERE f.media_id = ? AND f.frame_id IS NOT NULL AND f.not_face = 0 AND (p.id IS NULL OR p.is_hidden = 0)
                """,
                (media_id,),
            ).fetchall():
                frame_persons.setdefault(int(pr["frame_id"]), []).append(str(pr["pname"]))

            # Seskupit po reprezentativní scéně (scene_rep_frame_id) pro přehlednou časovou osu
            scene_map: Dict[int, Dict[str, Any]] = {}
            for fr in frames:
                fid = int(fr["id"])
                rep_id = int(fr["scene_rep_frame_id"] or fid)
                ts = float(fr["timestamp_sec"])
                if rep_id not in scene_map:
                    scene_map[rep_id] = {
                        "frame_id": fid,
                        "start_sec": ts,
                        "end_sec": ts,
                        "thumb_rel_path": fr["thumb_rel_path"],
                        "objects": set(),
                        "persons": set(),
                        "ocr_texts": [],
                    }
                sc = scene_map[rep_id]
                sc["end_sec"] = max(sc["end_sec"], ts)
                sc["objects"].update(frame_dets.get(fid, []))
                sc["persons"].update(frame_persons.get(fid, []))
                if fr["ocr_text"]:
                    sc["ocr_texts"].append(str(fr["ocr_text"]).strip())

            for sc in sorted(scene_map.values(), key=lambda x: x["start_sec"]):
                start_s = sc["start_sec"]
                end_s = sc["end_sec"]
                label = (
                    format_time_mmss(start_s)
                    if abs(end_s - start_s) < 0.5
                    else f"{format_time_mmss(start_s)} – {format_time_mmss(end_s)}"
                )
                timeline.append(
                    {
                        "frame_id": sc["frame_id"],
                        "start_sec": start_s,
                        "end_sec": end_s,
                        "time_range": label,
                        "thumb_rel_path": sc["thumb_rel_path"],
                        "objects": sorted(sc["objects"]),
                        "persons": sorted(sc["persons"]),
                        "ocr_text": " | ".join(dict.fromkeys(sc["ocr_texts"])),
                    }
                )

        # Jednotlivé detekované obličeje s normalizovaným bboxem pro zobrazení přímo na obrázku/videu
        face_boxes: List[Dict[str, Any]] = []
        for fr in conn.execute(
            """
            SELECT
                f.id AS face_id,
                f.person_id,
                f.bbox_json,
                f.det_score,
                f.timestamp_sec,
                f.crop_rel_path,
                p.name AS person_name,
                p.is_named
            FROM faces f
            LEFT JOIN persons p ON p.id = f.person_id
            WHERE f.media_id = ? AND f.not_face = 0 AND (p.id IS NULL OR p.is_hidden = 0)
            ORDER BY COALESCE(f.timestamp_sec, -1) ASC, f.det_score DESC
            """,
            (media_id,),
        ).fetchall():
            try:
                bbox = json.loads(fr["bbox_json"] or "[]")
            except Exception:
                bbox = []
            if isinstance(bbox, list) and len(bbox) == 4:
                face_boxes.append(
                    {
                        "face_id": int(fr["face_id"]),
                        "person_id": int(fr["person_id"]) if fr["person_id"] is not None else None,
                        "name": str(fr["person_name"]) if fr["person_name"] else "Nepřiřazený obličej",
                        "is_named": bool(fr["is_named"]) if fr["person_id"] is not None else False,
                        "det_score": round(float(fr["det_score"] or 0.0), 3),
                        "timestamp_sec": fr["timestamp_sec"],
                        "crop_rel_path": fr["crop_rel_path"],
                        "bbox": [float(v) for v in bbox],
                    }
                )

        # Skupiny duplicit, do kterých soubor patří
        dup_groups = [
            {
                "group_id": int(r["id"]),
                "match_level": str(r["match_level"]),
                "item_count": int(r["item_count"]),
                "wasted_bytes": int(r["wasted_bytes"]),
            }
            for r in conn.execute(
                """
                SELECT g.id, g.match_level, g.item_count, g.wasted_bytes
                FROM duplicate_items di
                JOIN duplicate_groups g ON g.id = di.group_id
                WHERE di.media_id = ?
                """,
                (media_id,),
            ).fetchall()
        ]

        return {
            "id": int(row["id"]),
            "rel_path": str(row["rel_path"]),
            "source_id": int(row["source_id"] or 1),
            "source_alias": self.source_aliases.get(int(row["source_id"] or 1), ""),
            "folder": str(row["folder"] or ""),
            "filename": str(row["filename"]),
            "media_type": str(row["media_type"]),
            "file_size": int(row["file_size"]),
            "file_size_human": format_bytes_human(int(row["file_size"])),
            "mtime": float(row["mtime"]),
            "width": row["width"],
            "height": row["height"],
            "duration_sec": row["duration_sec"],
            "duration_str": format_time_mmss(row["duration_sec"]) if row["duration_sec"] is not None else None,
            "fps": row["fps"],
            "taken_at": row["taken_at"],
            "taken_at_source": row["taken_at_source"],
            "camera_make": row["camera_make"],
            "camera_model": row["camera_model"],
            "gps_lat": row["gps_lat"],
            "gps_lon": row["gps_lon"],
            "gps_source": row["gps_source"],
            "gps_accuracy_m": row["gps_accuracy_m"],
            "gps_note": row["gps_note"],
            "city": row["city"],
            "admin1": row["admin1"],
            "country_code": row["country_code"],
            "country": row["country"],
            "location": ", ".join(p for p in (row["city"], row["country"]) if p),
            "ocr_text": str(row["ocr_text"] or ""),
            "exif": exif_dict,
            "thumb_rel_path": row["thumb_rel_path"],
            "content_hash": row["content_hash"],
            "indexed_at": row["indexed_at"],
            "objects": det_summary,
            "persons": persons_list,
            "face_boxes": face_boxes,
            "timeline": timeline,
            "duplicate_groups": dup_groups,
        }

    def get_person_faces(self, person_id: int, limit: int = 8) -> List[Dict[str, Any]]:
        """Vrátí ukázkové výřezy obličejů pro danou osobu (úvodní obličej první, pak nejlepší z různých médií)."""
        conn = self._get_conn()
        p_row = conn.execute("SELECT cover_face_id FROM persons WHERE id = ?", (person_id,)).fetchone()
        if not p_row:
            return []
        cover_id = int(p_row["cover_face_id"]) if p_row["cover_face_id"] is not None else -1

        rows = conn.execute(
            f"""
            SELECT
                f.id AS face_id,
                f.media_id,
                f.crop_rel_path,
                f.timestamp_sec,
                f.det_score,
                m.filename,
                m.media_type,
                m.taken_at,
                {DEDUP_KEY_SQL} AS dkey
            FROM faces f
            JOIN media_files m ON m.id = f.media_id AND m.status = 'ok'
            WHERE f.person_id = ? AND f.not_face = 0 AND f.crop_rel_path IS NOT NULL AND f.crop_rel_path != ''
            ORDER BY CASE WHEN f.id = ? THEN 0 ELSE 1 END, f.det_score DESC
            LIMIT 80
            """,
            (person_id, cover_id),
        ).fetchall()

        out: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()
        fallback: List[Any] = []
        max_n = max(1, int(limit))
        for r in rows:
            mid = int(r["media_id"])
            dkey = str(r["dkey"])
            item = {
                "face_id": int(r["face_id"]),
                "media_id": mid,
                "crop_rel_path": str(r["crop_rel_path"]),
                "timestamp_sec": r["timestamp_sec"],
                "det_score": round(float(r["det_score"] or 0.0), 3),
                "filename": str(r["filename"]),
                "media_type": str(r["media_type"]),
                "taken_at": r["taken_at"],
                "is_cover": int(r["face_id"]) == cover_id,
            }
            if dkey not in seen_keys:
                seen_keys.add(dkey)
                out.append(item)
                if len(out) >= max_n:
                    break
            else:
                fallback.append(item)
        if len(out) < max_n:
            out.extend(fallback[: max_n - len(out)])
        return out

    # --- Projekty střihu ---

    def list_clip_projects(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.created_at, p.updated_at,
                   COUNT(ci.id) AS n,
                   COALESCE(SUM(MAX(0, COALESCE(ci.out_sec, m.duration_sec, 0) - ci.in_sec)), 0) AS total_sec
            FROM clip_projects p
            LEFT JOIN clip_items ci ON ci.project_id = p.id
            LEFT JOIN media_files m ON m.id = ci.media_id
            GROUP BY p.id
            ORDER BY p.updated_at DESC, p.id DESC
            """
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": str(r["name"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "item_count": int(r["n"] or 0),
                "total_sec": round(float(r["total_sec"] or 0.0), 2),
            }
            for r in rows
        ]

    def create_clip_project(self, name: str) -> int:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO clip_projects (name, created_at, updated_at) VALUES (?, ?, ?)",
                (name.strip() or "Nový střih", now, now),
            )
            return int(cur.lastrowid)

    def rename_clip_project(self, project_id: int, name: str) -> bool:
        with self.transaction() as conn:
            self._push_history(conn, project_id, "Přejmenování projektu")
            cur = conn.execute(
                "UPDATE clip_projects SET name = ?, updated_at = ? WHERE id = ?",
                (name.strip(), utc_now_iso(), int(project_id)),
            )
            return cur.rowcount > 0

    def delete_clip_project(self, project_id: int) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM clip_projects WHERE id = ?", (int(project_id),)).rowcount > 0

    def _touch_project(self, conn: sqlite3.Connection, project_id: int) -> None:
        conn.execute("UPDATE clip_projects SET updated_at = ? WHERE id = ?", (utc_now_iso(), int(project_id)))

    def _enrich_panels(self, conn: sqlite3.Connection, panels: List[Dict[str, Any]], slot_len: float) -> List[Dict[str, Any]]:
        from findex.video_render import detect_face_focus

        enriched: List[Dict[str, Any]] = []
        for p in panels[:2]:
            mid = int(p["media_id"])
            m = conn.execute(
                "SELECT id, source_id, rel_path, folder, filename, media_type, duration_sec, fps, width, height, thumb_rel_path "
                "FROM media_files WHERE id = ?",
                (mid,),
            ).fetchone()
            if not m:
                continue
            dur = float(m["duration_sec"]) if m["duration_sec"] is not None else None
            p_in = float(p.get("in_sec") or 0.0)
            p_out = p.get("out_sec")
            if m["media_type"] == "photo":
                p_in = 0.0
                p_out = float(p_out) if p_out is not None else slot_len
            else:
                if p_out is None:
                    p_out = min(dur, p_in + slot_len) if dur else (p_in + slot_len)
                elif dur:
                    p_in = min(p_in, max(0.0, dur - 0.1))
                    p_out = min(float(p_out), dur)
            frame_thumb = None
            if m["media_type"] == "video":
                fr = conn.execute(
                    "SELECT thumb_rel_path FROM video_frames WHERE media_id = ? AND thumb_rel_path IS NOT NULL "
                    "ORDER BY ABS(timestamp_sec - ?) ASC LIMIT 1",
                    (mid, p_in + max(0.0, (float(p_out) - p_in) / 3.0)),
                ).fetchone()
                frame_thumb = fr["thumb_rel_path"] if fr else None
            p_face_cx, p_face_cy = detect_face_focus(self, int(m["id"]), p_in, float(p_out)) or (None, None)
            enriched.append({
                **p,
                "in_sec": round(p_in, 3),
                "out_sec": round(float(p_out), 3),
                "face_crop_x": p_face_cx,
                "face_crop_y": p_face_cy,
                "source_id": int(m["source_id"] or 1),
                "source_alias": self.source_aliases.get(int(m["source_id"] or 1), ""),
                "rel_path": str(m["rel_path"]),
                "folder": str(m["folder"] or ""),
                "filename": str(m["filename"]),
                "media_type": str(m["media_type"]),
                "duration_sec": dur,
                "fps": float(m["fps"]) if m["fps"] else None,
                "width": m["width"],
                "height": m["height"],
                "thumb_rel_path": frame_thumb or m["thumb_rel_path"],
            })
        return enriched

    def get_clip_project(self, project_id: int) -> Optional[Dict[str, Any]]:
        from findex.video_render import (
            clip_timeline_positions,
            detect_face_focus,
            effective_clip_length,
            normalize_clip_effects,
            normalize_overlay,
            normalize_project_settings,
            normalize_voiceover,
        )

        conn = self._get_conn()
        p = conn.execute("SELECT * FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
        if not p:
            return None
        pkeys = p.keys()
        settings = normalize_project_settings(p["settings_json"] if "settings_json" in pkeys else None)
        try:
            raw_ov = json.loads((p["overlays_json"] if "overlays_json" in pkeys else None) or "[]")
            overlays = [normalize_overlay(o) for o in raw_ov if isinstance(o, dict) and str(o.get("text") or "").strip()]
        except Exception:
            overlays = []
        try:
            raw_vo = json.loads((p["voiceovers_json"] if "voiceovers_json" in pkeys else None) or "[]")
            voiceovers = [normalize_voiceover(v) for v in raw_vo if isinstance(v, dict) and str(v.get("path") or "").strip()]
        except Exception:
            voiceovers = []

        items: List[Dict[str, Any]] = []
        for r in conn.execute(
            """
            SELECT ci.id, ci.media_id, ci.in_sec, ci.out_sec, ci.position, ci.note, ci.effects_json,
                   m.source_id, m.rel_path, m.folder, m.filename, m.media_type, m.duration_sec, m.fps,
                   m.width, m.height, m.taken_at, m.thumb_rel_path
            FROM clip_items ci
            JOIN media_files m ON m.id = ci.media_id
            WHERE ci.project_id = ?
            ORDER BY ci.position ASC, ci.id ASC
            """,
            (int(project_id),),
        ).fetchall():
            dur = float(r["duration_sec"]) if r["duration_sec"] is not None else None
            t_in = float(r["in_sec"] or 0.0)
            t_out = float(r["out_sec"]) if r["out_sec"] is not None else (dur if dur is not None else t_in)
            effects = normalize_clip_effects(r["effects_json"])
            length_sec = effective_clip_length(t_in, t_out, effects)
            if effects.get("panels"):
                effects["panels"] = self._enrich_panels(conn, effects["panels"], length_sec)
            frame_thumb = None
            if r["media_type"] == "video":
                fr = conn.execute(
                    """
                    SELECT thumb_rel_path FROM video_frames
                    WHERE media_id = ? AND thumb_rel_path IS NOT NULL
                    ORDER BY ABS(timestamp_sec - ?) ASC LIMIT 1
                    """,
                    (int(r["media_id"]), t_in + (t_out - t_in) / 3),
                ).fetchone()
                frame_thumb = fr["thumb_rel_path"] if fr else None
            face_cx, face_cy = detect_face_focus(self, int(r["media_id"]), t_in, t_out) or (None, None)
            items.append(
                {
                    "id": int(r["id"]),
                    "media_id": int(r["media_id"]),
                    "in_sec": round(t_in, 3),
                    "out_sec": round(t_out, 3),
                    "length_sec": length_sec,
                    "position": int(r["position"]),
                    "note": str(r["note"] or ""),
                    "effects": effects,
                    "face_crop_x": face_cx,
                    "face_crop_y": face_cy,
                    "source_id": int(r["source_id"] or 1),
                    "source_alias": self.source_aliases.get(int(r["source_id"] or 1), ""),
                    "rel_path": str(r["rel_path"]),
                    "folder": str(r["folder"] or ""),
                    "filename": str(r["filename"]),
                    "media_type": str(r["media_type"]),
                    "duration_sec": dur,
                    "fps": float(r["fps"]) if r["fps"] else None,
                    "width": r["width"],
                    "height": r["height"],
                    "taken_at": r["taken_at"],
                    "thumb_rel_path": frame_thumb or r["thumb_rel_path"],
                }
            )
        tl_pos, total_sec = clip_timeline_positions(items)
        for it, pos_info in zip(items, tl_pos):
            it["start_sec"] = pos_info["start_sec"]
            it["end_sec"] = pos_info["end_sec"]
            it["overlap_sec"] = pos_info["overlap_sec"]
        return {
            "id": int(p["id"]),
            "name": str(p["name"]),
            "created_at": p["created_at"],
            "updated_at": p["updated_at"],
            "items": items,
            "total_sec": total_sec,
            "settings": settings,
            "overlays": overlays,
            "voiceovers": voiceovers,
            "music": self._project_music(p),
            "history": self.clip_history_state(int(project_id)),
        }

    def add_clip_items(
        self,
        project_id: int,
        items: Sequence[Dict[str, Any]],
        *,
        skip_existing: bool = False,
        skipped_out: Optional[List[int]] = None,
    ) -> List[int]:
        """Přidá záběry na konec projektu. Fotka = statický záběr (out_sec = in_sec + 3 s, když chybí).

        Při `skip_existing=True` přeskočí fotku nebo celé video, které už v projektu je (včetně
        split-screen panelů), a u videa s konkrétním časovým úsekem přeskočí shodný úsek.
        """
        from findex.video_render import normalize_clip_effects

        ids: List[int] = []
        now = utc_now_iso()
        tol = 0.35
        with self.transaction() as conn:
            if not conn.execute("SELECT 1 FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone():
                raise KeyError(project_id)

            existing_media_ids: set[int] = set()
            existing_ranges: Dict[int, List[Tuple[float, Optional[float]]]] = {}
            if skip_existing:
                for row in conn.execute(
                    "SELECT media_id, in_sec, out_sec, effects_json FROM clip_items WHERE project_id = ?",
                    (int(project_id),),
                ).fetchall():
                    ex_mid = int(row["media_id"])
                    ex_in = float(row["in_sec"] or 0.0)
                    ex_out = float(row["out_sec"]) if row["out_sec"] is not None else None
                    existing_media_ids.add(ex_mid)
                    existing_ranges.setdefault(ex_mid, []).append((ex_in, ex_out))
                    if row["effects_json"]:
                        try:
                            eff_existing = json.loads(row["effects_json"])
                        except Exception:
                            eff_existing = None
                        if isinstance(eff_existing, dict):
                            for pan in eff_existing.get("panels") or []:
                                if not isinstance(pan, dict) or pan.get("media_id") is None:
                                    continue
                                p_mid = int(pan["media_id"])
                                p_in = float(pan.get("in_sec") or 0.0)
                                p_out = float(pan["out_sec"]) if pan.get("out_sec") is not None else None
                                existing_media_ids.add(p_mid)
                                existing_ranges.setdefault(p_mid, []).append((p_in, p_out))

            to_insert: List[Tuple[int, float, float, str, Optional[str]]] = []
            for it in items:
                mid = int(it["media_id"])
                m = conn.execute("SELECT media_type, duration_sec FROM media_files WHERE id = ?", (mid,)).fetchone()
                if not m:
                    continue
                dur = float(m["duration_sec"]) if m["duration_sec"] is not None else None
                raw_in = it.get("in_sec")
                raw_out = it.get("out_sec")
                has_explicit_range = (
                    m["media_type"] == "video"
                    and (raw_in not in (None, "") or raw_out not in (None, ""))
                )
                t_in = max(0.0, float(raw_in or 0.0))
                if m["media_type"] == "photo":
                    t_in = 0.0
                    t_out = float(raw_out) if raw_out not in (None, "") else 3.0
                else:
                    t_out = float(raw_out) if raw_out not in (None, "") else (dur if dur else t_in + 5.0)
                    if dur:
                        t_in = min(t_in, max(0.0, dur - 0.1))
                        t_out = min(t_out, dur)
                if t_out <= t_in:
                    t_out = t_in + (min(2.0, dur - t_in) if dur and dur - t_in > 0.1 else 2.0)

                r_in = round(t_in, 3)
                r_out = round(t_out, 3)

                if skip_existing:
                    is_dup = False
                    if m["media_type"] == "photo" or not has_explicit_range:
                        is_dup = mid in existing_media_ids
                    else:
                        for ex_in, ex_out in existing_ranges.get(mid, ()):
                            if ex_out is None:
                                if abs(ex_in - r_in) <= tol:
                                    is_dup = True
                                    break
                            elif abs(ex_in - r_in) <= tol and abs(ex_out - r_out) <= tol:
                                is_dup = True
                                break
                    if is_dup:
                        if skipped_out is not None:
                            skipped_out.append(mid)
                        continue
                    existing_media_ids.add(mid)
                    existing_ranges.setdefault(mid, []).append((r_in, r_out))

                raw_eff = dict(it.get("effects") or {}) if isinstance(it.get("effects"), dict) else {}
                if it.get("panels") and not raw_eff.get("panels"):
                    raw_eff["panels"] = it["panels"]
                eff_json = json.dumps(normalize_clip_effects(raw_eff), ensure_ascii=False) if raw_eff else None
                to_insert.append((mid, r_in, r_out, str(it.get("note") or ""), eff_json))

            if not to_insert:
                return ids

            self._push_history(conn, project_id, "Přidání záběrů" if len(to_insert) != 1 else "Přidání záběru")
            pos = int(conn.execute(
                "SELECT COALESCE(MAX(position), -1) FROM clip_items WHERE project_id = ?", (int(project_id),)
            ).fetchone()[0]) + 1
            for mid, r_in, r_out, note, eff_json in to_insert:
                cur = conn.execute(
                    """
                    INSERT INTO clip_items (project_id, media_id, in_sec, out_sec, position, note, effects_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (int(project_id), mid, r_in, r_out, pos, note, eff_json, now),
                )
                ids.append(int(cur.lastrowid))
                pos += 1
            self._touch_project(conn, project_id)
        return ids

    def update_clip_item(
        self,
        item_id: int,
        in_sec: Optional[float] = None,
        out_sec: Optional[float] = None,
        note: Optional[str] = None,
        effects: Optional[Dict[str, Any]] = None,
    ) -> bool:
        from findex.video_render import normalize_clip_effects

        with self.transaction() as conn:
            r = conn.execute(
                """
                SELECT ci.project_id, ci.in_sec, ci.out_sec, ci.effects_json, m.duration_sec, m.media_type
                FROM clip_items ci JOIN media_files m ON m.id = ci.media_id WHERE ci.id = ?
                """,
                (int(item_id),),
            ).fetchone()
            if not r:
                return False
            dur = float(r["duration_sec"]) if r["duration_sec"] is not None and r["media_type"] == "video" else None
            t_in = float(r["in_sec"]) if in_sec is None else max(0.0, float(in_sec))
            t_out = float(r["out_sec"] if r["out_sec"] is not None else (dur or t_in)) if out_sec is None else float(out_sec)
            if dur:
                t_in = min(t_in, max(0.0, dur - 0.1))
                t_out = min(t_out, dur)
            if t_out <= t_in:
                raise ValueError("Konec záběru musí být až za začátkem.")
            eff_json = r["effects_json"]
            if effects is not None:
                merged = normalize_clip_effects(r["effects_json"])
                for k, v in effects.items():
                    if k in merged:
                        merged[k] = v
                eff_json = json.dumps(normalize_clip_effects(merged), ensure_ascii=False)
            self._push_history(conn, int(r["project_id"]), "Úprava záběru")
            conn.execute(
                "UPDATE clip_items SET in_sec = ?, out_sec = ?, note = COALESCE(?, note), effects_json = ? WHERE id = ?",
                (round(t_in, 3), round(t_out, 3), note, eff_json, int(item_id)),
            )
            self._touch_project(conn, int(r["project_id"]))
            return True

    def combine_clip_items_split(self, project_id: int, item_ids: Sequence[int]) -> Optional[int]:
        """Spojí 2 nebo 3 existující záběry projektu do jednoho split-screen slotu (vedle sebe)."""
        from findex.video_render import normalize_clip_effects

        uniq = list(dict.fromkeys(int(i) for i in item_ids))
        if len(uniq) < 2 or len(uniq) > 3:
            raise ValueError("Pro zobrazení vedle sebe vyberte 2 nebo 3 záběry.")
        with self.transaction() as conn:
            rows = conn.execute(
                f"SELECT id, media_id, in_sec, out_sec, note, effects_json, position FROM clip_items "
                f"WHERE project_id = ? AND id IN ({','.join('?' for _ in uniq)})",
                [int(project_id), *uniq],
            ).fetchall()
            by_id = {int(r["id"]): r for r in rows}
            ordered = [by_id[i] for i in uniq if i in by_id]
            if len(ordered) < 2:
                raise ValueError("Vybrané záběry nebyly v projektu nalezeny.")
            primary = ordered[0]
            eff = normalize_clip_effects(primary["effects_json"])
            panels = list(eff.get("panels") or [])
            for other in ordered[1:]:
                if len(panels) >= 2:
                    break
                o_eff = normalize_clip_effects(other["effects_json"])
                panels.append({
                    "media_id": int(other["media_id"]),
                    "in_sec": float(other["in_sec"] or 0.0),
                    "out_sec": float(other["out_sec"]) if other["out_sec"] is not None else None,
                    "speed": o_eff["speed"],
                    "crop_x": o_eff["crop_x"],
                    "crop_y": o_eff["crop_y"],
                    "zoom": o_eff["zoom"],
                    "ken_burns": o_eff["ken_burns"],
                    "color_preset": o_eff["color_preset"],
                    "volume": 0.0,
                    "muted": True,
                })
            eff["panels"] = panels[:2]
            self._push_history(conn, int(project_id), f"Vedle sebe ({len(eff['panels']) + 1}×)")
            conn.execute(
                "UPDATE clip_items SET effects_json = ? WHERE id = ?",
                (json.dumps(normalize_clip_effects(eff), ensure_ascii=False), int(primary["id"])),
            )
            for other in ordered[1:]:
                conn.execute("DELETE FROM clip_items WHERE id = ?", (int(other["id"]),))
            self._touch_project(conn, int(project_id))
            return int(primary["id"])

    def unsplit_clip_item(self, item_id: int) -> List[int]:
        """Rozdělí split-screen záběr zpět na samostatné záběry za sebou."""
        from findex.video_render import normalize_clip_effects

        now = utc_now_iso()
        with self.transaction() as conn:
            r = conn.execute(
                "SELECT id, project_id, in_sec, out_sec, position, effects_json FROM clip_items WHERE id = ?",
                (int(item_id),),
            ).fetchone()
            if not r:
                return []
            pid = int(r["project_id"])
            eff = normalize_clip_effects(r["effects_json"])
            panels = list(eff.get("panels") or [])
            if not panels:
                return [int(r["id"])]
            self._push_history(conn, pid, "Rozdělení záběrů vedle sebe")
            eff["panels"] = []
            conn.execute(
                "UPDATE clip_items SET effects_json = ? WHERE id = ?",
                (json.dumps(eff, ensure_ascii=False), int(r["id"])),
            )
            slot_len = max(0.5, float(r["out_sec"] or 3.0) - float(r["in_sec"] or 0.0))
            all_ids = [int(x["id"]) for x in conn.execute(
                "SELECT id FROM clip_items WHERE project_id = ? ORDER BY position, id", (pid,)
            ).fetchall()]
            idx_after = all_ids.index(int(r["id"])) + 1
            created: List[int] = [int(r["id"])]
            for p in panels:
                p_in = float(p.get("in_sec") or 0.0)
                p_out = float(p["out_sec"]) if p.get("out_sec") is not None else (p_in + slot_len)
                if p_out <= p_in:
                    p_out = p_in + slot_len
                p_eff = normalize_clip_effects({
                    "speed": p.get("speed", 1.0),
                    "crop_x": p.get("crop_x"),
                    "crop_y": p.get("crop_y", 0.5),
                    "zoom": p.get("zoom", 1.0),
                    "ken_burns": p.get("ken_burns", "none"),
                    "color_preset": p.get("color_preset", "none"),
                })
                cur = conn.execute(
                    "INSERT INTO clip_items (project_id, media_id, in_sec, out_sec, position, note, effects_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (pid, int(p["media_id"]), round(p_in, 3), round(p_out, 3), 9999, "", json.dumps(p_eff, ensure_ascii=False), now),
                )
                created.append(int(cur.lastrowid))
            new_order = all_ids[:idx_after] + created[1:] + all_ids[idx_after:]
            for pos, iid in enumerate(new_order):
                conn.execute("UPDATE clip_items SET position = ? WHERE id = ?", (pos, iid))
            self._touch_project(conn, pid)
            return created

    def update_project_settings(self, project_id: int, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        from findex.video_render import normalize_project_settings

        with self.transaction() as conn:
            p = conn.execute("SELECT settings_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return None
            cur = normalize_project_settings(p["settings_json"])
            for k, v in patch.items():
                if v is not None and k in cur:
                    cur[k] = v
            norm = normalize_project_settings(cur)
            self._push_history(conn, int(project_id), "Nastavení formátu a renderu")
            conn.execute(
                "UPDATE clip_projects SET settings_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(norm, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return norm

    def add_project_overlay(self, project_id: int, overlay: Dict[str, Any]) -> Dict[str, Any]:
        from findex.video_render import normalize_overlay

        ov = normalize_overlay(overlay)
        if not ov["text"]:
            raise ValueError("Text nesmí být prázdný.")
        with self.transaction() as conn:
            p = conn.execute("SELECT overlays_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                raise KeyError(project_id)
            cur = json.loads(p["overlays_json"] or "[]") if p["overlays_json"] else []
            self._push_history(conn, int(project_id), "Přidání textu")
            cur.append(ov)
            cur.sort(key=lambda x: float(x.get("start_sec") or 0.0))
            conn.execute(
                "UPDATE clip_projects SET overlays_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cur, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return ov

    def update_project_overlay(self, project_id: int, overlay_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        from findex.video_render import normalize_overlay

        with self.transaction() as conn:
            p = conn.execute("SELECT overlays_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return None
            cur = json.loads(p["overlays_json"] or "[]") if p["overlays_json"] else []
            updated = None
            for i, ov in enumerate(cur):
                if str(ov.get("id")) == str(overlay_id):
                    merged = {**ov, **{k: v for k, v in patch.items() if v is not None}, "id": ov["id"]}
                    updated = normalize_overlay(merged)
                    if not updated["text"]:
                        raise ValueError("Text nesmí být prázdný.")
                    self._push_history(conn, int(project_id), "Úprava textu")
                    cur[i] = updated
                    break
            if updated is None:
                return None
            cur.sort(key=lambda x: float(x.get("start_sec") or 0.0))
            conn.execute(
                "UPDATE clip_projects SET overlays_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cur, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return updated

    def delete_project_overlay(self, project_id: int, overlay_id: str) -> bool:
        with self.transaction() as conn:
            p = conn.execute("SELECT overlays_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return False
            cur = json.loads(p["overlays_json"] or "[]") if p["overlays_json"] else []
            nxt = [ov for ov in cur if str(ov.get("id")) != str(overlay_id)]
            if len(nxt) == len(cur):
                return False
            self._push_history(conn, int(project_id), "Odebrání textu")
            conn.execute(
                "UPDATE clip_projects SET overlays_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(nxt, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return True

    def add_project_voiceover(self, project_id: int, voiceover: Dict[str, Any]) -> Dict[str, Any]:
        from findex.video_render import normalize_voiceover

        vo = normalize_voiceover(voiceover)
        if not vo["path"]:
            raise ValueError("Chybí cesta k souboru s dabingem.")
        with self.transaction() as conn:
            p = conn.execute("SELECT voiceovers_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                raise KeyError(project_id)
            cur = json.loads(p["voiceovers_json"] or "[]") if p["voiceovers_json"] else []
            self._push_history(conn, int(project_id), "Přidání dabingu")
            cur.append(vo)
            cur.sort(key=lambda x: float(x.get("start_sec") or 0.0))
            conn.execute(
                "UPDATE clip_projects SET voiceovers_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cur, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return vo

    def update_project_voiceover(self, project_id: int, vo_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        from findex.video_render import normalize_voiceover

        with self.transaction() as conn:
            p = conn.execute("SELECT voiceovers_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return None
            cur = json.loads(p["voiceovers_json"] or "[]") if p["voiceovers_json"] else []
            updated = None
            for i, vo in enumerate(cur):
                if str(vo.get("id")) == str(vo_id):
                    merged = {**vo, **{k: v for k, v in patch.items() if v is not None}, "id": vo["id"]}
                    updated = normalize_voiceover(merged)
                    self._push_history(conn, int(project_id), "Úprava dabingu")
                    cur[i] = updated
                    break
            if updated is None:
                return None
            cur.sort(key=lambda x: float(x.get("start_sec") or 0.0))
            conn.execute(
                "UPDATE clip_projects SET voiceovers_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cur, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return updated

    def delete_project_voiceover(self, project_id: int, vo_id: str) -> bool:
        with self.transaction() as conn:
            p = conn.execute("SELECT voiceovers_json FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return False
            cur = json.loads(p["voiceovers_json"] or "[]") if p["voiceovers_json"] else []
            nxt = [vo for vo in cur if str(vo.get("id")) != str(vo_id)]
            if len(nxt) == len(cur):
                return False
            self._push_history(conn, int(project_id), "Odebrání dabingu")
            conn.execute(
                "UPDATE clip_projects SET voiceovers_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(nxt, ensure_ascii=False), utc_now_iso(), int(project_id)),
            )
            return True

    def delete_clip_item(self, item_id: int) -> bool:
        with self.transaction() as conn:
            r = conn.execute("SELECT project_id FROM clip_items WHERE id = ?", (int(item_id),)).fetchone()
            if not r:
                return False
            self._push_history(conn, int(r["project_id"]), "Odebrání záběru")
            conn.execute("DELETE FROM clip_items WHERE id = ?", (int(item_id),))
            self._touch_project(conn, int(r["project_id"]))
            return True

    def _insert_after(self, conn: sqlite3.Connection, item: Any, **changes: Any) -> int:
        conn.execute(
            "UPDATE clip_items SET position = position + 1 WHERE project_id = ? AND (position > ? OR (position = ? AND id > ?))",
            (int(item["project_id"]), int(item["position"]), int(item["position"]), int(item["id"])),
        )
        row = {**dict(item), **changes}
        cur = conn.execute(
            "INSERT INTO clip_items (project_id, media_id, in_sec, out_sec, position, note, effects_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (row["project_id"], row["media_id"], row["in_sec"], row["out_sec"], int(item["position"]) + 1,
             row["note"], row["effects_json"], utc_now_iso()),
        )
        return int(cur.lastrowid)

    def split_clip_item(self, item_id: int, at_sec: float) -> Optional[Tuple[int, int]]:
        """
        Rozdělí záběr na dva. ``at_sec`` = kolik sekund od začátku záběru na časové ose (po započtení rychlosti).
        Přechod a náběh zvuku zůstanou první části, doznění druhé, takže střih uprostřed není slyšet ani vidět.
        """
        from findex.video_render import normalize_clip_effects

        with self.transaction() as conn:
            r = conn.execute(
                "SELECT ci.*, m.duration_sec, m.media_type FROM clip_items ci JOIN media_files m ON m.id = ci.media_id "
                "WHERE ci.id = ?", (int(item_id),)
            ).fetchone()
            if not r:
                return None
            eff = normalize_clip_effects(r["effects_json"])
            speed = float(eff["speed"]) if r["media_type"] == "video" else 1.0
            t_in = float(r["in_sec"])
            t_out = float(r["out_sec"] if r["out_sec"] is not None else (r["duration_sec"] or t_in))
            off = float(at_sec) * speed
            if float(at_sec) < 0.1 or (t_out - t_in - off) / speed < 0.1:
                raise ValueError("Místo řezu musí být aspoň 0,1 s od začátku i konce záběru.")
            first, second = dict(eff), dict(eff)
            first["audio_fade_out"] = second["audio_fade_in"] = 0.0
            second["transition"] = "none"
            second["panels"] = [
                {**p, "in_sec": round(float(p["in_sec"]) + float(at_sec) * float(p.get("speed") or 1.0), 3)} for p in eff["panels"]
            ]
            # Pozpátku se jako první hraje konec úseku
            cut = t_out - off if eff["reverse"] else t_in + off
            a, b = ((cut, t_out), (t_in, cut)) if eff["reverse"] else ((t_in, cut), (cut, t_out))
            if r["media_type"] == "photo":
                a, b = (0.0, off), (0.0, t_out - t_in - off)
            self._push_history(conn, int(r["project_id"]), "Rozdělení záběru")
            conn.execute(
                "UPDATE clip_items SET in_sec = ?, out_sec = ?, effects_json = ? WHERE id = ?",
                (round(a[0], 3), round(a[1], 3), json.dumps(first, ensure_ascii=False), int(item_id)),
            )
            new_id = self._insert_after(
                conn, conn.execute("SELECT * FROM clip_items WHERE id = ?", (int(item_id),)).fetchone(),
                in_sec=round(b[0], 3), out_sec=round(b[1], 3), effects_json=json.dumps(second, ensure_ascii=False),
            )
            self._touch_project(conn, int(r["project_id"]))
            return int(item_id), new_id

    def duplicate_clip_item(self, item_id: int) -> Optional[int]:
        with self.transaction() as conn:
            r = conn.execute("SELECT * FROM clip_items WHERE id = ?", (int(item_id),)).fetchone()
            if not r:
                return None
            self._push_history(conn, int(r["project_id"]), "Zdvojení záběru")
            new_id = self._insert_after(conn, r)
            self._touch_project(conn, int(r["project_id"]))
            return new_id

    def duplicate_clip_project(self, project_id: int, name: Optional[str] = None) -> Optional[int]:
        """Kopie celého střihu (záběry, hudba, texty, dabing, nastavení) na zkoušení jiné verze."""
        with self.transaction() as conn:
            p = conn.execute("SELECT * FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
            if not p:
                return None
            snap = self._project_snapshot(conn, project_id)
            now = utc_now_iso()
            new_name = (name or "").strip() or f"{p['name']} (kopie)"
            new_id = int(conn.execute(
                "INSERT INTO clip_projects (name, created_at, updated_at) VALUES (?, ?, ?)", (new_name, now, now)
            ).lastrowid)
            snap["name"] = new_name
            for it in snap["items"]:
                it["id"] = None
            self._restore_snapshot(conn, new_id, snap)
            return new_id

    def reorder_clip_items(self, project_id: int, item_ids: Sequence[int]) -> None:
        with self.transaction() as conn:
            existing = [int(r["id"]) for r in conn.execute(
                "SELECT id FROM clip_items WHERE project_id = ? ORDER BY position, id", (int(project_id),)
            ).fetchall()]
            wanted = [int(i) for i in item_ids if int(i) in set(existing)]
            self._push_history(conn, project_id, "Změna pořadí")
            # Co v novém pořadí chybí, zůstane na konci v původním pořadí
            order = wanted + [i for i in existing if i not in set(wanted)]
            for pos, iid in enumerate(order):
                conn.execute("UPDATE clip_items SET position = ? WHERE id = ?", (pos, iid))
            self._touch_project(conn, project_id)

    # --- Hudba v projektu ---

    @staticmethod
    def _project_music(p: Any) -> Optional[Dict[str, Any]]:
        keys = p.keys()
        path = p["music_path"] if "music_path" in keys else None
        if not path:
            return None
        try:
            beats = json.loads(p["music_beats_json"] or "null") if "music_beats_json" in keys else None
        except Exception:
            beats = None
        return {
            "path": str(path),
            "name": re.sub(r"^\d{3}_", "", str(path).replace("\\", "/").rsplit("/", 1)[-1]),
            "offset_sec": float(p["music_offset"] or 0.0),
            "volume": float(p["music_volume"]) if p["music_volume"] is not None else 1.0,
            "audio_mode": str(p["audio_mode"] or "music"),
            "analysis": beats,
        }

    def set_project_music(self, project_id: int, path: Optional[str], analysis: Optional[Dict[str, Any]] = None,
                          offset_sec: Optional[float] = None, volume: Optional[float] = None,
                          audio_mode: Optional[str] = None) -> bool:
        with self.transaction() as conn:
            if not conn.execute("SELECT 1 FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone():
                return False
            self._push_history(conn, project_id, "Hudba" if path else "Odebrání hudby")
            if path is None:
                conn.execute(
                    "UPDATE clip_projects SET music_path = NULL, music_beats_json = NULL, music_offset = NULL WHERE id = ?",
                    (int(project_id),),
                )
            else:
                conn.execute(
                    """UPDATE clip_projects SET music_path = ?, music_beats_json = COALESCE(?, music_beats_json),
                       music_offset = COALESCE(?, music_offset, 0), music_volume = COALESCE(?, music_volume, 1),
                       audio_mode = COALESCE(?, audio_mode, 'music') WHERE id = ?""",
                    (path, json.dumps(analysis) if analysis is not None else None, offset_sec, volume, audio_mode,
                     int(project_id)),
                )
            self._touch_project(conn, project_id)
            return True

    def set_clip_times(self, project_id: int, times: Sequence[Tuple[int, float, float]], label: str) -> None:
        """Hromadná změna in/out (střih do hudby) jako jeden krok historie."""
        with self.transaction() as conn:
            self._push_history(conn, project_id, label)
            conn.executemany(
                "UPDATE clip_items SET in_sec = ?, out_sec = ? WHERE id = ? AND project_id = ?",
                [(round(float(a), 3), round(float(b), 3), int(i), int(project_id)) for i, a, b in times],
            )
            self._touch_project(conn, project_id)

    # --- Historie úprav projektu (zpět / znovu) ---

    HISTORY_LIMIT = 100

    def _project_snapshot(self, conn: sqlite3.Connection, project_id: int) -> Dict[str, Any]:
        p = conn.execute("SELECT * FROM clip_projects WHERE id = ?", (int(project_id),)).fetchone()
        items = [
            {
                "id": int(r["id"]),
                "media_id": int(r["media_id"]),
                "in_sec": r["in_sec"],
                "out_sec": r["out_sec"],
                "note": r["note"],
                "effects_json": r["effects_json"],
            }
            for r in conn.execute(
                "SELECT id, media_id, in_sec, out_sec, note, effects_json FROM clip_items WHERE project_id = ? ORDER BY position, id",
                (int(project_id),),
            ).fetchall()
        ]
        keys = p.keys() if p else []
        extra_cols = ("music_path", "music_offset", "music_volume", "audio_mode", "music_beats_json",
                      "settings_json", "overlays_json", "voiceovers_json")
        return {
            "name": p["name"] if p else "",
            "music": {k: p[k] for k in extra_cols if k in keys} if p else {},
            "items": items,
        }

    def _push_history(self, conn: sqlite3.Connection, project_id: int, label: str, kind: str = "undo",
                      clear_redo: bool = True) -> None:
        snap = self._project_snapshot(conn, project_id)
        conn.execute(
            "INSERT INTO clip_history(project_id, kind, label, snapshot_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (int(project_id), kind, label, json.dumps(snap, ensure_ascii=False), utc_now_iso()),
        )
        if clear_redo:
            conn.execute("DELETE FROM clip_history WHERE project_id = ? AND kind = 'redo'", (int(project_id),))
        conn.execute(
            """DELETE FROM clip_history WHERE project_id = ? AND kind = ? AND id NOT IN (
                 SELECT id FROM clip_history WHERE project_id = ? AND kind = ? ORDER BY id DESC LIMIT ?)""",
            (int(project_id), kind, int(project_id), kind, self.HISTORY_LIMIT),
        )

    def _restore_snapshot(self, conn: sqlite3.Connection, project_id: int, snap: Dict[str, Any]) -> None:
        now = utc_now_iso()
        conn.execute("DELETE FROM clip_items WHERE project_id = ?", (int(project_id),))
        valid = {int(r[0]) for r in conn.execute(
            f"SELECT id FROM media_files WHERE id IN ({','.join('?' for _ in snap['items']) or 'NULL'})",
            [int(it["media_id"]) for it in snap["items"]],
        ).fetchall()} if snap["items"] else set()
        for pos, it in enumerate(it for it in snap["items"] if int(it["media_id"]) in valid):
            # Stejná ID záběrů jako předtím (agent i UI na ně můžou dál odkazovat)
            iid = it.get("id")
            if iid is not None and conn.execute("SELECT 1 FROM clip_items WHERE id = ?", (int(iid),)).fetchone():
                iid = None
            conn.execute(
                "INSERT INTO clip_items(id, project_id, media_id, in_sec, out_sec, position, note, effects_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (iid, int(project_id), int(it["media_id"]), it["in_sec"], it["out_sec"], pos,
                 it.get("note") or "", it.get("effects_json"), now),
            )
        music = snap.get("music") or {}
        sets = ["name = ?"] + [f"{k} = ?" for k in music]
        conn.execute(
            f"UPDATE clip_projects SET {', '.join(sets)}, updated_at = ? WHERE id = ?",
            [snap.get("name") or "Střih", *music.values(), now, int(project_id)],
        )

    def _history_step(self, project_id: int, take: str, give: str) -> Optional[str]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id, label, snapshot_json FROM clip_history WHERE project_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
                (int(project_id), take),
            ).fetchone()
            if not row:
                return None
            self._push_history(conn, project_id, str(row["label"]), kind=give, clear_redo=False)
            self._restore_snapshot(conn, project_id, json.loads(row["snapshot_json"]))
            conn.execute("DELETE FROM clip_history WHERE id = ?", (int(row["id"]),))
            return str(row["label"])

    def undo_clip_project(self, project_id: int) -> Optional[str]:
        """Vrátí poslední změnu; vrací její popis (nebo None, když není co vracet)."""
        return self._history_step(project_id, "undo", "redo")

    def redo_clip_project(self, project_id: int) -> Optional[str]:
        return self._history_step(project_id, "redo", "undo")

    def clip_history_state(self, project_id: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for kind in ("undo", "redo"):
            r = self._get_conn().execute(
                "SELECT label, COUNT(*) OVER () AS n FROM clip_history WHERE project_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
                (int(project_id), kind),
            ).fetchone()
            out[kind] = {"count": int(r["n"]), "label": str(r["label"])} if r else {"count": 0, "label": None}
        return out

    # --- Kolekce / alba (oblíbené záběry, B-roll knihovna) ---

    @staticmethod
    def _dup_media_ids(conn: sqlite3.Connection, media_ids: Sequence[int]) -> set:
        """Všechna ``media_id`` se stejným obsahem jako předané položky (včetně jich samotných)."""
        ids = list(dict.fromkeys(int(i) for i in media_ids))
        out = set(ids)
        if not ids:
            return out
        hashes: set = set()
        fkeys: set = set()
        gids: set = set()
        for i in range(0, len(ids), 900):
            sub = ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            for r in conn.execute(
                f"""
                SELECT m.content_hash, m.file_key,
                       (SELECT MIN(di.group_id) FROM duplicate_items di WHERE di.media_id = m.id) AS gid
                FROM media_files m WHERE m.id IN ({ph})
                """,
                tuple(sub),
            ):
                if r["content_hash"]:
                    hashes.add(str(r["content_hash"]))
                elif r["file_key"]:
                    fkeys.add(str(r["file_key"]))
                elif r["gid"] is not None:
                    gids.add(int(r["gid"]))
        for vals, col in ((sorted(hashes), "content_hash"), (sorted(fkeys), "file_key")):
            for i in range(0, len(vals), 900):
                sub = vals[i : i + 900]
                ph = ",".join("?" for _ in sub)
                for r in conn.execute(f"SELECT id FROM media_files WHERE status = 'ok' AND {col} IN ({ph})", tuple(sub)):
                    out.add(int(r[0]))
        if gids:
            glist = sorted(gids)
            for i in range(0, len(glist), 900):
                sub = glist[i : i + 900]
                ph = ",".join("?" for _ in sub)
                for r in conn.execute(
                    f"SELECT di.media_id FROM duplicate_items di JOIN media_files m ON m.id = di.media_id "
                    f"WHERE m.status = 'ok' AND di.group_id IN ({ph})",
                    tuple(sub),
                ):
                    out.add(int(r[0]))
        return out

    def list_collections(self) -> List[Dict[str, Any]]:
        rows = self._get_conn().execute(
            f"""
            SELECT c.*,
                   (SELECT COUNT(DISTINCT
                        {DEDUP_KEY_SQL} || '|' || COALESCE(CAST(x.in_sec AS TEXT), '') || '|' || COALESCE(CAST(x.out_sec AS TEXT), '')
                    )
                    FROM collection_items x
                    JOIN media_files m ON m.id = x.media_id
                    WHERE x.collection_id = c.id AND m.status = 'ok') AS n,
                   (SELECT m.thumb_rel_path FROM collection_items x JOIN media_files m ON m.id = x.media_id
                    WHERE x.collection_id = c.id AND m.status = 'ok' ORDER BY x.id DESC LIMIT 1) AS cover_thumb
            FROM collections c
            ORDER BY c.updated_at DESC, c.id DESC
            """
        ).fetchall()
        return [{"id": int(r["id"]), "name": str(r["name"]), "note": str(r["note"] or ""), "item_count": int(r["n"] or 0),
                 "cover_thumb": r["cover_thumb"], "updated_at": r["updated_at"]} for r in rows]

    def create_collection(self, name: str, note: str = "") -> int:
        now = utc_now_iso()
        with self.transaction() as conn:
            return int(conn.execute(
                "INSERT INTO collections(name, note, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name.strip() or "Kolekce", note, now, now),
            ).lastrowid)

    def rename_collection(self, collection_id: int, name: str, note: Optional[str] = None) -> bool:
        with self.transaction() as conn:
            return conn.execute("UPDATE collections SET name = ?, note = COALESCE(?, note), updated_at = ? WHERE id = ?",
                                (name.strip(), note, utc_now_iso(), int(collection_id))).rowcount > 0

    def delete_collection(self, collection_id: int) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM collections WHERE id = ?", (int(collection_id),)).rowcount > 0

    def add_collection_items(self, collection_id: int, items: Sequence[Dict[str, Any]]) -> List[int]:
        now = utc_now_iso()
        ids: List[int] = []
        with self.transaction() as conn:
            if not conn.execute("SELECT 1 FROM collections WHERE id = ?", (int(collection_id),)).fetchone():
                raise KeyError(collection_id)
            existing: Dict[Tuple[str, Any, Any], int] = {}
            for er in conn.execute(
                f"""
                SELECT ci.id, ci.in_sec, ci.out_sec, {DEDUP_KEY_SQL} AS dkey
                FROM collection_items ci
                JOIN media_files m ON m.id = ci.media_id
                WHERE ci.collection_id = ?
                """,
                (int(collection_id),),
            ):
                existing[(str(er["dkey"]), er["in_sec"], er["out_sec"])] = int(er["id"])
            for it in items:
                mid = int(it["media_id"])
                mrow = conn.execute(
                    f"SELECT {DEDUP_KEY_SQL} AS dkey FROM media_files m WHERE m.id = ?",
                    (mid,),
                ).fetchone()
                if not mrow:
                    continue
                t_in = it.get("in_sec")
                t_out = it.get("out_sec")
                sig = (str(mrow["dkey"]), t_in, t_out)
                if sig in existing:
                    ids.append(existing[sig])
                    continue
                new_id = int(conn.execute(
                    "INSERT INTO collection_items(collection_id, media_id, in_sec, out_sec, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (int(collection_id), mid, t_in, t_out, str(it.get("note") or ""), now),
                ).lastrowid)
                existing[sig] = new_id
                ids.append(new_id)
            conn.execute("UPDATE collections SET updated_at = ? WHERE id = ?", (now, int(collection_id)))
        return ids

    def remove_collection_media(self, collection_id: int, media_ids: Sequence[int]) -> int:
        """Odebere z alba všechny položky (i úseky a duplicitní kopie) daných souborů. Soubory samotné zůstávají."""
        removed = 0
        with self.transaction() as conn:
            ids = sorted(self._dup_media_ids(conn, media_ids))
            for i in range(0, len(ids), 900):
                sub = ids[i : i + 900]
                ph = ",".join("?" for _ in sub)
                removed += conn.execute(
                    f"DELETE FROM collection_items WHERE collection_id = ? AND media_id IN ({ph})",
                    (int(collection_id), *sub),
                ).rowcount
            if removed:
                conn.execute("UPDATE collections SET updated_at = ? WHERE id = ?", (utc_now_iso(), int(collection_id)))
        return removed

    def collection_media_ids(self, collection_id: int) -> List[int]:
        conn = self._get_conn()
        direct = [int(r[0]) for r in conn.execute(
            "SELECT DISTINCT media_id FROM collection_items WHERE collection_id = ?", (int(collection_id),)
        ).fetchall()]
        return sorted(self._dup_media_ids(conn, direct))

    def delete_collection_item(self, item_id: int) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM collection_items WHERE id = ?", (int(item_id),)).rowcount > 0

    def get_collection(self, collection_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        c = conn.execute("SELECT * FROM collections WHERE id = ?", (int(collection_id),)).fetchone()
        if not c:
            return None
        items = []
        for r in conn.execute(
            f"""
            WITH dedup AS (
                SELECT ci.id, ci.media_id, ci.in_sec, ci.out_sec, ci.note,
                       m.source_id, m.rel_path, m.filename, m.media_type,
                       m.duration_sec, m.width, m.height, m.fps, m.taken_at, m.thumb_rel_path,
                       ROW_NUMBER() OVER (
                           PARTITION BY {DEDUP_KEY_SQL}, ci.in_sec, ci.out_sec
                           ORDER BY {DEDUP_REP_ORDER_SQL}, ci.id DESC
                       ) AS _rn
                FROM collection_items ci
                JOIN media_files m ON m.id = ci.media_id
                WHERE ci.collection_id = ? AND m.status = 'ok'
            )
            SELECT id, media_id, in_sec, out_sec, note, source_id, rel_path, filename, media_type,
                   duration_sec, width, height, fps, taken_at, thumb_rel_path
            FROM dedup
            WHERE _rn = 1
            ORDER BY id DESC
            """,
            (int(collection_id),),
        ).fetchall():
            thumb = r["thumb_rel_path"]
            if r["media_type"] == "video" and r["in_sec"] is not None:
                fr = conn.execute(
                    "SELECT thumb_rel_path FROM video_frames WHERE media_id = ? AND thumb_rel_path IS NOT NULL "
                    "ORDER BY ABS(timestamp_sec - ?) LIMIT 1",
                    (int(r["media_id"]), float(r["in_sec"]) + (float(r["out_sec"] or r["in_sec"]) - float(r["in_sec"])) / 2),
                ).fetchone()
                thumb = fr["thumb_rel_path"] if fr else thumb
            items.append({
                "id": int(r["id"]), "media_id": int(r["media_id"]), "in_sec": r["in_sec"], "out_sec": r["out_sec"],
                "note": str(r["note"] or ""), "source_id": int(r["source_id"] or 1),
                "source_alias": self.source_aliases.get(int(r["source_id"] or 1), ""), "rel_path": str(r["rel_path"]),
                "filename": str(r["filename"]), "media_type": str(r["media_type"]), "duration_sec": r["duration_sec"],
                "width": r["width"], "height": r["height"], "fps": r["fps"], "taken_at": r["taken_at"],
                "thumb_rel_path": thumb,
            })
        return {"id": int(c["id"]), "name": str(c["name"]), "note": str(c["note"] or ""), "items": items}

    def collections_of_media(self, media_id: int) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        siblings = sorted(self._dup_media_ids(conn, [int(media_id)]))
        ph = ",".join("?" for _ in siblings)
        out: List[Dict[str, Any]] = []
        seen: set = set()
        for r in conn.execute(
            f"SELECT ci.id, ci.collection_id, ci.in_sec, ci.out_sec, c.name FROM collection_items ci "
            f"JOIN collections c ON c.id = ci.collection_id WHERE ci.media_id IN ({ph}) "
            f"ORDER BY (ci.media_id = ?) DESC, ci.id",
            (*siblings, int(media_id)),
        ).fetchall():
            sig = (int(r["collection_id"]), r["in_sec"], r["out_sec"])
            if sig in seen:
                continue
            seen.add(sig)
            out.append({"collection_id": int(r["collection_id"]), "name": str(r["name"]), "item_id": int(r["id"]),
                        "in_sec": r["in_sec"], "out_sec": r["out_sec"]})
        return out

    # --- Uložená hledání ---

    def list_saved_searches(self) -> List[Dict[str, Any]]:
        out = []
        for r in self._get_conn().execute("SELECT * FROM saved_searches ORDER BY id DESC").fetchall():
            try:
                params = json.loads(r["params_json"])
            except Exception:
                params = {}
            out.append({"id": int(r["id"]), "name": str(r["name"]), "params": params, "created_at": r["created_at"]})
        return out

    def save_search(self, name: str, params: Dict[str, Any]) -> int:
        with self.transaction() as conn:
            return int(conn.execute(
                "INSERT INTO saved_searches(name, params_json, created_at) VALUES (?, ?, ?)",
                (name.strip() or "Hledání", json.dumps(params, ensure_ascii=False), utc_now_iso()),
            ).lastrowid)

    def delete_saved_search(self, search_id: int) -> bool:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM saved_searches WHERE id = ?", (int(search_id),)).rowcount > 0

    # --- Export textového / CSV rejstříku celého archivu ---

    def export_catalog(self, output_path: Path | str, fmt: str = "txt") -> Tuple[Path, int]:
        """Vyexportuje přehledný textový nebo CSV rejstřík celého zaindexovaného archivu."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT
                m.id, m.rel_path, m.media_type, m.file_size, m.width, m.height,
                m.duration_sec, m.taken_at, m.camera_model, m.city, m.country, m.ocr_text,
                (
                    SELECT GROUP_CONCAT(DISTINCT lbl) FROM (
                        SELECT d.label_cs AS lbl FROM detections d WHERE d.media_id = m.id
                          AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
                        UNION
                        SELECT o.name FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id
                        WHERE cm.media_id = m.id AND (cm.decision = 'confirmed' OR (cm.decision IS NULL
                              AND o.thr_auto IS NOT NULL AND cm.score >= o.thr_auto))
                    )
                ) AS objects_csv,
                (
                    SELECT GROUP_CONCAT(DISTINCT p.name)
                    FROM faces f
                    JOIN persons p ON p.id = f.person_id
                    WHERE f.media_id = m.id AND p.is_hidden = 0
                ) AS persons_csv
            FROM media_files m
            WHERE m.status = 'ok'
            ORDER BY COALESCE(m.taken_at, '') DESC, m.rel_path ASC
            """
        ).fetchall()

        fmt_clean = fmt.lower().strip()
        if fmt_clean == "csv":
            with open(out, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f, delimiter=";")
                writer.writerow([
                    "rel_path", "media_type", "taken_at", "size_bytes", "size_human",
                    "resolution", "duration", "location", "camera", "objects", "persons", "ocr_text",
                ])
                for r in rows:
                    res = f"{r['width']}x{r['height']}" if r["width"] and r["height"] else ""
                    dur = format_time_mmss(r["duration_sec"]) if r["duration_sec"] is not None else ""
                    loc = ", ".join(p for p in (r["city"], r["country"]) if p)
                    ocr_clean = " ".join((r["ocr_text"] or "").split())[:500]
                    writer.writerow([
                        r["rel_path"],
                        r["media_type"],
                        r["taken_at"] or "",
                        r["file_size"],
                        format_bytes_human(int(r["file_size"])),
                        res,
                        dur,
                        loc,
                        r["camera_model"] or "",
                        r["objects_csv"] or "",
                        r["persons_csv"] or "",
                        ocr_clean,
                    ])
        else:
            stats = self.get_stats()
            with open(out, "w", encoding="utf-8") as f:
                f.write("====================================================================\n")
                f.write("  FINDEX — REJSTŘÍK ARCHIVU FOTEK A VIDEÍ (OFFLINE EXPORT)\n")
                f.write("====================================================================\n")
                f.write(
                    f"Vygenerováno: {utc_now_iso()} UTC | "
                    f"Fotek: {stats['photos']} | Videí: {stats['videos']} | "
                    f"Celkem: {stats['total_size_human']}\n\n"
                )
                for idx, r in enumerate(rows, 1):
                    kind = "VIDEO" if r["media_type"] == "video" else "FOTO "
                    res = f"{r['width']}x{r['height']}" if r["width"] and r["height"] else "?"
                    dur = f" | délka {format_time_mmss(r['duration_sec'])}" if r["duration_sec"] is not None else ""
                    loc = ", ".join(p for p in (r["city"], r["country"]) if p)
                    f.write(
                        f"[{idx:05d}] [{kind}] {r['rel_path']}\n"
                        f"        Datum: {r['taken_at'] or '-'} | Rozlišení: {res}{dur} | "
                        f"Velikost: {format_bytes_human(int(r['file_size']))}\n"
                    )
                    meta_bits: List[str] = []
                    if loc:
                        meta_bits.append(f"Lokace: {loc}")
                    if r["camera_model"]:
                        meta_bits.append(f"Zařízení: {r['camera_model']}")
                    if r["objects_csv"]:
                        meta_bits.append(f"Předměty: {r['objects_csv']}")
                    if r["persons_csv"]:
                        meta_bits.append(f"Osoby: {r['persons_csv']}")
                    if meta_bits:
                        f.write(f"        {' | '.join(meta_bits)}\n")
                    ocr_clean = " ".join((r["ocr_text"] or "").split())
                    if ocr_clean:
                        f.write(f"        OCR: {ocr_clean[:300]}\n")
                    f.write("\n")

        return out, len(rows)
