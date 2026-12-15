"""
Fulltext úseků videí: popisy scén (``frame_captions``) a věty přepisu řeči (``media_ai_text.transcript_json``).

Dřív se při každém hledání četly VŠECHNY popisy scén a všechny přepisy (JSON) a v Pythonu se na každém řádku
odstraňovala diakritika. Teď je drží FTS5 tabulka ``segment_fts`` s časem v videu:

* rowid popisu scény = ``frame_id`` (kladné číslo), rowid věty řeči = ``-(media_id * 100000 + pořadí + 1)``
  → mazání a přepis jednoho videa jde přes rowid (rychle), ne přes prohledávání celé tabulky,
* triggery ji udržují samy při každém zápisu (AI popisy, pročištění přepisů, smazání souboru…),
* naplnění z už existujících dat proběhne jednou při startu (SQL uvnitř SQLite, sekundy i pro 35 tis. souborů —
  nic se nepřeindexovává).
"""

from __future__ import annotations

import logging
import sqlite3

logger = logging.getLogger(__name__)

SEGMENT_FTS_VERSION = "1"
SPEECH_SLOT = 100000  # max. vět přepisu na jedno video v rozsahu rowid

SEGMENT_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS segment_fts USING fts5(
    text,
    media_id UNINDEXED,
    kind UNINDEXED,
    start_sec UNINDEXED,
    tokenize='unicode61 remove_diacritics 2'
);
"""

CAPTION_TRIGGERS_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_segfts_cap_ins AFTER INSERT ON frame_captions BEGIN
    DELETE FROM segment_fts WHERE rowid = new.frame_id;
    INSERT INTO segment_fts(rowid, text, media_id, kind, start_sec)
    VALUES (new.frame_id, new.caption, new.media_id, 'c', new.timestamp_sec);
END;
CREATE TRIGGER IF NOT EXISTS trg_segfts_cap_del AFTER DELETE ON frame_captions BEGIN
    DELETE FROM segment_fts WHERE rowid = old.frame_id;
END;
CREATE TRIGGER IF NOT EXISTS trg_segfts_cap_upd AFTER UPDATE ON frame_captions BEGIN
    DELETE FROM segment_fts WHERE rowid = old.frame_id;
    INSERT INTO segment_fts(rowid, text, media_id, kind, start_sec)
    VALUES (new.frame_id, new.caption, new.media_id, 'c', new.timestamp_sec);
END;
"""


def _speech_insert(alias: str) -> str:
    return f"""
    INSERT INTO segment_fts(rowid, text, media_id, kind, start_sec)
    SELECT -({alias}.media_id * {SPEECH_SLOT} + CAST(j.key AS INTEGER) + 1),
           json_extract(j.value, '$.text'), {alias}.media_id, 's',
           COALESCE(json_extract(j.value, '$.start'), 0.0)
    FROM json_each(CASE WHEN json_valid({alias}.transcript_json) THEN {alias}.transcript_json ELSE '[]' END) AS j
    WHERE CAST(j.key AS INTEGER) < {SPEECH_SLOT}
      AND TRIM(COALESCE(json_extract(j.value, '$.text'), '')) != ''
    """


def _speech_delete(alias: str) -> str:
    return (
        f"DELETE FROM segment_fts WHERE rowid BETWEEN -({alias}.media_id * {SPEECH_SLOT} + {SPEECH_SLOT}) "
        f"AND -({alias}.media_id * {SPEECH_SLOT} + 1)"
    )


SPEECH_TRIGGERS_SQL = f"""
CREATE TRIGGER IF NOT EXISTS trg_segfts_sp_ins AFTER INSERT ON media_ai_text BEGIN
    {_speech_delete('new')};
    {_speech_insert('new')};
END;
CREATE TRIGGER IF NOT EXISTS trg_segfts_sp_upd AFTER UPDATE OF transcript_json ON media_ai_text BEGIN
    {_speech_delete('old')};
    {_speech_insert('new')};
END;
CREATE TRIGGER IF NOT EXISTS trg_segfts_sp_del AFTER DELETE ON media_ai_text BEGIN
    {_speech_delete('old')};
END;
"""


def json_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT json_valid('[]'), json_extract('{\"a\":1}', '$.a')").fetchone()
        return True
    except sqlite3.Error:
        return False


def ensure_segment_index(conn: sqlite3.Connection, get_meta, set_meta) -> bool:
    """Vytvoří tabulku a triggery; jednou ji naplní z existujících dat. Vrátí False, když SQLite neumí JSON."""
    if not json_available(conn):
        logger.warning("SQLite bez JSON funkcí — hledání v řeči a popisech scén zůstane na pomalejší cestě.")
        return False
    conn.executescript(SEGMENT_FTS_SQL + CAPTION_TRIGGERS_SQL + SPEECH_TRIGGERS_SQL)
    conn.commit()
    if get_meta("segment_fts_version") != SEGMENT_FTS_VERSION:
        conn.execute("DELETE FROM segment_fts")
        conn.execute(
            "INSERT INTO segment_fts(rowid, text, media_id, kind, start_sec) "
            "SELECT frame_id, caption, media_id, 'c', timestamp_sec FROM frame_captions"
        )
        conn.execute(_speech_insert("a").replace("FROM json_each", "FROM media_ai_text AS a, json_each", 1))
        conn.commit()
        set_meta("segment_fts_version", SEGMENT_FTS_VERSION)
        n = conn.execute("SELECT COUNT(*) FROM segment_fts").fetchone()[0]
        logger.info("Fulltext úseků videí připraven (%d popisů scén a vět řeči)", n)
    return True
