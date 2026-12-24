"""
Série a téměř stejné fotky (sekvence, upravené kopie, zopakované snímky) s výběrem nejlepšího snímku.

Klasické duplicity (``duplicates.py``) hledají jen binárně / metadatově shodné soubory. Tady se porovnávají
SigLIP 2 vektory, které už v indexu jsou — nic se nepřeindexovává, 35 tis. fotek trvá jednotky sekund:

1. **Série** — po sobě jdoucí fotky stejného přístroje do ``gap`` sekund, které vypadají skoro stejně.
2. **Podobné fotky** — téměř identický obsah ve stejný den (upravená / zmenšená kopie, druhý pokus o stejný snímek).

Nejlepší snímek: nejvyšší kvalita z analýzy záběrů (ostrost, expozice), pak rozlišení a velikost souboru.
Vše jen ke čtení — originály se nemažou; galerie umí zobrazit „ze série jen nejlepší“.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from findex.db import FindexDB, format_bytes_human, utc_now_iso
from findex.vectors import VectorStore, l2_normalize

logger = logging.getLogger(__name__)

BURST_GAP_SEC = 90.0
BURST_SIM = 0.90
SIMILAR_SIM = 0.965
MAX_DAY_GROUP = 4000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photo_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK(kind IN ('burst', 'similar')),
    item_count INTEGER NOT NULL,
    best_media_id INTEGER,
    taken_from TEXT,
    taken_to TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS photo_series_items (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE,
    series_id INTEGER NOT NULL REFERENCES photo_series(id) ON DELETE CASCADE,
    score REAL,
    is_best INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_series_items_series ON photo_series_items(series_id);
CREATE INDEX IF NOT EXISTS idx_series_items_notbest ON photo_series_items(media_id) WHERE is_best = 0;
-- Ruční volba nejlepšího snímku (přežije nové hledání sérií)
CREATE TABLE IF NOT EXISTS photo_series_pins (
    media_id INTEGER PRIMARY KEY REFERENCES media_files(id) ON DELETE CASCADE
);
"""


def ensure_schema(conn: Any) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def _ts(taken_at: Optional[str]) -> Optional[float]:
    if not taken_at or len(taken_at) < 19:
        return None
    try:
        import datetime as _dt

        return _dt.datetime.strptime(taken_at[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


class _DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def find_series(db: FindexDB, visual_store: VectorStore) -> Dict[str, Any]:
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT m.id, m.embedding_idx, m.taken_at, COALESCE(m.camera_model, '') AS cam, m.folder, m.source_id,
               COALESCE(m.width, 0) * COALESCE(m.height, 0) AS px, m.file_size,
               a.quality, a.sharpness
        FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id
        WHERE m.status = 'ok' AND m.media_type = 'photo' AND m.embedding_idx IS NOT NULL
        ORDER BY COALESCE(m.taken_at, ''), m.id
        """
    ).fetchall()
    n = len(rows)
    if n < 2:
        _store(db, [], rows, {})
        return summary(db)

    def vectors(idx: List[int]) -> np.ndarray:
        # Jen potřebné řádky: matice celého archivu má u 150 tisíc fotek přes gigabajt
        return l2_normalize(visual_store.get_vectors([int(rows[i]["embedding_idx"]) for i in idx]))

    dsu = _DSU(n)
    kind_burst: set = set()

    # 1) Série: sousedé v čase, stejný přístroj, skoro stejný obraz
    times = [_ts(r["taken_at"]) for r in rows]
    close: List[int] = []
    for i in range(1, n):
        t0, t1 = times[i - 1], times[i]
        if t0 is None or t1 is None or t1 - t0 > BURST_GAP_SEC:
            continue
        a, b = rows[i - 1], rows[i]
        if a["cam"] and b["cam"] and a["cam"] != b["cam"]:
            continue
        close.append(i)
    for start in range(0, len(close), 8192):
        part = close[start : start + 8192]
        sims = np.einsum("ij,ij->i", vectors([i - 1 for i in part]), vectors(part))
        for i, sim in zip(part, sims.tolist()):
            if sim >= BURST_SIM:
                dsu.union(i - 1, i)
                kind_burst.add(i)
                kind_burst.add(i - 1)

    # 2) Téměř stejné fotky ve stejný den (bez data: ve stejné složce)
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = ("d", str(r["taken_at"])[:10]) if r["taken_at"] else ("f", int(r["source_id"]), str(r["folder"]))
        groups[key].append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        for start in range(0, len(idx), MAX_DAY_GROUP):
            part = idx[start : start + MAX_DAY_GROUP]
            sub = vectors(part)
            sims = sub @ sub.T
            iu = np.argwhere(np.triu(sims, 1) >= SIMILAR_SIM)
            for x, y in iu.tolist():
                dsu.union(part[x], part[y])

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[dsu.find(i)].append(i)
    series = [m for m in clusters.values() if len(m) >= 2]
    _store(db, series, rows, {i: (i in kind_burst) for i in range(n)})
    return summary(db)


def _score(r: Any) -> float:
    q = r["quality"] if r["quality"] is not None else (r["sharpness"] if r["sharpness"] is not None else 0.5)
    return float(q)


def _store(db: FindexDB, series: List[List[int]], rows: List[Any], burst: Dict[int, bool]) -> None:
    now = utc_now_iso()
    pins = {int(r[0]) for r in db._get_conn().execute("SELECT media_id FROM photo_series_pins")}
    with db.transaction() as tx:
        tx.execute("DELETE FROM photo_series_items")
        tx.execute("DELETE FROM photo_series")
        for members in series:
            ranked = sorted(
                members,
                key=lambda i: (int(rows[i]["id"]) in pins, round(_score(rows[i]), 3), int(rows[i]["px"] or 0),
                               int(rows[i]["file_size"] or 0)),
                reverse=True,
            )
            best = ranked[0]
            kind = "burst" if sum(1 for i in members if burst.get(i)) >= len(members) / 2 else "similar"
            dates = sorted(str(rows[i]["taken_at"]) for i in members if rows[i]["taken_at"])
            cur = tx.execute(
                "INSERT INTO photo_series(kind, item_count, best_media_id, taken_from, taken_to, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (kind, len(members), int(rows[best]["id"]), dates[0] if dates else None, dates[-1] if dates else None, now),
            )
            sid = int(cur.lastrowid)
            tx.executemany(
                "INSERT OR REPLACE INTO photo_series_items(media_id, series_id, score, is_best) VALUES (?, ?, ?, ?)",
                [(int(rows[i]["id"]), sid, _score(rows[i]), int(i == best)) for i in members],
            )
    db.set_meta("series_built", "1")


def summary(db: FindexDB) -> Dict[str, Any]:
    conn = db._get_conn()
    r = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(item_count), 0), COALESCE(SUM(kind = 'burst'), 0) FROM photo_series"
    ).fetchone()
    extra = conn.execute(
        "SELECT COALESCE(SUM(m.file_size), 0) FROM photo_series_items i JOIN media_files m ON m.id = i.media_id "
        "WHERE i.is_best = 0"
    ).fetchone()[0]
    return {
        "series": int(r[0]),
        "photos": int(r[1]),
        "bursts": int(r[2]),
        "similar": int(r[0]) - int(r[2]),
        "hidden_by_best": int(r[1]) - int(r[0]),
        "extra_bytes": int(extra),
        "extra_human": format_bytes_human(int(extra)),
    }


def list_series(db: FindexDB, kind: Optional[str] = None, limit: int = 40, offset: int = 0) -> Dict[str, Any]:
    conn = db._get_conn()
    where, params = ("WHERE kind = ?", [kind]) if kind in ("burst", "similar") else ("", [])
    total = int(conn.execute(f"SELECT COUNT(*) FROM photo_series {where}", params).fetchone()[0])
    srows = conn.execute(
        f"SELECT * FROM photo_series {where} ORDER BY item_count DESC, taken_from DESC, id LIMIT ? OFFSET ?",
        params + [int(limit), int(offset)],
    ).fetchall()
    out = []
    for s in srows:
        items = conn.execute(
            """
            SELECT m.id, m.filename, m.rel_path, m.thumb_rel_path, m.taken_at, m.width, m.height, m.file_size,
                   i.score, i.is_best
            FROM photo_series_items i JOIN media_files m ON m.id = i.media_id
            WHERE i.series_id = ? ORDER BY i.is_best DESC, COALESCE(m.taken_at, ''), m.id
            """,
            (int(s["id"]),),
        ).fetchall()
        out.append({
            "id": int(s["id"]), "kind": s["kind"], "item_count": int(s["item_count"]),
            "taken_from": s["taken_from"], "taken_to": s["taken_to"],
            "items": [{**dict(it), "is_best": bool(it["is_best"]), "file_size_human": format_bytes_human(int(it["file_size"] or 0))}
                      for it in items],
        })
    return {"total": total, "summary": summary(db), "groups": out}


def set_best(db: FindexDB, media_id: int) -> bool:
    """Ruční volba nejlepšího snímku série."""
    with db.transaction() as tx:
        row = tx.execute("SELECT series_id FROM photo_series_items WHERE media_id = ?", (int(media_id),)).fetchone()
        if row is None:
            return False
        sid = int(row["series_id"])
        tx.execute(
            "DELETE FROM photo_series_pins WHERE media_id IN (SELECT media_id FROM photo_series_items WHERE series_id = ?)",
            (sid,),
        )
        tx.execute("INSERT OR IGNORE INTO photo_series_pins(media_id) VALUES (?)", (int(media_id),))
        tx.execute("UPDATE photo_series_items SET is_best = (media_id = ?) WHERE series_id = ?", (int(media_id), sid))
        tx.execute("UPDATE photo_series SET best_media_id = ? WHERE id = ?", (int(media_id), sid))
    return True
