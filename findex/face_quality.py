"""
„Tohle není obličej“ — opravy falešných detekcí a učení z nich.

InsightFace občas označí jako obličej vzor na tričku, sochu, kolo nebo stín. Uživatel to v UI označí
(jednotlivě, nebo celou „osobu“ složenou ze samých nesmyslů) a Findex se z toho učí:

* ``faces.not_face``: 0 = obličej, 1 = uživatel řekl „není obličej“, 2 = automaticky podezřelý (ke kontrole),
* ``face_verdicts``: ruční rozhodnutí (``face`` / ``not_face``) = trénovací data, nikdy se nepřepíšou automaticky,
* klasifikátor (logistická regrese nad 512D embeddingem obličeje + jistotou detektoru) + „podobné jako
  označený nesmysl“ (stejný plakát, socha…) — přepočítá se po každé opravě a po indexaci za pár sekund,
  nic se nepřeindexovává.

Nejisté případy se jen schovají ze seznamu osob a čekají v UI „Možná nejsou obličeje“ na potvrzení.
Obličeje pojmenovaných osob a obličeje ručně potvrzené se automaticky nikdy neschovají.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from findex.db import FindexDB, utc_now_iso
from findex.vectors import VectorStore

logger = logging.getLogger(__name__)

NOT_FACE_USER = 1
NOT_FACE_AUTO = 2

AUTO_FLAG_PROB = 0.9        # jistota klasifikátoru pro automatické schování
NEAR_NEGATIVE_SIM = 0.72    # kosinová podobnost k ručně označenému nesmyslu (stejný předmět)
MIN_NEGATIVES = 3
MIN_POSITIVES = 10

_train_lock = threading.Lock()


def ensure_schema(db: FindexDB) -> None:
    conn = db._get_conn()
    cols = [str(r[1]) for r in conn.execute("PRAGMA table_info(faces)").fetchall()]
    with db.transaction() as tx:
        if "not_face" not in cols:
            # ADD COLUMN s výchozí hodnotou je v SQLite okamžité (tabulka se nepřepisuje)
            tx.execute("ALTER TABLE faces ADD COLUMN not_face INTEGER NOT NULL DEFAULT 0")
        tx.execute("CREATE INDEX IF NOT EXISTS idx_faces_not_face ON faces(not_face) WHERE not_face != 0")
        tx.execute(
            """
            CREATE TABLE IF NOT EXISTS face_verdicts (
                face_id INTEGER PRIMARY KEY REFERENCES faces(id) ON DELETE CASCADE,
                verdict TEXT NOT NULL CHECK(verdict IN ('face', 'not_face')),
                created_at TEXT NOT NULL
            )
            """
        )
        tx.execute(
            """
            CREATE TABLE IF NOT EXISTS face_auto_scores (
                face_id INTEGER PRIMARY KEY REFERENCES faces(id) ON DELETE CASCADE,
                prob REAL NOT NULL,
                reason TEXT NOT NULL DEFAULT ''
            )
            """
        )


def _chunks(seq: Sequence[int], n: int = 800) -> Iterable[Sequence[int]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _fix_persons(conn: Any, person_ids: Iterable[int]) -> None:
    """Po odebrání obličejů: nový úvodní obličej, prázdné nepojmenované osoby smazat."""
    for pid in {int(p) for p in person_ids if p is not None}:
        best = conn.execute(
            "SELECT id FROM faces WHERE person_id = ? AND not_face = 0 ORDER BY det_score DESC LIMIT 1", (pid,)
        ).fetchone()
        if best is None:
            row = conn.execute("SELECT is_named FROM persons WHERE id = ?", (pid,)).fetchone()
            if row is not None and not int(row["is_named"]):
                conn.execute("DELETE FROM persons WHERE id = ?", (pid,))
            else:
                conn.execute("UPDATE persons SET cover_face_id = NULL WHERE id = ?", (pid,))
        else:
            conn.execute(
                "UPDATE persons SET cover_face_id = ? WHERE id = ? AND (cover_face_id IS NULL OR cover_face_id NOT IN "
                "(SELECT id FROM faces WHERE person_id = ? AND not_face = 0))",
                (int(best["id"]), pid, pid),
            )


def _hide_faces(db: FindexDB, conn: Any, face_ids: Sequence[int], level: int) -> Dict[str, int]:
    persons: set = set()
    media: set = set()
    for chunk in _chunks(list(face_ids)):
        ph = ",".join("?" for _ in chunk)
        for r in conn.execute(f"SELECT person_id, media_id FROM faces WHERE id IN ({ph})", tuple(chunk)):
            if r["person_id"] is not None:
                persons.add(int(r["person_id"]))
            media.add(int(r["media_id"]))
        conn.execute(f"UPDATE faces SET not_face = ?, person_id = NULL WHERE id IN ({ph})", (level, *chunk))
    _fix_persons(conn, persons)
    if media:
        db.sync_fts_for_media_ids(media, conn=conn)
    return {"faces": len(face_ids), "persons_touched": len(persons), "media": len(media)}


def mark_not_face(db: FindexDB, face_ids: Sequence[int]) -> Dict[str, Any]:
    ids = sorted({int(i) for i in face_ids})
    if not ids:
        return {"faces": 0}
    now = utc_now_iso()
    with db.transaction() as conn:
        existing = []
        for chunk in _chunks(ids):
            ph = ",".join("?" for _ in chunk)
            existing += [int(r[0]) for r in conn.execute(f"SELECT id FROM faces WHERE id IN ({ph})", tuple(chunk))]
        conn.executemany(
            "INSERT INTO face_verdicts(face_id, verdict, created_at) VALUES (?, 'not_face', ?) "
            "ON CONFLICT(face_id) DO UPDATE SET verdict = 'not_face', created_at = excluded.created_at",
            [(fid, now) for fid in existing],
        )
        res = _hide_faces(db, conn, existing, NOT_FACE_USER)
    return res


def mark_is_face(db: FindexDB, face_ids: Sequence[int]) -> Dict[str, Any]:
    """„Je to obličej“ — vrátí schovaný obličej (při dalším shlukování se přiřadí k osobě)."""
    ids = sorted({int(i) for i in face_ids})
    now = utc_now_iso()
    media: set = set()
    with db.transaction() as conn:
        for chunk in _chunks(ids):
            ph = ",".join("?" for _ in chunk)
            media |= {int(r[0]) for r in conn.execute(f"SELECT media_id FROM faces WHERE id IN ({ph})", tuple(chunk))}
            conn.execute(f"UPDATE faces SET not_face = 0 WHERE id IN ({ph})", tuple(chunk))
            conn.execute(f"DELETE FROM face_auto_scores WHERE face_id IN ({ph})", tuple(chunk))
        conn.executemany(
            "INSERT INTO face_verdicts(face_id, verdict, created_at) "
            "SELECT ?, 'face', ? WHERE EXISTS (SELECT 1 FROM faces WHERE id = ?) "
            "ON CONFLICT(face_id) DO UPDATE SET verdict = 'face', created_at = excluded.created_at",
            [(fid, now, fid) for fid in ids],
        )
        if media:
            db.sync_fts_for_media_ids(media, conn=conn)
    return {"faces": len(ids)}


def mark_person_not_faces(db: FindexDB, person_id: int) -> Dict[str, Any]:
    """Celá „osoba“ je ve skutečnosti shluk nesmyslů (kola, sochy…) → všechny její obličeje jsou příklady chyb."""
    ids = [int(r[0]) for r in db._get_conn().execute("SELECT id FROM faces WHERE person_id = ?", (int(person_id),))]
    if not ids:
        raise KeyError(person_id)
    res = mark_not_face(db, ids)
    with db.transaction() as conn:
        row = conn.execute("SELECT is_named FROM persons WHERE id = ?", (int(person_id),)).fetchone()
        if row is not None and not conn.execute("SELECT 1 FROM faces WHERE person_id = ? LIMIT 1", (int(person_id),)).fetchone():
            conn.execute("DELETE FROM persons WHERE id = ?", (int(person_id),))
    return res


# ---------------------------------------------------------------------------
# Učení
# ---------------------------------------------------------------------------


def _vectors(face_store: VectorStore, emb_idx: Sequence[int]) -> np.ndarray:
    parts = [face_store.get_vectors(list(c)) for c in _chunks(list(emb_idx), 50000)]
    if not parts:
        return np.zeros((0, max(1, face_store.dim)), dtype=np.float32)
    return np.vstack(parts).astype(np.float32)


def _features(vecs: np.ndarray, det: np.ndarray) -> np.ndarray:
    return np.hstack([vecs, ((det - 0.75) * 4.0).reshape(-1, 1)]).astype(np.float32)


def retrain_and_flag(db: FindexDB, face_store: VectorStore) -> Dict[str, Any]:
    """Naučí se z ručních oprav a schová (ke kontrole) obličeje, které vypadají jako označené nesmysly."""
    if not _train_lock.acquire(blocking=False):
        return {"skipped": "běží"}
    try:
        return _retrain_and_flag(db, face_store)
    finally:
        _train_lock.release()


def _retrain_and_flag(db: FindexDB, face_store: VectorStore) -> Dict[str, Any]:
    conn = db._get_conn()
    neg = conn.execute(
        "SELECT f.id, f.embedding_idx, f.det_score FROM face_verdicts v JOIN faces f ON f.id = v.face_id "
        "WHERE v.verdict = 'not_face'"
    ).fetchall()
    if len(neg) < 1:
        return {"trained": False, "negatives": 0, "flagged": 0}
    pos = conn.execute(
        """
        SELECT id, embedding_idx, det_score FROM (
            SELECT f.id, f.embedding_idx, f.det_score FROM face_verdicts v JOIN faces f ON f.id = v.face_id
            WHERE v.verdict = 'face'
            UNION
            SELECT f.id, f.embedding_idx, f.det_score FROM faces f JOIN persons p ON p.id = f.person_id
            WHERE p.is_named = 1 AND f.not_face = 0
        ) ORDER BY random() LIMIT 6000
        """
    ).fetchall()
    if len(pos) < 200:  # málo pojmenovaných osob → přidat obličeje z velkých shluků (téměř jistě skutečné tváře)
        pos += conn.execute(
            """
            SELECT f.id, f.embedding_idx, f.det_score FROM faces f
            WHERE f.not_face = 0 AND f.person_id IN (
                SELECT person_id FROM faces WHERE person_id IS NOT NULL GROUP BY person_id HAVING COUNT(*) >= 5
            ) ORDER BY random() LIMIT 3000
            """
        ).fetchall()

    neg_vecs = _vectors(face_store, [int(r["embedding_idx"]) for r in neg])
    model = None
    if len(neg) >= MIN_NEGATIVES and len(pos) >= MIN_POSITIVES:
        try:
            from sklearn.linear_model import LogisticRegression

            pos_vecs = _vectors(face_store, [int(r["embedding_idx"]) for r in pos])
            X = np.vstack([
                _features(neg_vecs, np.array([float(r["det_score"]) for r in neg], dtype=np.float32)),
                _features(pos_vecs, np.array([float(r["det_score"]) for r in pos], dtype=np.float32)),
            ])
            y = np.concatenate([np.ones(len(neg)), np.zeros(len(pos))])
            model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400)
            model.fit(X, y)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Učení „není obličej“ selhalo: %s", exc)
            model = None

    # Kandidáti: obličeje bez ručního rozhodnutí, mimo pojmenované osoby
    cand = conn.execute(
        """
        SELECT f.id, f.embedding_idx, f.det_score, f.not_face FROM faces f
        LEFT JOIN face_verdicts v ON v.face_id = f.id
        LEFT JOIN persons p ON p.id = f.person_id
        WHERE v.face_id IS NULL AND f.not_face IN (0, 2) AND COALESCE(p.is_named, 0) = 0
        """
    ).fetchall()
    flag: List[int] = []
    unflag: List[int] = []
    scores_out: List[tuple] = []
    neg_n = neg_vecs / np.maximum(np.linalg.norm(neg_vecs, axis=1, keepdims=True), 1e-6) if len(neg_vecs) else neg_vecs
    for start in range(0, len(cand), 20000):
        rows = cand[start : start + 20000]
        vecs = _vectors(face_store, [int(r["embedding_idx"]) for r in rows])
        det = np.array([float(r["det_score"]) for r in rows], dtype=np.float32)
        prob = model.predict_proba(_features(vecs, det))[:, 1] if model is not None else np.zeros(len(rows))
        near = (vecs @ neg_n.T).max(axis=1) if len(neg_n) else np.zeros(len(rows))
        for r, p, s in zip(rows, prob.tolist(), near.tolist()):
            bad = p >= AUTO_FLAG_PROB or s >= NEAR_NEGATIVE_SIM
            fid = int(r["id"])
            if bad:
                reason = "podobné označenému nesmyslu" if s >= NEAR_NEGATIVE_SIM else "naučený model"
                scores_out.append((fid, float(max(p, s)), reason))
                if int(r["not_face"]) != NOT_FACE_AUTO:
                    flag.append(fid)
            elif int(r["not_face"]) == NOT_FACE_AUTO:
                unflag.append(fid)
    with db.transaction() as tx:
        if flag:
            _hide_faces(db, tx, flag, NOT_FACE_AUTO)
        for chunk in _chunks(unflag):
            ph = ",".join("?" for _ in chunk)
            tx.execute(f"UPDATE faces SET not_face = 0 WHERE id IN ({ph})", tuple(chunk))
        tx.execute("DELETE FROM face_auto_scores")
        tx.executemany("INSERT INTO face_auto_scores(face_id, prob, reason) VALUES (?, ?, ?)", scores_out)
    logger.info("Není obličej: %d příkladů, nově schováno %d, vráceno %d", len(neg), len(flag), len(unflag))
    return {"trained": model is not None, "negatives": len(neg), "positives": len(pos),
            "flagged": len(flag), "unflagged": len(unflag)}


# Odložené přeučení: rychlé opravy za sebou se sloučí do jednoho běhu a žádná se neztratí
_sched_lock = threading.Lock()
_sched: Dict[str, Any] = {"dirty": False, "thread": None, "last_at": 0.0, "runs": 0, "last_result": None,
                          "last_error": None, "last_finished": None}
RETRAIN_DEBOUNCE_SEC = 2.0


def schedule_retrain(db: FindexDB, face_store: VectorStore, delay: float = RETRAIN_DEBOUNCE_SEC) -> None:
    """Naplánuje přeučení za ``delay`` s od poslední opravy. Běží nejvýš jedno a po něm případně další."""
    import time

    with _sched_lock:
        _sched["dirty"] = True
        _sched["last_at"] = time.monotonic()
        t = _sched.get("thread")
        if t is not None and t.is_alive():
            return

        def run() -> None:
            try:
                while True:
                    with _sched_lock:
                        wait = _sched["last_at"] + delay - time.monotonic()
                        if not _sched["dirty"]:
                            _sched["thread"] = None
                            return
                    if wait > 0:
                        time.sleep(min(wait, 1.0))
                        continue
                    with _sched_lock:
                        _sched["dirty"] = False
                    try:
                        with _train_lock:  # počká na případné shlukování, které učení spouští samo
                            res = _retrain_and_flag(db, face_store)
                        with _sched_lock:
                            _sched["runs"] += 1
                            _sched["last_result"] = res
                            _sched["last_error"] = None
                            _sched["last_finished"] = time.strftime("%H:%M:%S")
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Učení „není obličej“ selhalo")
                        with _sched_lock:
                            _sched["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                db.close()

        th = threading.Thread(target=run, name="findex-face-learning", daemon=True)
        _sched["thread"] = th
        th.start()


def retrain_status() -> Dict[str, Any]:
    with _sched_lock:
        t = _sched.get("thread")
        return {
            "retrain_pending": bool(_sched["dirty"]),
            "retrain_running": bool(t is not None and t.is_alive()),
            "retrain_runs": int(_sched["runs"]),
            "retrain_last_result": _sched["last_result"],
            "retrain_last_error": _sched["last_error"],
            "retrain_last_finished": _sched["last_finished"],
        }


def retrain_in_background(db: FindexDB, face_store: VectorStore, on_done: Optional[Any] = None) -> None:
    def run() -> None:
        try:
            retrain_and_flag(db, face_store)
            if on_done:
                on_done()
        except Exception:  # noqa: BLE001
            logger.exception("Učení „není obličej“ selhalo")
        finally:
            db.close()

    threading.Thread(target=run, name="findex-face-learning", daemon=True).start()


def list_suspects(db: FindexDB, limit: int = 60, offset: int = 0) -> Dict[str, Any]:
    conn = db._get_conn()
    total = int(conn.execute("SELECT COUNT(*) FROM faces WHERE not_face = 2").fetchone()[0])
    rows = conn.execute(
        """
        SELECT f.id AS face_id, f.media_id, f.crop_rel_path, f.timestamp_sec, f.det_score,
               COALESCE(s.prob, 0) AS prob, COALESCE(s.reason, '') AS reason, m.filename, m.media_type
        FROM faces f JOIN media_files m ON m.id = f.media_id
        LEFT JOIN face_auto_scores s ON s.face_id = f.id
        WHERE f.not_face = 2
        ORDER BY prob DESC, f.id
        LIMIT ? OFFSET ?
        """,
        (int(limit), int(offset)),
    ).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}


def stats(db: FindexDB) -> Dict[str, int]:
    conn = db._get_conn()
    one = lambda sql: int(conn.execute(sql).fetchone()[0])  # noqa: E731
    return {
        "user_not_face": one("SELECT COUNT(*) FROM face_verdicts WHERE verdict = 'not_face'"),
        "user_face": one("SELECT COUNT(*) FROM face_verdicts WHERE verdict = 'face'"),
        "auto_flagged": one("SELECT COUNT(*) FROM faces WHERE not_face = 2"),
    }
