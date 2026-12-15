"""Nové funkce: fulltext úseků videí, hledání přirozenou větou, obličeje, série fotek, export souborů."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.search import SearchEngine, SearchQuery
from findex.vectors import VectorStore


def _cfg(tmp: Path) -> FindexConfig:
    cfg = FindexConfig(data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False)
    cfg.ensure_ssd_dirs()
    return cfg


def _media(db: FindexDB, conn, rel: str, media_type: str = "photo", **extra) -> int:
    rec = {
        "rel_path": rel, "folder": rel.rsplit("/", 1)[0] if "/" in rel else "", "filename": rel.rsplit("/", 1)[-1],
        "media_type": media_type, "file_size": 1000, "mtime": 1.0, "status": "ok", "indexed_at": utc_now_iso(),
    }
    rec.update(extra)
    return db.upsert_media(rec, conn=conn)


def test_segment_fulltext_follows_captions_and_transcripts():
    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t))
        db = FindexDB(cfg.db_path)
        assert db.segment_fts
        with db.transaction() as conn:
            vid = _media(db, conn, "rakety/start.mp4", "video", duration_sec=60.0)
            other = _media(db, conn, "jine/video.mp4", "video", duration_sec=30.0)
            fid = db.insert_video_frame(vid, 12.0, 13.0, "t/f12.webp", None, conn=conn)
            conn.execute(
                "INSERT INTO frame_captions(frame_id, media_id, timestamp_sec, end_timestamp_sec, caption) VALUES (?,?,?,?,?)",
                (fid, vid, 12.0, 13.0, "Raketa startuje z rampy, za ní se valí kouř"),
            )
            conn.execute(
                "INSERT INTO media_ai_text(media_id, transcript, transcript_json) VALUES (?,?,?)",
                (other, "x", json.dumps([{"start": 4.5, "end": 6.0, "text": "Teď přijde zážeh motoru"}], ensure_ascii=False)),
            )
        eng = SearchEngine(cfg, db, VectorStore(cfg.visual_vectors_path), mock_ai=True)

        res = eng.search(SearchQuery(q="kouř u rampy", view="shots"))  # „u“ je předložka, nepovinná
        assert [it["id"] for it in res["items"]] == [vid]
        assert res["items"][0]["shot"]["start_sec"] == 12.0
        assert "AI popis" in res["items"][0]["match_reasons"]

        res = eng.search(SearchQuery(q="zazeh motor", view="shots"))  # bez diakritiky, jiný pád
        assert [it["id"] for it in res["items"]] == [other]
        assert "Řeč ve videu" in res["items"][0]["match_reasons"]

        # Úprava přepisu a smazání videa se do fulltextu propíše samo (triggery)
        with db.transaction() as conn:
            conn.execute("UPDATE media_ai_text SET transcript_json = '[]' WHERE media_id = ?", (other,))
            conn.execute("DELETE FROM media_files WHERE id = ?", (vid,))
        eng.clear_rank_cache()
        assert eng.search(SearchQuery(q="zazeh motor"))["total"] == 0
        assert eng.search(SearchQuery(q="kouř rampy"))["total"] == 0
        assert db._get_conn().execute("SELECT COUNT(*) FROM segment_fts").fetchone()[0] == 0
        db.close()


def test_segment_fulltext_is_built_from_existing_data_once():
    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t))
        db = FindexDB(cfg.db_path)
        with db.transaction() as conn:
            vid = _media(db, conn, "a.mp4", "video")
            conn.execute(
                "INSERT INTO media_ai_text(media_id, transcript, transcript_json) VALUES (?,?,?)",
                (vid, "x", json.dumps([{"start": 1, "text": "ahoj"}, {"start": 2, "text": "světe"}])),
            )
            # Simulace staré databáze: fulltext úseků prázdný a bez značky verze
            conn.execute("DELETE FROM segment_fts")
            conn.execute("DELETE FROM index_meta WHERE key = 'segment_fts_version'")
        db.close()
        db2 = FindexDB(cfg.db_path)
        assert db2._get_conn().execute("SELECT COUNT(*) FROM segment_fts").fetchone()[0] == 2
        db2.close()


def test_natural_language_query_parsing():
    import datetime as dt

    from findex.nl_query import QueryParser

    with tempfile.TemporaryDirectory() as t:
        cfg = _cfg(Path(t))
        db = FindexDB(cfg.db_path)
        with db.transaction() as conn:
            for name in ("Pepa", "Tomáš Novák", "Jan Dvořák", "Jan Novák"):
                conn.execute(
                    "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES (?, 1, 0, ?, ?)",
                    (name, utc_now_iso(), utc_now_iso()),
                )
            for i, (city, country) in enumerate([("Praha", "Česko"), ("Most", "Česko"), ("Split", "Chorvatsko")]):
                _media(db, conn, f"a{i}.jpg", city=city, country=country)
        p = QueryParser(db)
        today = dt.date(2026, 12, 15)

        u = p.parse("Pepa se psem u moře v létě 2023", today)
        assert u.person_ids == [1] and u.months == [6, 7, 8]
        assert (u.date_from, u.date_to) == ("2023-01-01", "2023-12-31")
        assert u.q == "se psem u moře"

        u = p.parse("fotky z Prahy loni večer", today)
        assert u.location == "Praha" and u.media_type == "photo" and u.q == ""
        assert (u.date_from, u.date_to, u.time_from) == ("2025-01-01", "2025-12-31", "18:00")

        u = p.parse("s Tomášem v Chorvatsku", today)
        assert u.person_ids == [2] and u.location == "Chorvatsko"

        assert not p.parse("most přes řeku", today).changed   # most (stavba) ≠ město Most
        assert not p.parse("Jan na kole", today).changed      # dva různí Janové → nehádat
        u = p.parse("západ slunce na výšku 4K", today)
        assert u.orientation == "portrait" and u.min_resolution == 3840 and u.q == "západ slunce"
        db.close()


def test_smart_search_api_applies_understood_filters():
    from fastapi.testclient import TestClient

    from findex.server import create_app

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = _cfg(tmp)
        cfg.save(tmp / "config.json")
        db = FindexDB(cfg.db_path)
        with db.transaction() as conn:
            _media(db, conn, "a/leto.jpg", taken_at="2023-07-10 12:00:00", city="Praha", country="Česko")
            _media(db, conn, "a/zima.jpg", taken_at="2023-01-10 12:00:00", city="Praha", country="Česko")
            _media(db, conn, "a/brno.jpg", taken_at="2023-07-11 12:00:00", city="Brno", country="Česko")
        db.close()
        c = TestClient(create_app(cfg, mock_ai=True))
        r = c.get("/api/search", params={"q": "v létě 2023 v Praze", "smart": "1"}).json()
        assert [it["filename"] for it in r["items"]] == ["leto.jpg"]
        assert {ch["kind"] for ch in r["understood"]["chips"]} == {"date", "place"}
        # Doslova (bez smart) se nic z toho nepoužije jako filtr
        assert "understood" not in c.get("/api/search", params={"q": "v létě 2023 v Praze"}).json()


def _face_fixture(tmp: Path):
    """Pojmenovaná osoba (směr A), shluk „obličejů“, které jsou ve skutečnosti kola (směr B)."""
    cfg = _cfg(tmp)
    db = FindexDB(cfg.db_path)
    store = VectorStore(cfg.face_vectors_path, expected_dim=512)
    rng = np.random.default_rng(7)
    a = rng.normal(size=512)
    b = rng.normal(size=512)

    def around(base, n, noise=0.35):
        return np.stack([base / np.linalg.norm(base) + rng.normal(size=512) * noise / np.sqrt(512) for _ in range(n)])

    ids = {}
    with db.transaction() as conn:
        mid = _media(db, conn, "lide/foto.jpg")
        conn.execute(
            "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES ('Pepa', 1, 0, ?, ?)",
            (utc_now_iso(), utc_now_iso()),
        )
        pepa = int(conn.execute("SELECT id FROM persons WHERE name = 'Pepa'").fetchone()[0])
        conn.execute(
            "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES ('Osoba #1', 0, 0, ?, ?)",
            (utc_now_iso(), utc_now_iso()),
        )
        junk = int(conn.execute("SELECT id FROM persons WHERE name = 'Osoba #1'").fetchone()[0])
        for kind, base, n, pid in (("pepa", a, 30, pepa), ("kolo", b, 12, junk), ("nove_pepa", a, 5, None), ("nove_kolo", b, 6, None)):
            idx = store.append(around(base, n))
            db.insert_faces(mid, [{"det_score": 0.7, "bbox": [0, 0, 1, 1], "crop_rel_path": f"x/{kind}{i}.webp",
                                   "embedding_idx": e, "person_id": pid} for i, e in enumerate(idx)], conn=conn)
            ids[kind] = [int(r[0]) for r in conn.execute(
                "SELECT id FROM faces WHERE crop_rel_path LIKE ? ORDER BY id", (f"x/{kind}%",))]
    return cfg, db, store, pepa, junk, ids


def test_not_a_face_feedback_is_learned_and_reversible():
    from findex import face_quality

    with tempfile.TemporaryDirectory() as t:
        cfg, db, store, pepa, junk, ids = _face_fixture(Path(t))
        conn = db._get_conn()
        # Uživatel řekne, že „Osoba #1“ jsou samá kola
        res = face_quality.mark_person_not_faces(db, junk)
        assert res["faces"] == 12
        assert conn.execute("SELECT COUNT(*) FROM persons WHERE id = ?", (junk,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM faces WHERE not_face = 1").fetchone()[0] == 12

        out = face_quality.retrain_and_flag(db, store)
        assert out["trained"]
        flagged = {int(r[0]) for r in conn.execute("SELECT id FROM faces WHERE not_face = 2")}
        assert set(ids["nove_kolo"]) <= flagged          # nová kola se schovala sama
        assert not (set(ids["pepa"]) | set(ids["nove_pepa"])) & flagged  # skutečné tváře zůstaly

        # Shlukování přiřadí nové tváře Pepovi, kola už nikam
        from findex.faces import cluster_faces

        cluster_faces(db, store, cfg)
        assigned = {int(r[0]) for r in conn.execute("SELECT id FROM faces WHERE person_id = ?", (pepa,))}
        assert set(ids["nove_pepa"]) <= assigned
        assert not set(ids["nove_kolo"]) & assigned
        assert conn.execute("SELECT COUNT(*) FROM faces WHERE not_face != 0 AND person_id IS NOT NULL").fetchone()[0] == 0

        # „Je to obličej“ vrátí výřez a model ho už znovu neschová
        back = ids["nove_kolo"][0]
        face_quality.mark_is_face(db, [back])
        face_quality.retrain_and_flag(db, store)
        assert conn.execute("SELECT not_face FROM faces WHERE id = ?", (back,)).fetchone()[0] == 0
        sus = face_quality.list_suspects(db)
        assert sus["total"] == len(ids["nove_kolo"]) - 1
        db.close()


def test_new_faces_are_assigned_to_named_person_during_indexing():
    from findex.faces import assign_new_faces_to_named

    with tempfile.TemporaryDirectory() as t:
        cfg, db, store, pepa, junk, ids = _face_fixture(Path(t))
        n = assign_new_faces_to_named(db, store, cfg, min_face_id=max(ids["kolo"]))
        assert n == len(ids["nove_pepa"])
        got = {int(r[0]) for r in db._get_conn().execute("SELECT id FROM faces WHERE person_id = ?", (pepa,))}
        assert set(ids["nove_pepa"]) <= got
        db.close()


def test_face_api_endpoints():
    from fastapi.testclient import TestClient

    from findex.server import create_app

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg, db, store, pepa, junk, ids = _face_fixture(tmp)
        cfg.save(tmp / "config.json")
        db.close()
        c = TestClient(create_app(cfg, mock_ai=True))
        r = c.post("/api/faces/not-face", json={"face_ids": ids["kolo"][:3]})
        assert r.status_code == 200 and r.json()["learning"]["user_not_face"] == 3
        r = c.post(f"/api/persons/{junk}/not-faces")
        assert r.status_code == 200
        assert c.post("/api/persons/999999/not-faces").status_code == 404
        detail = c.get(f"/api/media/{1}").json()
        shown = {f["face_id"] for f in detail["face_boxes"]}
        assert not shown & set(ids["kolo"])
        assert c.get("/api/faces/suspects").status_code == 200
