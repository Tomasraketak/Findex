"""Více zdrojů (složek/disků) s aliasy, filtr podle zdroje, cesta ve vyhledávání, trvalý index."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.czech import fts_variants
from findex.db import FindexDB, build_safe_fts_query, path_words
from findex.indexer import same_file_signature
from findex.server import create_app


def _img(path: Path, color=(120, 120, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 240), color).save(path)


def _wait(client: TestClient, url: str = "/api/index/status", timeout: float = 120.0) -> dict:
    t0 = time.time()
    time.sleep(0.1)
    while time.time() - t0 < timeout:
        st = client.get(url).json()
        if not st["running"]:
            return st
        time.sleep(0.15)
    raise AssertionError(f"{url} nedoběhlo")


def _index(client: TestClient, source_ids=None) -> dict:
    body = {"with_post": False}
    if source_ids is not None:
        body["source_ids"] = source_ids
    r = client.post("/api/index/start", json=body)
    assert r.status_code == 200, r.text
    st = _wait(client)
    assert st["stage"] == "done", st
    return st


def _cfg(tmp: Path, **kw) -> FindexConfig:
    cfg = FindexConfig(data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False, **kw)
    # Nikdy nezapisovat do config.json v repozitáři
    cfg.save(tmp / "config.json")
    return cfg


def _search(client: TestClient, **params) -> list:
    params.setdefault("limit", 100)
    return client.get("/api/search", params=params).json()["items"]


# --- Čisté funkce ---


def test_path_words_and_stemming():
    w = path_words("Rakety", "rakety/Daidalos/motor/zážeh 1", "IMG_2041.JPG")
    for token in ("Rakety", "Daidalos", "motor", "zážeh", "1", "IMG", "2041"):
        assert token in w.split(), (token, w)
    # camelCase a písmena/číslice se rozdělí, diakritika zůstane v celku
    w2 = path_words("", "StatickýZážeh2024", "a.jpg")
    assert {"Statický", "Zážeh", "2024"} <= set(w2.split()), w2
    assert fts_variants("motoru")[0] == ["motor"]
    assert fts_variants("raket")[0] == ["raket"]
    q = build_safe_fts_query("motoru zážeh")
    assert "motor" in q and "zazeh" in q


def test_same_file_signature_tolerates_fat_and_dst():
    assert same_file_signature(100, 1000.0, 100, 1001.5)
    assert same_file_signature(100, 1000.0, 100, 1000.0 + 3600)
    assert same_file_signature(100, 1000.0, 100, 1000.0 - 7200)
    assert not same_file_signature(100, 1000.0, 101, 1000.0)
    assert not same_file_signature(100, 1000.0, 100, 1000.0 + 600)


# --- Migrace staré databáze ---


def test_migrates_old_single_archive_db():
    with tempfile.TemporaryDirectory() as t:
        db_path = Path(t) / "findex.db"
        con = sqlite3.connect(db_path)
        con.executescript(
            """
            CREATE TABLE media_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rel_path TEXT UNIQUE NOT NULL,
                folder TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL CHECK(media_type IN ('photo', 'video')),
                file_size INTEGER NOT NULL DEFAULT 0,
                mtime REAL NOT NULL DEFAULT 0,
                width INTEGER, height INTEGER, duration_sec REAL, fps REAL,
                taken_at TEXT, taken_at_source TEXT, camera_make TEXT, camera_model TEXT,
                gps_lat REAL, gps_lon REAL, city TEXT, admin1 TEXT, country_code TEXT, country TEXT,
                ocr_text TEXT NOT NULL DEFAULT '',
                exif_json TEXT NOT NULL DEFAULT '{}',
                thumb_rel_path TEXT, content_hash TEXT, embedding_idx INTEGER,
                indexed_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ok',
                error_msg TEXT
            );
            INSERT INTO media_files (id, rel_path, folder, filename, media_type, file_size, mtime, indexed_at)
            VALUES (7, 'rakety/daidalos/start.jpg', 'rakety/daidalos', 'start.jpg', 'photo', 10, 1.0, '2025-01-01');
            """
        )
        con.commit()
        con.close()

        db = FindexDB(db_path)
        row = db._get_conn().execute("SELECT id, source_id, rel_path FROM media_files").fetchone()
        assert (row["id"], row["source_id"], row["rel_path"]) == (7, 1, "rakety/daidalos/start.jpg")
        # Stejná relativní cesta v jiném zdroji už nekoliduje
        db._get_conn().execute(
            "INSERT INTO media_files (source_id, rel_path, folder, filename, media_type, indexed_at)"
            " VALUES (2, 'rakety/daidalos/start.jpg', 'rakety/daidalos', 'start.jpg', 'photo', 'x')"
        )
        assert db._get_conn().execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.get_indexed_signature_map(1).keys() == {"rakety/daidalos/start.jpg"}
        db.close()


# --- Konec-konců přes API ---


def test_two_sources_aliases_filter_and_path_search():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        a = tmp / "disk_a"
        b = tmp / "disk_b"
        # Stejná relativní cesta na obou discích
        _img(a / "spolecne" / "foto.jpg", (200, 30, 30))
        _img(b / "spolecne" / "foto.jpg", (30, 30, 200))
        _img(a / "rakety" / "daidalos" / "motor" / "zážeh 1" / "IMG_0001.jpg")
        _img(a / "dovolena" / "more.jpg", (20, 120, 220))

        cfg = _cfg(tmp, archive_root=str(a))
        client = TestClient(create_app(cfg, mock_ai=True))

        # Starý archive_root se objeví jako první zdroj; přejmenujeme ho
        srcs = client.get("/api/sources").json()["sources"]
        assert len(srcs) == 1 and srcs[0]["id"] == 1 and srcs[0]["connected"]
        assert client.patch("/api/sources/1", json={"alias": "Rakety"}).status_code == 200

        r = client.post("/api/sources", json={"root": str(b), "alias": "Starý disk"})
        assert r.status_code == 200, r.text
        sid_b = r.json()["source"]["id"]
        assert sid_b == 2
        # Duplicitní složka i alias jsou odmítnuty
        assert client.post("/api/sources", json={"root": str(b), "alias": "Jiný"}).status_code == 409
        assert client.post("/api/sources", json={"root": str(tmp), "alias": "rakety"}).status_code == 409
        assert client.post("/api/sources", json={"root": str(tmp / "neni"), "alias": "X"}).status_code == 400

        # config.json v dočasné složce si zdroje pamatuje
        saved = FindexConfig.load(tmp / "config.json")
        assert [s["alias"] for s in saved.get_sources()] == ["Rakety", "Starý disk"]

        _index(client)
        items = _search(client)
        assert len(items) == 4
        same = [it for it in items if it["filename"] == "foto.jpg"]
        assert sorted(it["source_id"] for it in same) == [1, 2]
        assert {it["source_alias"] for it in same} == {"Rakety", "Starý disk"}

        # Filtr podle zdroje
        only_b = _search(client, source_ids=str(sid_b))
        assert [it["filename"] for it in only_b] == ["foto.jpg"]
        assert only_b[0]["source_id"] == sid_b
        assert len(_search(client, source_ids="1")) == 3

        # Hledání podle názvů složek (bez diakritiky, s pádem)
        hits = _search(client, q="daidalos zazeh")
        assert hits and hits[0]["filename"] == "IMG_0001.jpg", [h["filename"] for h in hits]
        assert "Složka" in hits[0]["match_reasons"]
        hits = _search(client, q="motoru")
        assert hits and hits[0]["filename"] == "IMG_0001.jpg"
        # Alias zdroje je taky hledatelný
        hits = _search(client, q="starý disk")
        assert hits and hits[0]["source_id"] == sid_b

        # Detail média nese zdroj a složku (drobečková navigace)
        d = client.get(f"/api/media/{hits[0]['id']}").json()
        assert d["source_alias"] == "Starý disk" and d["folder"] == "spolecne"

        # Fasety
        facets = client.get("/api/facets").json()
        assert {f["id"]: f["count"] for f in facets["sources"]} == {1: 3, 2: 1}

        # Přejmenování se propíše do vyhledávání
        assert client.patch(f"/api/sources/{sid_b}", json={"alias": "Archiv Babička"}).status_code == 200
        deadline = time.time() + 10
        while time.time() < deadline:
            hits = _search(client, q="babička")
            if hits and "Složka" in hits[0]["match_reasons"]:
                break
            time.sleep(0.1)
        assert hits and hits[0]["source_id"] == sid_b, hits[:2]

        # Druhá indexace: nic nového, nic znovu
        st = _index(client)
        assert st["result"]["photos_indexed"] + st["result"]["videos_indexed"] == 0, st

        # Odebrání zdroje smaže jen jeho soubory a id se znovu nepoužije
        r = client.delete(f"/api/sources/{sid_b}", params={"purge": True})
        assert r.status_code == 200 and r.json()["deleted_files"] == 1
        assert len(_search(client)) == 3
        r = client.post("/api/sources", json={"root": str(b), "alias": "Znovu"})
        assert r.json()["source"]["id"] == 3


def test_index_survives_restart_and_relinks_moved_files():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        a = tmp / "fotky"
        _img(a / "2024" / "start.jpg", (10, 200, 10))
        _img(a / "2024" / "pristani.jpg", (200, 200, 10))

        cfg = _cfg(tmp, archive_root=str(a))
        client = TestClient(create_app(cfg, mock_ai=True))
        _index(client)
        items = {it["filename"]: it["id"] for it in _search(client)}
        assert len(items) == 2

        # „Restart počítače“: nová aplikace nad stejným config.json a daty
        cfg2 = FindexConfig.load(tmp / "config.json")
        client2 = TestClient(create_app(cfg2, mock_ai=True))
        assert len(_search(client2)) == 2

        # Přesun do nové složky + posun času o hodinu (letní čas / FAT)
        dst = a / "rakety" / "daidalos"
        dst.mkdir(parents=True)
        os.replace(a / "2024" / "start.jpg", dst / "start.jpg")
        st0 = (a / "2024" / "pristani.jpg").stat()
        os.utime(a / "2024" / "pristani.jpg", (st0.st_atime, st0.st_mtime + 3600))

        st = _index(client2)
        assert st["result"]["photos_indexed"] + st["result"]["videos_indexed"] == 0, st
        assert st["result"].get("relinked") == 1, st

        after = {it["filename"]: it for it in _search(client2)}
        assert after["start.jpg"]["id"] == items["start.jpg"]
        assert after["start.jpg"]["rel_path"] == "rakety/daidalos/start.jpg"
        hits = _search(client2, q="daidalos")
        assert hits and hits[0]["filename"] == "start.jpg"


def test_offline_source_keeps_index_and_is_skipped():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        a = tmp / "a"
        b = tmp / "b"
        _img(a / "x.jpg")
        _img(b / "y.jpg")
        cfg = _cfg(tmp, archive_root=str(a))
        client = TestClient(create_app(cfg, mock_ai=True))
        client.post("/api/sources", json={"root": str(b), "alias": "Externí"})
        _index(client)
        assert len(_search(client)) == 2

        # Odpojení disku: index zůstane, indexace ho přeskočí
        b.rename(tmp / "b_odpojeno")
        from findex.config import clear_resolve_cache

        clear_resolve_cache()
        srcs = {s["alias"]: s for s in client.get("/api/sources").json()["sources"]}
        assert srcs["Externí"]["connected"] is False
        st = _index(client)
        assert st["result"]["sources_offline"] == ["Externí"], st
        assert st["result"]["sources_indexed"] == ["a"], st
        assert len(_search(client)) == 2
