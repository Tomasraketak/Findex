"""Testy přechodu z malých podsložek na celý disk bez opakované indexace a ochrany proti pádům."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.ai_text import AiTextEngine
from findex.analysis import ShotAnalyzer
from findex.config import FindexConfig, relative_subpath
from findex.db import FindexDB, utc_now_iso
from findex.indexer import ArchiveIndexer
from findex.server import create_app
from findex.vectors import VectorStore


def _make_jpg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 90), color).save(path, format="JPEG", quality=90)


def test_relative_subpath_windows_and_posix():
    assert relative_subpath(r"D:\Fotky\2024", r"D:\\") == "Fotky/2024"
    assert relative_subpath(r"d:/fotky/2024/", r"D:\Fotky") == "2024"
    assert relative_subpath(r"D:\Fotky", r"D:\Fotky\\") == ""
    assert relative_subpath(r"D:\Fotky2", r"D:\Fotky") is None
    assert relative_subpath(r"E:\Fotky\2024", r"D:\\") is None


def test_promoting_subfolders_to_whole_disk_preserves_index_ai_and_skips_junk():
    with tempfile.TemporaryDirectory() as t:
        disk = Path(t) / "disk"
        sub_a = disk / "SubA"
        sub_b = disk / "SubB"
        other = disk / "Other"
        data_dir = disk / "findex_data"  # Schválně UVNITŘ disku — musí se přeskočit!

        _make_jpg(sub_a / "photo_a.jpg", (200, 80, 60))
        _make_jpg(sub_b / "nested" / "photo_b.jpg", (60, 180, 90))
        _make_jpg(other / "photo_new.jpg", (70, 90, 210))
        # Systémová složka + vlastní WebP náhled Findexu uvnitř disku
        _make_jpg(disk / "$Recycle.Bin" / "trash.jpg", (10, 10, 10))
        (data_dir / "thumbs").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (120, 120, 120)).save(data_dir / "thumbs" / "internal.webp", format="WEBP")

        cfg = FindexConfig(data_dir=str(data_dir), enable_ocr=False, enable_objects=False, enable_faces=False)
        cfg.config_path = str(data_dir / "config.json")
        cfg.ensure_ssd_dirs()
        s_a = cfg.add_source(str(sub_a), alias="SubA")
        s_b = cfg.add_source(str(sub_b), alias="SubB")
        cfg.save()

        db = FindexDB(cfg.db_path)
        visual_store = VectorStore(cfg.visual_vectors_path)
        face_store = VectorStore(cfg.face_vectors_path, expected_dim=512)
        indexer = ArchiveIndexer(
            config=cfg,
            db=db,
            visual_store=visual_store,
            face_store=face_store,
            mock_ai=True,
        )

        # 1. Nejprve zaindexujeme jen obě malé podsložky
        r1 = indexer.run(show_progress=False, install_signal_handlers=False)
        assert r1["photos_indexed"] == 2
        assert r1["skipped_unchanged"] == 0

        # Doplníme AI popis, přepis, hodnocení kvality a osobu k photo_a.jpg
        now = utc_now_iso()
        conn = db._get_conn()
        mid_a = int(conn.execute("SELECT id FROM media_files WHERE filename = 'photo_a.jpg'").fetchone()[0])
        mid_b = int(conn.execute("SELECT id FROM media_files WHERE filename = 'photo_b.jpg'").fetchone()[0])
        with db.transaction() as tx:
            tx.execute(
                "INSERT INTO media_ai_text(media_id, caption, caption_at, transcript, transcript_at) VALUES (?, ?, ?, ?, ?)",
                (mid_a, "Červený západ slunce", now, "Tady mluvíme u jezera.", now),
            )
            tx.execute(
                "INSERT INTO media_ai_text(media_id, caption, caption_at) VALUES (?, ?, ?)",
                (mid_b, "Zelený les", now),
            )
            tx.execute(
                "INSERT INTO media_analysis(media_id, quality, analyzed_at) VALUES (?, 0.91, ?)",
                (mid_a, now),
            )
            pid = int(
                tx.execute(
                    "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES ('Tomáš', 1, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            tx.execute(
                "INSERT INTO faces(media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.98, '[]', 0)",
                (mid_a, pid),
            )

        # 2. Uživatel v UI přidá CELÝ DISK
        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)

        add_resp = client.post("/api/sources", json={"root": str(disk), "alias": "CelyDisk"})
        assert add_resp.status_code == 200
        body = add_resp.json()
        assert body["adopted_files"] == 2
        assert set(body["adopted_sources"]) == {"SubA", "SubB"}
        assert set(body["adopted_source_ids"]) == {s_a["id"], s_b["id"]}
        assert len(body["sources"]) == 1
        whole_id = body["source"]["id"]

        # Pokus znovu přidat podsložku musí vrátit 409 (ochrana proti duplicitám)
        dup_resp = client.post("/api/sources", json={"root": str(sub_a), "alias": "SubA_again"})
        assert dup_resp.status_code == 409

        # Ověřit, že ID médií, AI popis, přepis, kvalita i osoba zůstaly netknuté a cesty se přepsaly
        row_a = conn.execute("SELECT id, source_id, rel_path, folder FROM media_files WHERE id = ?", (mid_a,)).fetchone()
        row_b = conn.execute("SELECT id, source_id, rel_path, folder FROM media_files WHERE id = ?", (mid_b,)).fetchone()
        assert int(row_a["source_id"]) == whole_id
        assert row_a["rel_path"] == "SubA/photo_a.jpg"
        assert row_a["folder"] == "SubA"
        assert int(row_b["source_id"]) == whole_id
        assert row_b["rel_path"] == "SubB/nested/photo_b.jpg"
        assert row_b["folder"] == "SubB/nested"

        ai_a = conn.execute("SELECT caption, transcript FROM media_ai_text WHERE media_id = ?", (mid_a,)).fetchone()
        assert ai_a["caption"] == "Červený západ slunce"
        assert ai_a["transcript"] == "Tady mluvíme u jezera."
        an_a = conn.execute("SELECT quality FROM media_analysis WHERE media_id = ?", (mid_a,)).fetchone()
        assert abs(float(an_a["quality"]) - 0.91) < 1e-6

        # 3. Spustíme indexaci celého disku -> staré 2 fotky se PŘESKOČÍ, zaindexuje se JEN 1 nová!
        r2 = indexer.run(show_progress=False, install_signal_handlers=False)
        assert r2["skipped_unchanged"] == 2
        assert r2["photos_indexed"] == 1

        all_rels = {r[0] for r in conn.execute("SELECT rel_path FROM media_files").fetchall()}
        assert all_rels == {"SubA/photo_a.jpg", "SubB/nested/photo_b.jpg", "Other/photo_new.jpg"}
        assert not any("Recycle" in r or "findex_data" in r for r in all_rels)

        # AI popis čeká už jen na 1 novou fotku (staré 2 se nebudou dělat znovu!)
        ai_engine = AiTextEngine(cfg, db, mock_ai=True)
        wl = ai_engine.pending_workload()
        assert wl["photos"] == 1


def test_preexisting_overlapping_sources_consolidate_and_keep_richer_record():
    """Pojistka pro starší config.json, kde už uživatel měl nadřazený disk i podsložku současně."""
    with tempfile.TemporaryDirectory() as t:
        disk = Path(t) / "disk"
        sub = disk / "2024"
        _make_jpg(sub / "same.jpg", (100, 120, 140))

        cfg = FindexConfig(data_dir=str(Path(t) / "data"), enable_ocr=False, enable_objects=False, enable_faces=False)
        cfg.config_path = str(Path(t) / "data" / "config.json")
        cfg.ensure_ssd_dirs()
        s_child = cfg.add_source(str(sub), alias="2024")
        s_parent = cfg.add_source(str(disk), alias="Disk")
        cfg.save()

        db = FindexDB(cfg.db_path)
        now = utc_now_iso()
        st = (sub / "same.jpg").stat()
        with db.transaction() as tx:
            # Záznam v podsložce má už hotový AI popis
            m_child = db.upsert_media(
                {
                    "source_id": s_child["id"],
                    "rel_path": "same.jpg",
                    "folder": "",
                    "filename": "same.jpg",
                    "media_type": "photo",
                    "file_size": int(st.st_size),
                    "mtime": round(float(st.st_mtime), 3),
                    "status": "ok",
                },
                conn=tx,
            )
            tx.execute(
                "INSERT INTO media_ai_text(media_id, caption, caption_at) VALUES (?, 'Hotový popis', ?)",
                (m_child, now),
            )
            # Záznam v nadřazeném disku ještě popis nemá
            db.upsert_media(
                {
                    "source_id": s_parent["id"],
                    "rel_path": "2024/same.jpg",
                    "folder": "2024",
                    "filename": "same.jpg",
                    "media_type": "photo",
                    "file_size": int(st.st_size),
                    "mtime": round(float(st.st_mtime), 3),
                    "status": "ok",
                },
                conn=tx,
            )

        indexer = ArchiveIndexer(
            config=cfg,
            db=db,
            visual_store=VectorStore(cfg.visual_vectors_path),
            face_store=VectorStore(cfg.face_vectors_path, expected_dim=512),
            mock_ai=True,
        )
        res = indexer.run(show_progress=False, install_signal_handlers=False)
        assert res["photos_indexed"] == 0
        assert res["skipped_unchanged"] == 1
        assert len(cfg.get_sources()) == 1
        assert cfg.get_sources()[0]["id"] == s_parent["id"]

        # Musí zůstat bohatší záznam s hotovým AI popisem a bez duplicit
        conn = db._get_conn()
        rows = conn.execute("SELECT id, source_id, rel_path FROM media_files").fetchall()
        assert len(rows) == 1
        assert int(rows[0]["id"]) == m_child
        assert int(rows[0]["source_id"]) == s_parent["id"]
        assert rows[0]["rel_path"] == "2024/same.jpg"
        cap = conn.execute("SELECT caption FROM media_ai_text WHERE media_id = ?", (m_child,)).fetchone()
        assert cap and cap["caption"] == "Hotový popis"


def test_patch_source_root_upwards_migrates_paths_in_place():
    with tempfile.TemporaryDirectory() as t:
        disk = Path(t) / "disk"
        sub = disk / "Vylet"
        _make_jpg(sub / "obr.jpg", (50, 150, 200))

        cfg = FindexConfig(data_dir=str(Path(t) / "data"))
        cfg.config_path = str(Path(t) / "data" / "config.json")
        cfg.ensure_ssd_dirs()
        src = cfg.add_source(str(sub), alias="Vylet")
        cfg.save()

        db = FindexDB(cfg.db_path)
        st = (sub / "obr.jpg").stat()
        mid = db.upsert_media(
            {
                "source_id": src["id"],
                "rel_path": "obr.jpg",
                "folder": "",
                "filename": "obr.jpg",
                "media_type": "photo",
                "file_size": int(st.st_size),
                "mtime": round(float(st.st_mtime), 3),
                "status": "ok",
            }
        )

        client = TestClient(create_app(cfg, mock_ai=True))
        resp = client.patch(f"/api/sources/{src['id']}", json={"root": str(disk), "alias": "Disk"})
        assert resp.status_code == 200
        assert resp.json()["adopted_files"] == 1

        row = db._get_conn().execute("SELECT rel_path, folder FROM media_files WHERE id = ?", (mid,)).fetchone()
        assert row["rel_path"] == "Vylet/obr.jpg"
        assert row["folder"] == "Vylet"


def test_large_in_clause_chunking_in_analysis_and_ai_text():
    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(archive_root=t, data_dir=str(Path(t) / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        many_ids = list(range(1, 1250))

        ai_engine = AiTextEngine(cfg, db, mock_ai=True)
        assert ai_engine._fetch_pending_rows(many_ids) == []

        analyzer = ShotAnalyzer(cfg, db, visual_store=VectorStore(cfg.visual_vectors_path, 768), mock_ai=True)
        assert analyzer._fetch_pending_rows(many_ids) == []
