"""Testy hromadného exportu vyfiltrovaných výsledků (CSV, TXT, JSON)."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.server import create_app


def _seed_rich_archive(db: FindexDB) -> dict:
    now = utc_now_iso()
    with db.transaction() as conn:
        m1 = db.upsert_media(
            {
                "rel_path": "2024/Praha/karluv_most.jpg",
                "folder": "2024/Praha",
                "filename": "karluv_most.jpg",
                "media_type": "photo",
                "file_size": 2_450_000,
                "mtime": 1715000001.0,
                "width": 4000,
                "height": 3000,
                "taken_at": "2024-06-15 09:15:00",
                "camera_model": "Apple iPhone 15 Pro",
                "city": "Praha",
                "country": "Česko",
                "gps_lat": 50.0865,
                "gps_lon": 14.4114,
                "gps_source": "exif",
                "ocr_text": "Karlův most 1357",
                "status": "ok",
            },
            conn=conn,
        )
        m2 = db.upsert_media(
            {
                "rel_path": "2024/Praha/vylet_video.mp4",
                "folder": "2024/Praha",
                "filename": "vylet_video.mp4",
                "media_type": "video",
                "file_size": 18_000_000,
                "mtime": 1715000002.0,
                "width": 3840,
                "height": 2160,
                "fps": 29.97,
                "duration_sec": 42.5,
                "taken_at": "2024-06-15 11:30:00",
                "camera_model": "Sony A7 IV",
                "city": "Praha",
                "country": "Česko",
                "gps_lat": 50.0870,
                "gps_lon": 14.4205,
                "gps_source": "exif",
                "status": "ok",
            },
            conn=conn,
        )
        m3 = db.upsert_media(
            {
                "rel_path": "2025/Alpy/sjezdovka.jpg",
                "folder": "2025/Alpy",
                "filename": "sjezdovka.jpg",
                "media_type": "photo",
                "file_size": 1_800_000,
                "mtime": 1737000003.0,
                "width": 3000,
                "height": 2000,
                "taken_at": "2025-01-20 13:00:00",
                "camera_model": "Canon EOS R6",
                "city": "Innsbruck",
                "country": "Rakousko",
                "status": "ok",
            },
            conn=conn,
        )

        # Osoby + obličeje
        p1 = int(
            conn.execute(
                "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES (?, 1, 0, ?, ?)",
                ("Tomáš", now, now),
            ).lastrowid
        )
        p2 = int(
            conn.execute(
                "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES (?, 1, 0, ?, ?)",
                ("Jana", now, now),
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO faces(media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.99, '[]', 0)",
            (m1, p1),
        )
        conn.execute(
            "INSERT INTO faces(media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.97, '[]', 1)",
            (m1, p2),
        )
        conn.execute(
            "INSERT INTO faces(media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.95, '[]', 2)",
            (m2, p1),
        )

        # Objekty
        conn.execute(
            "INSERT INTO detections(media_id, label_en, label_cs, confidence) VALUES (?, 'dog', 'pes', 0.91)",
            (m1,),
        )
        conn.execute(
            "INSERT INTO detections(media_id, label_en, label_cs, confidence) VALUES (?, 'boat', 'loď', 0.85)",
            (m2,),
        )

        # AI popis a přepis řeči
        conn.execute(
            "INSERT INTO media_ai_text(media_id, caption, transcript) VALUES (?, ?, ?)",
            (m1, "Ranní procházka po Karlově mostě v mlze", ""),
        )
        conn.execute(
            "INSERT INTO media_ai_text(media_id, caption, transcript) VALUES (?, ?, ?)",
            (m2, "Plavba lodí po Vltavě za slunečného dne", "Podívej se na ten výhled na hrad."),
        )

        # Hodnocení kvality a zvuky
        conn.execute(
            """
            INSERT INTO media_analysis(media_id, quality, sharpness, exposure, stability, activity, flags, shot_type)
            VALUES (?, 0.88, 0.92, 0.84, NULL, NULL, '', 'celek')
            """,
            (m1,),
        )
        conn.execute(
            """
            INSERT INTO media_analysis(media_id, quality, sharpness, exposure, stability, activity, flags, shot_type)
            VALUES (?, 0.64, 0.70, 0.80, 0.55, 0.62, 'shaky', 'střední')
            """,
            (m2,),
        )
        conn.execute(
            "INSERT INTO audio_segments(media_id, start_sec, end_sec, labels) VALUES (?, 0, 10, 'řeč,voda')",
            (m2,),
        )

        # Akce a kolekce
        ev_id = int(
            conn.execute(
                "INSERT INTO events(name, city, country, media_count, photo_count, video_count, updated_at) VALUES (?, 'Praha', 'Česko', 2, 1, 1, ?)",
                ("Víkend v Praze", now),
            ).lastrowid
        )
        conn.execute("INSERT INTO event_media(media_id, event_id) VALUES (?, ?)", (m1, ev_id))
        conn.execute("INSERT INTO event_media(media_id, event_id) VALUES (?, ?)", (m2, ev_id))

        col_id = int(
            conn.execute(
                "INSERT INTO collections(name, note, created_at, updated_at) VALUES (?, '', ?, ?)",
                ("Oblíbené 2024", now, now),
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO collection_items(collection_id, media_id, created_at) VALUES (?, ?, ?)",
            (col_id, m1, now),
        )

        db.sync_fts_for_media_ids([m1, m2, m3], conn=conn)
    return {"m1": m1, "m2": m2, "m3": m3, "p1": p1, "p2": p2}


def test_bulk_search_export_csv_txt_json_respects_filters():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        ids = _seed_rich_archive(db)

        client = TestClient(create_app(cfg, mock_ai=True))

        # 1. CSV export filtrovaný podle města Praha -> jen 2 ze 3 souborů
        resp_csv = client.get("/api/search/export", params={"fmt": "csv", "location": "Praha", "sort": "oldest"})
        assert resp_csv.status_code == 200
        assert "attachment;" in resp_csv.headers["content-disposition"]
        assert resp_csv.headers["content-disposition"].endswith('.csv"')
        raw_bytes = resp_csv.content
        assert raw_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM pro Excel

        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")), delimiter=";")
        rows = list(reader)
        assert [r["Název"] for r in rows] == ["karluv_most.jpg", "vylet_video.mp4"]

        r1, r2 = rows
        assert r1["Umístění na disku"] == str(tmp / "2024/Praha/karluv_most.jpg")
        assert r1["Datum a čas"] == "2024-06-15 09:15:00"
        assert "Praha" in r1["Místo"]
        assert "50.08650" in r1["GPS"]
        assert "Jana" in r1["Osoby"] and "Tomáš" in r1["Osoby"]
        assert "pes" in r1["Předměty"]
        assert "Karlově mostě" in r1["AI popis"]
        assert "Karlův most 1357" in r1["OCR text"]
        assert r1["Hodnocení (%)"] == "88"
        assert r1["Akce"] == "Víkend v Praze"
        assert r1["Kolekce"] == "Oblíbené 2024"

        assert r2["Typ"] == "video"
        assert "výhled na hrad" in r2["Přepis řeči"]
        assert r2["Hodnocení (%)"] == "64"
        assert "roztřesené" in r2["Štítky kvality"]
        assert "řeč" in r2["Zvuky"] and "voda" in r2["Zvuky"]

        # 2. JSON export s filtrem osoby Jana -> jen 1 fotka
        resp_json = client.get(
            "/api/search/export",
            params={"fmt": "json", "person_ids": str(ids["p2"])},
        )
        assert resp_json.status_code == 200
        payload = json.loads(resp_json.text)
        assert payload["count"] == 1
        item = payload["items"][0]
        assert item["filename"] == "karluv_most.jpg"
        assert item["quality_pct"] == 88
        assert item["persons"] == ["Jana", "Tomáš"]
        assert item["ai_caption"] == "Ranní procházka po Karlově mostě v mlze"
        assert item["event"] == "Víkend v Praze"
        assert item["collections"] == ["Oblíbené 2024"]

        # 3. TXT export jen videí -> obsahuje video a neobsahuje fotku z Alp
        resp_txt = client.get(
            "/api/search/export",
            params={"fmt": "txt", "media_type": "video"},
        )
        assert resp_txt.status_code == 200
        txt = resp_txt.text
        assert "vylet_video.mp4" in txt
        assert "Plavba lodí po Vltavě" in txt
        assert "Podívej se na ten výhled na hrad." in txt
        assert "celkem 64 %" in txt
        assert "sjezdovka.jpg" not in txt
