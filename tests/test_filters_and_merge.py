"""Testy filtrování podle místa, data/času, typu média, zařízení a slučování + návrhů podobných osob."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.server import create_app
from findex.vectors import VectorStore, l2_normalize


def _seed_media(db: FindexDB) -> None:
    items = [
        {
            "rel_path": "2024/rano_praha.jpg",
            "folder": "2024",
            "filename": "rano_praha.jpg",
            "media_type": "photo",
            "file_size": 1200,
            "mtime": 1710000001.0,
            "taken_at": "2024-05-10 07:30:00",
            "camera_model": "Apple iPhone 15 Pro",
            "city": "Praha",
            "country": "Česko",
            "status": "ok",
        },
        {
            "rel_path": "2024/vecer_brno.jpg",
            "folder": "2024",
            "filename": "vecer_brno.jpg",
            "media_type": "photo",
            "file_size": 1500,
            "mtime": 1710000002.0,
            "taken_at": "2024-05-12 19:45:00",
            "camera_model": "Apple iPhone 15",
            "city": "Brno",
            "country": "Česko",
            "status": "ok",
        },
        {
            "rel_path": "2025/noc_split.mp4",
            "folder": "2025",
            "filename": "noc_split.mp4",
            "media_type": "video",
            "file_size": 9000,
            "mtime": 1740000003.0,
            "duration_sec": 12.0,
            "taken_at": "2025-07-20 23:30:00",
            "camera_model": "Canon EOS R6",
            "city": "Split",
            "country": "Chorvatsko",
            "status": "ok",
        },
        {
            "rel_path": "2025/po_pulnoci_split.jpg",
            "folder": "2025",
            "filename": "po_pulnoci_split.jpg",
            "media_type": "photo",
            "file_size": 2100,
            "mtime": 1740000004.0,
            "taken_at": "2025-07-21 02:10:00",
            "camera_model": "Canon EOS R6",
            "city": "Split",
            "country": "Chorvatsko",
            "status": "ok",
        },
        {
            "rel_path": "2025/screenshot_odpoledne.png",
            "folder": "2025",
            "filename": "screenshot_odpoledne.png",
            "media_type": "photo",
            "file_size": 500,
            "mtime": 1740000005.0,
            "taken_at": "2025-08-01 14:15:00",
            "camera_model": None,
            "city": None,
            "country": None,
            "status": "ok",
        },
    ]
    ids = []
    with db.transaction() as conn:
        for rec in items:
            ids.append(db.upsert_media(rec, conn=conn))
        db.sync_fts_for_media_ids(ids, conn=conn)


def test_filters_by_device_location_date_time_and_type():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        _seed_media(db)

        client = TestClient(create_app(cfg, mock_ai=True))

        # 1. Fasety obsahují zařízení, státy, města i roky
        facets = client.get("/api/facets").json()
        cam_names = [c["camera"] for c in facets["cameras"]]
        assert "Canon EOS R6" in cam_names
        assert "Apple iPhone 15 Pro" in cam_names
        assert "Apple iPhone 15" in cam_names
        assert facets["unknown_camera_count"] == 1
        assert [c["country"] for c in facets["countries"]] == ["Chorvatsko", "Česko"] or set(
            c["country"] for c in facets["countries"]
        ) == {"Česko", "Chorvatsko"}
        assert [y["year"] for y in facets["years"]] == ["2025", "2024"]

        # 2. Filtr podle přesného zařízení (iPhone 15 nesmí chytit iPhone 15 Pro)
        r_cam = client.get("/api/search", params={"camera": "Apple iPhone 15"}).json()
        assert [it["filename"] for it in r_cam["items"]] == ["vecer_brno.jpg"]

        r_cam_pro = client.get("/api/search", params={"camera": "Apple iPhone 15 Pro"}).json()
        assert [it["filename"] for it in r_cam_pro["items"]] == ["rano_praha.jpg"]

        r_cam_unk = client.get("/api/search", params={"camera": "__unknown__"}).json()
        assert [it["filename"] for it in r_cam_unk["items"]] == ["screenshot_odpoledne.png"]

        # 3. Filtr podle místa (celý stát vs konkrétní město)
        r_cz = client.get("/api/search", params={"location": "Česko"}).json()
        assert {it["filename"] for it in r_cz["items"]} == {"rano_praha.jpg", "vecer_brno.jpg"}

        r_split = client.get("/api/search", params={"location": "Split, Chorvatsko"}).json()
        assert {it["filename"] for it in r_split["items"]} == {"noc_split.mp4", "po_pulnoci_split.jpg"}

        # 4. Filtr podle typu média (fotka vs video)
        r_vid = client.get("/api/search", params={"media_type": "video"}).json()
        assert [it["filename"] for it in r_vid["items"]] == ["noc_split.mp4"]

        r_photo_split = client.get(
            "/api/search", params={"media_type": "photo", "location": "Split, Chorvatsko"}
        ).json()
        assert [it["filename"] for it in r_photo_split["items"]] == ["po_pulnoci_split.jpg"]

        # 5. Filtr podle data a denní doby (včetně přechodu přes půlnoc)
        r_morning = client.get("/api/search", params={"time_from": "05:00", "time_to": "10:59"}).json()
        assert [it["filename"] for it in r_morning["items"]] == ["rano_praha.jpg"]

        r_night = client.get("/api/search", params={"time_from": "22:00", "time_to": "04:59"}).json()
        assert {it["filename"] for it in r_night["items"]} == {"noc_split.mp4", "po_pulnoci_split.jpg"}

        r_combo = client.get(
            "/api/search",
            params={
                "media_type": "photo",
                "camera": "Canon EOS R6",
                "location": "Chorvatsko",
                "date_from": "2025-01-01",
                "date_to": "2025-12-31",
                "time_from": "22:00",
                "time_to": "04:59",
            },
        ).json()
        assert [it["filename"] for it in r_combo["items"]] == ["po_pulnoci_split.jpg"]


def test_person_merge_suggestions_and_merge_api():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name="test-face")

        # Dva podobné vektory (Tomáš ve dvou shlucích, sim ~ 0.7) a jeden zcela odlišný (Jana)
        v_base = np.zeros(512, dtype=np.float32)
        v_base[0] = 1.0
        v_similar = np.zeros(512, dtype=np.float32)
        v_similar[0] = 0.72
        v_similar[1] = 0.69
        v_similar = l2_normalize(v_similar)
        v_other = np.zeros(512, dtype=np.float32)
        v_other[10] = 1.0

        f_indices = face_store.append(np.vstack([v_base, v_similar, v_other]), model_name="test-face")

        now = utc_now_iso()
        with db.transaction() as conn:
            m1 = db.upsert_media({"rel_path": "a.jpg", "folder": "", "filename": "a.jpg", "media_type": "photo", "status": "ok"}, conn=conn)
            m2 = db.upsert_media({"rel_path": "b.jpg", "folder": "", "filename": "b.jpg", "media_type": "photo", "status": "ok"}, conn=conn)
            m3 = db.upsert_media({"rel_path": "c.jpg", "folder": "", "filename": "c.jpg", "media_type": "photo", "status": "ok"}, conn=conn)

            p_tomas = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Tomáš', 1, 0, ?, ?)", (now, now)).lastrowid)
            p_dup = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Osoba #2', 0, 0, ?, ?)", (now, now)).lastrowid)
            p_jana = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Jana', 1, 0, ?, ?)", (now, now)).lastrowid)

            conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.95, '[]', ?)", (m1, p_tomas, int(f_indices[0])))
            conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.92, '[]', ?)", (m2, p_dup, int(f_indices[1])))
            conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.94, '[]', ?)", (m3, p_jana, int(f_indices[2])))
            db.sync_fts_for_media_ids([m1, m2, m3], conn=conn)

        client = TestClient(create_app(cfg, mock_ai=True))

        # 1. Globální návrhy najdou dvojici (Tomáš, Osoba #2) a jako cíl upřednostní pojmenovaného Tomáše
        sugg = client.get("/api/persons/suggestions").json()["suggestions"]
        assert len(sugg) == 1
        assert sugg[0]["target"]["id"] == p_tomas
        assert sugg[0]["source"]["id"] == p_dup
        assert sugg[0]["similarity"] > 0.65

        # 2. Návrhy pro Osobu #2 dají Tomáše na 1. místo před Janu
        for_dup = client.get("/api/persons/suggestions", params={"person_id": p_dup}).json()["suggestions"]
        assert for_dup[0]["person"]["id"] == p_tomas
        assert for_dup[0]["similarity"] > for_dup[1]["similarity"]

        # 3. Sloučení nepojmenovaného cíle s pojmenovaným zdrojem automaticky zachová jméno „Tomáš“
        merge_res = client.post(
            "/api/persons/merge",
            json={"target_id": p_dup, "source_ids": [p_tomas]},
        ).json()
        assert merge_res["ok"] is True
        assert merge_res["target_name"] == "Tomáš"

        # 4. Po sloučení existují už jen 2 osoby a obě fotky (a.jpg, b.jpg) patří pod sloučenou osobu
        persons = client.get("/api/persons").json()["persons"]
        assert len(persons) == 2
        merged_p = next(p for p in persons if p["id"] == p_dup)
        assert merged_p["name"] == "Tomáš"
        assert merged_p["media_count"] == 2

        # 5. Sloučení s explicitním new_name přejmenuje výslednou osobu jedním požadavkem
        merge2 = client.post(
            "/api/persons/merge",
            json={"target_id": p_dup, "source_ids": [p_jana], "new_name": "Rodina"},
        ).json()
        assert merge2["target_name"] == "Rodina"
        persons2 = client.get("/api/persons").json()["persons"]
        assert len(persons2) == 1 and persons2[0]["name"] == "Rodina" and persons2[0]["media_count"] == 3


def test_media_detail_face_boxes_and_person_faces_endpoint():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)

        now = utc_now_iso()
        with db.transaction() as conn:
            m1 = db.upsert_media(
                {"rel_path": "group.jpg", "folder": "", "filename": "group.jpg", "media_type": "photo", "taken_at": "2025-05-01 12:00:00", "status": "ok"},
                conn=conn,
            )
            m2 = db.upsert_media(
                {"rel_path": "solo.jpg", "folder": "", "filename": "solo.jpg", "media_type": "photo", "taken_at": "2025-05-02 12:00:00", "status": "ok"},
                conn=conn,
            )
            p1 = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Tomáš', 1, 0, ?, ?)", (now, now)).lastrowid)
            p2 = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Skrytý', 0, 1, ?, ?)", (now, now)).lastrowid)

            f1 = int(
                conn.execute(
                    "INSERT INTO faces (media_id, person_id, det_score, bbox_json, crop_rel_path, embedding_idx) VALUES (?, ?, 0.91, ?, 'aa/f1.webp', 0)",
                    (m1, p1, "[0.1, 0.2, 0.35, 0.55]"),
                ).lastrowid
            )
            f2 = int(
                conn.execute(
                    "INSERT INTO faces (media_id, person_id, det_score, bbox_json, crop_rel_path, embedding_idx) VALUES (?, ?, 0.98, ?, 'bb/f2.webp', 1)",
                    (m2, p1, "[0.4, 0.1, 0.6, 0.4]"),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO faces (media_id, person_id, det_score, bbox_json, crop_rel_path, embedding_idx) VALUES (?, ?, 0.90, ?, 'cc/f3.webp', 2)",
                (m1, p2, "[0.6, 0.2, 0.8, 0.5]"),
            )
            conn.execute("UPDATE persons SET cover_face_id = ? WHERE id = ?", (f1, p1))

        client = TestClient(create_app(cfg, mock_ai=True))

        # Detail fotky vrací face_boxes jen pro neskryté osoby se správným bboxem a jménem
        detail = client.get(f"/api/media/{m1}").json()
        assert len(detail["face_boxes"]) == 1
        fb = detail["face_boxes"][0]
        assert fb["person_id"] == p1
        assert fb["name"] == "Tomáš"
        assert fb["bbox"] == [0.1, 0.2, 0.35, 0.55]

        # Endpoint /api/persons/{id}/faces vrátí úvodní obličej jako první a další z různých fotek
        pf = client.get(f"/api/persons/{p1}/faces").json()
        assert pf["person_id"] == p1
        assert [x["face_id"] for x in pf["faces"]] == [f1, f2]
        assert pf["faces"][0]["is_cover"] is True
        assert pf["faces"][0]["media_id"] == m1
        assert pf["faces"][1]["media_id"] == m2


def test_bulk_remove_person_from_media_and_persistent_rejections():
    from findex.faces import cluster_faces

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name="test-face")

        # Stejný 512D embedding pro všechny 3 fotky osoby „Tomáš“ + jiný embedding pro „Jana“
        v_tomas = np.zeros(512, dtype=np.float32)
        v_tomas[0] = 1.0
        v_jana = np.zeros(512, dtype=np.float32)
        v_jana[5] = 1.0
        idxs = face_store.append(
            np.vstack([v_tomas, v_tomas, v_tomas, v_jana]),
            model_name="test-face",
        )

        now = utc_now_iso()
        with db.transaction() as conn:
            m1 = db.upsert_media({"rel_path": "p1.jpg", "folder": "", "filename": "p1.jpg", "media_type": "photo", "status": "ok"}, conn=conn)
            m2 = db.upsert_media({"rel_path": "p2.jpg", "folder": "", "filename": "p2.jpg", "media_type": "photo", "status": "ok"}, conn=conn)
            m3 = db.upsert_media({"rel_path": "p3.jpg", "folder": "", "filename": "p3.jpg", "media_type": "photo", "status": "ok"}, conn=conn)

            p_tomas = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Tomáš', 1, 0, ?, ?)", (now, now)).lastrowid)
            p_jana = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Jana', 1, 0, ?, ?)", (now, now)).lastrowid)

            f1 = int(conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.99, '[0.1,0.1,0.3,0.3]', ?)", (m1, p_tomas, int(idxs[0]))).lastrowid)
            f2 = int(conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.95, '[0.2,0.2,0.4,0.4]', ?)", (m2, p_tomas, int(idxs[1]))).lastrowid)
            f3 = int(conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.92, '[0.3,0.3,0.5,0.5]', ?)", (m3, p_tomas, int(idxs[2]))).lastrowid)
            # Na m2 je i Jana — odebrání Tomáše z m2 nesmí Janu ovlivnit
            conn.execute("INSERT INTO faces (media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 0.94, '[0.6,0.2,0.8,0.4]', ?)", (m2, p_jana, int(idxs[3])))
            conn.execute("UPDATE persons SET cover_face_id = ? WHERE id = ?", (f1, p_tomas))
            db.sync_fts_for_media_ids([m1, m2, m3], conn=conn)

        client = TestClient(create_app(cfg, mock_ai=True))

        # 1. Hromadně odebereme Tomáše z m1 (kde byl cover_face_id) a m2
        resp = client.post(
            f"/api/persons/{p_tomas}/remove-media",
            json={"media_ids": [m1, m2]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["removed_faces"] == 2
        assert body["affected_media"] == 2
        assert body["person_name"] == "Tomáš"

        # 2. Tomáš zůstane jen na m3; cover_face_id se automaticky přepne na f3
        res_tomas = client.get("/api/search", params={"person_ids": str(p_tomas)}).json()
        assert [it["filename"] for it in res_tomas["items"]] == ["p3.jpg"]
        res_fts = client.get("/api/search", params={"q": "Tomáš", "mode": "text"}).json()
        assert [it["filename"] for it in res_fts["items"]] == ["p3.jpg"]
        with db.transaction() as conn:
            p_row = conn.execute("SELECT cover_face_id FROM persons WHERE id = ?", (p_tomas,)).fetchone()
        assert int(p_row["cover_face_id"]) == f3

        # 3. Jana na m2 zůstala nedotčená
        res_jana = client.get("/api/search", params={"person_ids": str(p_jana)}).json()
        assert [it["filename"] for it in res_jana["items"]] == ["p2.jpg"]

        # 4. Opakované shlukování NESMÍ odpojené obličeje (f1, f2) znovu přiřadit Tomášovi,
        #    přestože mají totožný 512D embedding jako f3!
        cluster_faces(db, face_store, cfg, min_samples=3)
        with db.transaction() as conn:
            rows = conn.execute("SELECT id, person_id FROM faces WHERE id IN (?, ?, ?)", (f1, f2, f3)).fetchall()
        by_id = {int(r["id"]): r["person_id"] for r in rows}
        assert by_id[f3] == p_tomas
        assert by_id[f1] != p_tomas
        assert by_id[f2] != p_tomas

        # 5. Sloučení Tomáše do nové osoby zachová face_rejections na cílové osobě
        with db.transaction() as conn:
            p_target = int(conn.execute("INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES ('Tomáš Hlavní', 1, 0, ?, ?)", (now, now)).lastrowid)
        db.merge_persons(p_target, [p_tomas])
        with db.transaction() as conn:
            rej_faces = {
                int(r["face_id"])
                for r in conn.execute("SELECT face_id FROM face_rejections WHERE person_id = ?", (p_target,)).fetchall()
            }
        assert {f1, f2}.issubset(rej_faces)


