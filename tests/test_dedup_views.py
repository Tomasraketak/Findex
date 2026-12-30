"""Skrytí duplicit ve vyhledávání, na mapě, v albech a akcích: stejná fotka 3× na disku se ukáže jen 1×."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.events import list_events, rebuild_events
from findex.search import SearchEngine, SearchQuery
from findex.server import create_app
from findex.vectors import VectorStore, l2_normalize


def _make_env(tmp_path: Path):
    cfg = FindexConfig(archive_root=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    vs = VectorStore(cfg.visual_vectors_path)
    return cfg, db, vs


def _add_photo(db: FindexDB, rel_path: str, *, content_hash: str | None = None, file_key: str | None = None,
               taken_at: str = "2024-08-12 12:00:00", city: str | None = "Praha", country: str | None = "Česko",
               gps_lat: float | None = 50.0875, gps_lon: float | None = 14.42125, gps_source: str | None = "exif",
               camera: str = "Canon EOS", media_type: str = "photo", file_size: int = 5000,
               embedding_idx: int | None = None, ocr_text: str = "") -> int:
    folder = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
    filename = rel_path.rsplit("/", 1)[-1]
    mid = db.upsert_media({
        "rel_path": rel_path, "folder": folder, "filename": filename, "media_type": media_type,
        "file_size": file_size, "mtime": 1723457410.0, "width": 4000, "height": 3000,
        "taken_at": taken_at, "taken_at_source": "exif", "camera_model": camera,
        "gps_lat": gps_lat, "gps_lon": gps_lon, "gps_source": gps_source if gps_lat is not None else None,
        "city": city, "country": country, "ocr_text": ocr_text, "thumb_rel_path": f"{filename}.webp",
        "content_hash": content_hash, "embedding_idx": embedding_idx, "status": "ok",
    })
    if file_key is not None:
        with db.transaction() as tx:
            tx.execute("UPDATE media_files SET file_key = ? WHERE id = ?", (file_key, mid))
    return mid


def test_search_hides_duplicates_across_all_modes_and_keeps_folder_filter(tmp_path):
    cfg, db, vs = _make_env(tmp_path)
    vecs = l2_normalize(np.array([
        [1.0, 0.0, 0.0, 0.0] + [0.0] * 12,  # fotka A (3 kopie)
        [1.0, 0.0, 0.0, 0.0] + [0.0] * 12,
        [1.0, 0.0, 0.0, 0.0] + [0.0] * 12,
        [0.9, 0.4, 0.0, 0.0] + [0.0] * 12,  # podobná fotka B (2 kopie)
        [0.9, 0.4, 0.0, 0.0] + [0.0] * 12,
    ], dtype=np.float32))
    e = vs.append(vecs)

    # Kopie 1 v Downloads bez GPS a bez foťáku (foreign), kopie 2 v 2024/Dovolena (vlastní + GPS), kopie 3 v Zaloha
    a1 = _add_photo(db, "Downloads/IMG_0001.jpg", content_hash="hash_aaa", gps_lat=None, gps_lon=None,
                    camera="", embedding_idx=e[0], ocr_text="raketa start")
    a2 = _add_photo(db, "2024/Dovolena/IMG_0001.jpg", content_hash="hash_aaa", gps_lat=50.0875, gps_lon=14.42125,
                    camera="Sony A6300", embedding_idx=e[1], ocr_text="raketa start")
    a3 = _add_photo(db, "Zaloha/IMG_0001.jpg", content_hash="hash_aaa", gps_lat=50.0875, gps_lon=14.42125,
                    camera="Sony A6300", embedding_idx=e[2], ocr_text="raketa start")
    b1 = _add_photo(db, "2024/Dovolena/IMG_0002.jpg", content_hash="hash_bbb", taken_at="2024-08-12 12:05:00",
                    embedding_idx=e[3], ocr_text="raketa let")
    b2 = _add_photo(db, "Zaloha/IMG_0002.jpg", content_hash="hash_bbb", taken_at="2024-08-12 12:05:00",
                    embedding_idx=e[4], ocr_text="raketa let")
    # Video duplicitní jen přes pevný odkaz (file_key bez content_hash)
    v1 = _add_photo(db, "2024/Dovolena/DJI_0001.mp4", content_hash=None, file_key="99:1234",
                    media_type="video", taken_at="2024-08-12 13:00:00")
    v2 = _add_photo(db, "Zaloha/DJI_0001.mp4", content_hash=None, file_key="99:1234",
                    media_type="video", taken_at="2024-08-12 13:00:00")
    # Video duplicitní jen přes tabulku duplicate_items (bez content_hash i bez file_key)
    v3 = _add_photo(db, "2024/Dovolena/DJI_0002.mp4", content_hash=None, media_type="video", taken_at="2024-08-12 13:05:00")
    v4 = _add_photo(db, "Zaloha/DJI_0002.mp4", content_hash=None, media_type="video", taken_at="2024-08-12 13:05:00")
    with db.transaction() as tx:
        gid = int(tx.execute(
            "INSERT INTO duplicate_groups(group_key, match_level, file_size, item_count, wasted_bytes, created_at) "
            "VALUES ('meta:test', 'metadata_size', 5000, 2, 5000, ?)", (utc_now_iso(),)
        ).lastrowid)
        tx.execute("INSERT INTO duplicate_items(group_id, media_id) VALUES (?, ?), (?, ?)", (gid, v3, gid, v4))
    db.sync_fts_for_media_ids([a1, a2, a3, b1, b2, v1, v2, v3, v4])

    eng = SearchEngine(cfg, db, vs, mock_ai=True)

    # 1) Procházení galerie bez dotazu: 9 souborů na disku → 4 unikátní položky (A, B, V1, V3)
    res = eng.search(SearchQuery(limit=60))
    assert res["total"] == 4
    got_ids = {it["id"] for it in res["items"]}
    assert got_ids == {a2, b1, v1, v3}  # u A vyhrála vlastní kopie s GPS (a2), ne Downloads (a1)!

    # 2) Textové + OCR vyhledávání: „raketa“ trefí A (3 kopie) a B (2 kopie) → jen 2 výsledky
    res_q = eng.search(SearchQuery(q="raketa", mode="all"))
    assert res_q["total"] == 2 and {it["id"] for it in res_q["items"]} == {a2, b1}

    res_ocr = eng.search(SearchQuery(q="raketa", mode="ocr"))
    assert res_ocr["total"] == 2 and {it["id"] for it in res_ocr["items"]} == {a2, b1}

    # 3) Podobné záběry k a2: nevyplivne kopie a1/a3 samotné předlohy a fotku B ukáže jen 1×
    res_sim = eng.similar(a2, None, SearchQuery(limit=20))
    sim_ids = [it["id"] for it in res_sim["items"]]
    assert a1 not in sim_ids and a3 not in sim_ids and a2 not in sim_ids
    assert sim_ids == [b1]

    # 4) Filtr na konkrétní složku „Zaloha“: ukáže kopie v „Zaloha“, neskryje je kvůli „2024/Dovolena“!
    res_fld = eng.search(SearchQuery(folder="Zaloha"))
    assert res_fld["total"] == 4 and {it["id"] for it in res_fld["items"]} == {a3, b2, v2, v4}

    # 5) Výslovné hide_duplicates=False vrátí všech 9 souborů
    res_all = eng.search(SearchQuery(hide_duplicates=False))
    assert res_all["total"] == 9
    vs.close()
    db.close()


def test_map_and_stats_show_each_duplicate_photo_once(tmp_path):
    cfg, db, vs = _make_env(tmp_path)
    # 3 kopie téže fotky: jedna v Downloads (foreign), jedna vlastní s GPS, jedna vlastní bez GPS
    _add_photo(db, "Downloads/IMG_1.jpg", content_hash="h_map1", camera="", gps_lat=50.0875, gps_lon=14.42125)
    a_cam = _add_photo(db, "DCIM/IMG_1.jpg", content_hash="h_map1", camera="DJI FC7303", gps_lat=50.0875, gps_lon=14.42125)
    _add_photo(db, "Zaloha/IMG_1.jpg", content_hash="h_map1", camera="DJI FC7303", gps_lat=None, gps_lon=None)
    # Další unikátní fotka bez GPS (2 kopie)
    _add_photo(db, "DCIM/IMG_2.jpg", content_hash="h_nogps", gps_lat=None, gps_lon=None)
    _add_photo(db, "Zaloha/IMG_2.jpg", content_hash="h_nogps", gps_lat=None, gps_lon=None)

    eng = SearchEngine(cfg, db, vs, mock_ai=True)

    # Mapa bez filtru: 1 bod (vyhrála vlastní kopie a_cam, foreign=0!), without_gps == 1 (jen IMG_2, ne Zaloha/IMG_1!)
    mp = eng.map_points(SearchQuery())
    assert mp["total"] == 1 and len(mp["points"]) == 1
    assert mp["points"][0][0] == a_cam
    assert mp["points"][0][7] == 0  # foreign == 0 (vlastní fotka)
    assert mp["without_gps"] == 1

    # Filtrovaná mapa (rok 2024): totéž — 1 bod, without_gps == 1
    mp_f = eng.map_points(SearchQuery(date_from="2024-01-01"))
    assert mp_f["total"] == 1 and mp_f["points"][0][0] == a_cam and mp_f["without_gps"] == 1

    # Místa na mapě a statistiky pro odznak záložky Mapa
    places = {p["name"]: p["count"] for p in eng.map_places()}
    assert places.get("Praha, Česko") == 1 and places.get("Česko") == 1
    st = db.get_stats()
    assert st["with_gps"] == 1 and st["with_gps_own"] == 1
    vs.close()
    db.close()


def test_albums_deduplicate_add_list_get_search_and_remove(tmp_path):
    cfg, db, vs = _make_env(tmp_path)
    p1 = _add_photo(db, "A/IMG_1.jpg", content_hash="h_alb_1")
    p2 = _add_photo(db, "B/IMG_1.jpg", content_hash="h_alb_1")
    p3 = _add_photo(db, "C/IMG_1.jpg", content_hash="h_alb_1")
    v1 = _add_photo(db, "A/VID_1.mp4", content_hash="h_alb_v", media_type="video")
    v2 = _add_photo(db, "B/VID_1.mp4", content_hash="h_alb_v", media_type="video")

    cid = db.create_collection("Výběr")

    # 1) Přidání 3 kopií téže fotky přes add_collection_items přidá jen 1 záznam
    db.add_collection_items(cid, [{"media_id": p1}, {"media_id": p2}, {"media_id": p3}])
    assert db.list_collections()[0]["item_count"] == 1
    assert len(db.get_collection(cid)["items"]) == 1
    # Hvězdička / seznam ID v albu zná všechny duplicitní kopie
    assert {p1, p2, p3}.issubset(set(db.collection_media_ids(cid)))
    assert [c["collection_id"] for c in db.collections_of_media(p2)] == [cid]

    # 2) Dva RŮZNÉ úseky téhož videa v albu zůstanou 2, ale duplicitní kopie stejného úseku se nepřidá
    db.add_collection_items(cid, [
        {"media_id": v1, "in_sec": 5.0, "out_sec": 10.0},
        {"media_id": v2, "in_sec": 5.0, "out_sec": 10.0},  # stejný úsek na kopii → sloučit
        {"media_id": v1, "in_sec": 30.0, "out_sec": 40.0},  # jiný úsek → ponechat
    ])
    assert db.list_collections()[0]["item_count"] == 3  # 1 fotka + 2 různé úseky videa
    assert len(db.get_collection(cid)["items"]) == 3

    # 3) I když ve starší DB už byly v collection_items 3 kopie téže fotky, UI / API / vyhledávání ukáže jen 1
    with db.transaction() as tx:
        now = utc_now_iso()
        tx.execute("INSERT INTO collection_items(collection_id, media_id, note, created_at) VALUES (?, ?, '', ?)", (cid, p2, now))
        tx.execute("INSERT INTO collection_items(collection_id, media_id, note, created_at) VALUES (?, ?, '', ?)", (cid, p3, now))
    assert db.list_collections()[0]["item_count"] == 3
    assert len(db.get_collection(cid)["items"]) == 3

    eng = SearchEngine(cfg, db, vs, mock_ai=True)
    res_album = eng.search(SearchQuery(collection_id=cid))
    assert res_album["total"] == 2  # 1 unikátní fotka + 1 unikátní video
    mp_album = eng.map_points(SearchQuery(collection_id=cid))
    assert mp_album["total"] == 2

    # 4) Odebrání p1 z alba odebere i staré duplicitní řádky p2/p3, aby fotka po odebrání „nevyskočila znovu“
    db.remove_collection_media(cid, [p1])
    assert len(db.get_collection(cid)["items"]) == 2  # zbyly jen 2 úseky videa
    assert eng.search(SearchQuery(collection_id=cid))["total"] == 1
    vs.close()
    db.close()


def test_events_count_unique_photos_only(tmp_path):
    cfg, db, vs = _make_env(tmp_path)
    # 3 unikátní fotky, každá uložená 3× → akce má media_count == 3 (ne 9)
    for k in range(3):
        for fld in ("A", "B", "C"):
            _add_photo(db, f"{fld}/DSC_{k}.jpg", content_hash=f"h_ev_{k}", taken_at=f"2024-06-01 10:0{k}:00")
    rebuild_events(db)
    evs = list_events(db)
    assert len(evs) == 1 and evs[0]["media_count"] == 3 and evs[0]["photo_count"] == 3
    vs.close()
    db.close()


def test_api_search_export_and_map_dedup_end_to_end(tmp_path):
    cfg = FindexConfig(archive_root=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    cfg.save(tmp_path / "config.json")
    app = create_app(cfg, mock_ai=True)
    db: FindexDB = app.state.db
    p1 = _add_photo(db, "A/IMG_1.jpg", content_hash="h_api_1")
    _add_photo(db, "B/IMG_1.jpg", content_hash="h_api_1")
    _add_photo(db, "C/IMG_1.jpg", content_hash="h_api_1")

    with TestClient(app) as client:
        r = client.get("/api/search").json()
        assert r["total"] == 1 and [it["id"] for it in r["items"]] == [p1]
        r_all = client.get("/api/search?hide_duplicates=false").json()
        assert r_all["total"] == 3
        exp = client.get("/api/search/export?fmt=ids").json()
        assert exp["ids"] == [p1]
        mp = client.get("/api/map/points").json()
        assert mp["total"] == 1 and len(mp["points"]) == 1


def test_persons_count_unique_media_matching_gallery(tmp_path):
    cfg = FindexConfig(archive_root=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    cfg.save(tmp_path / "config.json")
    app = create_app(cfg, mock_ai=True)
    db: FindexDB = app.state.db

    # 1 unikátní fotka A ve 3 kopiích (stejný content_hash) + 1 unikátní fotka B
    a1 = _add_photo(db, "A/IMG_1.jpg", content_hash="h_p_a")
    a2 = _add_photo(db, "B/IMG_1.jpg", content_hash="h_p_a")
    a3 = _add_photo(db, "C/IMG_1.jpg", content_hash="h_p_a")
    b1 = _add_photo(db, "A/IMG_2.jpg", content_hash="h_p_b")
    # 1 unikátní video ve 2 kopiích (stejný file_key) + 1 smazaná/chybějící fotka (status='missing')
    v1 = _add_photo(db, "A/VID_1.mp4", content_hash=None, file_key="42:777", media_type="video")
    v2 = _add_photo(db, "B/VID_1.mp4", content_hash=None, file_key="42:777", media_type="video")
    missing_p = _add_photo(db, "A/MISSING.jpg", content_hash="h_p_missing")
    with db.transaction() as tx:
        tx.execute("UPDATE media_files SET status = 'missing' WHERE id = ?", (missing_p,))
        now = utc_now_iso()
        pid = int(
            tx.execute(
                "INSERT INTO persons(name, is_named, is_hidden, created_at, updated_at) VALUES ('Pepa', 1, 0, ?, ?)",
                (now, now),
            ).lastrowid
        )
        # Obličeje na všech kopiích (včetně více snímků ve videu) + 1 falešný obličej (not_face=1)
        face_rows = [
            (a1, pid, "c_a1.webp", 0.99, 0),
            (a2, pid, "c_a2.webp", 0.98, 0),
            (a3, pid, "c_a3.webp", 0.97, 0),
            (b1, pid, "c_b1.webp", 0.95, 0),
            (v1, pid, "c_v1a.webp", 0.92, 0),
            (v1, pid, "c_v1b.webp", 0.91, 0),
            (v2, pid, "c_v2.webp", 0.90, 0),
            (missing_p, pid, "c_miss.webp", 0.89, 0),
            (b1, pid, "c_nf.webp", 0.80, 1),
        ]
        for idx, (mid, p_id, crop, score, nf) in enumerate(face_rows):
            tx.execute(
                "INSERT INTO faces(media_id, person_id, det_score, bbox_json, crop_rel_path, embedding_idx, not_face) "
                "VALUES (?, ?, ?, '[0.1,0.1,0.3,0.3]', ?, ?, ?)",
                (mid, p_id, score, crop, idx, nf),
            )

    with TestClient(app) as client:
        persons = client.get("/api/persons").json()["persons"]
        assert len(persons) == 1
        pepa = persons[0]
        # 2 unikátní fotky (A, B) + 1 unikátní video (V) = 3 položky (ne 6 souborů!)
        assert pepa["photo_count"] == 2
        assert pepa["video_count"] == 1
        assert pepa["media_count"] == 3

        # Po rozkliknutí v Galerii sedí počet přesně s kartou osoby
        gal = client.get(f"/api/search?person_ids={pid}").json()
        assert gal["total"] == pepa["media_count"] == 3
        gal_photos = client.get(f"/api/search?person_ids={pid}&media_type=photo").json()
        assert gal_photos["total"] == pepa["photo_count"] == 2
        gal_videos = client.get(f"/api/search?person_ids={pid}&media_type=video").json()
        assert gal_videos["total"] == pepa["video_count"] == 1

        # Stejný počet i v postranním panelu (facets)
        facets_p = [x for x in client.get("/api/facets").json()["persons"] if x["id"] == pid][0]
        assert facets_p["media_count"] == 3

        # Náhled výřezů obličejů neopakuje duplicitní kopie stejné fotky dřív než jiné fotky
        faces_preview = client.get(f"/api/persons/{pid}/faces?limit=3").json()["faces"]
        assert len(faces_preview) == 3
        assert {f["media_id"] for f in faces_preview} == {a1, b1, v1}

