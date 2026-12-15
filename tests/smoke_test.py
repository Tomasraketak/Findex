"""
Automatický end-to-end smoke-test pro Findex.

Vygeneruje dočasnou testovací složku (fotky s EXIF + GPS + OCR textem, 100% binární duplikát,
poškozený soubor, 6s testovací video) a ověří:
1. Diagnostiku prostředí (`check_environment`).
2. Plnou indexaci (EXIF, offline geocoding, skutečný RapidOCR, 1FPS zpracování videa + sdílení náhledů scény).
3. Inkrementální přeskočení nezměněných souborů při opakovaném spuštění.
4. Shlukování obličejů, přejmenování osoby a sloučení shluků.
5. Přísně read-only detekci duplicit (100% binární kopie + export CSV/TXT).
6. Hybridní, vizuální i OCR vyhledávání včetně kombinací (osoba + předmět) a seskupování 1FPS úseků videa.
7. Offline fungování při odpojeném externím disku + FastAPI web server a všechny klíčové API endpointy.
8. 100% záruku READ-ONLY (ani jeden bajt v testovacím archivu nesmí být změněn ani přidán).
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Dict

import av
import pytest
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from findex.config import FindexConfig, resolve_archive_root
from findex.db import FindexDB
from findex.duplicates import find_duplicates
from findex.env_check import check_environment
from findex.faces import cluster_faces
from findex.indexer import ArchiveIndexer
from findex.search import SearchEngine, SearchQuery
from findex.server import create_app
from findex.vectors import VectorStore


def _build_exif_bytes(
    dt_original: str,
    make: str = "Sony",
    model: str = "ILCE-7M4",
    gps_lat: float | None = None,
    gps_lon: float | None = None,
) -> bytes:
    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    exif[306] = dt_original

    # Exif Sub-IFD (0x8769)
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[36867] = dt_original  # DateTimeOriginal
    exif_ifd[36868] = dt_original  # DateTimeDigitized
    exif_ifd[33437] = 2.8          # FNumber
    exif_ifd[34855] = 400          # ISO
    exif_ifd[37386] = 35.0         # FocalLength

    # GPS Sub-IFD (0x8825)
    if gps_lat is not None and gps_lon is not None:
        def _to_dms(val: float):
            aval = abs(val)
            d = int(aval)
            m_f = (aval - d) * 60.0
            m = int(m_f)
            s = round((m_f - m) * 60.0, 4)
            return (float(d), float(m), float(s))

        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1] = "N" if gps_lat >= 0 else "S"
        gps_ifd[2] = _to_dms(gps_lat)
        gps_ifd[3] = "E" if gps_lon >= 0 else "W"
        gps_ifd[4] = _to_dms(gps_lon)

    return exif.tobytes()


def _load_large_font(size: int = 56):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_synthetic_portrait(draw: ImageDraw.ImageDraw, cx: int, cy: int, skin_rgb: tuple[int, int, int]) -> None:
    """Nakreslí syntetický obličej v teplém pleťovém odstínu pro deterministické mock_ai shlukování."""
    draw.ellipse([(cx - 65, cy - 80), (cx + 65, cy + 80)], fill=skin_rgb)
    # Oči a úsměv
    draw.ellipse([(cx - 28, cy - 22), (cx - 14, cy - 8)], fill=(30, 30, 35))
    draw.ellipse([(cx + 14, cy - 22), (cx + 28, cy - 8)], fill=(30, 30, 35))
    draw.arc([(cx - 26, cy + 8), (cx + 26, cy + 38)], start=10, end=170, fill=(90, 40, 40), width=4)


def _create_test_video_mp4(path: Path) -> None:
    """
    Vygeneruje 6sekundové testovací MP4 video (H.264, 10 fps) se dvěma jasně odlišenými scénami:
    - 0.0–2.9 s: stabilní modrá scéna (moře) -> po sobě jdoucí 1FPS snímky sdílí WebP náhled!
    - 3.0–5.9 s: stabilní červená scéna (auto) + syntetický portrét osoby #1 -> detekce objektu i osoby v čase 00:03–00:05!
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 10
    width, height = 384, 256

    scene_a = Image.new("RGB", (width, height), (28, 76, 210))
    draw_a = ImageDraw.Draw(scene_a)
    draw_a.rectangle([(0, 170), (width, height)], fill=(15, 50, 165))

    scene_b = Image.new("RGB", (width, height), (205, 42, 38))
    draw_b = ImageDraw.Draw(scene_b)
    _draw_synthetic_portrait(draw_b, width // 2, height // 2, skin_rgb=(215, 162, 128))

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        for sec in range(6):
            base_img = scene_a if sec < 3 else scene_b
            arr = np.asarray(base_img)
            for _ in range(fps):
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _snapshot_tree_hashes(root: Path) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def _build_synthetic_archive(archive_dir: Path) -> None:
    (archive_dir / "2024" / "Praha").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "Kopie").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "Priroda").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "More").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "Mesto").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "Videa").mkdir(parents=True, exist_ok=True)
    (archive_dir / "2024" / "Rozbite").mkdir(parents=True, exist_ok=True)

    # 1. Fotka s EXIF (Praha GPS) + výrazným textem pro reálné RapidOCR
    ocr_img = Image.new("RGB", (900, 440), (248, 250, 252))
    draw = ImageDraw.Draw(ocr_img)
    font = _load_large_font(56)
    draw.text((70, 90), "PRAHA", fill=(15, 23, 42), font=font)
    draw.text((70, 230), "FAKTURA 2024", fill=(15, 23, 42), font=font)
    exif_prague = _build_exif_bytes(
        "2024:07:15 12:30:00",
        make="Sony",
        model="ILCE-7M4",
        gps_lat=50.0755,
        gps_lon=14.4378,
    )
    ocr_photo = archive_dir / "2024" / "Praha" / "IMG_20240715_ocr.jpg"
    ocr_img.save(ocr_photo, format="JPEG", quality=92, exif=exif_prague)

    # 2. Přesný 100% binární duplikát fotky #1 (stejná velikost, metadata i hash)
    dup_photo = archive_dir / "2024" / "Kopie" / "IMG_20240715_ocr_kopie.jpg"
    shutil.copy2(ocr_photo, dup_photo)

    # 3. Zelená přírodní fotka (detekce 'pes') + Osoba #1 (GPS Brno)
    forest = Image.new("RGB", (640, 480), (35, 165, 55))
    _draw_synthetic_portrait(ImageDraw.Draw(forest), 320, 240, skin_rgb=(215, 162, 128))
    exif_brno = _build_exif_bytes(
        "2024:08:02 09:15:00",
        make="Apple",
        model="iPhone 15 Pro",
        gps_lat=49.1951,
        gps_lon=16.6068,
    )
    forest.save(archive_dir / "2024" / "Priroda" / "les_pes.jpg", format="JPEG", quality=90, exif=exif_brno)

    # 4. Modrá mořská fotka (detekce 'loď') + stejná Osoba #1
    sea = Image.new("RGB", (640, 480), (25, 80, 215))
    _draw_synthetic_portrait(ImageDraw.Draw(sea), 320, 240, skin_rgb=(214, 161, 127))
    exif_sea = _build_exif_bytes("2024:08:20 18:45:00", make="Apple", model="iPhone 15 Pro")
    sea.save(archive_dir / "2024" / "More" / "dovolena_lod.jpg", format="JPEG", quality=90, exif=exif_sea)

    # 5. Červená fotka (detekce 'auto') + jiná Osoba #2 (jiný odstín)
    city = Image.new("RGB", (640, 480), (210, 40, 35))
    _draw_synthetic_portrait(ImageDraw.Draw(city), 320, 240, skin_rgb=(176, 125, 92))
    exif_city = _build_exif_bytes("2024:09:10 15:20:00", make="Canon", model="EOS R6")
    city.save(archive_dir / "2024" / "Mesto" / "cervene_auto.jpg", format="JPEG", quality=90, exif=exif_city)

    # 6. Poškozený soubor pro test odolnosti indexeru
    (archive_dir / "2024" / "Rozbite" / "poskozena_fotka.jpg").write_bytes(b"NOT_A_VALID_JPEG_DATA_12345")

    # 7. Testovací 6s MP4 video pro 1FPS indexaci, sdílení náhledů a seskupování úseků
    _create_test_video_mp4(archive_dir / "2024" / "Videa" / "vylet_1fps.mp4")


def test_findex_end_to_end_smoke():
    """Kompletní průchod: prostředí -> indexace -> 1FPS video -> osoby -> duplicity -> hledání -> FastAPI -> offline režim."""
    # Průchod ověřuje i skutečné OCR — RapidOCR zatím nemá balíček pro Python 3.13+ (OCR se tam vypne)
    pytest.importorskip("rapidocr_onnxruntime", reason="RapidOCR není nainstalované (Python 3.13+)")
    env = check_environment()
    assert env["sqlite_fts5"] is True, "SQLite FTS5 musí být dostupné"
    assert env["ffmpeg_exe"] or env["pyav_ok"], "Musí být dostupný ffmpeg nebo PyAV"

    with tempfile.TemporaryDirectory(prefix="findex_smoke_") as tmp:
        root = Path(tmp)
        archive_dir = root / "external_hdd_archive"
        ssd_data_dir = root / "internal_ssd_data"
        cfg_path = root / "config.json"

        _build_synthetic_archive(archive_dir)
        archive_before = _snapshot_tree_hashes(archive_dir)

        cfg = FindexConfig(
            archive_root=str(archive_dir),
            data_dir=str(ssd_data_dir),
            models_cache_dir=str(ssd_data_dir / "models_cache"),
            commit_batch_size=3,
            cpu_workers=2,
            video_fps=1.0,
            video_scene_sim_threshold=0.96,
            enable_ocr=True,
            enable_objects=True,
            enable_faces=True,
            enable_siglip=True,
        )
        cfg.save(cfg_path)

        # --- 1. Plná indexace (s reálným RapidOCR, EXIF, reverse_geocoder, 1FPS videem) ---
        indexer = ArchiveIndexer(cfg, mock_ai=True)
        res1 = indexer.run(show_progress=False, install_signal_handlers=False)
        assert res1["photos_indexed"] == 5, f"Očekáváno 5 fotek, získáno {res1}"
        assert res1["photos_errors"] == 1, f"Očekávána 1 poškozená fotka, získáno {res1}"
        assert res1["videos_indexed"] == 1, f"Očekáváno 1 video, získáno {res1}"
        assert res1["video_frames_indexed"] >= 5, f"Očekáváno >=5 1FPS snímků videa, získáno {res1}"

        # --- 2. Ověřit chytré sdílení WebP náhledů u 1FPS videa ---
        db = FindexDB(cfg.db_path)
        vf_rows = db._get_conn().execute(
            "SELECT timestamp_sec, thumb_rel_path, scene_rep_frame_id FROM video_frames ORDER BY timestamp_sec"
        ).fetchall()
        unique_video_thumbs = {r["thumb_rel_path"] for r in vf_rows}
        assert len(vf_rows) >= 5
        assert len(unique_video_thumbs) < len(vf_rows), (
            f"Očekávána úspora WebP náhledů přes sdílení scény (snímků={len(vf_rows)}, unikátních náhledů={len(unique_video_thumbs)})"
        )

        # Ověřit reálné EXIF + offline geocoding + reálné RapidOCR
        ocr_row = db._get_conn().execute(
            "SELECT * FROM media_files WHERE rel_path = '2024/Praha/IMG_20240715_ocr.jpg'"
        ).fetchone()
        assert ocr_row is not None
        assert ocr_row["taken_at"] == "2024-07-15 12:30:00"
        assert ocr_row["taken_at_source"] == "exif"
        assert ocr_row["country"] == "Česko", f"Očekáváno Česko z offline geocoderu, bylo: {ocr_row['country']}"
        assert ocr_row["city"], "Očekáváno město z offline reverse_geocoder"
        assert "PRAHA" in (ocr_row["ocr_text"] or "").upper() or "FINDEX" in (ocr_row["ocr_text"] or "").upper(), (
            f"RapidOCR měl přečíst text z fotky, ale vrátil: {ocr_row['ocr_text']!r}"
        )

        # --- 3. Inkrementální běh (přeskočení všech nezměněných souborů) ---
        res2 = indexer.run(show_progress=False, install_signal_handlers=False)
        assert res2["photos_indexed"] == 0
        assert res2["videos_indexed"] == 0
        assert res2["skipped_unchanged"] >= 6

        # --- 4. Shlukování obličejů + přejmenování + FTS5 ---
        face_store = VectorStore(cfg.face_vectors_path, expected_dim=512)
        cls_res = cluster_faces(db, face_store, cfg, eps=0.35, min_samples=2)
        assert cls_res["new_persons"] >= 1, f"Očekávána alespoň 1 shluknutá osoba: {cls_res}"
        persons = db.list_persons()
        assert len(persons) >= 1
        main_person_id = persons[0]["id"]
        assert db.rename_person(main_person_id, "Tomáš") is True
        renamed = [p for p in db.list_persons() if p["id"] == main_person_id][0]
        assert renamed["name"] == "Tomáš"
        assert renamed["photo_count"] >= 2 and renamed["video_count"] >= 1

        # --- 5. Detekce duplicit (přísně READ-ONLY) ---
        dup_res = find_duplicates(db, cfg, verify_hash=True)
        assert dup_res["group_count"] == 1, f"Očekávána 1 skupina duplicit, získáno {dup_res}"
        assert dup_res["exact_binary_groups"] == 1
        assert dup_res["total_duplicate_files"] == 2
        assert dup_res["wasted_bytes"] > 0

        # --- 6. Vyhledávání (OCR, předměty CZ, kombinace Osoba + předmět, časové seskupení videa) ---
        visual_store = VectorStore(cfg.visual_vectors_path)
        engine = SearchEngine(cfg, db, visual_store, mock_ai=True)

        # 6a. OCR režim
        r_ocr = engine.search(SearchQuery(q="FAKTURA", mode="ocr"))
        assert r_ocr["total"] == 2, f"OCR 'FAKTURA' mělo najít originál i duplikát, našlo: {r_ocr}"

        # 6b. Kombinace Osoba ("Tomáš") + český předmět ("pes")
        r_combo = engine.search(SearchQuery(person_ids=[main_person_id], objects=["pes"]))
        assert r_combo["total"] == 1
        assert r_combo["items"][0]["filename"] == "les_pes.jpg"

        # 6c. Časové seskupování 1FPS videa pro Osobu ("Tomáš") — musí vrátit 1 výsledek s úsekem 00:03 – 00:05
        r_vid = engine.search(SearchQuery(media_type="video", person_ids=[main_person_id]))
        assert r_vid["total"] == 1
        seg = r_vid["items"][0]["matched_segment"]
        assert seg is not None, "Video musí mít seskupený časový úsek matched_segment"
        assert seg["start_sec"] >= 2.0 and seg["end_sec"] >= seg["start_sec"] + 1.0, f"Nečekaný úsek: {seg}"
        assert "–" in seg["time_range"], f"Úsek by měl být sloučený rozsah (např. 00:03 – 00:05): {seg}"

        # 6d. Vizuální AI vyhledávání česky ("červené auto" / "modré moře")
        r_vis = engine.search(SearchQuery(q="modré moře", mode="visual"))
        assert r_vis["visual_active"] is True
        assert r_vis["total"] >= 1

        # 6e. Export textového rejstříku
        txt_out, exp_count = db.export_catalog(ssd_data_dir / "katalog.txt", fmt="txt")
        assert exp_count == 6 and txt_out.is_file()
        assert "2024/Praha/IMG_20240715_ocr.jpg" in txt_out.read_text(encoding="utf-8")

        # --- 7. FastAPI Server + Offline režim při odpojeném HDD ---
        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)

        # UI a statické soubory
        assert client.get("/").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # Stav při připojeném HDD
        st_on = client.get("/api/status").json()
        assert st_on["archive"]["connected"] is True
        assert st_on["stats"]["photos"] == 5
        assert st_on["stats"]["videos"] == 1

        # Fasety, hledání, detail, WebP náhled, originál
        facets = client.get("/api/facets").json()
        assert any(o["label_cs"] == "pes" for o in facets["objects"])
        assert any(p["name"] == "Tomáš" for p in facets["persons"])

        api_srch = client.get("/api/search", params={"q": "auto", "mode": "all"}).json()
        assert api_srch["total"] >= 1
        first_item = api_srch["items"][0]
        assert client.get(f"/thumbs/{first_item['thumb_rel_path']}").status_code == 200
        detail_on = client.get(f"/api/media/{first_item['id']}").json()
        assert detail_on["hdd_connected"] is True
        assert client.get(f"/api/media/{first_item['id']}/original").status_code == 200

        # Duplicity API + exporty (žádné mazání)
        dups_api = client.get("/api/duplicates").json()
        assert dups_api["summary"]["group_count"] == 1
        csv_resp = client.get("/api/duplicates/export?fmt=csv")
        assert csv_resp.status_code == 200 and "IMG_20240715_ocr_kopie.jpg" in csv_resp.text
        txt_resp = client.get("/api/duplicates/export?fmt=txt")
        assert txt_resp.status_code == 200 and "READ-ONLY" in txt_resp.text

        # Simulace ODPOJENÍ externího HDD -> plné offline vyhledávání, náhledy i duplicity fungují!
        cfg.archive_root = str(root / "neexistujici_odpojeny_disk")
        assert resolve_archive_root(cfg).connected is False
        st_off = client.get("/api/status").json()
        assert st_off["archive"]["connected"] is False
        assert client.get("/api/search", params={"q": "PRAHA", "mode": "ocr"}).json()["total"] == 2
        assert client.get(f"/thumbs/{first_item['thumb_rel_path']}").status_code == 200
        assert client.get(f"/api/media/{first_item['id']}/original").status_code == 503
        assert client.get("/api/duplicates").json()["summary"]["group_count"] == 1

        # --- 8. Ověření přísné READ-ONLY garance nad celým archivem ---
        archive_after = _snapshot_tree_hashes(archive_dir)
        assert archive_before == archive_after, "CHYBA: Externí archiv byl změněn — porušení READ-ONLY!"

        visual_store.close()
        face_store.close()
        db.close()


def test_person_merge_hide_and_duplicate_levels():
    """Ověří sloučení dvou shluků osob, skrytí šumu a oba režimy duplicit (exact_binary vs metadata_size)."""
    with tempfile.TemporaryDirectory(prefix="findex_merge_") as tmp:
        root = Path(tmp)
        archive_dir = root / "hdd"
        ssd_dir = root / "ssd"
        _build_synthetic_archive(archive_dir)

        # Přidat druhou fotku osoby #2, aby vznikl druhý shluk pro test sloučení
        city2 = Image.new("RGB", (640, 480), (195, 45, 40))
        _draw_synthetic_portrait(ImageDraw.Draw(city2), 320, 240, skin_rgb=(176, 125, 92))
        city2.save(
            archive_dir / "2024" / "Mesto" / "cervene_auto_2.jpg",
            format="JPEG",
            quality=90,
            exif=_build_exif_bytes("2024:09:11 10:00:00", make="Canon", model="EOS R6"),
        )

        cfg = FindexConfig(
            archive_root=str(archive_dir),
            data_dir=str(ssd_dir),
            models_cache_dir=str(ssd_dir / "models_cache"),
            enable_ocr=False,
        )
        cfg.save(root / "config.json")

        indexer = ArchiveIndexer(cfg, mock_ai=True)
        indexer.run(show_progress=False, install_signal_handlers=False)

        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)

        # Spustit shlukování přes API -> měly by vzniknout alespoň 2 osoby
        cls_resp = client.post("/api/persons/cluster", json={"eps": 0.35, "min_samples": 2})
        assert cls_resp.status_code == 200
        persons = client.get("/api/persons").json()["persons"]
        assert len(persons) >= 2, f"Očekávány >= 2 osoby pro test sloučení, nalezeno: {persons}"

        p1, p2 = persons[0], persons[1]
        # Přejmenovat první osobu a sloučit druhou do ní
        assert client.patch(f"/api/persons/{p1['id']}", json={"name": "Jan Novák"}).status_code == 200
        merge_resp = client.post(
            "/api/persons/merge",
            json={"target_id": p1["id"], "source_ids": [p2["id"]]},
        )
        assert merge_resp.status_code == 200
        assert merge_resp.json()["merged"] == 1

        after_persons = client.get("/api/persons").json()["persons"]
        assert len(after_persons) == len(persons) - 1
        assert after_persons[0]["name"] == "Jan Novák"
        assert after_persons[0]["face_count"] == p1["face_count"] + p2["face_count"]

        # Skrytí šumu a obnova
        assert client.patch(f"/api/persons/{p1['id']}", json={"is_hidden": True}).status_code == 200
        assert len(client.get("/api/persons").json()["persons"]) == 0
        assert len(client.get("/api/persons?include_hidden=true").json()["persons"]) == 1
        assert client.patch(f"/api/persons/{p1['id']}", json={"is_hidden": False}).status_code == 200

        # Duplicity bez ověření hashe -> metadata_size
        scan_meta = client.post("/api/duplicates/scan", json={"verify_hash": False}).json()
        assert scan_meta["summary"]["metadata_size_groups"] == 1
        assert scan_meta["summary"]["exact_binary_groups"] == 0

        # Duplicity s ověřením hashe -> exact_binary
        scan_exact = client.post("/api/duplicates/scan", json={"verify_hash": True}).json()
        assert scan_exact["summary"]["exact_binary_groups"] == 1


def test_cli_commands_and_live_server():
    """Ověří všechny hlavní CLI příkazy i skutečný start FastAPI/Uvicorn serveru."""
    import socket
    import threading
    import time
    import urllib.request
    import uvicorn
    from findex.cli import main as cli_main

    with tempfile.TemporaryDirectory(prefix="findex_cli_") as tmp:
        root = Path(tmp)
        archive_dir = root / "hdd"
        ssd_dir = root / "ssd"
        cfg_file = root / "config.json"
        _build_synthetic_archive(archive_dir)

        assert cli_main(["--config", str(cfg_file), "check-env"]) == 0
        assert cli_main([
            "--config", str(cfg_file),
            "--data-dir", str(ssd_dir),
            "index", "--archive", str(archive_dir), "--mock-ai", "--no-ocr", "--quiet",
        ]) == 0
        assert cli_main(["--config", str(cfg_file), "--data-dir", str(ssd_dir), "cluster-faces"]) == 0
        assert cli_main(["--config", str(cfg_file), "--data-dir", str(ssd_dir), "find-duplicates"]) == 0
        assert cli_main(["--config", str(cfg_file), "--data-dir", str(ssd_dir), "status"]) == 0

        txt_out = root / "export.txt"
        csv_out = root / "export.csv"
        assert cli_main([
            "--config", str(cfg_file), "--data-dir", str(ssd_dir),
            "export-txt", "--format", "txt", "--output", str(txt_out),
        ]) == 0
        assert cli_main([
            "--config", str(cfg_file), "--data-dir", str(ssd_dir),
            "export-txt", "--format", "csv", "--output", str(csv_out),
        ]) == 0
        assert txt_out.is_file() and csv_out.is_file()

        # Reálný start Uvicorn serveru na volném portu
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        cfg = FindexConfig.load(cfg_file)
        cfg.data_dir = str(ssd_dir)
        app = create_app(cfg, mock_ai=True)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(uv_cfg)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        try:
            ready = False
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)
            assert ready, "FastAPI/Uvicorn server se nepodařilo spustit."
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as resp:
                html = resp.read().decode("utf-8")
                assert "Findex" in html
        finally:
            server.should_exit = True
            t.join(timeout=5)


if __name__ == "__main__":
    test_findex_end_to_end_smoke()
    test_person_merge_hide_and_duplicate_levels()
    test_cli_commands_and_live_server()
    print("[OK] Všechny Findex smoke-testy úspěšně prošly!")
