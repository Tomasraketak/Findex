"""Alba: hromadné přidání/odebrání a skutečná složka z alba (odkazy / kopie) pro DaVinci Resolve."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.db import utc_now_iso
from findex.file_export import MANIFEST_NAME, SUMMARY_NAME, safe_folder_name
from findex.server import create_app


def _wait(c: TestClient) -> dict:
    for _ in range(400):
        st = c.get("/api/export/files/status").json()
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("export alba nedoběhl")


def _setup(tmp: Path):
    arch = tmp / "archiv"
    (arch / "2024" / "a").mkdir(parents=True)
    (arch / "2024" / "b").mkdir(parents=True)
    Image.new("RGB", (64, 48), (200, 10, 10)).save(arch / "2024" / "a" / "IMG_1.jpg")
    Image.new("RGB", (64, 48), (10, 200, 10)).save(arch / "2024" / "b" / "IMG_1.jpg")  # stejné jméno
    Image.new("RGB", (64, 48), (10, 10, 200)).save(arch / "2024" / "b" / "IMG_2.jpg")
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False)
    app = create_app(cfg, mock_ai=True)
    c = TestClient(app)
    c.post("/api/index/start", json={"with_post": False})
    t0 = time.time()
    while c.get("/api/index/status").json()["running"] and time.time() - t0 < 60:
        time.sleep(0.1)
    # Video jen jako záznam v indexu (obsah souboru pro export nehraje roli)
    (arch / "2024" / "a" / "klip.mp4").write_bytes(b"\x00" * 4096)
    db = app.state.ai_engine.db
    with db.transaction() as conn:
        vid = db.upsert_media({
            "rel_path": "2024/a/klip.mp4", "folder": "2024/a", "filename": "klip.mp4", "media_type": "video",
            "file_size": 4096, "mtime": 1.0, "status": "ok", "indexed_at": utc_now_iso(), "duration_sec": 30.0,
        }, conn=conn)
    ids = c.get("/api/search/export", params={"fmt": "ids"}).json()["ids"]
    assert len(ids) == 4
    return arch, c, ids, vid


def test_album_bulk_add_remove_and_media_ids():
    with tempfile.TemporaryDirectory() as t:
        _arch, c, ids, vid = _setup(Path(t))
        col = c.post("/api/collections", json={"name": "Video rakety"}).json()["collection"]
        items = [{"media_id": i} for i in ids if i != vid] + [{"media_id": vid, "in_sec": 3.0, "out_sec": 8.5}]
        r = c.post(f"/api/collections/{col['id']}/items", json={"items": items}).json()
        assert len(r["collection"]["items"]) == 4
        # Opakované přidání nic nezdvojí
        c.post(f"/api/collections/{col['id']}/items", json={"items": items})
        assert sorted(c.get(f"/api/collections/{col['id']}/media-ids").json()["media_ids"]) == sorted(ids)
        r = c.post(f"/api/collections/{col['id']}/remove-media", json={"media_ids": [ids[0], vid]}).json()
        assert r["removed"] == 2
        assert sorted(c.get(f"/api/collections/{col['id']}/media-ids").json()["media_ids"]) == sorted(
            i for i in ids if i not in (ids[0], vid))


def test_album_folder_links_sync_and_prune():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch, c, ids, vid = _setup(tmp)
        before = {p: p.stat().st_mtime_ns for p in arch.rglob("*") if p.is_file()}
        col = c.post("/api/collections", json={"name": "Video: rakety?"}).json()["collection"]
        c.post(f"/api/collections/{col['id']}/items", json={"items": [{"media_id": i} for i in ids if i != vid] + [
            {"media_id": vid, "in_sec": 3.0, "out_sec": 8.5, "note": "start"}]})
        out_root = tmp / "davinci"
        r = c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(out_root), "mode": "link"})
        assert r.status_code == 200, r.text
        st = _wait(c)
        assert st["stage"] == "done", st
        dest = out_root / safe_folder_name("Video: rakety?")
        assert dest.name == "Video_ rakety_"
        photos = sorted(p.name for p in (dest / "Fotky").iterdir())
        assert photos == ["IMG_1 (2).jpg", "IMG_1.jpg", "IMG_2.jpg"]
        assert [p.name for p in (dest / "Videa").iterdir()] == ["klip.mp4"]
        assert st["linked"] + st["hardlinked"] + st["copied"] == 4
        if st["symlink_ok"]:
            assert os.path.islink(dest / "Videa" / "klip.mp4")
            assert os.path.realpath(dest / "Videa" / "klip.mp4") == os.path.realpath(arch / "2024" / "a" / "klip.mp4")
        manifest = json.loads((dest / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert len(manifest["files"]) == 4
        summary = (dest / SUMMARY_NAME).read_text(encoding="utf-8")
        assert "00:03–00:08,5" in summary and "start" in summary

        # Cizí soubor ve složce (třeba projekt DaVinci) se nikdy nesmaže
        (dest / "moje_poznamky.txt").write_text("x")
        # Odebrání z alba + aktualizace složky: nic se nezdvojí, odebrané zmizí
        c.post(f"/api/collections/{col['id']}/remove-media", json={"media_ids": [vid]})
        c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(out_root), "mode": "link"})
        st = _wait(c)
        assert st["stage"] == "done" and st["kept"] == 3 and st["removed"] == 1, st
        assert not (dest / "Videa").exists()
        assert sorted(p.name for p in (dest / "Fotky").iterdir()) == photos
        assert (dest / "moje_poznamky.txt").exists()

        # Archiv zůstal nedotčený
        after = {p: p.stat().st_mtime_ns for p in arch.rglob("*") if p.is_file()}
        assert after == before


def test_album_folder_copies_and_guards():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch, c, ids, vid = _setup(tmp)
        col = c.post("/api/collections", json={"name": "Kopie"}).json()["collection"]
        assert c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(tmp / "x")}).status_code == 409  # prázdné
        c.post(f"/api/collections/{col['id']}/items", json={"items": [{"media_id": i} for i in ids]})
        # Do archivu se nezapisuje
        bad = c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(arch / "alba")})
        assert bad.status_code == 409 and not (arch / "alba").exists()
        assert c.post(f"/api/collections/{col['id']}/folder", json={"mode": "zip"}).status_code == 400

        out_root = tmp / "ssd"
        c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(out_root), "mode": "folder", "layout": "flat"})
        st = _wait(c)
        assert st["stage"] == "done" and st["copied"] == 4, st
        dest = out_root / "Kopie"
        files = sorted(p.name for p in dest.iterdir() if not p.name.startswith((".", "_")))
        assert files == ["IMG_1 (2).jpg", "IMG_1.jpg", "IMG_2.jpg", "klip.mp4"]
        assert not any(os.path.islink(dest / f) for f in files)
        # Druhé spuštění nic nekopíruje znovu
        c.post(f"/api/collections/{col['id']}/folder", json={"dest_root": str(out_root), "mode": "folder", "layout": "flat"})
        st = _wait(c)
        assert st["copied"] == 0 and st["kept"] == 4, st
        # Výchozí cíl = data Findexu / alba / název
        c.post(f"/api/collections/{col['id']}/folder", json={"mode": "link"})
        st = _wait(c)
        assert st["stage"] == "done" and Path(st["out_path"]) == tmp / "data" / "alba" / "Kopie"
