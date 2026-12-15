"""Rychlé klikání (desítky odpovědí naráz), rozpuštění osob a export diagnostiky."""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from findex import face_quality
from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.server import create_app
from findex.vectors import VectorStore, l2_normalize


def _seed_people(tmp: Path, n_faces: int = 30):
    cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name="test-face")
    rng = np.random.default_rng(1)
    vecs = l2_normalize(rng.normal(size=(n_faces, 512)).astype(np.float32))
    idx = face_store.append(vecs, model_name="test-face")
    now = utc_now_iso()
    persons = []
    with db.transaction() as conn:
        # Tři různé „Jindry“ (jména se liší jen velikostí písmen / diakritikou / mezerami), Tomáš a 10 nepojmenovaných
        names = ["Jindra Michalová", "jindra michalova", "Jindra  Michalová ", "Tomáš"] + [f"Osoba #{i}" for i in range(1, 11)]
        for k, nm in enumerate(names):
            pid = int(conn.execute(
                "INSERT INTO persons (name, is_named, is_hidden, created_at, updated_at) VALUES (?, ?, 0, ?, ?)",
                (nm, 0 if nm.startswith("Osoba") else 1, now, now),
            ).lastrowid)
            persons.append(pid)
        for i in range(n_faces):
            mid = db.upsert_media({"rel_path": f"f{i}.jpg", "folder": "", "filename": f"f{i}.jpg",
                                   "media_type": "photo", "status": "ok"}, conn=conn)
            conn.execute(
                "INSERT INTO faces (media_id, person_id, det_score, bbox_json, crop_rel_path, embedding_idx) "
                "VALUES (?, ?, 0.9, '[]', ?, ?)",
                (mid, persons[i % len(persons)], f"c{i}.webp", int(idx[i])),
            )
    db.close()
    return cfg, persons


def test_dissolve_all_persons_with_same_name():
    with tempfile.TemporaryDirectory() as t:
        cfg, persons = _seed_people(Path(t))
        c = TestClient(create_app(cfg, mock_ai=True))
        res = c.post("/api/persons/dissolve", json={"name": "JINDRA MICHALOVA"}).json()
        assert res["ok"] and res["dissolved"] == 3
        assert res["faces_released"] > 0
        names = [p["name"] for p in c.get("/api/persons", params={"include_hidden": True}).json()["persons"]]
        assert not any("indra" in n for n in names)
        assert "Tomáš" in names
        # Obličeje zůstaly, jen bez osoby
        db = FindexDB(cfg.db_path)
        assert db._get_conn().execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 30
        # Jednotlivě podle ID
        tomas = persons[3]
        assert c.post("/api/persons/dissolve", json={"person_ids": [tomas]}).json()["dissolved"] == 1
        assert c.post("/api/persons/dissolve", json={"name": "Nikdo takový"}).status_code == 404


def test_burst_of_not_face_and_merges_is_handled():
    with tempfile.TemporaryDirectory() as t:
        cfg, persons = _seed_people(Path(t), n_faces=40)
        app = create_app(cfg, mock_ai=True)
        c = TestClient(app)
        db = FindexDB(cfg.db_path)
        face_ids = [int(r[0]) for r in db._get_conn().execute("SELECT id FROM faces ORDER BY id").fetchall()]
        runs_before = face_quality.retrain_status()["retrain_runs"]

        # 20 kliknutí „není obličej“ najednou + 10 sloučení najednou (část na už sloučené osoby)
        def not_face(fid):
            return c.post("/api/faces/not-face", json={"face_ids": [fid]}).status_code

        def merge(src):
            return c.post("/api/persons/merge", json={"target_id": persons[4], "source_ids": [src]}).status_code

        with ThreadPoolExecutor(max_workers=20) as pool:
            codes = list(pool.map(not_face, face_ids[:20]))
            mcodes = list(pool.map(merge, persons[5:] + persons[5:7]))
        assert codes == [200] * 20
        assert all(code in (200, 404) for code in mcodes) and mcodes.count(200) >= len(persons[5:])

        # Učení proběhne odložené a sloučené (ne 20× za sebou) a nic se neztratí
        t0 = time.time()
        while time.time() - t0 < 30:
            st = face_quality.retrain_status()
            if not st["retrain_running"] and not st["retrain_pending"] and st["retrain_runs"] > runs_before:
                break
            time.sleep(0.1)
        st = face_quality.retrain_status()
        assert st["retrain_runs"] - runs_before <= 3
        assert st["retrain_last_result"]["negatives"] == 20
        assert face_quality.stats(db)["user_not_face"] == 20


def test_diagnostics_export_and_readable_500():
    with tempfile.TemporaryDirectory() as t:
        cfg, _ = _seed_people(Path(t), n_faces=5)
        app = create_app(cfg, mock_ai=True)

        @app.get("/api/__boom")
        def boom():
            raise ValueError("operands could not be broadcast together with shapes (3,) (4,)")

        c = TestClient(app)
        r = c.get("/api/__boom")
        assert r.status_code == 500
        body = r.json()
        assert "ValueError" in body["detail"] and body["error_id"]

        rep = c.post("/api/diagnostics/export", json={"client": {"errors": [{"kind": "network", "message": "Failed to fetch"}]}})
        assert rep.status_code == 200
        assert "attachment" in rep.headers["content-disposition"]
        data = json.loads(rep.content)
        for key in ("findex", "system", "database", "jobs", "requests", "server_errors", "client", "custom_learning", "face_learning"):
            assert key in data, key
        assert data["database"]["persons"] == 14
        assert any(body["error_id"] in e["message"] and "traceback" in e for e in data["server_errors"])
        assert any(x["path"] == "/api/__boom" and x["status"] == 500 for x in data["requests"]["slow_or_failed"])
        assert data["client"]["errors"][0]["message"] == "Failed to fetch"
