"""Chybějící originály: důvody, přepojení jinak zapsaných jmen a úklid záznamů smazaných souborů."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.server import create_app


def test_missing_report_fix_and_remove():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "a"
        (arch / "vylet").mkdir(parents=True)
        (arch / "smazana").mkdir()
        for p in ("ok.jpg", "vylet/Fotka.jpg", "vylet/zmizi.jpg", "smazana/x.jpg", "smazana/y.jpg"):
            Image.new("RGB", (64, 48), (len(p) * 9 % 255, 40, 90)).save(arch / p)
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "d"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        c = TestClient(app)
        c.post("/api/index/start", json={"with_post": False})
        t0 = time.time()
        while c.get("/api/index/status").json()["running"] and time.time() - t0 < 60:
            time.sleep(0.1)
        db = app.state.index_jobs.db if hasattr(app.state.index_jobs, "db") else app.state.ai_engine.db
        assert db._get_conn().execute("SELECT COUNT(*) FROM media_files").fetchone()[0] == 5

        # Jen jinak zapsané jméno, smazaný soubor, smazaná složka
        (arch / "vylet/Fotka.jpg").rename(arch / "vylet/fotka.JPG")
        (arch / "vylet/zmizi.jpg").unlink()
        for p in (arch / "smazana").iterdir():
            p.unlink()
        (arch / "smazana").rmdir()

        rep = c.get("/api/originals/missing").json()
        assert rep["counts"] == {"source_offline": 0, "folder_missing": 2, "file_missing": 1, "name_differs": 1}, rep
        assert rep["renamed"] == 1 and rep["removable"] == 3
        assert {f["folder"] for f in rep["folders"]} >= {"smazana", "vylet"}

        rep2 = c.get("/api/originals/missing").json()
        assert rep2["counts"]["name_differs"] == 0 and rep2["missing"] == 3

        res = c.post("/api/originals/missing/remove").json()
        assert res["removed"] == 3
        rep3 = c.get("/api/originals/missing").json()
        assert rep3["missing"] == 0 and rep3["total"] == 2
