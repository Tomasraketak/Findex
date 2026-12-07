"""Indexace spouštěná z webového UI: start, průběh, výsledek, zastavení a ochrana proti souběhu."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.server import create_app
from tests.smoke_test import _build_synthetic_archive


def _wait_idle(client: TestClient, timeout: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/index/status").json()
        if not st["running"]:
            return st
        time.sleep(0.2)
    raise AssertionError("Indexace nedoběhla včas")


def test_index_from_web_ui_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        _build_synthetic_archive(archive)
        cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp / "data"), cpu_workers=2, commit_batch_size=2)
        cfg.save(tmp / "config.json")
        client = TestClient(create_app(cfg, mock_ai=True))

        assert client.get("/api/index/status").json()["stage"] == "idle"
        assert client.get("/api/status").json()["stats"]["total_files"] == 0

        st = client.post("/api/index/start", json={"with_post": True}).json()
        assert st["running"] is True
        # Během indexace nejde spustit druhou ani shlukování
        busy = client.post("/api/index/start", json={})
        assert busy.status_code in (200, 409)  # mohla už doběhnout

        st = _wait_idle(client)
        assert st["stage"] == "done", st
        r = st["result"]
        assert r["photos_indexed"] == 5 and r["videos_indexed"] == 1
        assert r["photos_errors"] == 1
        assert r["total_persons"] >= 1 and r["duplicate_groups"] >= 1
        assert st["photos_total"] == 6 and st["photos_done"] == 6
        assert st["videos_total"] == 1 and st["videos_done"] == 1

        # Výsledky jsou hned vidět ve vyhledávání
        assert client.get("/api/search").json()["total"] == 6

        # Druhý běh: vše beze změny přeskočeno
        client.post("/api/index/start", json={"with_post": False})
        st2 = _wait_idle(client)
        assert st2["stage"] == "done"
        assert st2["result"]["photos_indexed"] == 0 and st2["result"]["skipped_unchanged"] >= 6


def test_index_start_requires_connected_archive_and_stop_is_safe():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp / "neexistuje"), data_dir=str(tmp / "data"))
        cfg.save(tmp / "config.json")
        client = TestClient(create_app(cfg, mock_ai=True))
        res = client.post("/api/index/start", json={})
        assert res.status_code == 409 and "Archiv není dostupný" in res.json()["detail"]
        # Zastavení bez běžící úlohy nic nerozbije
        assert client.post("/api/index/stop").json()["running"] is False


def test_stop_running_index():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        _build_synthetic_archive(archive)
        cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp / "data"), cpu_workers=1, commit_batch_size=1)
        cfg.save(tmp / "config.json")
        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)
        client.post("/api/index/start", json={})
        stopped = client.post("/api/index/stop").json()
        assert stopped["stage"] in ("stopping", "done", "stopped")
        st = _wait_idle(client)
        assert st["stage"] in ("stopped", "done")
        # Cluster endpoint po doběhnutí opět funguje
        assert client.post("/api/persons/cluster", json={}).status_code == 200
