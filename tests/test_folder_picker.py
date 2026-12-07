"""Testy výběru složky archivu přes nativní dialog (dialog samotný je v testech nahrazen)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import findex.server as server_mod
from findex.config import FindexConfig
from findex.folder_picker import FolderPickerError, describe_picked_folder


def _app(tmp: Path):
    cfg = FindexConfig(data_dir=str(tmp / "data"))
    cfg.save(tmp / "config.json")
    return server_mod.create_app(cfg, mock_ai=True), cfg


def test_pick_folder_returns_selection(monkeypatch):
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "Fotky"
        archive.mkdir()
        monkeypatch.setattr(server_mod, "pick_folder", lambda initial="": str(archive))
        app, _ = _app(tmp)
        client = TestClient(app)
        res = client.post("/api/config/pick-folder", json={}).json()
        assert res["selected"] is True
        assert res["path"] == str(archive)
        # Uložení vybrané cesty -> archiv je připojen
        saved = client.post("/api/config/archive", json={"archive_root": res["path"]}).json()
        assert saved["archive"]["connected"] is True


def test_pick_folder_cancel_and_error(monkeypatch):
    with tempfile.TemporaryDirectory() as t:
        app, _ = _app(Path(t))
        client = TestClient(app)
        monkeypatch.setattr(server_mod, "pick_folder", lambda initial="": None)
        assert client.post("/api/config/pick-folder", json={}).json() == {"selected": False}

        def boom(initial=""):
            raise FolderPickerError("tkinter není k dispozici")

        monkeypatch.setattr(server_mod, "pick_folder", boom)
        r = client.post("/api/config/pick-folder", json={})
        assert r.status_code == 500 and "tkinter" in r.json()["detail"]


def test_describe_picked_folder_posix():
    d = describe_picked_folder("/mnt/archiv/Fotky")
    assert d["path"] == str(Path("/mnt/archiv/Fotky"))
    assert d["volume_label"] == "" and d["subpath"] == ""
