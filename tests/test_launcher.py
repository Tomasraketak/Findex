"""Po aktualizaci se musí načíst nová verze: žádná stará verze z mezipaměti ani z běžícího serveru."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from findex import cli
from findex.config import FindexConfig
from findex.server import build_id, create_app


def _client(tmp: Path) -> TestClient:
    cfg = FindexConfig(data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False)
    cfg.save(tmp / "config.json")
    return TestClient(create_app(cfg, mock_ai=True))


def test_index_busts_cache_and_reports_build():
    with tempfile.TemporaryDirectory() as t:
        client = _client(Path(t))
        ver = build_id()
        r = client.get("/")
        assert r.status_code == 200
        assert "no-store" in r.headers["cache-control"]
        assert f"/static/app.js?v={ver}" in r.text and f"/static/styles.css?v={ver}" in r.text
        js = client.get(f"/static/app.js?v={ver}")
        assert js.status_code == 200 and js.headers["cache-control"] == "no-cache"
        assert client.get("/api/status").json()["build"] == ver


def test_same_running_version_is_reused(monkeypatch):
    monkeypatch.setattr(cli, "_port_busy", lambda host, port: True)
    monkeypatch.setattr(cli, "_http_json", lambda url, method="GET", timeout=3.0: {"stats": {}, "build": build_id()})
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "same"


def test_foreign_program_on_port_is_left_alone(monkeypatch):
    monkeypatch.setattr(cli, "_port_busy", lambda host, port: True)
    monkeypatch.setattr(cli, "_http_json", lambda url, method="GET", timeout=3.0: None)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "foreign"
