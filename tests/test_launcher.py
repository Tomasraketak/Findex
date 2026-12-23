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
        assert f"/static/favicon.svg?v={ver}" in r.text and f"/favicon.ico?v={ver}" in r.text
        svg = client.get(f"/static/favicon.svg?v={ver}")
        assert svg.status_code == 200 and "svg" in svg.headers["content-type"] and "<svg" in svg.text
        ico = client.get(f"/favicon.ico?v={ver}")
        assert ico.status_code == 200 and ico.content[:4] == b"\x00\x00\x01\x00"
        js = client.get(f"/static/app.js?v={ver}")
        assert js.status_code == 200 and js.headers["cache-control"] == "no-cache"
        assert client.get("/api/status").json()["build"] == ver


def test_same_running_version_is_reused(monkeypatch):
    monkeypatch.setattr(cli, "_port_busy", lambda host, port: True)
    monkeypatch.setattr(
        cli,
        "_http_json",
        lambda url, method="GET", timeout=3.0: {"stats": {}, "build": build_id(), "build_frozen": True},
    )
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "same"


def test_legacy_unfrozen_server_and_force_restart_are_replaced(monkeypatch):
    busy = [True]
    shutdowns = []

    def fake_http(url, method="GET", timeout=3.0):
        if method == "POST" and url.endswith("/api/shutdown"):
            shutdowns.append(url)
            busy[0] = False
            return {"ok": True}
        return {"stats": {}, "build": build_id()}  # starší server bez build_frozen

    monkeypatch.setattr(cli, "_port_busy", lambda host, port: busy[0])
    monkeypatch.setattr(cli, "_http_json", fake_http)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "free"
    assert len(shutdowns) == 1

    # force_restart=True musí ukončit i server s build_frozen=True
    busy[0] = True

    def fake_http_frozen(url, method="GET", timeout=3.0):
        if method == "POST" and url.endswith("/api/shutdown"):
            shutdowns.append(url)
            busy[0] = False
            return {"ok": True}
        return {"stats": {}, "build": build_id(), "build_frozen": True}

    monkeypatch.setattr(cli, "_http_json", fake_http_frozen)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765", force_restart=True) == "free"
    assert len(shutdowns) == 2


def test_server_freezes_build_id_at_boot(monkeypatch):
    from findex import server as srv

    cur = ["aaaa111"]
    monkeypatch.setattr(srv, "build_id", lambda: cur[0])
    with tempfile.TemporaryDirectory() as t:
        client = _client(Path(t))
        assert client.get("/api/status").json()["build"] == "aaaa111"
        assert client.get("/api/status").json()["build_frozen"] is True
        # Po git pull se změní HEAD na disku, ale běžící server musí dál hlásit původní build
        cur[0] = "bbbb222"
        assert client.get("/api/status").json()["build"] == "aaaa111"


def test_foreign_program_on_port_is_left_alone(monkeypatch):
    monkeypatch.setattr(cli, "_port_busy", lambda host, port: True)
    monkeypatch.setattr(cli, "_http_json", lambda url, method="GET", timeout=3.0: None)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "foreign"


def test_ping_endpoint_is_fast_and_used_by_launcher(monkeypatch):
    with tempfile.TemporaryDirectory() as t:
        client = _client(Path(t))
        r = client.get("/api/ping")
        assert r.status_code == 200
        data = r.json()
        assert data["app"] == "findex"
        assert data["build"] == build_id()
        assert data["build_frozen"] is True
        assert isinstance(data["pid"], int) and data["pid"] > 0

    called = []

    def fake_http(url, method="GET", timeout=3.0):
        called.append(url)
        if url.endswith("/api/ping"):
            return {"app": "findex", "build": build_id(), "build_frozen": True, "pid": 4242}
        raise AssertionError("Neměl se volat pomalý /api/status, když odpověděl /api/ping")

    monkeypatch.setattr(cli, "_port_busy", lambda host, port: True)
    monkeypatch.setattr(cli, "_http_json", fake_http)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "same"
    assert called == ["http://127.0.0.1:8765/api/ping"]


def test_parse_netstat_listening_pids_handles_czech_and_ipv6():
    sample = """
Aktivní připojení

  Proto  Místní adresa          Cizí adresa            Stav           PID
  TCP    127.0.0.1:8765         0.0.0.0:0              NASLOUCHÁNÍ     1234
  TCP    127.0.0.1:8765         127.0.0.1:54321        NAVÁZÁNO        9999
  TCP    [::1]:8765             [::]:0                 LISTENING       2345
  TCP    0.0.0.0:18765          0.0.0.0:0              LISTENING       5555
  TCP    127.0.0.1:8765         0.0.0.0:0              NASLOUCH?N?     3456
  TCP    127.0.0.1:8765         0.0.0.0:0              LISTENING       7777
"""
    assert cli._parse_netstat_listening_pids(sample, 8765, self_pid=7777) == [1234, 2345, 3456]


def test_is_findex_process_info_distinguishes_findex_from_foreign():
    assert cli._is_findex_process_info("python.exe", r'C:\Findex\.venv\Scripts\python.exe C:\Findex\app.py')
    assert cli._is_findex_process_info("pythonw.exe", "pythonw -m findex.cli serve")
    assert not cli._is_findex_process_info("node.exe", "node C:\\Findex\\server.js")
    assert not cli._is_findex_process_info("python.exe", r"C:\OtherApp\venv\python.exe C:\OtherApp\app.py")


def test_unresponsive_findex_pid_is_replaced_but_foreign_is_kept(monkeypatch):
    busy = [True]
    killed = []

    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "_port_busy", lambda host, port: busy[0])
    monkeypatch.setattr(cli, "_http_json", lambda url, method="GET", timeout=3.0: None)
    monkeypatch.setattr(cli, "_windows_pids_on_port", lambda port: [4321])
    monkeypatch.setattr(cli, "_windows_is_findex_pid", lambda pid: pid == 4321)

    def fake_kill(pids, host, port):
        killed.extend(pids)
        busy[0] = False
        return True

    monkeypatch.setattr(cli, "_kill_windows_pids", fake_kill)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "free"
    assert killed == [4321]

    # Cizí proces na portu 8765 se zabít nesmí
    busy[0] = True
    killed.clear()
    monkeypatch.setattr(cli, "_windows_is_findex_pid", lambda pid: False)
    assert cli._replace_running_instance("127.0.0.1", 8765, "http://127.0.0.1:8765") == "foreign"
    assert killed == []

