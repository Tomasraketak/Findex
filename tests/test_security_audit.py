"""Opravy z auditu: ochrana proti CSRF / DNS rebindingu, bezpečné nahrávání zvuku, migrace GPS indexu."""

from __future__ import annotations

import sqlite3
import tempfile
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from findex import db as db_mod
from findex.config import FindexConfig
from findex.security import allowed_host_names, host_allowed, request_blocked
from findex.server import create_app


def _client(tmp: Path) -> TestClient:
    cfg = FindexConfig(data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False)
    cfg.save(tmp / "config.json")
    return TestClient(create_app(cfg, mock_ai=True))


def _wav(path: Path, sec: float = 0.5) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * int(8000 * sec))


def test_host_allowlist_blocks_dns_rebinding():
    names = allowed_host_names("127.0.0.1", extra=[])
    assert host_allowed("127.0.0.1:8765", names)
    assert host_allowed("localhost:8765", names)
    assert host_allowed("[::1]:8765", names)
    assert host_allowed("192.168.1.20:8765", names)  # IP adresa — rebinding přes IP nejde
    assert not host_allowed("evil.example:8765", names)
    assert not host_allowed("127.0.0.1.nip.io:8765", names)


def test_cross_site_requests_are_rejected():
    names = {"localhost"}
    base = {"host": "127.0.0.1:8765"}
    # Vlastní UI a klienti mimo prohlížeč (MCP, CLI) projdou
    assert request_blocked("POST", "/api/shutdown", {**base, "origin": "http://127.0.0.1:8765"}, names) is None
    assert request_blocked("POST", "/api/shutdown", dict(base), names) is None
    assert request_blocked("GET", "/api/search", {**base, "sec-fetch-site": "same-origin"}, names) is None
    # Cizí stránka
    assert request_blocked("POST", "/api/shutdown", {**base, "origin": "https://evil.example"}, names)
    assert request_blocked("POST", "/api/media/1/open", {**base, "origin": "null"}, names)
    assert request_blocked("GET", "/api/search", {**base, "sec-fetch-site": "cross-site"}, names)
    assert request_blocked("GET", "/thumbs/a.webp", {**base, "sec-fetch-site": "same-site"}, names)
    # Hlavní stránku smí otevřít i odkaz odjinud
    assert request_blocked("GET", "/", {**base, "sec-fetch-site": "cross-site"}, names) is None


def test_middleware_in_app_and_security_headers():
    with tempfile.TemporaryDirectory() as t:
        c = _client(Path(t))
        r = c.get("/")
        assert r.status_code == 200
        assert "script-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        # OpenStreetMap dlaždice vyžadují Referer (same-origin / no-referrer vyvolá HTTP 403)
        assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert c.get("/api/status").status_code == 200

        evil = c.post("/api/index/stop", headers={"Origin": "https://evil.example"})
        assert evil.status_code == 403
        rebinding = c.get("/api/status", headers={"Host": "evil.example:8765"})
        assert rebinding.status_code == 403
        assert c.post("/api/index/stop", headers={"Origin": "http://testserver"}).status_code == 200


def test_voiceover_and_music_upload():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        c = _client(tmp)
        pid = c.post("/api/projects", json={"name": "Test"}).json()["project"]["id"]
        wav = tmp / "hlas.wav"
        _wav(wav)
        # Dřív HTTP 500: v serveru chyběl ``import time``
        with wav.open("rb") as fh:
            r = c.post(f"/api/projects/{pid}/voiceovers/upload", params={"transcribe": False},
                       files={"file": ("hlas.wav", fh, "audio/wav")})
        assert r.status_code == 200, r.text
        vo = r.json()["voiceover"]
        f = c.get(f"/api/projects/{pid}/voiceovers/{vo['id']}/file")
        assert f.status_code == 200 and f.headers["content-type"].startswith("audio/")

        # Nahrání jiného souboru než zvuku (např. .html) se odmítne
        r = c.post(f"/api/projects/{pid}/voiceovers/upload", files={"file": ("x.html", b"<script>1</script>", "text/html")})
        assert r.status_code == 400
        r = c.post(f"/api/projects/{pid}/music/upload", files={"file": ("x.svg", b"<svg/>", "image/svg+xml")})
        assert r.status_code == 400


def test_old_gps_index_is_migrated_to_partial_map_index():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "old.db"
        old_schema = db_mod.SCHEMA_SQL.replace(
            "CREATE INDEX IF NOT EXISTS idx_media_gps ON media_files(status, taken_at DESC) "
            "WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL;",
            "CREATE INDEX IF NOT EXISTS idx_media_gps ON media_files(gps_lat, gps_lon);",
        )
        conn = sqlite3.connect(p)
        conn.executescript(old_schema)
        conn.close()
        d = db_mod.FindexDB(p)
        sql = d._get_conn().execute("SELECT sql FROM sqlite_master WHERE name = 'idx_media_gps'").fetchone()[0]
        assert "WHERE" in sql.upper() and "taken_at" in sql
        assert d._get_conn().execute("SELECT 1 FROM sqlite_master WHERE name = 'idx_media_latlon'").fetchone()
        d.close()


def test_search_pages_reuse_ranking_instead_of_recomputing():
    from findex.db import FindexDB, utc_now_iso
    from findex.search import SearchEngine, SearchQuery
    from findex.vectors import VectorStore

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False)
        cfg.ensure_ssd_dirs()
        d = FindexDB(cfg.db_path)
        with d.transaction() as conn:
            for i in range(25):
                d.upsert_media({
                    "rel_path": f"raketa/start_{i:02d}.jpg", "folder": "raketa", "filename": f"start_{i:02d}.jpg",
                    "media_type": "photo", "file_size": 1000 + i, "mtime": 1.0 + i,
                    "taken_at": f"2024-06-{i % 28 + 1:02d} 10:00:00", "ocr_text": "raketa", "status": "ok",
                    "indexed_at": utc_now_iso(),
                }, conn=conn)
        d.sync_fts_for_media_ids([r[0] for r in d._get_conn().execute("SELECT id FROM media_files")])
        eng = SearchEngine(cfg, d, VectorStore(cfg.visual_vectors_path), mock_ai=True)
        calls = []
        orig = eng._filter_candidate_media_ids
        eng._filter_candidate_media_ids = lambda sq, **kw: calls.append(1) or orig(sq, **kw)

        seen = []
        for off in (0, 10, 20):
            res = eng.search(SearchQuery(q="raketa", limit=10, offset=off))
            assert res["total"] == 25
            seen += [it["id"] for it in res["items"]]
        assert len(seen) == 25 and len(set(seen)) == 25  # stránky na sebe navazují bez duplicit
        assert len(calls) == 1  # další stránky použily už seřazené výsledky
        eng.search(SearchQuery(q="raketa", limit=10, offset=0))
        assert len(calls) == 2  # první stránka se vždy počítá znovu (aktuální data)
        d.close()
