"""Findex z archivu jen čte: po indexaci, AI popisech, analýze záběrů, poloze i úklidu indexu
musí být každý soubor v archivu bajt po bajtu stejný a nic nesmí přibýt ani zmizet."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.server import create_app
from tests.test_ai_text import FakeTranscriber, _create_test_video_mp4, _wait


def _snapshot(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        out[str(p.relative_to(root))] = (
            p.is_dir(), st.st_size, st.st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
        )
    return out


def test_whole_pipeline_never_modifies_archive():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archive"
        (arch / "vylet").mkdir(parents=True)
        Image.new("RGB", (320, 240), (200, 40, 40)).save(arch / "vylet" / "a.jpg")
        Image.new("RGB", (320, 240), (40, 40, 200)).save(arch / "b.jpg")
        _create_test_video_mp4(arch / "vylet" / "klip.mp4")
        (arch / "vylet" / "a.jpg.xmp").write_text("<x:xmpmeta/>", encoding="utf-8")
        os.utime(arch / "b.jpg", (1_600_000_000, 1_600_000_000))
        before = _snapshot(arch)

        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        app.state.ai_engine._transcriber = FakeTranscriber()
        c = TestClient(app)
        c.post("/api/index/start", json={"with_post": False})
        assert _wait(c, "/api/index/status")["stage"] == "done"
        c.post("/api/ai-text/start")
        _wait(c, "/api/ai-text/status")
        c.post("/api/analysis/start")
        _wait(c, "/api/analysis/status")
        c.post("/api/geo/run")
        _wait(c, "/api/geo/status")
        c.get("/api/originals/missing")
        c.post("/api/originals/missing/remove")
        mid = c.get("/api/search").json()["items"][0]["id"]
        c.post(f"/api/media/{mid}/location", json={"lat": 50.0, "lon": 14.0, "scope": "folder"})
        _wait(c, "/api/geo/status")
        c.post("/api/index/start", json={"with_post": False})
        _wait(c, "/api/index/status")

        assert _snapshot(arch) == before
