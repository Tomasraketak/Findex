"""Zvuk z videa, stahování z YouTube (proti místnímu serveru) a automatické připojení MCP."""

from __future__ import annotations

import functools
import json
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from findex import mcp_setup, media_tools
from findex.config import FindexConfig
from findex.env_check import find_ffmpeg_executable
from findex.mcp_server import AUDIO_FORMATS, VIDEO_FORMATS, FindexClient, FindexMCP
from findex.server import create_app


def _ff(*args: str) -> None:
    subprocess.run([find_ffmpeg_executable(), "-loglevel", "error", "-y", *args], check=True)


AV = ("-f", "lavfi", "-i", "testsrc=s=320x240:r=10:d=3", "-f", "lavfi", "-i", "sine=440:d=3")
X264 = ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tools")
    arch, web = tmp / "archiv", tmp / "web"
    arch.mkdir()
    web.mkdir()
    (tmp / "out").mkdir()
    _ff(*AV, *X264, str(arch / "start.mp4"))
    _ff(*AV[:4], "-c:v", "libx264", "-pix_fmt", "yuv420p", str(arch / "nemy.mp4"))
    # Obraz a zvuk zvlášť, jako na YouTube
    _ff(*AV, *X264, "-map", "0:v", "-map", "1:a", "-f", "hls", "-hls_playlist_type", "vod",
        "-var_stream_map", "v:0,agroup:a a:0,agroup:a", "-master_pl_name", "video.m3u8", str(web / "s%v.m3u8"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(web)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=1, enable_ocr=False,
                       media_tools_dir=str(tmp / "out"))
    cfg.save(tmp / "config.json")
    client = TestClient(create_app(cfg, mock_ai=True))
    client.post("/api/index/start", json={"with_post": False})
    t0 = time.time()
    while time.time() - t0 < 60:
        time.sleep(0.2)
        if not client.get("/api/index/status").json()["running"]:
            break
    ids = {i["filename"]: i["id"] for i in client.get("/api/search", params={"limit": 9}).json()["items"]}

    def requester(method, path, params, body, timeout):
        r = client.request(method, path, params=params, json=body)
        return r.status_code, r.headers.get("content-type", ""), r.content

    yield {"client": client, "ids": ids, "cfg": cfg, "arch": arch, "out": tmp / "out", "tmp": tmp,
           "url": f"http://127.0.0.1:{server.server_port}/video.m3u8",
           "mcp": FindexMCP(FindexClient("http://findex.test", requester=requester))}
    server.shutdown()


def call(env, name, args):
    res = env["mcp"].handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})["result"]
    return res["isError"], "\n".join(c["text"] for c in res["content"])


def wait(env, kind):
    for _ in range(300):
        st = env["client"].get(f"/api/media-tools/{kind}/status").json()
        if not st["running"]:
            return st
        time.sleep(0.1)
    raise AssertionError("úloha nedoběhla")


@pytest.mark.parametrize("fmt", media_tools.AUDIO_FORMATS)
def test_extract_every_format(env, fmt):
    err, txt = call(env, "extract_audio", {"media_id": env["ids"]["start.mp4"], "format": fmt})
    assert not err, txt
    path = Path(txt.splitlines()[0].removeprefix("Hotovo: "))
    assert path.parent == env["out"] and path.suffix == f".{fmt}"
    info = media_tools.probe(path)
    assert info["has_audio"]
    if fmt != "aac":  # holý AAC délku jen odhaduje
        assert info["duration_sec"] == pytest.approx(3, abs=0.2)


def test_extract_range_normalize_and_no_overwrite(env):
    args = {"path": str(env["arch"] / "start.mp4"), "format": "wav", "start_sec": 1, "end_sec": 2.5, "normalize": True}
    results = []
    for _ in range(2):
        assert not call(env, "extract_audio", args)[0]
        results.append(Path(wait(env, "audio")["result"]["path"]))
    assert [p.name for p in results] == ["start_1-2.5s.wav", "start_1-2.5s (2).wav"]
    assert media_tools.probe(results[0])["duration_sec"] == pytest.approx(1.5, abs=0.05)
    assert not list(env["out"].glob(".findex_*"))


def test_extract_errors(env):
    vid = env["ids"]["start.mp4"]
    for args, needle in (
        ({"media_id": env["ids"]["nemy.mp4"]}, "nemá zvukovou stopu"),
        ({"media_id": vid, "out_dir": str(env["arch"] / "zvuk")}, "nezapisuje"),
        ({"media_id": vid, "out_dir": "relativni"}, "celou cestu"),
        ({"media_id": vid, "start_sec": 99}, "za koncem"),
        ({"media_id": vid, "start_sec": 2, "end_sec": 1}, "za začátkem"),
        ({"path": str(env["tmp"] / "neni.mp4")}, "nebyl nalezen"),
        ({}, "buď media_id"),
    ):
        err, txt = call(env, "extract_audio", args)
        assert err and needle in txt, (args, txt)
    assert not (env["arch"] / "zvuk").exists()


@pytest.mark.parametrize("url", ["https://example.com/watch?v=1", "http://127.0.0.1/x", "file:///etc/passwd",
                                 "https://youtube.com.evil.example/a", "https://evil.example/?youtube.com", ""])
def test_only_youtube_links(env, url):
    assert env["client"].post("/api/media-tools/youtube", json={"url": url}).status_code == 400
    assert env["client"].get("/api/media-tools/youtube/info", params={"url": url}).status_code == 400


def test_youtube_link_forms():
    for url in ("https://www.youtube.com/watch?v=a", "youtu.be/a", "https://m.youtube.com/shorts/a", "https://music.youtube.com/watch?v=a"):
        assert media_tools.check_youtube_url(url).startswith("https://")


@pytest.mark.parametrize("fmt", ["mp4", "mkv", "mp3", "m4a"])
def test_download(env, monkeypatch, fmt):
    pytest.importorskip("yt_dlp")
    monkeypatch.setattr(media_tools, "check_youtube_url", lambda u: u)
    err, txt = call(env, "download_youtube", {"url": env["url"], "format": fmt})
    assert not err, txt
    path = Path(wait(env, "youtube")["result"]["path"])
    assert path.suffix == f".{fmt}" and path.parent == env["out"]
    res = subprocess.run([find_ffmpeg_executable(), "-i", str(path)], capture_output=True, text=True).stderr
    assert "Audio:" in res and ("Video:" in res) == (fmt in media_tools.VIDEO_FORMATS), res
    assert not list(env["out"].glob(".findex_*"))


def test_download_stop_leaves_nothing(env, monkeypatch):
    pytest.importorskip("yt_dlp")
    monkeypatch.setattr(media_tools, "check_youtube_url", lambda u: u)
    before = sorted(env["out"].iterdir())
    real, gate = media_tools._yt_info, threading.Event()

    def slow(ydl, url):
        gate.wait(10)
        return real(ydl, url)

    monkeypatch.setattr(media_tools, "_yt_info", slow)
    c = env["client"]
    assert c.post("/api/media-tools/youtube", json={"url": env["url"]}).status_code == 200
    assert c.post("/api/media-tools/youtube", json={"url": env["url"]}).status_code == 409
    c.post("/api/media-tools/youtube/stop")
    gate.set()
    assert wait(env, "youtube")["stage"] == "stopped"
    assert sorted(env["out"].iterdir()) == before


def test_playlist_and_live_refused():
    class Ydl:
        def __init__(self, info):
            self.info = info

        def extract_info(self, *_a, **_k):
            return self.info

    for info, needle in (({"_type": "playlist", "entries": []}, "playlist"), ({"is_live": True}, "Živé"), (None, "playlist")):
        with pytest.raises(media_tools.MediaToolError, match=needle):
            media_tools._yt_info(Ydl(info), "x")


def test_mcp_tools_registered():
    assert (AUDIO_FORMATS, VIDEO_FORMATS) == (media_tools.AUDIO_FORMATS, media_tools.VIDEO_FORMATS)
    tools = FindexMCP(FindexClient("http://x", requester=lambda *a: (200, "", b"{}"))).handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    hints = {t["name"]: t["annotations"] for t in tools}
    assert hints["youtube_info"]["readOnlyHint"] and hints["download_youtube"]["openWorldHint"]
    assert not hints["extract_audio"]["readOnlyHint"] and "media_job_status" in hints


def test_mcp_auto_connect_once(tmp_path, monkeypatch):
    assert FindexConfig().mcp_auto_connect is True
    desktop, ag = tmp_path / "Claude" / "c.json", tmp_path / "ag" / "m.json"
    desktop.parent.mkdir()
    desktop.write_text('{"mcpServers": {"jiny": {"command": "x"}}}', encoding="utf-8")
    monkeypatch.setattr(mcp_setup, "claude_desktop_config_path", lambda: desktop)
    monkeypatch.setattr(mcp_setup, "antigravity_config_path", lambda: ag)
    monkeypatch.setattr(mcp_setup.shutil, "which", lambda _n: None)

    done = mcp_setup.auto_connect([], "py")
    assert done == ["claude_desktop"] and not ag.exists()
    assert set(json.loads(desktop.read_text(encoding="utf-8"))["mcpServers"]) == {"jiny", "findex"}
    assert len(list(desktop.parent.glob("*.bak"))) == 1

    desktop.write_text("{}", encoding="utf-8")  # uživatel Findex odebral → nevnucovat
    assert mcp_setup.auto_connect(done, "py") == done
    assert desktop.read_text(encoding="utf-8") == "{}"


def test_mcp_auto_toggle(env):
    c = env["client"]
    assert c.get("/api/mcp/status").json()["auto_connect"] is True
    c.post("/api/mcp/auto", json={"enabled": False})
    assert json.loads((env["tmp"] / "config.json").read_text(encoding="utf-8"))["mcp_auto_connect"] is False
