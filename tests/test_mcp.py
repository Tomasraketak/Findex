"""MCP server pro AI agenty: protokol (stdio JSON-RPC), nástroje a obrázky „jak to vypadá“."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.env_check import find_ffmpeg_executable
from findex.mcp_server import FindexClient, FindexMCP, serve_stdio
from findex.server import create_app

from smoke_test import _create_test_video_mp4

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        _create_test_video_mp4(arch / "rakety" / "start.mp4")
        _create_test_video_mp4(arch / "vylet" / "more.mp4")
        Image.new("RGB", (640, 480), (205, 42, 38)).save(arch / "cervena.jpg")
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        cfg.save(tmp / "config.json")
        client = TestClient(create_app(cfg, mock_ai=True))
        client.post("/api/index/start", json={"with_post": False})
        time.sleep(0.2)
        t0 = time.time()
        while client.get("/api/index/status").json()["running"] and time.time() - t0 < 120:
            time.sleep(0.2)
        items = client.get("/api/search", params={"limit": 50}).json()["items"]
        ids = {it["filename"]: it["id"] for it in items}
        assert len(ids) == 3, ids

        def requester(method, path, params, body, timeout):
            r = client.request(method, path, params=params, json=body)
            return r.status_code, r.headers.get("content-type", ""), r.content

        mcp = FindexMCP(FindexClient("http://findex.test", requester=requester))
        yield {"client": client, "mcp": mcp, "ids": ids, "cfg": cfg}


def call(mcp: FindexMCP, name: str, args: dict | None = None, rid: int = 1) -> dict:
    reply = mcp.handle({"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                        "params": {"name": name, "arguments": args or {}}})
    assert reply is not None and "result" in reply, reply
    return reply["result"]


def texts(result: dict) -> str:
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text")


def images(result: dict) -> list:
    out = []
    for c in result["content"]:
        if c["type"] == "image":
            assert c["mimeType"] == "image/jpeg"
            out.append(Image.open(io.BytesIO(base64.b64decode(c["data"]))))
    return out


def test_protocol_over_stdio(env):
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
        {"jsonrpc": "2.0", "id": 4, "method": "nesmysl"},
    ]
    inp = io.BytesIO(("\n".join(json.dumps(m) for m in msgs) + "\nnení json\n").encode("utf-8"))
    out = io.BytesIO()
    serve_stdio(env["mcp"], inp, out)
    replies = [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines()]
    # notifikace nemá odpověď → 4 odpovědi + chyba parsování
    assert [r.get("id") for r in replies] == [1, 2, 3, 4, None]
    init = replies[0]["result"]
    assert init["protocolVersion"] == "2025-03-26"
    assert init["serverInfo"]["name"] == "findex" and "tools" in init["capabilities"]
    assert "search_media" in init["instructions"]
    names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert {"search_media", "similar_shots", "get_media", "view_media", "create_project", "add_clips",
            "update_clip", "remove_clip", "reorder_clips", "view_project", "render_preview",
            "export_project", "findex_status", "list_projects", "get_project"} <= names
    for tool in replies[1]["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"
    assert replies[2]["result"] == {}
    assert replies[3]["error"]["code"] == -32601
    assert replies[4]["error"]["code"] == -32700

    # neznámá verze protokolu → nejnovější podporovaná
    r = env["mcp"].handle({"jsonrpc": "2.0", "id": 9, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}})
    assert r["result"]["protocolVersion"] == "2025-06-18"


def test_status_and_search(env):
    mcp = env["mcp"]
    st = call(mcp, "findex_status")
    assert not st["isError"]
    assert "připojen" in texts(st) and "Projekty střihu" in texts(st)

    res = call(mcp, "search_media", {"query": "red", "limit": 5})
    assert not res["isError"], res
    txt = texts(res)
    assert "media_id=" in txt and "in_sec=" in txt and "out_sec=" in txt
    assert "cervena.jpg" not in txt  # záběry jsou jen z videí
    imgs = images(res)
    assert len(imgs) == 1 and imgs[0].width > 256

    files = call(mcp, "search_media", {"query": "", "view": "files", "media_type": "photo", "thumbnails": False})
    assert "cervena.jpg" in texts(files) and images(files) == []

    portrait = call(mcp, "search_media", {"query": "", "orientation": "portrait"})
    assert "Nic nenalezeno" in texts(portrait)

    bad = call(mcp, "search_media", {"query": "x", "persons": ["Nikdo Takový"]})
    assert bad["isError"] and "Neznámé osoby" in texts(bad)


def test_similar_and_media_detail(env):
    mcp, vid = env["mcp"], env["ids"]["start.mp4"]
    sim = call(mcp, "similar_shots", {"media_id": vid, "t": 4.0, "thumbnails": False})
    assert not sim["isError"] and "Podobné k media_id=" in texts(sim)
    detail = call(mcp, "get_media", {"media_id": vid})
    txt = texts(detail)
    assert "start.mp4" in txt and "disk připojen: ano" in txt and "Scény" in txt
    missing = call(mcp, "get_media", {"media_id": 999999})
    assert missing["isError"] and "404" in texts(missing)


def test_view_media_frames(env):
    mcp, vid = env["mcp"], env["ids"]["start.mp4"]
    one = call(mcp, "view_media", {"media_id": vid, "start": 1.0, "width": 320})
    (img,) = images(one)
    assert img.width == 320
    r, g, b = img.convert("RGB").resize((1, 1)).getpixel((0, 0))
    assert b > r  # 0–3 s je modrá scéna

    later = images(call(mcp, "view_media", {"media_id": vid, "start": 4.5, "width": 320}))[0]
    r2, _g2, b2 = later.convert("RGB").resize((1, 1)).getpixel((0, 0))
    assert r2 > b2  # 3–6 s červená scéna → snímek je opravdu z daného času

    sheet = call(mcp, "view_media", {"media_id": vid, "start": 0, "end": 6, "count": 6})
    (sh,) = images(sheet)
    assert sh.width > 900 and "6 snímků" in texts(sheet)

    # API: zdroj snímku = originál; bez originálu se použije náhled
    resp = env["client"].get(f"/api/media/{vid}/frame.jpg", params={"t": 2, "w": 200})
    assert resp.status_code == 200 and resp.headers["x-findex-frame-source"] == "original"
    resp = env["client"].get(f"/api/media/{vid}/frame.jpg", params={"t": 2, "w": 200, "precise": False})
    assert resp.status_code == 200 and resp.headers["x-findex-frame-source"] == "thumb"
    photo = env["client"].get(f"/api/media/{env['ids']['cervena.jpg']}/frame.jpg", params={"w": 300})
    assert photo.status_code == 200 and Image.open(io.BytesIO(photo.content)).width == 300


def test_project_workflow_storyboard_preview_export(env):
    mcp, ids = env["mcp"], env["ids"]
    created = call(mcp, "create_project", {"name": "AI střih"})
    pid = int(texts(created).split("id=")[1].split()[0])

    add = call(mcp, "add_clips", {"project_id": pid, "clips": [
        {"media_id": ids["start.mp4"], "in_sec": 3.5, "out_sec": 5.5, "note": "červená"},
        {"media_id": ids["more.mp4"], "in_sec": 0.5, "out_sec": 2.0},
    ]})
    assert "Přidáno: 2 záběry" in texts(add)
    # vložit fotku na začátek
    add2 = call(mcp, "add_clips", {"project_id": pid, "insert_at": 0, "clips": [
        {"media_id": ids["cervena.jpg"], "out_sec": 1.0}, {"media_id": 999999}]})
    txt = texts(add2)
    assert "Vynecháno: 1 záběr" in txt
    proj = env["client"].get(f"/api/projects/{pid}").json()["project"]
    assert [it["filename"] for it in proj["items"]] == ["cervena.jpg", "start.mp4", "more.mp4"]
    photo_item, red_item, blue_item = proj["items"]

    upd = call(mcp, "update_clip", {"item_id": blue_item["id"], "in_sec": 0.5, "out_sec": 2.5})
    assert not upd["isError"]
    bad = call(mcp, "update_clip", {"item_id": blue_item["id"], "in_sec": 3, "out_sec": 2})
    assert bad["isError"] and "Konec" in texts(bad)

    reo = call(mcp, "reorder_clips", {"project_id": pid, "item_ids": [blue_item["id"], red_item["id"], photo_item["id"]]})
    lines = [ln for ln in texts(reo).splitlines() if "item_id=" in ln]
    assert "more.mp4" in lines[0] and "cervena.jpg" in lines[2]
    assert "na ose 00:00.0–00:02.0" in lines[0] and "00:02.0–00:04.0" in lines[1]

    view = call(mcp, "view_project", {"project_id": pid, "frames_per_clip": 3, "tile_width": 160})
    (board,) = images(view)
    assert board.width >= 3 * 160 and board.height > 3 * 90
    # první řádek = modrá scéna, druhý = červená
    top = board.convert("RGB").crop((6, 40, 160, 100)).resize((1, 1)).getpixel((0, 0))
    assert top[2] > top[0], top

    listing = texts(call(mcp, "list_projects"))
    assert "AI střih" in listing and "3 záběry" in listing

    exp = call(mcp, "export_project", {"project_id": pid, "format": "xml"})
    path = Path(texts(exp).split("Uloženo: ")[1].split(" (")[0])
    assert path.is_file() and "<xmeml" in path.read_text(encoding="utf-8")
    csv_res = call(mcp, "export_project", {"project_id": pid, "format": "csv"})
    assert ".csv" in texts(csv_res)

    if not find_ffmpeg_executable():
        pytest.skip("ffmpeg není k dispozici")
    prev = call(mcp, "render_preview", {"project_id": pid, "height": 180})
    assert not prev["isError"], texts(prev)
    mp4 = Path(texts(prev).split("Náhled hotový: ")[1].splitlines()[0])
    assert mp4.is_file()
    with av.open(str(mp4)) as c:
        v = c.streams.video[0]
        assert v.height == 180 and c.streams.audio, "náhled má mít obraz i zvuk"
        dur = float(c.duration) / av.time_base
    assert abs(dur - 5.0) < 0.35, dur
    served = env["client"].get(f"/api/projects/{pid}/preview.mp4")
    assert served.status_code == 200 and served.headers["content-type"] == "video/mp4"

    rem = call(mcp, "remove_clip", {"item_id": photo_item["id"]})
    assert not rem["isError"]
    assert "2 záběry" in texts(call(mcp, "get_project", {"project_id": pid}))


def test_errors_are_tool_errors(env):
    mcp = env["mcp"]
    r = call(mcp, "add_clips", {"project_id": 1})
    assert r["isError"] and "clips" in texts(r)
    r = call(mcp, "view_project", {"project_id": 424242})
    assert r["isError"] and "404" in texts(r)
    reply = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "smaz_disk"}})
    assert reply["error"]["code"] == -32602


def test_real_process_without_running_findex():
    """Spuštěný jako proces (jak ho spouští Claude Code / Antigravity): bez Findexu vrátí srozumitelnou chybu."""
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_projects", "arguments": {}}},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "findex.mcp_server", "--url", "http://127.0.0.1:9", "--no-autostart"],
        input=("\n".join(json.dumps(m) for m in msgs) + "\n").encode("utf-8"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT), timeout=60,
    )
    lines = proc.stdout.decode("utf-8").splitlines()
    assert len(lines) == 2, (lines, proc.stderr.decode("utf-8", "replace"))
    assert json.loads(lines[0])["result"]["serverInfo"]["name"] == "findex"
    res = json.loads(lines[1])["result"]
    assert res["isError"] and "Findex neběží" in res["content"][0]["text"]


def test_setup_merges_existing_config(tmp_path):
    from findex.mcp_setup import config_snippet, install_json_config

    cfg = tmp_path / "antigravity" / "mcp_config.json"
    assert "přidáno" in install_json_config(cfg, python="C:\\Findex\\.venv\\Scripts\\python.exe")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["mcpServers"]["findex"] == {"command": "C:\\Findex\\.venv\\Scripts\\python.exe",
                                            "args": ["-m", "findex.mcp_server"]}

    # jiné servery zůstanou, findex se jen aktualizuje a původní soubor se zazálohuje
    data["mcpServers"]["github"] = {"command": "npx", "args": ["gh-mcp"]}
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert "aktualizováno" in install_json_config(cfg, python="/venv/bin/python")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["mcpServers"]["github"]["command"] == "npx"
    assert data["mcpServers"]["findex"]["command"] == "/venv/bin/python"
    assert len(list(cfg.parent.glob("mcp_config.json.*.bak"))) == 1

    cfg.write_text("{rozbitý", encoding="utf-8")
    with pytest.raises(RuntimeError):
        install_json_config(cfg)
    assert json.loads(config_snippet("py"))["mcpServers"]["findex"]["args"] == ["-m", "findex.mcp_server"]
