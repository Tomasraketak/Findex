"""MCP: kontrola parametrů, souběh, průběh renderu, jména bez diakritiky a kontrola střihu."""

import io
import json
import threading
import time

import pytest

from findex.mcp_server import READ_ONLY, FindexError, FindexMCP, check_arguments, serve_stdio


class FakeClient:
    base_url = "http://x"

    def __init__(self):
        self.calls = []
        self.steps = 0
        self.release = threading.Event()

    def json(self, method, path, params=None, body=None, timeout=0):
        self.calls.append((method, path, params, body))
        if path == "/api/persons":
            return {"persons": [{"id": 1, "name": "Tomáš Novák"}, {"id": 2, "name": "Tomáš Dvořák"}, {"id": 3, "name": "Jana Nováková"}]}
        if path == "/api/custom-objects":
            return {"objects": [{"id": 7, "name": "Raketa Sapphire"}]}
        if path == "/api/search":
            return {"items": [], "total": 0}
        if path.endswith("/status"):
            self.steps += 1
            if self.steps < 3:
                return {"running": True, "stage": "working", "done": self.steps, "total": 4, "current": "a.mp4"}
            return {"running": False, "stage": "done", "done": 4, "total": 4, "project_id": 5, "result": {
                "path": "x.mp4", "url": "/x", "clips": 2, "duration_sec": 3, "width": 1, "height": 1, "skipped": []}}
        if path == "/api/projects":
            self.release.wait(5)
            return {"projects": []}
        return {}


def run(server, *msgs):
    out = io.BytesIO()
    serve_stdio(server, io.BytesIO("\n".join(json.dumps(m) for m in msgs).encode() + b"\n"), out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def tool(mid, name, args=None, **params):
    return {"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name, "arguments": args or {}, **params}}


def test_arguments_are_checked():
    mcp = FindexMCP(FakeClient())
    res = mcp.handle(tool(1, "search_media", {"query": "pes", "persone": ["Jana"]}))["result"]
    assert res["isError"] and "persone" in res["content"][0]["text"]
    schema = mcp.tools["add_clips"][1]
    assert not check_arguments(schema, {"project_id": "3", "clips": [{"media_id": 1, "effects": {"speed": 0.5}}]})
    bad = check_arguments(schema, {"clips": [{"in_sec": 1, "effects": {"speed": 9, "transition": "xx"}}]})
    assert any("project_id" in b for b in bad) and any("media_id" in b for b in bad)
    assert any("speed" in b for b in bad) and any("transition" in b for b in bad)


def test_names_without_diacritics_and_ambiguity():
    client = FakeClient()
    mcp = FindexMCP(client)
    assert mcp._filter_params({"persons": ["jana novakova"], "my_objects": ["raketu"], "months": [6, 7]}) == {
        "person_ids": "3", "custom_object_ids": "7", "months": "6,7"}
    with pytest.raises(FindexError, match="Dvořák"):
        mcp._filter_params({"persons": ["Tomáš"]})
    with pytest.raises(FindexError, match="Neznámé osoby: Karel"):
        mcp._filter_params({"persons": ["Karel"]})


def test_render_reports_progress_and_can_continue_later():
    mcp = FindexMCP(FakeClient())
    replies = run(mcp, tool(1, "render_video", {"project_id": 5}, _meta={"progressToken": "t"}))
    progress = [r["params"] for r in replies if r.get("method") == "notifications/progress"]
    assert [p["progress"] for p in progress] == [1, 2, 4] and progress[0]["progressToken"] == "t"
    assert "x.mp4" in replies[-1]["result"]["content"][0]["text"]

    mcp = FindexMCP(FakeClient())
    mcp.render_wait = 0
    text = mcp.handle(tool(2, "render_video", {"project_id": 5}))["result"]["content"][0]["text"]
    assert "běží na pozadí" in text and "render_status" in text
    mcp.render_wait = 10
    assert "hotový" in mcp.handle(tool(3, "render_status"))["result"]["content"][0]["text"]


def test_slow_call_does_not_block_others_and_cancel_is_silent():
    client = FakeClient()
    mcp = FindexMCP(client)
    threading.Timer(0.6, client.release.set).start()
    t = time.monotonic()
    replies = run(
        mcp, tool(1, "list_projects"), tool(2, "list_projects"),
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 2}},
        tool(3, "search_media", {"query": "x"}), {"jsonrpc": "2.0", "id": 4, "method": "ping"},
    )
    assert [r["id"] for r in replies][-1] == 1 and {r["id"] for r in replies} == {1, 3, 4}
    assert time.monotonic() - t < 4


def test_annotations_match_registered_tools():
    mcp = FindexMCP(FakeClient())
    assert READ_ONLY <= set(mcp.tools)
    tools = {t["name"]: t["annotations"] for t in mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert tools["search_media"]["readOnlyHint"] and not tools["add_clips"]["readOnlyHint"]
    assert tools["remove_clip"]["destructiveHint"]


def test_project_check(tmp_path):
    from findex.db import FindexDB
    from findex.project_check import check_project

    db = FindexDB(tmp_path / "f.db")
    mid = db.upsert_media({
        "source_id": 1, "rel_path": "v.mp4", "folder": "", "filename": "v.mp4", "media_type": "video", "file_size": 1, "mtime": 1.0,
        "duration_sec": 20.0, "fps": 25.0, "width": 640, "height": 360, "city": "Česko-Lhota", "country": "Česko", "status": "ok",
    })
    pid = db.create_clip_project("T")
    db.update_project_settings(pid, {"aspect_ratio": "16:9"})
    db.add_clip_items(pid, [
        {"media_id": mid, "in_sec": 0, "out_sec": 0.3}, {"media_id": mid, "in_sec": 2, "out_sec": 4, "effects": {"speed": 0.5}}])
    db.add_project_overlay(pid, {"text": "x" * 100, "start_sec": 0, "end_sec": 1})
    db.add_project_overlay(pid, {"text": "pozdě", "start_sec": 50, "end_sec": 52})
    res = check_project(db, db.get_clip_project(pid), lambda it: False)
    text = " ".join(i["text"] for i in res["issues"])
    for part in ("není dostupný", "trhané", "zvětšuje", "stihne", "potřeba", "až po konci"):
        assert part in text, part
    assert res["issues"][0]["level"] == "error" and not res["ok"]

    # „cesko“ i „ČESKO“ najdou „Česko“
    conn = db._get_conn()
    assert conn.execute("SELECT COUNT(*) FROM media_files WHERE fold(country) LIKE ?", ("%cesko%",)).fetchone()[0] == 1
