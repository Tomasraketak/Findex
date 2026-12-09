"""Střih videa s pomocí AI: záběry, podobné záběry, filtry videa, projekty a export (XML, CSV, ffmpeg)."""

from __future__ import annotations

import tempfile
import time
import xml.dom.minidom
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.edit_export import frames, path_to_url, snap_rate, timecode
from findex.env_check import find_ffmpeg_executable
from findex.search import make_shot
from findex.server import create_app

from smoke_test import _create_test_video_mp4


def _portrait_video(path: Path, fps: int = 60, seconds: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 192, 320, "yuv420p"
        arr = np.zeros((320, 192, 3), dtype=np.uint8)
        arr[:, :, 1] = 180
        for _ in range(fps * seconds):
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(scope="module")
def env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        _create_test_video_mp4(arch / "rakety" / "start.mp4")
        _create_test_video_mp4(arch / "vylet" / "more.mp4")
        _portrait_video(arch / "mobil" / "reels.mp4")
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
        assert len(ids) == 4, ids
        yield {"client": client, "ids": ids, "tmp": tmp, "arch": arch}


# --- Čisté funkce ---


def test_make_shot_pads_and_clamps():
    seg = {"start_sec": 3.0, "end_sec": 5.0, "time_range": "00:03 – 00:05", "score": 0.5}
    shot = make_shot(seg, 6.0)
    assert (shot["in_sec"], shot["out_sec"]) == (2.0, 6.0)
    # Krátký úsek na začátku videa dostane aspoň 2 s
    shot = make_shot({"start_sec": 0.0, "end_sec": 0.0}, 10.0)
    assert shot["in_sec"] == 0.0 and shot["out_sec"] >= 2.0
    # Na konci videa se nevyjede za délku
    shot = make_shot({"start_sec": 9.5, "end_sec": 9.5}, 10.0)
    assert shot["out_sec"] == 10.0 and shot["out_sec"] - shot["in_sec"] >= 2.0


def test_frame_rate_and_timecode_helpers():
    assert snap_rate(29.96) == 29.97 and snap_rate(25.02) == 25.0
    assert snap_rate(119.88) == 119.88 and snap_rate(120.1) == 120.0 and snap_rate(48) == 48.0
    assert frames(2.0, 25) == 50
    assert timecode(65.48, 25) == "00:01:05:12"
    assert path_to_url(r"E:\Fotky\Daidalos start.mp4") == "file://localhost/E:/Fotky/Daidalos%20start.mp4"
    assert path_to_url("/home/u/a b.mp4") == "file://localhost/home/u/a%20b.mp4"


# --- Hledání záběrů ---


def test_shots_view_returns_padded_segments(env):
    c = env["client"]
    res = c.get("/api/search", params={"q": "auto", "view": "shots"}).json()
    assert res["view"] == "shots"
    assert {"start.mp4", "more.mp4"} <= {it["filename"] for it in res["items"]}
    assert all(it["media_type"] == "video" for it in res["items"])
    for it in res["items"]:
        if it["filename"] not in ("start.mp4", "more.mp4"):
            continue
        shot = it["shot"]
        assert shot["start_sec"] >= 3.0 - 1e-6 and shot["in_sec"] == 2.0 and shot["out_sec"] == 6.0
        assert not shot["whole"]
    # Bez dotazu: každé video jako celý záběr, fotky ne
    res = c.get("/api/search", params={"view": "shots"}).json()
    assert res["total"] == 3 and all(it["media_type"] == "video" and it["shot"]["whole"] for it in res["items"])


def test_video_filters(env):
    c = env["client"]

    def names(**p):
        return {it["filename"] for it in c.get("/api/search", params=p).json()["items"]}

    assert names(orientation="portrait") == {"reels.mp4"}
    assert names(orientation="landscape") == {"start.mp4", "more.mp4", "cervena.jpg"}
    assert names(min_fps=50) == {"reels.mp4"}
    assert names(min_duration=5) == {"start.mp4", "more.mp4"}
    assert names(max_duration=4) == {"reels.mp4"}
    assert names(min_resolution=3840) == set()


def test_similar_shots_exclude_reference(env):
    c = env["client"]
    ids = env["ids"]
    res = c.get("/api/similar", params={"media_id": ids["start.mp4"], "t": 4, "view": "shots"}).json()
    assert res["reference"]["at_sec"] is not None
    hits = [(it["filename"], it["shot"]["start_sec"]) for it in res["items"]]
    assert hits and hits[0][0] == "more.mp4" and hits[0][1] >= 3.0, hits
    # Samotná předloha (start.mp4 kolem 4. sekundy) ve výsledcích není
    assert all(not (name == "start.mp4" and abs(t - 4) <= 6) for name, t in hits)
    assert "Podobný záběr" in res["items"][0]["match_reasons"]
    assert c.get("/api/similar", params={"media_id": 999999}).status_code == 404


# --- Projekty střihu ---


def test_project_crud_reorder_and_validation(env):
    c = env["client"]
    ids = env["ids"]
    p = c.post("/api/projects", json={"name": "Raketa — sestřih"}).json()["project"]
    res = c.post(f"/api/projects/{p['id']}/items", json={"items": [
        {"media_id": ids["start.mp4"], "in_sec": 2.5, "out_sec": 5.5, "note": "zážeh"},
        {"media_id": ids["more.mp4"], "in_sec": 0, "out_sec": 99},  # ořízne se na délku videa
        {"media_id": ids["cervena.jpg"]},
    ]}).json()
    items = res["project"]["items"]
    assert [(i["filename"], i["in_sec"], i["out_sec"]) for i in items] == [
        ("start.mp4", 2.5, 5.5), ("more.mp4", 0.0, 6.0), ("cervena.jpg", 0.0, 3.0)
    ]
    assert res["project"]["total_sec"] == pytest.approx(12.0)
    assert items[0]["note"] == "zážeh" and items[0]["thumb_rel_path"]

    a, b, ph = (i["id"] for i in items)
    order = c.post(f"/api/projects/{p['id']}/reorder", json={"item_ids": [ph, a]}).json()["project"]["items"]
    assert [i["id"] for i in order] == [ph, a, b]

    assert c.patch(f"/api/clip-items/{a}", json={"in_sec": 5, "out_sec": 4}).status_code == 400
    assert c.patch(f"/api/clip-items/{a}", json={"in_sec": 1.0, "note": "nový"}).status_code == 200
    assert c.delete(f"/api/clip-items/{b}").status_code == 200
    proj = c.get(f"/api/projects/{p['id']}").json()["project"]
    assert [(i["in_sec"], i["note"]) for i in proj["items"] if i["id"] == a] == [(1.0, "nový")]
    assert len(proj["items"]) == 2

    lst = c.get("/api/projects").json()["projects"]
    assert lst[0]["id"] == p["id"] and lst[0]["item_count"] == 2
    assert c.patch(f"/api/projects/{p['id']}", json={"name": "Daidalos"}).json()["project"]["name"] == "Daidalos"
    assert c.post("/api/projects/9999/items", json={"items": []}).status_code == 404
    assert c.delete(f"/api/projects/{p['id']}").status_code == 200
    assert c.get(f"/api/projects/{p['id']}").status_code == 404


def test_export_xml_and_csv(env):
    c = env["client"]
    ids = env["ids"]
    p = c.post("/api/projects", json={"name": "Můj střih"}).json()["project"]
    c.post(f"/api/projects/{p['id']}/items", json={"items": [
        {"media_id": ids["start.mp4"], "in_sec": 2.0, "out_sec": 5.0},
        {"media_id": ids["reels.mp4"], "in_sec": 0.5, "out_sec": 2.5},
        {"media_id": ids["start.mp4"], "in_sec": 0.0, "out_sec": 1.0},
        {"media_id": ids["cervena.jpg"]},
    ]})
    r = c.get(f"/api/projects/{p['id']}/export.xml")
    assert r.status_code == 200 and 'filename="Muj_strih.xml"' in r.headers["content-disposition"]
    dom = xml.dom.minidom.parseString(r.content)
    seq = dom.getElementsByTagName("sequence")[0]
    assert seq.getElementsByTagName("name")[0].firstChild.data == "Můj střih"
    video_track = dom.getElementsByTagName("video")[0].getElementsByTagName("track")[0]
    clips = video_track.getElementsByTagName("clipitem")
    assert len(clips) == 4

    def val(el, tag):
        return int(el.getElementsByTagName(tag)[0].firstChild.data)

    # Za sebou na časové ose, in/out ve snímcích daného souboru
    assert [(val(cl, "start"), val(cl, "end")) for cl in clips][:2] == [(0, 75), (75, 125)]
    assert (val(clips[0], "in"), val(clips[0], "out")) == (20, 50)       # 10 fps zdroj
    assert (val(clips[1], "in"), val(clips[1], "out")) == (30, 150)      # 60 fps reels
    assert clips[3].getElementsByTagName("stillframe")
    # Stejný soubor podruhé jen odkazem na <file id>
    files = dom.getElementsByTagName("file")
    full = [f for f in files if f.getElementsByTagName("pathurl")]
    assert len(full) == 3
    assert full[0].getElementsByTagName("pathurl")[0].firstChild.data.startswith("file://localhost/")
    # Zvuk jen u videí
    audio_clips = dom.getElementsByTagName("audio")[-1].getElementsByTagName("clipitem")
    assert len(audio_clips) == 3

    csv_text = c.get(f"/api/projects/{p['id']}/export.csv").text
    lines = csv_text.lstrip("\ufeff").strip().splitlines()
    assert lines[0].startswith("#;Soubor;Cesta") and len(lines) == 5
    assert lines[1].split(";")[3:6] == ["2,00", "5,00", "3,00"]
    assert lines[1].endswith(";ano")

    empty = c.post("/api/projects", json={"name": "Prázdný"}).json()["project"]
    assert c.get(f"/api/projects/{empty['id']}/export.xml").status_code == 400


@pytest.mark.skipif(not find_ffmpeg_executable(), reason="ffmpeg není k dispozici")
@pytest.mark.parametrize("precise", [False, True])
def test_cut_clips_to_folder(env, precise):
    c = env["client"]
    ids = env["ids"]
    p = c.post("/api/projects", json={"name": "Výřez"}).json()["project"]
    c.post(f"/api/projects/{p['id']}/items", json={"items": [
        {"media_id": ids["start.mp4"], "in_sec": 3.0, "out_sec": 5.0},
        {"media_id": ids["cervena.jpg"]},
    ]})
    # Do archivu se nikdy nezapisuje
    assert c.post(f"/api/projects/{p['id']}/cut", json={"out_dir": str(env["arch"] / "x")}).status_code == 400
    out = env["tmp"] / f"vyrez_{int(precise)}"
    st = c.post(f"/api/projects/{p['id']}/cut", json={"out_dir": str(out), "precise": precise}).json()
    assert st["running"] or st["done"]
    t0 = time.time()
    while c.get("/api/cut/status").json()["running"] and time.time() - t0 < 60:
        time.sleep(0.1)
    st = c.get("/api/cut/status").json()
    assert st["done"] == 2 and not st["errors"], st
    names = sorted(x.name for x in out.iterdir())
    assert names == ["001_start_00m03s.mp4", "002_cervena.jpg"]
    with av.open(str(out / names[0])) as cont:
        dur = float(cont.duration or 0) / 1e6
    assert 1.5 <= dur <= 3.5, dur
