"""
Střih s AI: analýza záběrů (kvalita, roztřesení, nejlepší momenty, zvuky), hudba a beaty,
titulky, náhled MP4 na pozadí, historie (Ctrl+Z), akce, kolekce, uložená hledání a popisy pro agenta.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from findex import music as music_mod
from findex.analysis import decode_gray_frames, find_highlights, measure_gray_frames, summarize
from findex.config import FindexConfig
from findex.edit_export import build_xmeml
from findex.env_check import find_ffmpeg_executable
from findex.events import cluster_media
from findex.server import create_app
from findex.subtitles import to_srt

FFMPEG = find_ffmpeg_executable()


# --- testovací záběry -------------------------------------------------------------


def _texture() -> np.ndarray:
    rng = np.random.default_rng(1)
    base = (rng.random((540, 960, 3)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    for _ in range(60):
        p1 = tuple(int(v) for v in rng.integers(0, 900, 2))
        p2 = tuple(int(v) for v in rng.integers(0, 960, 2))
        cv2.rectangle(base, p1, p2, tuple(int(x) for x in rng.integers(0, 255, 3)), 3)
    return base


BASE = _texture()
RNG = np.random.default_rng(7)


def _crop(x: int = 0, y: int = 0) -> np.ndarray:
    return cv2.resize(BASE[200 + y : 500 + y, 200 + x : 733 + x], (640, 360))


def _action(i: int) -> np.ndarray:
    f = _crop().copy()
    if 75 <= i < 125:
        cv2.circle(f, (40 + (i - 75) * 10, 180), 60, (255, 255, 0), -1)
    return f


CLIPS = {
    "stable": lambda i: _crop(),
    "shaky": lambda i: _crop(int(RNG.integers(-14, 14)), int(RNG.integers(-10, 10)) + 10),
    "blurry": lambda i: cv2.GaussianBlur(_crop(), (0, 0), 6),
    "dark": lambda i: (_crop() * 0.12).astype(np.uint8),
    "action": _action,
}


def _write(path: Path, frame_fn, n: int = 150, fps: int = 25, audio: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    silent = path.with_suffix(".silent.mp4") if audio else path
    with av.open(str(silent), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
        for i in range(n):
            for p in s.encode(av.VideoFrame.from_ndarray(frame_fn(i), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    if audio:
        src = {"tone": "sine=frequency=880:sample_rate=48000", "noise": "anoisesrc=color=white:sample_rate=48000:amplitude=0.4"}[audio]
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent), "-f", "lavfi", "-i", src,
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", str(path)], check=True)
        silent.unlink()


def _click_track(path: Path, first: float = 1.0, period: float = 0.5, dur: float = 20.0) -> None:
    expr = f"0.9*exp(-30*mod(t-{first},{period}))*sin(2*PI*90*t)*gte(t,{first})"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"aevalsrc='{expr}':s=48000:d={dur}", str(path)], check=True)


def _wait(client: TestClient, url: str, timeout: float = 180.0) -> dict:
    t0 = time.time()
    st = client.get(url).json()
    while st.get("running") and time.time() - t0 < timeout:
        time.sleep(0.2)
        st = client.get(url).json()
    return st


@pytest.fixture(scope="module")
def env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        for name, fn in CLIPS.items():
            _write(arch / "zaber" / f"{name}.mp4", fn, audio="noise" if name == "action" else ("tone" if name == "stable" else ""))
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        cfg.save(tmp / "config.json")
        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)
        client.post("/api/index/start", json={"with_post": False})
        time.sleep(0.2)
        _wait(client, "/api/index/status")
        items = client.get("/api/search", params={"limit": 50}).json()["items"]
        ids = {it["filename"].split(".")[0]: it["id"] for it in items}
        assert len(ids) == len(CLIPS), ids
        st = client.post("/api/analysis/start").json()
        assert st["running"] or st["stage"] in ("done", "starting")
        st = _wait(client, "/api/analysis/status")
        assert st["stage"] == "done", st
        music = tmp / "click120.wav"
        _click_track(music)
        yield {"client": client, "ids": ids, "cfg": cfg, "app": app, "tmp": tmp, "music": music}


# --- analýza záběrů ---------------------------------------------------------------


def test_quality_flags(env):
    c, ids = env["client"], env["ids"]
    an = {k: c.get(f"/api/media/{v}/analysis").json()["analysis"] for k, v in ids.items()}
    assert an["stable"]["usable"] and an["stable"]["quality"] > 0.8 and an["stable"]["flags"] == ["static"]
    assert "shaky" in an["shaky"]["flags"] and not an["shaky"]["usable"]
    assert "blurry" in an["blurry"]["flags"] and not an["blurry"]["usable"]
    assert "dark" in an["dark"]["flags"]
    assert "rozmazané" in an["blurry"]["flag_labels"]
    st = c.get("/api/analysis/status").json()
    assert st["totals"]["analyzed"] == len(CLIPS) and st["flags"]["shaky"] >= 1


def test_highlights_find_action(env):
    c, ids = env["client"], env["ids"]
    hl = c.get(f"/api/media/{ids['action']}/highlights", params={"length": 2, "count": 2}).json()["highlights"]
    assert hl and 2.5 <= hl[0]["in_sec"] <= 4.5, hl
    assert "děje" in hl[0]["reason"]


def test_usable_only_filter_and_quality_in_results(env):
    c = env["client"]
    all_items = c.get("/api/search", params={"limit": 50}).json()["items"]
    usable = c.get("/api/search", params={"limit": 50, "usable_only": True}).json()["items"]
    names = {it["filename"] for it in usable}
    assert "shaky.mp4" not in names and "blurry.mp4" not in names and "stable.mp4" in names
    assert len(usable) < len(all_items)
    stable = next(it for it in all_items if it["filename"] == "stable.mp4")
    assert stable["quality"]["usable"] is True
    shots = c.get("/api/search", params={"view": "shots", "limit": 50, "usable_only": True}).json()["items"]
    assert shots and all(it["shot"]["quality"] is None or it["shot"]["quality"]["usable"] for it in shots)
    # celé video bez konkrétní shody → nabídne nejlepší moment
    act = [it for it in c.get("/api/search", params={"view": "shots", "limit": 50}).json()["items"]
           if it["filename"] == "action.mp4"]
    assert act and act[0]["shot"]["highlight"], act[0]["shot"]


def test_sound_search(env):
    c, ids = env["client"], env["ids"]
    motor = c.get("/api/search", params={"sound": "motor", "view": "shots", "limit": 20}).json()["items"]
    assert {it["filename"] for it in motor} == {"action.mp4"}
    assert any(r.startswith("Zvuk") for r in motor[0]["match_reasons"])
    beep = c.get("/api/search", params={"sound": "pípání", "limit": 20}).json()["items"]
    assert {it["filename"] for it in beep} == {"stable.mp4"}
    snd = c.get(f"/api/media/{ids['action']}/analysis").json()["analysis"]["sounds"]
    assert snd and "motor" in snd[0]["labels"]


def test_describe_shots_for_agent(env):
    c, ids = env["client"], env["ids"]
    res = c.post("/api/shots/describe", json={"shots": [
        {"media_id": ids["action"], "in_sec": 2.0, "out_sec": 6.0},
        {"media_id": ids["shaky"]},
    ]}).json()["shots"]
    a, s = res
    assert a["time_range"] and a["quality"]["usable"] and a["best_moment"]
    assert "motor" in a["sounds"]
    assert "děje" in a["summary"] or "pohyb" in a["summary"]
    assert "roztřesené" in s["summary"]


# --- hudba, beaty, historie, titulky, náhled --------------------------------------


def test_beat_detection_accuracy(env):
    an = music_mod.analyze_music(music_mod.load_music(str(env["music"])))
    assert abs(an["tempo"] - 120) < 1.0
    b = np.array(an["beats"])
    phase = (b - 1.0) / 0.5
    assert float(np.abs(phase - np.round(phase)).mean()) < 0.05


def test_music_fit_to_beats_undo_and_xml(env):
    c, ids = env["client"], env["ids"]
    pid = c.post("/api/projects", json={"name": "Hudba"}).json()["project"]["id"]
    c.post(f"/api/projects/{pid}/items", json={"items": [
        {"media_id": ids["stable"], "in_sec": 0.0, "out_sec": 1.3},
        {"media_id": ids["action"], "in_sec": 2.0, "out_sec": 4.1},
        {"media_id": ids["dark"], "in_sec": 0.5, "out_sec": 2.4},
    ]})
    res = c.post(f"/api/projects/{pid}/music", json={"path": str(env["music"]), "audio_mode": "mix"}).json()
    mus = res["music"]
    assert abs(mus["tempo"] - 120) < 1 and mus["audio_mode"] == "mix"
    off = mus["offset_sec"]
    assert 0.95 <= off <= 3.1 and abs((off - 1.0) / 0.5 - round((off - 1.0) / 0.5)) < 0.1  # začíná na době
    before = [(it["in_sec"], it["out_sec"]) for it in res["project"]["items"]]
    fit = c.post(f"/api/projects/{pid}/fit-to-beats", json={}).json()
    assert abs(fit["fit"]["beat_sec"] - 0.5) < 0.02
    proj = fit["project"]
    pos = 0.0
    for it in proj["items"]:
        pos += it["length_sec"]
        assert abs(pos / 0.5 - round(pos / 0.5)) < 0.06, (pos, proj["items"])  # každý střih na beatu
    assert proj["history"]["undo"]["label"] == "Střih do hudby"
    # Ctrl+Z vrátí původní délky, Ctrl+Y je zopakuje
    und = c.post(f"/api/projects/{pid}/undo").json()
    assert und["undone"] == "Střih do hudby"
    assert [(it["in_sec"], it["out_sec"]) for it in und["project"]["items"]] == before
    red = c.post(f"/api/projects/{pid}/redo").json()
    assert [it["length_sec"] for it in red["project"]["items"]] == [it["length_sec"] for it in proj["items"]]
    assert [it["id"] for it in red["project"]["items"]] == [it["id"] for it in proj["items"]]  # ID zůstávají
    xml = build_xmeml(red["project"], env["cfg"])
    assert "clipitem-music" in xml and "click120.wav" in xml
    # smazání záběru a undo
    c.delete(f"/api/clip-items/{proj['items'][0]['id']}")
    assert len(c.get(f"/api/projects/{pid}").json()["project"]["items"]) == 2
    c.post(f"/api/projects/{pid}/undo")
    assert len(c.get(f"/api/projects/{pid}").json()["project"]["items"]) == 3
    env["music_pid"] = pid


def test_subtitles_and_preview_job(env):
    c, ids = env["client"], env["ids"]
    db = env["app"].state.db
    with db.transaction() as tx:
        tx.execute(
            "INSERT INTO media_ai_text(media_id, transcript, transcript_json, transcript_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(media_id) DO UPDATE SET transcript = excluded.transcript, transcript_json = excluded.transcript_json",
            (ids["action"], "Tři, dva, jedna, start!", json.dumps([
                {"start": 2.2, "end": 3.4, "text": "Tři, dva, jedna"}, {"start": 3.5, "end": 4.6, "text": "start!"},
                {"start": 5.0, "end": 5.8, "text": "mimo záběr"}]), "2026-01-01"),
        )
    pid = env["music_pid"]
    proj = c.get(f"/api/projects/{pid}").json()["project"]
    cues = c.get(f"/api/projects/{pid}/subtitles").json()["cues"]
    first_len = proj["items"][0]["length_sec"]
    act = proj["items"][1]
    assert cues and abs(cues[0]["start"] - (first_len + 2.2 - act["in_sec"])) < 0.01
    assert all(cu["end"] <= first_len + act["length_sec"] + 1e-6 for cu in cues)
    srt = c.get(f"/api/projects/{pid}/subtitles.srt").text
    assert "Tři, dva, jedna" in srt and "-->" in srt and "mimo záběr" not in srt
    exp = c.post(f"/api/projects/{pid}/export", params={"fmt": "xml"}).json()
    assert exp["subtitles"] >= 1 and Path(exp["srt_path"]).is_file()
    # náhled na pozadí s hudbou (mix) a titulky
    st = c.post(f"/api/projects/{pid}/preview", params={"wait": False, "subtitles": True, "height": 180}).json()
    assert st["running"] or st["stage"] in ("working", "done")
    st = _wait(c, "/api/preview/status")
    assert st["stage"] == "done", st
    res = st["result"]
    assert res["music"] == "click120.wav" and res["audio_mode"] == "mix" and res["subtitles"] in ("vypálené", "stopa")
    mp4 = c.get(f"/api/projects/{pid}/preview.mp4")
    assert mp4.status_code == 200 and len(mp4.content) > 1000
    with av.open(res["path"]) as f:
        assert f.streams.audio and abs(float(f.duration / 1e6) - res["duration_sec"]) < 0.3


def test_fit_clips_math():
    analysis = {"duration": 30.0, "tempo": 120.0, "beats": [0.5 + 0.5 * k for k in range(58)],
                "bars": [0.5 + 2.0 * k for k in range(15)]}
    items = [{"id": 1, "in_sec": 0, "length_sec": 2.1, "media_type": "video", "duration_sec": 10},
             {"id": 2, "in_sec": 9, "length_sec": 3.9, "media_type": "video", "duration_sec": 10}]
    times, summary = music_mod.fit_clips_to_beats(items, analysis, offset_sec=0.5)
    assert times[0] == (1, 0.0, 2.0)
    assert times[1][2] - times[1][1] == pytest.approx(4.0) and times[1][2] <= 10.0  # posunutý začátek, ať se vejde
    bars, _ = music_mod.fit_clips_to_beats(items, analysis, offset_sec=0.5, unit="bars")
    assert all(abs((b - a) / 2.0 - round((b - a) / 2.0)) < 1e-6 for _i, a, b in bars)


def test_srt_format():
    srt = to_srt([{"start": 0.0, "end": 1.5, "text": "Ahoj"}, {"start": 61.25, "end": 3725.0, "text": "x" * 100}])
    assert "00:00:00,000 --> 00:00:01,500" in srt and "00:01:01,250 --> 01:02:05,000" in srt
    assert srt.split("\n\n")[1].count("\n") >= 3  # dlouhý text zalomený


# --- akce, kolekce, uložená hledání -----------------------------------------------


def test_event_clustering():
    rows = [
        {"id": 1, "t": dt.datetime(2025, 7, 1, 10), "lat": 50.0, "lon": 14.0},
        {"id": 2, "t": dt.datetime(2025, 7, 1, 12), "lat": 50.01, "lon": 14.01},
        {"id": 3, "t": dt.datetime(2025, 7, 1, 15), "lat": None, "lon": None},
        {"id": 4, "t": dt.datetime(2025, 7, 5, 9), "lat": 50.0, "lon": 14.0},  # jiný den
        {"id": 5, "t": dt.datetime(2025, 7, 5, 10), "lat": 49.0, "lon": 17.0},  # jiné místo
    ]
    groups = cluster_media(rows, gap_hours=6, max_km=40)
    assert [[r["id"] for r in g] for g in groups] == [[1, 2, 3], [4], [5]]


def test_event_clustering_multiday_same_place():
    # Den 1: 5 fotek v Kunovicích; Den 2: 3 ráno + 3 večer (~8 km vedle, v okruhu 30 km) -> 6 celkem;
    # Den 3: jen 3 fotky na stejném místě (< 5) -> už neslučovat; Den 4: 5 fotek o 60 km jinde -> samostatná akce.
    rows = []
    nid = 1
    for h in (9, 10, 11, 12, 13):
        rows.append({"id": nid, "t": dt.datetime(2025, 7, 10, h), "lat": 49.04, "lon": 17.47, "country_code": "CZ"})
        nid += 1
    for h in (8, 9, 10, 19, 20, 21):  # > 6h pauza během dne 2, ale stejný okruh 30 km
        rows.append({"id": nid, "t": dt.datetime(2025, 7, 11, h), "lat": 49.07, "lon": 17.55, "country_code": "CZ"})
        nid += 1
    for h in (10, 11, 12):  # jen 3 fotky (< 5)
        rows.append({"id": nid, "t": dt.datetime(2025, 7, 12, h), "lat": 49.04, "lon": 17.47, "country_code": "CZ"})
        nid += 1
    for h in (10, 11, 12, 13, 14):  # 5 fotek, ale Brno (~65 km daleko)
        rows.append({"id": nid, "t": dt.datetime(2025, 7, 13, h), "lat": 49.19, "lon": 16.61, "country_code": "CZ"})
        nid += 1

    groups = cluster_media(rows, gap_hours=6, max_km=40, same_place_km=30, multiday_min_per_day=5, home_country="CZ")
    assert [len(g) for g in groups] == [11, 3, 5]
    assert groups[0][0]["t"].date() == dt.date(2025, 7, 10)
    assert groups[0][-1]["t"].date() == dt.date(2025, 7, 11)


def test_event_clustering_foreign_trip_until_return_home():
    from findex.events import event_name

    # 20denní trip NL -> (fotky bez GPS) -> FR -> CH; před a po návratu fotky v Česku
    rows = [
        {"id": 1, "t": dt.datetime(2025, 7, 1, 10), "lat": 50.08, "lon": 14.43, "city": "Praha", "country": "Česko", "country_code": "CZ"},
        {"id": 2, "t": dt.datetime(2025, 7, 2, 14), "lat": 52.37, "lon": 4.90, "city": "Amsterdam", "country": "Nizozemsko", "country_code": "NL"},
        {"id": 3, "t": dt.datetime(2025, 7, 5, 11), "lat": 51.92, "lon": 4.48, "city": "Rotterdam", "country": "Nizozemsko", "country_code": "NL"},
        {"id": 4, "t": dt.datetime(2025, 7, 8, 16), "lat": None, "lon": None, "city": None, "country": None, "country_code": None},
        {"id": 5, "t": dt.datetime(2025, 7, 10, 12), "lat": 48.85, "lon": 2.35, "city": "Paříž", "country": "Francie", "country_code": "FR"},
        {"id": 6, "t": dt.datetime(2025, 7, 16, 15), "lat": 46.02, "lon": 7.75, "city": "Zermatt", "country": "Švýcarsko", "country_code": "CH"},
        {"id": 7, "t": dt.datetime(2025, 7, 21, 9), "lat": 47.37, "lon": 8.54, "city": "Curych", "country": "Švýcarsko", "country_code": "CH"},
        {"id": 8, "t": dt.datetime(2025, 7, 22, 18), "lat": 50.08, "lon": 14.43, "city": "Praha", "country": "Česko", "country_code": "CZ"},
        # Další úplně jiný trip o měsíc později bez mezifotky v CZ (> 10 dní pauza)
        {"id": 9, "t": dt.datetime(2025, 9, 5, 12), "lat": 45.44, "lon": 12.32, "city": "Benátky", "country": "Itálie", "country_code": "IT"},
        {"id": 10, "t": dt.datetime(2025, 9, 7, 12), "lat": 43.77, "lon": 11.25, "city": "Florencie", "country": "Itálie", "country_code": "IT"},
    ]
    groups = cluster_media(rows, gap_hours=6, max_km=40, home_country="CZ", trip_max_gap_days=10)
    assert [[r["id"] for r in g] for g in groups] == [[1], [2, 3, 4, 5, 6, 7], [8], [9, 10]]
    name, _, _ = event_name(groups[1])
    assert "Nizozemsko, Francie, Švýcarsko" in name
    assert "2.–21. 7. 2025" in name


def test_events_api(env):
    c, ids = env["client"], env["ids"]
    db = env["app"].state.db
    with db.transaction() as tx:
        for k, mid in enumerate(ids.values()):
            tx.execute("UPDATE media_files SET taken_at = ?, city = 'Plzeň', country = 'Česko' WHERE id = ?",
                       (f"2025-08-0{1 + (k >= 3) * 4} 1{k}:00:00", mid))
    evs = c.post("/api/events/rebuild").json()["events"]
    assert len(evs) == 1 and evs[0]["media_count"] == 3 and "Plzeň" in evs[0]["name"]
    eid = evs[0]["id"]
    found = c.get("/api/search", params={"event_id": eid, "limit": 50}).json()["items"]
    assert len(found) == 3
    c.patch(f"/api/events/{eid}", json={"name": "Start rakety"})
    evs2 = c.post("/api/events/rebuild").json()["events"]
    assert evs2[0]["id"] == eid and evs2[0]["name"] == "Start rakety"  # vlastní název přežije přepočet
    detail = c.get(f"/api/media/{found[0]['id']}").json()
    assert detail["event"]["name"] == "Start rakety" and detail["analysis"]


def test_collections_and_saved_searches(env):
    c, ids = env["client"], env["ids"]
    col = c.post("/api/collections", json={"name": "B-roll"}).json()["collection"]
    res = c.post(f"/api/collections/{col['id']}/items", json={"items": [
        {"media_id": ids["action"], "in_sec": 2.0, "out_sec": 5.0},
        {"media_id": ids["action"], "in_sec": 2.0, "out_sec": 5.0},  # duplicita se nepřidá
        {"media_id": ids["stable"]},
    ]}).json()
    assert len(res["collection"]["items"]) == 2
    shots = c.get("/api/search", params={"collection_id": col["id"], "view": "shots", "limit": 50}).json()["items"]
    act = [s for s in shots if s["filename"] == "action.mp4"]
    assert act and abs(act[0]["shot"]["in_sec"] - 2.0) < 1.01 and act[0]["shot"]["out_sec"] >= 4.5
    assert c.get(f"/api/media/{ids['action']}").json()["collections"][0]["name"] == "B-roll"
    lst = c.get("/api/collections").json()["collections"]
    assert lst[0]["item_count"] == 2
    s = c.post("/api/saved-searches", json={"name": "Akční", "params": {"q": "start", "usable_only": True, "x": ""}}).json()
    assert s["searches"][0]["params"] == {"q": "start", "usable_only": True}
    c.delete(f"/api/saved-searches/{s['id']}")
    assert c.get("/api/saved-searches").json()["searches"] == []
    c.delete(f"/api/collection-items/{res['collection']['items'][0]['id']}")
    assert len(c.get(f"/api/collections/{col['id']}").json()["collection"]["items"]) == 1


def test_gray_measure_calibration():
    """Přímé ověření měření bez serveru (rychlé)."""
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "a.mp4"
        _write(p, _action)
        secs = measure_gray_frames(decode_gray_frames(str(p), 5.0), 5.0)
        assert len(secs) == 6
        assert summarize(secs)["quality"] > 0.7
        assert 2.5 <= find_highlights(secs, 2.0, 1, duration=6)[0]["in_sec"] <= 4.5


def test_mcp_tools_for_new_features(env):
    from findex.mcp_server import FindexClient, FindexMCP

    c, ids = env["client"], env["ids"]

    def requester(method, path, params, body, timeout):
        r = c.request(method, path, params=params, json=body)
        return r.status_code, r.headers.get("content-type", ""), r.content

    mcp = FindexMCP(FindexClient("http://findex.test", requester=requester))

    def call(name, args):
        reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        res = reply["result"]
        text = "\n".join(x["text"] for x in res["content"] if x["type"] == "text")
        assert not res["isError"], text
        return text

    names = {t["name"] for t in mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert {"describe_shots", "highlights", "set_music", "fit_to_beats", "undo", "redo", "list_events",
            "list_collections", "get_collection", "add_to_collection"} <= names
    t = call("describe_shots", {"shots": [{"media_id": ids["blurry"]}, {"media_id": ids["action"], "in_sec": 2, "out_sec": 6}]})
    assert "rozmazané" in t and "motor" in t
    assert "in_sec=" in call("highlights", {"media_id": ids["action"], "length": 2})
    t = call("search_media", {"query": "", "usable_only": True, "limit": 20, "thumbnails": False})
    assert "shaky" not in t and "stable" in t
    t = call("search_media", {"query": "", "sound": "motor", "thumbnails": False})
    assert "action.mp4" in t and "Zvuk" in t
    pid = c.post("/api/projects", json={"name": "Agent"}).json()["project"]["id"]
    call("add_clips", {"project_id": pid, "clips": [{"media_id": ids["stable"], "in_sec": 0, "out_sec": 1.2},
                                                     {"media_id": ids["action"], "in_sec": 2, "out_sec": 3.3}]})
    t = call("set_music", {"project_id": pid, "path": str(env["music"])})
    assert "BPM" in t and "Hudba: click120.wav" in t
    t = call("fit_to_beats", {"project_id": pid, "beats_per_clip": 2})
    assert "Střih do rytmu" in t and "(1.00 s)" in t
    assert "Vráceno: Střih do hudby" in call("undo", {"project_id": pid})
    assert "Zopakováno" in call("redo", {"project_id": pid})
    t = call("add_to_collection", {"collection_name": "Nejlepší", "items": [{"media_id": ids["action"], "in_sec": 2, "out_sec": 5}]})
    assert "Nejlepší" in t
    assert "Nejlepší" in call("list_collections", {})
    cid = next(x["id"] for x in c.get("/api/collections").json()["collections"] if x["name"] == "Nejlepší")
    assert "in_sec=2.0" in call("get_collection", {"collection_id": cid})
    assert "event_id=" in call("list_events", {})
    assert "kvalita" in call("get_media", {"media_id": ids["shaky"]})


def test_clap_feats_handles_pooler_output_tensor_object(monkeypatch, tmp_path):
    import contextlib
    import sys
    import types
    from findex.analysis import ClapAudioEncoder
    from findex.config import FindexConfig

    class _Tensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def __bool__(self):
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

        def to(self, _dev):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _Output:
        def __init__(self, pool):
            self.pooler_output = pool

        def __getitem__(self, idx):
            raise AssertionError("fallback out[0] should not be touched when pooler_output is not None")

    fake_torch = types.SimpleNamespace(Tensor=_Tensor, inference_mode=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    enc = ClapAudioEncoder(FindexConfig(data_dir=str(tmp_path / "data")))
    vecs = enc._feats(lambda **kw: _Output(_Tensor([[3.0, 4.0]])), {"x": _Tensor([[1.0]])})
    assert vecs.shape == (1, 2)
    assert abs(float(vecs[0, 0]) - 0.6) < 1e-5


def test_events_merge_and_survives_rebuild(tmp_path):
    from findex.config import FindexConfig
    from findex.server import create_app

    cfg = FindexConfig(data_dir=str(tmp_path / "data"), cpu_workers=1, enable_ocr=False)
    app = create_app(cfg, mock_ai=True)
    db = app.state.db
    # Dvě samostatné akce (10 dní od sebe) po 3 fotkách
    for i in range(3):
        db.upsert_media({
            "rel_path": f"a_{i}.jpg", "filename": f"a_{i}.jpg", "folder": "vylet",
            "media_type": "photo", "file_size": 100, "mtime": 1.0, "status": "ok",
            "taken_at": f"2025-07-01 1{i}:00:00", "city": "Praha", "country": "Česko", "country_code": "CZ",
        })
    for i in range(3):
        db.upsert_media({
            "rel_path": f"b_{i}.jpg", "filename": f"b_{i}.jpg", "folder": "vylet",
            "media_type": "photo", "file_size": 100, "mtime": 1.0, "status": "ok",
            "taken_at": f"2025-07-12 1{i}:00:00", "city": "Brno", "country": "Česko", "country_code": "CZ",
        })

    c = TestClient(app)
    evs = c.post("/api/events/rebuild").json()["events"]
    assert len(evs) == 2

    res = c.post(
        "/api/events/merge",
        json={"target_id": evs[0]["id"], "source_ids": [evs[1]["id"]], "name": "Celý letní sraz"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["merged_count"] == 1
    assert len(body["events"]) == 1
    ev = body["event"]
    assert ev["name"] == "Celý letní sraz"
    assert ev["media_count"] == 6
    assert ev["manual_merged"] is True
    assert ev["date_range"] == "1.–12. 7. 2025"

    # Přepočet akcí po další indexaci nesmí ručně sloučenou akci znovu roztrhnout
    evs_after = c.post("/api/events/rebuild").json()["events"]
    assert len(evs_after) == 1
    assert evs_after[0]["id"] == ev["id"]
    assert evs_after[0]["name"] == "Celý letní sraz"
    assert evs_after[0]["media_count"] == 6


def test_events_dismiss_survives_rebuild_and_restore(tmp_path):
    from findex.config import FindexConfig
    from findex.server import create_app

    cfg = FindexConfig(data_dir=str(tmp_path / "data"), cpu_workers=1, enable_ocr=False)
    app = create_app(cfg, mock_ai=True)
    db = app.state.db
    ids_a = []
    for i in range(3):
        ids_a.append(db.upsert_media({
            "rel_path": f"a_{i}.jpg", "filename": f"a_{i}.jpg", "folder": "nahodne",
            "media_type": "photo", "file_size": 100, "mtime": 1.0, "status": "ok",
            "taken_at": f"2025-07-01 1{i}:00:00", "city": "Praha", "country": "Česko", "country_code": "CZ",
        }))
    for i in range(3):
        db.upsert_media({
            "rel_path": f"b_{i}.jpg", "filename": f"b_{i}.jpg", "folder": "vylet",
            "media_type": "photo", "file_size": 100, "mtime": 1.0, "status": "ok",
            "taken_at": f"2025-07-12 1{i}:00:00", "city": "Brno", "country": "Česko", "country_code": "CZ",
        })

    c = TestClient(app)
    evs = c.post("/api/events/rebuild").json()["events"]
    assert len(evs) == 2
    target_ev = next(e for e in evs if e["city"] == "Praha")
    eid = target_ev["id"]

    # Zrušit akci -> zmizí ze seznamu akcí, média zůstanou v archivu bez vazby na akci
    res = c.delete(f"/api/events/{eid}")
    assert res.status_code == 200
    body = res.json()
    assert len(body["events"]) == 1
    assert len(body["dismissed"]) == 1 and body["dismissed"][0]["id"] == eid
    assert c.get(f"/api/events/{eid}").status_code == 404
    assert c.get("/api/events/dismissed").json()["events"][0]["id"] == eid
    assert db._get_conn().execute("SELECT COUNT(*) FROM media_files").fetchone()[0] == 6
    assert db._get_conn().execute("SELECT COUNT(*) FROM event_media WHERE event_id = ?", (eid,)).fetchone()[0] == 0
    assert c.get(f"/api/media/{ids_a[0]}").json()["event"] is None

    # Přepočet akcí nesmí zrušenou akci znovu vytvořit
    rebuilt = c.post("/api/events/rebuild").json()
    assert len(rebuilt["events"]) == 1
    assert len(c.get("/api/events/dismissed").json()["events"]) == 1

    # Obnovení zrušené akce ji vrátí zpět i pro další přepočty
    restored = c.post(f"/api/events/{eid}/restore")
    assert restored.status_code == 200
    assert len(restored.json()["events"]) == 2
    assert len(restored.json()["dismissed"]) == 0
    assert c.get(f"/api/media/{ids_a[0]}").json()["event"]["id"] == eid
    rebuilt2 = c.post("/api/events/rebuild").json()
    assert len(rebuilt2["events"]) == 2
