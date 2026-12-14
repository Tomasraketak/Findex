"""
Komplexní testy pro Fázi 1–3 střihového studia + MCP připojení z GUI + 2–3× vertikální split-screen v landscape videu.
"""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import time
import wave
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.env_check import find_ffmpeg_executable
from findex.mcp_server import FindexClient, FindexMCP
from findex.server import create_app


def _make_solid_video(path: Path, width: int, height: int, rgb: tuple[int, int, int], sec: float = 3.0, fps: int = 25) -> None:
    """Vytvoří krátké testovací MP4 s daným rozlišením, barvou a tichým/tónovým zvukem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("mpeg4", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=48000)
        astream.layout = "stereo"
        arr = np.full((height, width, 3), rgb, dtype=np.uint8)
        for i in range(int(round(sec * fps))):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        # Krátký audio signál (440 Hz sinus)
        total_samples = int(round(sec * 48000))
        chunk = 1024
        for pos in range(0, total_samples, chunk):
            n = min(chunk, total_samples - pos)
            t = (np.arange(n) + pos) / 48000.0
            sig = (np.sin(2 * math.pi * 440.0 * t) * 0.15).astype(np.float32)
            stereo = np.stack([sig, sig], axis=0)
            aframe = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
            aframe.sample_rate = 48000
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)


def _make_wav(path: Path, sec: float = 4.0, freq: float = 300.0, amp: float = 0.4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 22050
    n = int(sr * sec)
    t = np.arange(n) / sr
    # Přidej zřetelný rytmus (120 BPM) aby prošla i analýza hudby
    env = np.where((t % 0.5) < 0.08, 1.0, 0.25)
    samples = (np.sin(2 * math.pi * freq * t) * env * amp * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


@pytest.fixture(scope="module")
def studio_env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        # 3 výrazně barevná VERTIKÁLNÍ (9:16) videa pro test 2× a 3× split-screenu v 16:9 landscape
        _make_solid_video(arch / "v_red.mp4", 360, 640, (220, 40, 40), sec=3.0)
        _make_solid_video(arch / "v_green.mp4", 360, 640, (40, 210, 60), sec=3.0)
        _make_solid_video(arch / "v_blue.mp4", 360, 640, (45, 90, 230), sec=3.0)
        # 1 horizontální video + 1 fotka (pro Ken Burns)
        _make_solid_video(arch / "h_gold.mp4", 640, 360, (230, 180, 40), sec=4.0)
        Image.new("RGB", (800, 600), (140, 60, 200)).save(arch / "foto.jpg")

        music_wav = tmp / "hudba.wav"
        vo_wav = tmp / "dabing.wav"
        _make_wav(music_wav, sec=8.0, freq=220.0, amp=0.5)
        _make_wav(vo_wav, sec=3.5, freq=520.0, amp=0.6)

        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        cfg.save(tmp / "config.json")
        app = create_app(cfg, mock_ai=True)
        client = TestClient(app)
        client.post("/api/index/start", json={"with_post": False})
        t0 = time.time()
        while client.get("/api/index/status").json()["running"] and time.time() - t0 < 120:
            time.sleep(0.15)
        items = client.get("/api/search", params={"limit": 50}).json()["items"]
        ids = {it["filename"]: it["id"] for it in items}
        assert len(ids) == 5, ids

        def requester(method, path, params, body, timeout):
            r = client.request(method, path, params=params, json=body)
            return r.status_code, r.headers.get("content-type", ""), r.content

        mcp = FindexMCP(FindexClient("http://findex.test", requester=requester))
        yield {
            "app": app,
            "client": client,
            "mcp": mcp,
            "ids": ids,
            "tmp": tmp,
            "music_wav": music_wav,
            "vo_wav": vo_wav,
        }


def _mcp_call(mcp: FindexMCP, name: str, args: dict | None = None) -> dict:
    reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})
    assert reply is not None and "result" in reply, reply
    return reply["result"]


def _mcp_text(res: dict) -> str:
    return "\n".join(c["text"] for c in res["content"] if c["type"] == "text")


def test_mcp_gui_status_and_setup(studio_env, monkeypatch, tmp_path):
    """Test GUI endpointů /api/mcp/status a /api/mcp/setup (jednoklikové připojení jako mcp_pripojit.bat)."""
    from findex import mcp_setup

    fake_ag = tmp_path / ".gemini" / "antigravity" / "mcp_config.json"
    fake_ag.parent.mkdir(parents=True)
    fake_cd = tmp_path / "Claude" / "claude_desktop_config.json"
    monkeypatch.setattr(mcp_setup, "antigravity_config_path", lambda: fake_ag)
    monkeypatch.setattr(mcp_setup, "claude_desktop_config_path", lambda: fake_cd)
    monkeypatch.setattr(mcp_setup.shutil, "which", lambda _cmd: None)

    c = studio_env["client"]
    st = c.get("/api/mcp/status").json()
    assert st["server_name"] == "findex"
    assert '"findex"' in st["config_snippet"]
    assert st["antigravity"]["dir_exists"] is True
    assert st["antigravity"]["configured"] is False

    res = c.post("/api/mcp/setup", json={"targets": ["antigravity", "claude_code"]}).json()
    assert res["ok"] is True
    assert fake_ag.is_file()
    saved = json.loads(fake_ag.read_text(encoding="utf-8"))
    assert "findex" in saved["mcpServers"]
    assert res["status"]["antigravity"]["configured"] is True
    assert res["status"]["antigravity"]["matches_current"] is True


def test_landscape_3x_and_2x_vertical_split_screen_render(studio_env):
    """
    Hlavní požadavek: v landscape (16:9) videu dát 3 (a 2) vertikální videa vedle sebe,
    ověřit storyboard, finální render FFmpegem i skutečné barvy v levém/středním/pravém panelu!
    """
    if not find_ffmpeg_executable():
        pytest.skip("ffmpeg není k dispozici")

    c, mcp, ids = studio_env["client"], studio_env["mcp"], studio_env["ids"]
    pid = c.post("/api/projects", json={"name": "Landscape ze 3 vertikálních"}).json()["project"]["id"]

    # 1. Nastavit 16:9 landscape přes MCP configure_project
    cfg_res = _mcp_call(mcp, "configure_project", {
        "project_id": pid,
        "aspect_ratio": "16:9",
        "fps": 25,
        "split_gap": 8,
        "split_bg": "#0b0d14",
    })
    assert not cfg_res["isError"], _mcp_text(cfg_res)

    # 2. Přidat 3 vertikální videa a sloučit je přes combine_split_clips do jednoho 3× split-screen slotu
    add_res = _mcp_call(mcp, "add_clips", {
        "project_id": pid,
        "clips": [
            {"media_id": ids["v_red.mp4"], "in_sec": 0.0, "out_sec": 2.0},
            {"media_id": ids["v_green.mp4"], "in_sec": 0.0, "out_sec": 2.0},
            {"media_id": ids["v_blue.mp4"], "in_sec": 0.0, "out_sec": 2.0},
        ],
    })
    assert not add_res["isError"], _mcp_text(add_res)
    proj = c.get(f"/api/projects/{pid}").json()["project"]
    item_ids = [it["id"] for it in proj["items"]]
    assert len(item_ids) == 3

    comb = _mcp_call(mcp, "combine_split_clips", {"project_id": pid, "item_ids": item_ids})
    assert not comb["isError"], _mcp_text(comb)
    assert "VEDLE SEBE 3×" in _mcp_text(comb)

    # 3. Přidat i 2× split-screen slot přímo přes add_clips s `panels` + xfade přechod
    add2 = _mcp_call(mcp, "add_clips", {
        "project_id": pid,
        "clips": [{
            "media_id": ids["v_blue.mp4"],
            "in_sec": 0.0,
            "out_sec": 2.0,
            "effects": {"transition": "fade", "transition_sec": 0.4},
            "panels": [{"media_id": ids["v_red.mp4"], "in_sec": 0.0, "out_sec": 2.0}],
        }],
    })
    assert not add2["isError"], _mcp_text(add2)
    assert "VEDLE SEBE 2×" in _mcp_text(add2)

    # 4. Storyboard vrací platný obrázek s kompozicí vedle sebe
    vp = _mcp_call(mcp, "view_project", {"project_id": pid, "frames_per_clip": 2})
    assert not vp["isError"]
    assert any(x["type"] == "image" for x in vp["content"])

    # 5. Finální render přes MCP render_video (360p pro rychlý test, ale přes plnou final pipeline)
    ren = _mcp_call(mcp, "render_video", {"project_id": pid, "height": 360, "subtitles": False})
    assert not ren["isError"], _mcp_text(ren)
    txt = _mcp_text(ren)
    assert "Finální video hotové:" in txt and "split-screen: 2" in txt
    mp4 = Path(txt.split("Finální video hotové: ")[1].splitlines()[0])
    assert mp4.is_file()

    # Ověř rozlišení 16:9 (640×360), délku (2 + 2 - 0.4 = 3.6 s) a barvy 3 panelů v čase 0.5 s (červená | zelená | modrá)!
    with av.open(str(mp4)) as container:
        v = container.streams.video[0]
        assert v.width == 640 and v.height == 360
        dur = float(container.duration) / av.time_base
        assert abs(dur - 3.6) < 0.35, dur
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    mid_slot1 = frames[min(12, len(frames) - 1)]
    y = mid_slot1.shape[0] // 2
    left_px = mid_slot1[y, mid_slot1.shape[1] // 6]
    center_px = mid_slot1[y, mid_slot1.shape[1] // 2]
    right_px = mid_slot1[y, (mid_slot1.shape[1] * 5) // 6]
    # Levý panel červený (R > G, B), střední zelený (G > R, B), pravý modrý (B > R, G)
    assert int(left_px[0]) > int(left_px[1]) + 80 and int(left_px[0]) > int(left_px[2]) + 80, left_px
    assert int(center_px[1]) > int(center_px[0]) + 80 and int(center_px[1]) > int(center_px[2]) + 80, center_px
    assert int(right_px[2]) > int(right_px[0]) + 80 and int(right_px[2]) > int(right_px[1]) + 80, right_px

    # 6. Rozdělit split-screen zpět + Undo vrátí zpět na 3×
    first_id = c.get(f"/api/projects/{pid}").json()["project"]["items"][0]["id"]
    unsp = _mcp_call(mcp, "unsplit_clip", {"item_id": first_id})
    assert not unsp["isError"]
    assert len(c.get(f"/api/projects/{pid}").json()["project"]["items"]) == 4  # 3 rozdělené + 1 (2×)
    undo_res = _mcp_call(mcp, "undo", {"project_id": pid})
    assert not undo_res["isError"]
    assert len(c.get(f"/api/projects/{pid}").json()["project"]["items"]) == 2


def test_reels_full_pipeline_voiceover_ducking_texts_effects_ken_burns(studio_env):
    """
    Celý Reels 9:16 workflow: formát 9:16, rychlost 2×, barevný preset, Ken Burns na fotce,
    přechod slideleft, hudba + dabing s auto-duckingem, textové vrstvy, Reels titulky z dabingu a finální render.
    """
    if not find_ffmpeg_executable():
        pytest.skip("ffmpeg není k dispozici")

    c, mcp, ids = studio_env["client"], studio_env["mcp"], studio_env["ids"]
    pid = c.post("/api/projects", json={"name": "Raketa Reels 9:16"}).json()["project"]["id"]

    # Nastavení 9:16 Reels + karaoke titulky + ducking
    r = c.patch(f"/api/projects/{pid}/settings", json={
        "aspect_ratio": "9:16",
        "fps": 30,
        "fit_mode": "cover",
        "subtitle_style": "karaoke",
        "subtitle_source": "voiceover",
        "music_ducking_db": -14.0,
    })
    assert r.status_code == 200

    # Přidat horizontální video (zrychlené 2×, barevný filtr vivid) + fotku (Ken Burns zoom_in + slideleft přechod)
    r = c.post(f"/api/projects/{pid}/items", json={"items": [
        {
            "media_id": ids["h_gold.mp4"],
            "in_sec": 0.0,
            "out_sec": 4.0,
            "effects": {"speed": 2.0, "color_preset": "vivid", "transition": "fadeblack", "transition_sec": 0.3},
        },
        {
            "media_id": ids["foto.jpg"],
            "in_sec": 0.0,
            "out_sec": 2.2,
            "effects": {"ken_burns": "zoom_in", "transition": "slideleft", "transition_sec": 0.35},
        },
    ]})
    assert r.status_code == 200
    proj = r.json()["project"]
    # 4.0s / 2.0 = 2.0s + 2.2s - 0.35s overlap = 3.85s
    assert proj["items"][0]["length_sec"] == pytest.approx(2.0, abs=0.02)
    assert proj["total_sec"] == pytest.approx(3.85, abs=0.05)

    # Přidat textový nadpis přes MCP
    t_res = _mcp_call(mcp, "add_text", {
        "project_id": pid,
        "text": "START RAKETY!",
        "start_sec": 0.2,
        "end_sec": 2.5,
        "position": "top",
        "style": "pill",
        "color": "#FFE135",
    })
    assert not t_res["isError"], _mcp_text(t_res)

    # Přidat hudbu + dabing s časovaným přepisem (simuluje Whisper přepis dabingu)
    m_res = c.post(f"/api/projects/{pid}/music", json={"path": str(studio_env["music_wav"]), "audio_mode": "mix"})
    assert m_res.status_code == 200
    vo_res = c.post(f"/api/projects/{pid}/voiceovers", json={
        "path": str(studio_env["vo_wav"]),
        "start_sec": 0.1,
        "volume": 1.2,
        "transcribe": False,
        "transcript": [
            {"start": 0.0, "end": 1.6, "text": "Dnes jsme odpálili raketu"},
            {"start": 1.7, "end": 3.2, "text": "a letěla přes tři kilometry!"},
        ],
    })
    assert vo_res.status_code == 200
    vo_id = vo_res.json()["voiceover"]["id"]
    assert c.get(f"/api/projects/{pid}/voiceovers/{vo_id}/file").status_code == 200

    # Ověřit, že SRT titulky berou přepis z dabingu
    srt = c.get(f"/api/projects/{pid}/subtitles.srt").text
    assert "Dnes jsme odpálili raketu" in srt

    # Finální render 9:16 (v 360px šířce pro rychlý běh testu → 360×640)
    res = c.post(f"/api/projects/{pid}/render", params={
        "height": 360,
        "subtitles": True,
        "music": True,
        "voiceover": True,
        "overlays": True,
        "wait": True,
    })
    assert res.status_code == 200, res.text
    info = res.json()
    assert info["height"] > info["width"]  # 9:16 vertikální!
    assert info["voiceovers"] == 1 and info["ducking"] is True
    assert info["overlays"] == 1
    assert info["subtitles"] == "vypálené"
    assert c.get(f"/api/projects/{pid}/render.mp4").status_code == 200

    with av.open(info["path"]) as container:
        v = container.streams.video[0]
        assert v.height > v.width and container.streams.audio
        dur = float(container.duration) / av.time_base
        assert abs(dur - 3.85) < 0.45, dur
