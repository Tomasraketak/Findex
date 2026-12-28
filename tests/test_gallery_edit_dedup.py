"""Testy ochrany proti duplicitnímu přidávání do střihu z Galerie a duplikování na záložce Střih."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.server import create_app


def _make_video(path: Path, color: tuple[int, int, int], *, width: int = 320, height: int = 240, fps: int = 10, seconds: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = color
        for i in range(fps * seconds):
            frame_arr = arr.copy()
            frame_arr[0:8, 0:8, 0] = (i * 7) % 256
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame_arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(scope="module")
def edit_env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        _make_video(arch / "rakety" / "start.mp4", (200, 40, 40), seconds=6)
        _make_video(arch / "vylet" / "more.mp4", (40, 120, 220), seconds=6)
        _make_video(arch / "mobil" / "reels.mp4", (40, 200, 90), width=192, height=320, fps=30, seconds=3)
        Image.new("RGB", (640, 480), (205, 42, 38)).save(arch / "cervena.jpg")
        Image.new("RGB", (640, 480), (38, 120, 205)).save(arch / "modra.jpg")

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
        assert len(ids) == 5, ids
        yield {"client": client, "ids": ids}


def test_skip_existing_dedup_photos_videos_shots_and_split_panels(edit_env):
    c = edit_env["client"]
    ids = edit_env["ids"]
    p = c.post("/api/projects", json={"name": "Bez duplicit"}).json()["project"]
    pid = p["id"]

    # 1) Fotka: první přidání projde, druhé (i ve stejné dávce) se přeskočí
    r1 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["cervena.jpg"]}, {"media_id": ids["cervena.jpg"]}],
    }).json()
    assert len(r1["added"]) == 1 and r1["skipped"] == 1
    assert len(r1["project"]["items"]) == 1
    photo_item_id = r1["added"][0]

    # Změna délky fotky na Střihu nesmí způsobit, že ji Galerie přidá podruhé
    assert c.patch(f"/api/clip-items/{photo_item_id}", json={"in_sec": 0.0, "out_sec": 5.0}).status_code == 200
    hist_before = c.get(f"/api/projects/{pid}").json()["project"]["history"]
    r2 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["cervena.jpg"]}],
    }).json()
    assert r2["added"] == [] and r2["skipped"] == 1
    assert len(r2["project"]["items"]) == 1
    # Přeskočený požadavek nezanechá prázdný krok v Undo historii
    assert r2["project"]["history"] == hist_before

    # 2) Celé video z Galerie (bez in_sec/out_sec): přidá se jen jednou i po oříznutí na Střihu
    r3 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["start.mp4"]}],
    }).json()
    assert len(r3["added"]) == 1 and r3["skipped"] == 0
    vid_item_id = r3["added"][0]
    assert c.patch(f"/api/clip-items/{vid_item_id}", json={"in_sec": 1.0, "out_sec": 4.0}).status_code == 200
    r4 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["start.mp4"]}],
    }).json()
    assert r4["added"] == [] and r4["skipped"] == 1

    # 3) Konkrétní záběry z videa: dva různé úseky projdou, stejný úsek (v toleranci) se přeskočí
    r5 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["more.mp4"], "in_sec": 0.5, "out_sec": 2.5}],
    }).json()
    assert len(r5["added"]) == 1 and r5["skipped"] == 0
    r6 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["more.mp4"], "in_sec": 0.6, "out_sec": 2.4}],
    }).json()
    assert r6["added"] == [] and r6["skipped"] == 1
    r7 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["more.mp4"], "in_sec": 3.0, "out_sec": 5.5}],
    }).json()
    assert len(r7["added"]) == 1 and r7["skipped"] == 0

    # 4) Split-screen panel: médium vložené v effects.panels se také pozná jako už přidané
    r8 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["reels.mp4"]}],
    }).json()
    reels_item_id = r8["added"][0]
    comb = c.post(f"/api/projects/{pid}/split-combine", json={"item_ids": [vid_item_id, reels_item_id]})
    assert comb.status_code == 200
    r9 = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["reels.mp4"]}],
    }).json()
    assert r9["added"] == [] and r9["skipped"] == 1

    # 5) Smíšená dávka (nová fotka + už přidaná fotka): přidá se jen nová
    r_mix = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["cervena.jpg"]}, {"media_id": ids["modra.jpg"]}],
    }).json()
    assert len(r_mix["added"]) == 1 and r_mix["skipped"] == 1

    # 6) Odebrání ze střihu umožní položku znovu přidat z Galerie
    modra_clip_id = r_mix["added"][0]
    assert c.delete(f"/api/clip-items/{modra_clip_id}").status_code == 200
    r_readd = c.post(f"/api/projects/{pid}/items", json={
        "skip_existing": True,
        "items": [{"media_id": ids["modra.jpg"]}],
    }).json()
    assert len(r_readd["added"]) == 1 and r_readd["skipped"] == 0

    # 7) Duplikování na záložce Střih (/duplicate) vytvoří kopii v projektu
    before_count = len(r_readd["project"]["items"])
    dup = c.post(f"/api/clip-items/{photo_item_id}/duplicate")
    assert dup.status_code == 200 and dup.json()["item_id"]
    after_items = c.get(f"/api/projects/{pid}").json()["project"]["items"]
    assert len(after_items) == before_count + 1
    assert sum(1 for it in after_items if it["media_id"] == ids["cervena.jpg"]) == 2

    # 8) Výchozí skip_existing=False zachovává zpětnou kompatibilitu
    r_def = c.post(f"/api/projects/{pid}/items", json={"items": [{"media_id": ids["cervena.jpg"]}]}).json()
    assert len(r_def["added"]) == 1 and r_def["skipped"] == 0

    assert c.delete(f"/api/projects/{pid}").status_code == 200
