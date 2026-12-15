"""Vlastní předměty: naučení z označení, hledání v archivu, potvrzení/odmítnutí, oprava YOLO štítků."""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from findex.config import FindexConfig
from findex.custom_objects import (
    compute_thresholds,
    grid_regions_px,
    normalize_bbox,
    square_box_px,
)
from findex.server import create_app


def hist_encode(crops):
    """Testovací enkodér (barevný histogram) — na rozdíl od 64D mocku rozliší předměty."""
    out = []
    for c in crops:
        a = np.asarray(c.convert("RGB").resize((64, 64)), dtype=np.int32) // 64
        idx = a[..., 0] * 16 + a[..., 1] * 4 + a[..., 2]
        h = np.sqrt(np.bincount(idx.ravel(), minlength=64).astype(np.float32))
        out.append(h / np.linalg.norm(h))
    return np.vstack(out)


def _rocket(size: int) -> Image.Image:
    im = Image.new("RGB", (size, size * 3), (240, 240, 240))
    d = ImageDraw.Draw(im)
    for i in range(0, size * 3, max(4, size // 3)):
        d.rectangle([0, i, size, i + max(2, size // 6)], fill=(220, 20, 30))
    return im


def _build_archive(root: Path):
    rng = random.Random(7)
    truth, teach = set(), None
    for i in range(16):
        w, h = 900, 700
        base = (rng.randint(40, 120), rng.randint(120, 200), rng.randint(40, 120))  # zelené pozadí
        im = Image.new("RGB", (w, h), base)
        d = ImageDraw.Draw(im)
        for _ in range(12):
            x, y = rng.randint(0, w), rng.randint(0, h)
            d.ellipse([x, y, x + 120, y + 90], fill=tuple(max(0, c - 30) for c in base))
        if i % 3 == 0:
            s = rng.randint(50, 90)
            x, y = rng.randint(0, w - s), rng.randint(0, h - 3 * s)
            im.paste(_rocket(s), (x, y))
            truth.add(f"p{i:02d}.jpg")
            if teach is None:
                teach = (f"p{i:02d}.jpg", [x / w, y / h, (x + s) / w, (y + 3 * s) / h])
        im.save(root / f"p{i:02d}.jpg", quality=92)
    # Fotka, kde (mock) YOLO uvidí „auto“ — ve skutečnosti je to můj červený předmět
    red = Image.new("RGB", (800, 600), (200, 30, 30))
    ImageDraw.Draw(red).rectangle([150, 220, 650, 470], fill=(250, 250, 250))
    red.save(root / "cervene.jpg", quality=92)
    return truth, teach


def _wait(client: TestClient, url: str, timeout: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(url).json()
        if not st["running"]:
            return st
        time.sleep(0.15)
    raise AssertionError(f"{url} nedoběhlo")


def _media_id(client: TestClient, filename: str) -> int:
    res = client.get("/api/search", params={"q": filename.split(".")[0], "limit": 200}).json()
    for it in res["items"]:
        if it["filename"] == filename:
            return int(it["id"])
    raise AssertionError(filename)


def _wait_learning(client, timeout: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if client.get("/api/custom-objects/status").json()["learning"]["pending"] == 0:
            return
        time.sleep(0.1)
    raise AssertionError("Učení z odpovědí nedoběhlo")


def test_geometry_helpers():
    assert normalize_bbox([0.8, 0.9, 0.2, 0.1]) == [0.2, 0.1, 0.8, 0.9]
    l, t, r, b = square_box_px([0.4, 0.4, 0.5, 0.7], 1000, 1000, 0.0)
    assert (r - l) == (b - t) == 300  # čtverec kolem delší strany
    boxes = grid_regions_px(1200, 900)
    assert boxes[0] == (0, 0, 1200, 900) and 30 <= len(boxes) <= 80
    assert all(0 <= x1 < x2 <= 1200 and 0 <= y1 < y2 <= 900 for x1, y1, x2, y2 in boxes)


def test_thresholds_are_ordered_and_follow_sensitivity():
    a_strict, r_strict = compute_thresholds(0.4, 0.05, None, -2)
    a_def, r_def = compute_thresholds(0.4, 0.05, None, 0)
    a_loose, r_loose = compute_thresholds(0.4, 0.05, None, 2)
    assert a_strict > a_def > a_loose
    assert r_strict > r_def > r_loose
    assert all(a > r for a, r in ((a_strict, r_strict), (a_def, r_def), (a_loose, r_loose)))
    # Absolutní hranice SigLIP chrání před zhroucenými statistikami
    a_floor, r_floor = compute_thresholds(0.01, 0.0, None, 0, 0.62, 0.5)
    assert a_floor >= 0.62 and r_floor >= 0.5


def test_custom_object_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        archive.mkdir()
        truth, (teach_file, teach_bbox) = _build_archive(archive)
        cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        app.state.custom_engine.encode = hist_encode
        client = TestClient(app)

        client.post("/api/index/start", json={"with_post": False})
        assert _wait(client, "/api/index/status")["stage"] == "done"

        # 1) Naučit „Moje raketa“ z jedné fotky
        mid = _media_id(client, teach_file)
        obj = client.post(
            "/api/custom-objects/examples", json={"media_id": mid, "bbox": teach_bbox, "name": "Moje raketa"}
        ).json()
        assert obj["name"] == "Moje raketa" and obj["positive_examples"] == 1 and obj["confirmed"] == 1
        assert obj["cover_rel_path"] and client.get(f"/custom-crops/{obj['cover_rel_path']}").status_code == 200
        oid = obj["id"]

        job = _wait(client, "/api/custom-objects/status")
        assert job["stage"] == "done", job
        obj = client.get(f"/api/custom-objects/{oid}").json()
        assert obj["thr_auto"] is not None and obj["scanned_units"] >= 16

        # Rakety jsou mezi nalezenými / návrhy a nejvýš seřazené (testovací enkodér je jen histogram barev)
        found = client.get(f"/api/custom-objects/{oid}/matches", params={"status": "found", "limit": 200}).json()
        review = client.get(f"/api/custom-objects/{oid}/matches", params={"status": "review", "limit": 200}).json()
        names = [m["filename"] for m in found["items"] + review["items"]]
        assert len(truth & set(names)) >= 4, (truth, names)
        ranked = [m["filename"] for m in sorted(found["items"] + review["items"], key=lambda m: -m["score"])]
        assert set(ranked[:2]) <= truth, ranked

        # 2) Hledání podle názvu i bez diakritiky / části slova
        res = client.get("/api/search", params={"q": "raketa"}).json()
        hit_names = {it["filename"] for it in res["items"]}
        assert teach_file in hit_names
        top = res["items"][0]
        assert "Můj předmět" in top["match_reasons"]
        res_f = client.get("/api/search", params={"custom_object_ids": str(oid)}).json()
        assert teach_file in {it["filename"] for it in res_f["items"]}

        # 3) Odmítnutí návrhu se naučí jako negativní příklad a z hledání zmizí
        cands = [m for m in found["items"] + review["items"] if m["decision"] is None and m["filename"] not in truth]
        if cands:
            bad = cands[0]
            obj = client.post(f"/api/custom-objects/matches/{bad['id']}/decision", json={"decision": "rejected"}).json()
            assert obj["rejected"] >= 1  # odpověď platí hned, učení běží ve frontě na pozadí
            _wait_learning(client)
            obj = client.get(f"/api/custom-objects/{oid}").json()
            assert obj["negative_examples"] >= 1 and obj["rejected"] >= 1
            res = client.get("/api/search", params={"custom_object_ids": str(oid)}).json()
            assert bad["filename"] not in {it["filename"] for it in res["items"]}
            # „Zpět“ odvolá i naučený příklad
            undone = client.post(f"/api/custom-objects/matches/{bad['id']}/decision", json={"decision": "clear"}).json()
            assert undone["negative_examples"] == obj["negative_examples"] - 1
            obj = client.post(f"/api/custom-objects/matches/{bad['id']}/decision", json={"decision": "rejected"}).json()
            _wait_learning(client)

        # 4) Lightbox ukazuje předmět s polohou
        detail = client.get(f"/api/media/{mid}").json()
        assert any(c["name"] == "Moje raketa" and len(c["bbox"]) == 4 for c in detail["custom_objects"])

        # 5) Citlivost a přejmenování
        loose = client.patch(f"/api/custom-objects/{oid}", json={"sensitivity": 2}).json()
        assert loose["thr_auto"] < obj["thr_auto"] or loose["thr_auto"] == obj["thr_auto"]
        renamed = client.patch(f"/api/custom-objects/{oid}", json={"name": "Raketa Voltino"}).json()
        assert renamed["name"] == "Raketa Voltino"
        assert teach_file in {it["filename"] for it in client.get("/api/search", params={"q": "voltino"}).json()["items"]}

        # 6) Oprava YOLO: „auto“ je ve skutečnosti můj senzor
        red_id = _media_id(client, "cervene.jpg")
        det = [d for d in client.get(f"/api/media/{red_id}").json()["detections"] if d["label_en"] == "car"][0]
        sensor = client.post(
            "/api/custom-objects/examples",
            json={"media_id": red_id, "bbox": det["bbox"], "name": "TriSense senzor", "detection_id": det["id"]},
        ).json()
        assert "auto" in sensor["mistaken_for"]
        detail = client.get(f"/api/media/{red_id}").json()
        assert all(o["label_en"] != "car" for o in detail["objects"])  # opravený štítek zmizel
        assert any(d["corrected"] for d in detail["detections"])
        # (mock vizuální hledání vrací všechno — rozhoduje, že už nejde o shodu na štítek „auto“)
        car_items = client.get("/api/search", params={"q": "auto", "mode": "all"}).json()["items"]
        red_item = next((it for it in car_items if it["filename"] == "cervene.jpg"), None)
        assert red_item is None or "Předmět" not in red_item["match_reasons"]
        assert not client.get("/api/search", params={"objects": "car"}).json()["items"] or all(
            it["filename"] != "cervene.jpg" for it in client.get("/api/search", params={"objects": "car"}).json()["items"]
        )
        assert "cervene.jpg" in {it["filename"] for it in client.get("/api/search", params={"q": "trisense"}).json()["items"]}

        # 6b) Rychlé klikání: všechny návrhy Ano/Ne najednou (paralelně) → nic nespadne a vše se doučí
        _wait(client, "/api/custom-objects/status")
        allm = []
        for st in ("review", "found", "rejected"):
            allm += client.get(f"/api/custom-objects/{oid}/matches", params={"status": st, "limit": 200}).json()["items"]
        from concurrent.futures import ThreadPoolExecutor

        def click(args):
            mm, i = args
            dec = "confirmed" if mm["filename"] in truth else "rejected"
            return client.post(f"/api/custom-objects/matches/{mm['id']}/decision", json={"decision": dec}).status_code

        with ThreadPoolExecutor(max_workers=20) as pool:
            codes = list(pool.map(click, [(mm, i) for i, mm in enumerate(allm * 2)]))  # každá shoda 2× (dvojklik)
        assert codes and set(codes) == {200}, codes
        _wait_learning(client)
        after = client.get(f"/api/custom-objects/{oid}").json()
        assert after["confirmed"] + after["rejected"] >= len({m["id"] for m in allm}) - after["auto"]
        st = client.get("/api/custom-objects/status").json()["learning"]
        assert st["pending"] == 0 and not st["recent_errors"], st

        # 7) Smazání předmětu vrátí původní stav
        _wait(client, "/api/custom-objects/status")
        assert client.delete(f"/api/custom-objects/{sensor['id']}").status_code == 200
        assert any(o["label_en"] == "car" for o in client.get(f"/api/media/{red_id}").json()["objects"])
        assert len(client.get("/api/custom-objects").json()["objects"]) == 1


def test_indexing_and_custom_scan_are_exclusive():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        app = create_app(cfg, mock_ai=True)
        jobs, cjobs = app.state.index_jobs, app.state.custom_jobs
        assert jobs.blocker() is None and cjobs.blocker() is None
        with jobs._lock:
            jobs._state["running"] = True
        assert "indexace" in cjobs.blocker().lower()
        with jobs._lock:
            jobs._state["running"] = False
