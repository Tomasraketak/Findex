"""Učení vlastních předmětů: klasifikátor, kalibrace prahů a simulace odpovědí uživatele."""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from findex.config import FindexConfig
from findex.object_learning import (
    Group,
    augment_positive_crops,
    calibrate_thresholds,
    classifier_weight,
    cross_validated_scores,
    fuse_scores,
    knn_scores,
    train_probe,
)
from findex.server import create_app


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_probe_learns_the_difference_knn_cannot_see():
    rng = np.random.default_rng(0)
    d = 40
    base = _unit(rng.normal(size=d))
    # předmět a podobná věc se liší jen v jednom rozměru s malým rozptylem
    pos = _unit(base + 0.02 * rng.normal(size=(20, d)) + np.eye(d)[7] * 0.06)
    decoy = _unit(base + 0.02 * rng.normal(size=(20, d)) - np.eye(d)[7] * 0.06)
    bg = _unit(rng.normal(size=(400, d)))
    probe = train_probe(pos[:10], decoy[:5], bg)
    assert probe is not None
    p_pos, p_dec = probe.predict(pos[10:]), probe.predict(decoy[5:])
    assert p_pos.mean() > 0.8 and p_dec.mean() < 0.45 and p_pos.min() > p_dec.mean()
    # k-NN je vidí skoro stejně; klasifikátor jen snižuje (nikdy nezvýší) skóre
    k = knn_scores(decoy[5:], pos[:10], None)
    fused = fuse_scores(k, p_dec, classifier_weight(5, 3))
    assert np.all(fused <= k + 1e-6) and fused.mean() < k.mean() - 0.05


def test_classifier_waits_for_first_rejection():
    assert classifier_weight(3, 0) == 0.0
    assert 0.3 <= classifier_weight(3, 1) <= classifier_weight(10, 10) <= 0.65


def test_calibration_uses_answers():
    t_auto, t_rev, w = calibrate_thresholds(0.80, 0.70, [0.9, 0.92, 0.95, 0.97], [0.6, 0.62, 0.85], 0)
    assert w > 0 and t_rev < t_auto
    assert t_auto > 0.80  # odmítnuté místo se skóre 0.85 posune jistý práh nahoru
    assert calibrate_thresholds(0.8, 0.7, [0.9], [0.6], 0)[2] == 0.0  # málo odpovědí = beze změny
    strict = calibrate_thresholds(0.80, 0.70, [0.9, 0.92, 0.95, 0.97], [0.6, 0.62, 0.85], -2)
    loose = calibrate_thresholds(0.80, 0.70, [0.9, 0.92, 0.95, 0.97], [0.6, 0.62, 0.85], 2)
    assert strict[0] >= loose[0] and strict[1] >= loose[1]


def test_cross_validation_keeps_units_apart():
    rng = np.random.default_rng(1)
    groups = [Group(f"m{i}", 1, _unit(rng.normal(size=(3, 8)) + 3)) for i in range(4)]
    groups += [Group(f"n{i}", 0, _unit(rng.normal(size=(3, 8)) - 3)) for i in range(4)]
    ps, ns = cross_validated_scores(groups, _unit(rng.normal(size=(100, 8))))
    assert len(ps) == 4 and len(ns) == 4 and min(ps) > max(ns)


def test_augmentations_keep_size():
    im = Image.new("RGB", (256, 256), (10, 200, 30))
    ImageDraw.Draw(im).rectangle([60, 20, 190, 240], fill=(220, 20, 30))
    aug = augment_positive_crops(im)
    assert len(aug) >= 5 and all(a.size == im.size for a in aug)


# --- Simulace: raketa (vodorovné pruhy) vs. stejně barevné trubky se svislými pruhy ---


def tex_encode(crops):
    """Barvy (97 %) + směr hran (3 %): podobnosti skoro nerozliší raketu od trubky, učení ano."""
    out = []
    for c in crops:
        a = np.asarray(c.convert("RGB").resize((64, 64)), dtype=np.int32)
        q = a // 64
        h = np.sqrt(np.bincount((q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]).ravel(), minlength=64).astype(np.float32))
        h /= np.linalg.norm(h) + 1e-9
        gy, gx = np.gradient(a.mean(axis=2).astype(np.float32))
        mag = np.hypot(gx, gy)
        b = np.minimum(7, ((np.arctan2(gy, gx) % np.pi) / np.pi * 8).astype(int))
        o = np.concatenate([
            np.bincount(b[y:y + 32, x:x + 32].ravel(), weights=mag[y:y + 32, x:x + 32].ravel(), minlength=8)
            for y in (0, 32) for x in (0, 32)
        ])
        o = np.sqrt(o.astype(np.float32))
        o /= np.linalg.norm(o) + 1e-9
        out.append(np.concatenate([h * np.sqrt(0.97), o * np.sqrt(0.03)]))
    return np.vstack(out).astype(np.float32)


def _striped(size: int, vertical: bool) -> Image.Image:
    im = Image.new("RGB", (size, size * 3), (240, 240, 240))
    d = ImageDraw.Draw(im)
    if vertical:
        for i in range(0, size, max(4, size // 5)):
            d.rectangle([i, 0, i + max(2, size // 10), size * 3], fill=(220, 20, 30))
    else:
        for i in range(0, size * 3, max(4, size // 3)):
            d.rectangle([0, i, size, i + max(2, size // 6)], fill=(220, 20, 30))
    return im


def _build(root: Path, n: int = 36):
    rng = random.Random(3)
    truth, decoys, teach = set(), set(), None
    for i in range(n):
        w, hh = 900, 700
        base = (rng.randint(40, 120), rng.randint(120, 200), rng.randint(40, 120))
        im = Image.new("RGB", (w, hh), base)
        d = ImageDraw.Draw(im)
        for _ in range(12):
            x, y = rng.randint(0, w), rng.randint(0, hh)
            d.ellipse([x, y, x + 120, y + 90], fill=tuple(max(0, c - 30) for c in base))
        if i % 3 in (0, 1):
            s = rng.randint(50, 90)
            x, y = rng.randint(0, w - s), rng.randint(0, hh - 3 * s)
            im.paste(_striped(s, vertical=(i % 3 == 1)), (x, y))
            name = f"p{i:02d}.jpg"
            (truth if i % 3 == 0 else decoys).add(name)
            if i % 3 == 0 and teach is None:
                teach = (name, [x / w, y / hh, (x + s) / w, (y + 3 * s) / hh])
        im.save(root / f"p{i:02d}.jpg", quality=92)
    return truth, decoys, teach


def _wait(client: TestClient, url: str) -> None:
    t0 = time.time()
    while time.time() - t0 < 300:
        if not client.get(url).json()["running"]:
            return
        time.sleep(0.1)
    raise AssertionError(url)


def test_answers_teach_the_object_apart_from_lookalikes():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "a"
        arch.mkdir()
        truth, decoys, (tf, tb) = _build(arch)
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "d"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        app.state.custom_engine.encode = tex_encode
        c = TestClient(app)
        c.post("/api/index/start", json={"with_post": False})
        _wait(c, "/api/index/status")
        mid = {it["filename"]: it["id"] for it in c.get("/api/search", params={"limit": 200}).json()["items"]}
        oid = c.post("/api/custom-objects/examples", json={"media_id": mid[tf], "bbox": tb, "name": "Raketa"}).json()["id"]
        _wait(c, "/api/custom-objects/status")

        for _ in range(3):  # tři kola: uživatel odpoví na 5 nejistých míst, pak se hledá znovu
            queue = c.get(f"/api/custom-objects/{oid}/matches", params={"status": "learn", "limit": 5}).json()["items"]
            for m in queue:
                dec = "confirmed" if m["filename"] in truth else "rejected"
                c.post(f"/api/custom-objects/matches/{m['id']}/decision", json={"decision": dec})
            c.post("/api/custom-objects/scan", json={"object_ids": [oid]})
            _wait(c, "/api/custom-objects/status")

        found = {m["filename"] for m in c.get(f"/api/custom-objects/{oid}/matches", params={"status": "found", "limit": 200}).json()["items"]}
        assert not (found & decoys), sorted(found & decoys)
        assert len(found & truth) >= 10, sorted(found & truth)
        learning = c.get(f"/api/custom-objects/{oid}").json()["learning"]
        assert learning["classifier"] and learning["calibrated"] and learning["negatives"] >= 2


def test_hybrid_features_and_fallback(monkeypatch):
    from findex import hf_models

    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(archive_root=t, data_dir=str(Path(t) / "d"))
        app = create_app(cfg, mock_ai=True)
        eng = app.state.custom_engine
        crops = [Image.new("RGB", (256, 256), (200, 30, 30)), Image.new("RGB", (256, 256), (30, 30, 200))]

        class FakeInstance:
            is_loaded = True

            def load(self):
                pass

            def unload(self):
                pass

            def encode_images(self, imgs):
                return np.tile(np.eye(16)[0], (len(imgs), 1)).astype(np.float32)

        eng.use_instance = True
        eng._instance = FakeInstance()
        v = eng.encode(crops)
        assert v.shape == (2, 64 + 16) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert "+" in eng.model_name and eng.hybrid
        sig = eng.siglip_part(v, 64)
        assert sig.shape == (2, 64) and np.allclose(np.linalg.norm(sig, axis=1), 1.0, atol=1e-5)

        # DINOv2 nejde načíst (offline bez cache) -> pokračuje se jen se SigLIP 2
        class Broken:
            def __init__(self, *_a, **_k):
                pass

            def load(self):
                raise hf_models.ModelUnavailableError("offline")

        monkeypatch.setattr(hf_models, "InstanceEncoder", Broken)
        eng._instance = None
        eng._instance_failed = False
        v2 = eng.encode(crops)
        assert v2.shape == (2, 64) and not eng.hybrid and eng.instance_error
