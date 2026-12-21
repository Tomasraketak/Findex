"""Hledání česky, místa, mapa, OCR, obličeje, ostrost a nápověda z auditu (prosinec 2026)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex import place_names
from findex.analysis import photo_sharpness
from findex.config import FindexConfig
from findex.czech import fold, match_coco_spans, to_english
from findex.db import FindexDB, utc_now_iso
from findex.faces import _PersonMatcher, merge_boxes
from findex.hf_models import pick_language
from findex.nl_query import QueryParser
from findex.refresh import OcrRefreshJob
from findex.server import create_app

STATIC = Path(__file__).parent.parent / "findex" / "static"


@pytest.fixture()
def cfg(tmp_path):
    arch = tmp_path / "arch"
    arch.mkdir()
    c = FindexConfig(archive_root=str(arch), data_dir=str(tmp_path / "data"), cpu_workers=1, enable_ocr=False)
    c.ensure_ssd_dirs()
    c.save(tmp_path / "config.json")
    return c


def add(db, rel, **extra):
    rec = {"rel_path": rel, "folder": "", "filename": rel, "media_type": "photo", "file_size": 1000, "mtime": 1.0,
           "status": "ok", "indexed_at": utc_now_iso(), **extra}
    with db.transaction() as conn:
        return db.upsert_media(rec, conn=conn)


# --- čeština ---

def test_czech_objects_and_translation():
    labels = lambda q: {s[2] for s in match_coco_spans(q)}  # noqa: E731
    assert labels("psi na pláži") == {"dog"}
    assert labels("fotky s kočkou a se psem") == {"cat", "dog"}
    assert labels("dogs and planes") == {"dog", "airplane"}
    for other in ("popsat plán", "čára na silnici", "hora v pláni"):  # anglická slova se neskloňují česky
        assert not labels(other) & {"airplane", "car"}, other
    en = to_english("červené auto") or ""
    assert "red" in en and "car" in en


# --- místa ---

@pytest.fixture()
def places(cfg):
    db = FindexDB(cfg.db_path)
    geo = lambda c, a, k, la, lo: dict(city=c, admin1=a, country=k, country_code="CZ", gps_lat=la, gps_lon=lo)  # noqa: E731
    ids = {
        "centrum": add(db, "a.jpg", taken_at="2024-05-01 10:00:00", **geo("Prague", "Praha", "Česko", 50.08, 14.42)),
        "karlin": add(db, "b.jpg", taken_at="2023-05-01 10:00:00", **geo("Karlin", "Praha", "Česko", 50.09, 14.45)),
        "brno": add(db, "c.jpg", taken_at="2024-05-01 08:00:00", **geo("Brno", "South Moravian", "Česko", 49.19, 16.6)),
        "viden": add(db, "d.jpg", taken_at="2024-06-01 08:00:00", **geo("Vienna", "Vienna", "Rakousko", 48.2, 16.37)),
        "nikde": add(db, "e.jpg"),
    }
    yield cfg, db, ids
    db.close()


@pytest.mark.parametrize("query, expected, label", [
    ("fotky z Prahy", {"centrum", "karlin"}, "Praha"),
    ("fotky z Vídně", {"viden"}, "Vídeň"),
    ("fotky z Brna", {"brno"}, "Brno"),
    ("fotky z Prague", {"centrum", "karlin"}, "Prague"),
])
def test_czech_place_names_in_queries(places, query, expected, label):
    _cfg, db, ids = places
    u = QueryParser(db).parse(query)
    assert u.location == label
    sql, params = place_names.location_clause("Praha" if label == "Prague" else u.location)
    got = {r[0] for r in db._get_conn().execute(f"SELECT m.id FROM media_files m WHERE {sql}", params)}
    assert got == {ids[k] for k in expected}


def test_place_filter_is_combined_with_country(places):
    _cfg, db, ids = places
    sql, params = place_names.location_clause("Praha, Česko")
    assert {r[0] for r in db._get_conn().execute(f"SELECT m.id FROM media_files m WHERE {sql}", params)} == {ids["centrum"], ids["karlin"]}
    sql, params = place_names.location_clause("Praha, Rakousko")
    assert not db._get_conn().execute(f"SELECT m.id FROM media_files m WHERE {sql}", params).fetchall()


def test_facets_and_map_places_count_the_whole_city(places):
    cfg, db, ids = places
    labels = {x["label"]: x["count"] for x in db.get_facets()["locations"]}
    assert labels["Praha, Česko"] == 2 and labels["Karlin, Česko"] == 1 and labels["Vídeň, Rakousko"] == 1
    c = TestClient(create_app(cfg, mock_ai=True))
    got = {p["name"]: p for p in c.get("/api/map/places").json()["places"]}
    assert got["Praha, Česko"]["count"] == 2 and got["Česko"]["count"] == 3
    assert got["Praha, Česko"]["bounds"] == pytest.approx([50.08, 14.42, 50.09, 14.45])
    for loc in ("Praha, Česko", "Praha", "Česko"):
        n = c.get("/api/search", params={"location": loc}).json()["total"]
        assert n == (3 if loc == "Česko" else 2)


# --- OCR ---

class FakeOcr:
    available = True

    def extract_text(self, _img):
        return "Příliš žluťoučký kůň"


def test_ocr_refresh_rereads_only_old_texts(cfg):
    db = FindexDB(cfg.db_path)
    src = 1
    Image.new("RGB", (80, 60), "white").save(Path(cfg.archive_root) / "napis.jpg")
    old = add(db, "napis.jpg", ocr_text="Prilis zlutoucky kun", source_id=src)
    add(db, "bez_textu.jpg", source_id=src)
    job = OcrRefreshJob(cfg, db, engine_factory=FakeOcr)
    new = add(db, "novy.jpg", ocr_text="Už čtený novým modelem", source_id=src)
    assert job.pending_count() == 1
    job.start()
    for _ in range(100):
        if not job.is_running:
            break
        time.sleep(0.05)
    st = job.status()
    assert st["error"] is None and st["changed"] == 1 and st["pending"] == 0
    text = lambda i: db._get_conn().execute("SELECT ocr_text FROM media_files WHERE id = ?", (i,)).fetchone()[0]  # noqa: E731
    assert text(old) == "Příliš žluťoučký kůň" and text(new) == "Už čtený novým modelem"
    db.close()


# --- obličeje, řeč, ostrost ---

def test_merge_boxes_from_two_passes():
    b = np.array([[0, 0, 100, 100, 0.7], [4, 4, 104, 104, 0.9], [300, 300, 320, 320, 0.6], [20, 20, 60, 60, 0.5]], float)
    assert sorted(merge_boxes(b)) == [1, 2]


def test_one_person_only_once_per_photo():
    m = _PersonMatcher()
    m.pids, m.named = [7], np.array([1.0], np.float32)
    m.scores = lambda v: np.asarray(v, np.float32)
    sims = [[0.6], [0.8], [0.7]]
    assert m.choose(sims, [None] * 3, 0.5, images=["a", "a", "b"]) == [None, 7, 7]
    assert m.choose(sims, [None] * 3, 0.5, images=["a", "a", "b"], taken={"b": {7}}) == [None, 7, None]


def test_language_prefers_home_against_similar_one():
    assert pick_language({"cs": 0.4, "sk": 0.5}, "cs") == "cs"
    assert pick_language({"en": 0.97, "cs": 0.01}, "cs") == "en"


def test_sharpness_sees_motion_blur_but_accepts_bokeh():
    from PIL import ImageFilter

    rng = np.random.default_rng(4)
    img = Image.fromarray(rng.integers(0, 256, (60, 80), np.uint8)).resize((640, 480), Image.NEAREST)
    arr = np.asarray(img, np.float32)
    motion = np.mean([np.roll(arr, k, axis=1) for k in range(-7, 8)], axis=0)
    soft = np.asarray(img.filter(ImageFilter.GaussianBlur(3)), np.float32)
    portrait = soft.copy()
    portrait[120:380, 200:460] = arr[120:380, 200:460]
    s, mo, so, po = (photo_sharpness(x) for x in (arr, motion, soft, portrait))
    assert s > 0.5 and po > 0.4 and mo < 0.3 and so < 0.3


def test_improve_overview_and_remeasure(cfg):
    app = create_app(cfg, mock_ai=True)
    db = FindexDB(cfg.db_path)
    c = TestClient(app)
    assert c.get("/api/improve").json()["photos"] == 0
    mid = add(db, "a.jpg")
    with db.transaction() as conn:
        conn.execute("INSERT INTO media_analysis(media_id, version, analyzed_at) VALUES (?, 1, '2025-01-01')", (mid,))
        conn.execute("DELETE FROM index_meta WHERE key = 'photo_sharpness_method'")
    assert c.get("/api/improve").json()["photos"] == 1
    assert c.post("/api/analysis/redo-photos").json()["queued"] == 1
    assert c.get("/api/improve").json()["photos"] == 0
    db.close()


# --- rozhraní ---

def test_help_and_script_refer_to_existing_elements():
    html, js = (STATIC / "index.html").read_text("utf-8"), (STATIC / "app.js").read_text("utf-8")
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids)), "opakované id v index.html"
    for sec in re.findall(r'data-help="(\w+)"', html):
        assert f"help-{sec}" in ids
    for name in ("help-search", "improve-panel", "improve-ocr-btn", "improve-photos-btn", "improve-speech-btn"):
        assert name in ids and f"#{name}" in js
    assert not re.search(r'\son\w+="', html), "inline obsluha událostí by neprošla přes CSP"


def test_fold():
    assert fold("Žluťoučký KŮŇ") == "zlutoucky kun"
