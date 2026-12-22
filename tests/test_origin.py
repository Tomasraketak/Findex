"""Původ souboru: screenshoty a přijaté soubory jde skrýt a na mapě jsou označené."""

import pytest

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.origin import classify_origin
from findex.search import SearchEngine, SearchQuery
from findex.vectors import VectorStore


@pytest.mark.parametrize("name,folder,camera,kind,expected", [
    ("IMG_20240101_120000.jpg", "DCIM/Camera", "Google Pixel 8", "photo", "camera"),
    ("Screenshot_20240101-120000.png", "Pictures", "", "photo", "screenshot"),
    ("Snímek obrazovky 2024-01-01.png", "", "", "photo", "screenshot"),
    ("IMG_1234.PNG", "2024/2024-01", "", "photo", "screenshot"),
    ("IMG-20240101-WA0003.jpg", "2024/2024-01", "", "photo", "chat"),
    ("VID-20240101-WA0003.mp4", "2024/2024-01", "", "video", "chat"),
    ("abc.jpg", "WhatsApp Images", "", "photo", "chat"),
    ("FB_IMG_1700000000.jpg", "", "", "photo", "social"),
    ("IMG_20240101_120000_123.jpg", "Pictures/Instagram", "", "photo", "social"),
    ("DSC_0001.JPG", "na instagram", "NIKON D750", "photo", "camera"),
    ("vylet.jpg", "Download", "Canon EOS R6", "photo", "camera"),
    ("vylet.jpg", "Download", "", "photo", "other"),
    ("IMG_0042.JPG", "2024", "", "photo", "other"),
    ("VID_20240101_120000.mp4", "DCIM/Camera", "", "video", "camera"),
    ("GX010042.MP4", "gopro", "", "video", "camera"),
    ("klip od kamaráda.mp4", "", "", "video", "other"),
])
def test_classify(name, folder, camera, kind, expected):
    assert classify_origin(name, folder, camera, kind) == expected


def test_search_facets_and_map(tmp_path):
    cfg = FindexConfig(archive_root=tmp_path, data_dir=tmp_path / "data")
    db = FindexDB(cfg.db_path)
    for name, camera in (("IMG_1.jpg", "Pixel 8"), ("Screenshot_1.png", None), ("IMG-20240101-WA0001.jpg", None)):
        db.upsert_media({"rel_path": name, "filename": name, "media_type": "photo", "camera_model": camera,
                         "gps_lat": 49.0, "gps_lon": 14.7, "taken_at": "2024-01-01 12:00:00"})
    engine = SearchEngine(cfg, db, VectorStore(cfg.visual_vectors_path), mock_ai=True)

    counts = {o["id"]: o["count"] for o in db.get_facets()["origins"]}
    assert counts == {"camera": 1, "screenshot": 1, "chat": 1, "social": 0, "other": 0}
    assert db.get_stats()["with_gps_own"] == 1

    def names(**kw):
        return sorted(i["filename"] for i in engine.search(SearchQuery(**kw))["items"])

    assert len(names()) == 3
    assert names(exclude_origins=["screenshot", "chat"]) == ["IMG_1.jpg"]
    assert names(exclude_origins=["camera", "chat"]) == ["Screenshot_1.png"]

    for sq in (SearchQuery(), SearchQuery(media_type="photo")):  # rychlá i filtrovaná cesta
        points = engine.map_points(sq)["points"]
        assert sorted(p[7] for p in points) == [0, 1, 1]
    assert len(engine.map_points(SearchQuery(exclude_origins=["chat"]))["points"]) == 2
