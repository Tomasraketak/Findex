"""Mapa: body s GPS (se stejnými filtry jako galerie) a hledání v oblasti mapy."""

from __future__ import annotations

import tempfile
import time
from fractions import Fraction
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.server import _parse_bbox, create_app


def _dms(x: float):
    d = int(x)
    m = int((x - d) * 60)
    s = ((x - d) * 60 - m) * 60
    return (Fraction(d), Fraction(m), Fraction(s).limit_denominator(100))


def _photo(path: Path, color, lat=None, lon=None, date="2024:05:01 10:00:00"):
    ex = Image.Exif()
    ex[0x0132] = date
    if lat is not None:
        ex[0x8825] = {1: "N" if lat >= 0 else "S", 2: _dms(abs(lat)), 3: "E" if lon >= 0 else "W", 4: _dms(abs(lon))}
    Image.new("RGB", (400, 300), color).save(path, exif=ex)


def test_map_points_and_bbox_search():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "a"
        arch.mkdir()
        _photo(arch / "praha.jpg", (200, 40, 40), 50.087, 14.421)
        _photo(arch / "brno.jpg", (40, 70, 200), 49.195, 16.608, date="2023:05:01 10:00:00")
        _photo(arch / "fidzi.jpg", (40, 160, 60), -17.7, 179.5)
        _photo(arch / "bez_gps.jpg", (240, 240, 240))
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "d"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        c = TestClient(app)
        c.post("/api/index/start", json={"with_post": False})
        t0 = time.time()
        while c.get("/api/index/status").json()["running"] and time.time() - t0 < 60:
            time.sleep(0.1)

        assert c.get("/api/status").json()["stats"]["with_gps"] == 3
        mp = c.get("/api/map/points").json()
        assert mp["total"] == 3 and mp["without_gps"] == 1
        assert {round(p[1]) for p in mp["points"]} == {50, 49, -18}

        # Filtry z galerie platí i pro mapu
        mp23 = c.get("/api/map/points", params={"date_from": "2023-01-01", "date_to": "2023-12-31"}).json()
        assert mp23["total"] == 1

        names = lambda r: {i["filename"] for i in r.json()["items"]}  # noqa: E731
        cz = c.get("/api/search", params={"bbox": "48.5,12,51.1,19"})
        assert names(cz) == {"praha.jpg", "brno.jpg"}
        # Oblast přes 180. poledník (Leaflet vrací délku > 180)
        pac = c.get("/api/search", params={"bbox": "-20,179,-15,181"})
        assert names(pac) == {"fidzi.jpg"}
        assert c.get("/api/search", params={"bbox": "nesmysl"}).status_code == 400


def test_parse_bbox_world():
    assert _parse_bbox("-80,-400,80,400") == (-80.0, -180.0, 80.0, 180.0)
    assert _parse_bbox("10,190,20,200") == (10.0, -170.0, 20.0, -160.0)
