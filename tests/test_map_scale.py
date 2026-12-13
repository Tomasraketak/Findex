"""Testy výkonu a správnosti mapového endpointu /api/map/points s 12 000+ fotkami s polohou."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.server import create_app


def test_map_points_12k_fast_path_and_gzip():
    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(archive_root=t, data_dir=str(Path(t) / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)

        now = utc_now_iso()
        n_gps = 12_000
        n_no_gps = 1_000
        rows = []
        for i in range(n_gps):
            lat = 49.0 + (i % 200) * 0.01
            lon = 13.0 + ((i // 200) % 200) * 0.02
            day = 1 + (i % 28)
            month = 1 + ((i // 28) % 12)
            year = 2020 + (i % 6)
            taken = f"{year:04d}-{month:02d}-{day:02d} 12:00:00"
            mtype = "video" if (i % 20 == 0) else "photo"
            city = "Praha" if (i % 3 == 0) else "Brno"
            gps_src = "nearby" if (i < 2000) else "exif"
            acc = 150.0 if (i < 2000) else None
            rows.append((
                1,
                f"d/{i:05d}.jpg",
                "d",
                f"{i:05d}.jpg",
                mtype,
                100_000,
                1700000000.0 + i,
                taken,
                city,
                "Česko",
                lat,
                lon,
                gps_src,
                acc,
                f"t/{i % 100}.webp",
                now,
                "ok",
            ))
        for j in range(n_no_gps):
            idx = n_gps + j
            rows.append((
                1,
                f"nogps/{idx:05d}.jpg",
                "nogps",
                f"{idx:05d}.jpg",
                "photo",
                50_000,
                1700000000.0 + idx,
                "2024-01-01 10:00:00",
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                now,
                "ok",
            ))

        with db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO media_files(
                    source_id, rel_path, folder, filename, media_type, file_size, mtime,
                    taken_at, city, country, gps_lat, gps_lon, gps_source, gps_accuracy_m,
                    thumb_rel_path, indexed_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        client = TestClient(create_app(cfg, mock_ai=True))

        # 1. Rychlá nefiltrovaná cesta s gzip kompresí pro 12 000 bodů
        t0 = time.perf_counter()
        resp = client.get("/api/map/points", headers={"Accept-Encoding": "gzip"})
        dt = time.perf_counter() - t0
        assert resp.status_code == 200
        assert resp.headers.get("content-encoding") == "gzip"
        data = resp.json()
        assert data["total"] == n_gps
        assert len(data["points"]) == n_gps
        assert data["without_gps"] == n_no_gps
        assert data["approx"] == 2000
        # Seřazeno od nejnovějších
        assert data["points"][0][4] >= data["points"][-1][4]
        assert dt < 2.0, f"/api/map/points pro 12k fotek trvalo příliš dlouho: {dt:.2f}s"

        # 2. Filtrovaná cesta (Praha + jen videa)
        resp_f = client.get("/api/map/points", params={"location": "Praha", "media_type": "video"})
        assert resp_f.status_code == 200
        df = resp_f.json()
        # Každý 3. je Praha a každý 20. je video -> každých 60 -> 12000 / 60 = 200
        assert df["total"] == 200
        assert all(p[3] == "v" for p in df["points"])
