"""Testy: vícenásobný filtr zařízení, černobílý náhled v lightboxu a oprava roztažených náhledů videí na výšku."""

from __future__ import annotations

import tempfile
from pathlib import Path

import av
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.metadata import (
    extract_video_metadata,
    repair_portrait_video_thumbnails,
    save_webp_thumbnail,
)
from findex.server import create_app
from findex.vision import _iter_pyav_1fps, iter_video_frames_1fps


def _make_rotated_mp4(path: Path, coded_w: int = 320, coded_h: int = 180, rotation: int = -90) -> None:
    """Vytvoří krátké MP4 video s Display Matrix rotací (jako telefon natáčející na výšku)."""
    with av.open(str(path), mode="w") as out:
        st = out.add_stream("libx264", rate=10)
        st.width = coded_w
        st.height = coded_h
        st.pix_fmt = "yuv420p"
        if rotation:
            st.set_display_rotation(rotation)
        for _ in range(15):
            arr = np.zeros((coded_h, coded_w, 3), dtype=np.uint8)
            arr[: coded_h // 2, : coded_w // 2, 0] = 240
            arr[: coded_h // 2, coded_w // 2 :, 1] = 240
            arr[coded_h // 2 :, : coded_w // 2, 2] = 240
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in st.encode(frame):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)


def test_portrait_video_rotation_metadata_and_frames() -> None:
    """Video s Display Matrix rotací -90° / +90° musí mít rozměry na výšku a neroztažené snímky."""
    with tempfile.TemporaryDirectory() as td:
        cfg = FindexConfig(data_dir=Path(td) / "data")
        for angle in (-90, 90):
            mp4 = Path(td) / f"portrait_{angle}.mp4"
            _make_rotated_mp4(mp4, coded_w=320, coded_h=180, rotation=angle)

            meta = extract_video_metadata(mp4, filename=mp4.name, mtime=0.0)
            assert meta["width"] == 180, f"angle={angle}: čekám width=180, dostal jsem {meta['width']}"
            assert meta["height"] == 320, f"angle={angle}: čekám height=320, dostal jsem {meta['height']}"

            ff_frames = list(iter_video_frames_1fps(mp4, src_width=meta["width"], src_height=meta["height"], config=cfg))
            av_frames = list(_iter_pyav_1fps(mp4, max_side=1024, fps=1.0))
            assert ff_frames and av_frames
            assert ff_frames[0][1].size == (180, 320)
            assert av_frames[0][1].size == (180, 320)
            # FFmpeg i PyAV fallback musí vrátit stejnou orientaci bez roztažení
            diff = np.abs(np.asarray(ff_frames[0][1], dtype=np.int16) - np.asarray(av_frames[0][1], dtype=np.int16)).mean()
            assert diff < 2.0


def test_repair_portrait_video_thumbnails_fixes_existing_stretched_thumb() -> None:
    """Oprava už dříve zaindexovaného portrétního videa přepíše roztažený WebP náhled i rozměry v DB."""
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "archive"
        data_dir = Path(td) / "data"
        archive.mkdir()
        mp4 = archive / "VID_portrait.mp4"
        _make_rotated_mp4(mp4, coded_w=320, coded_h=180, rotation=-90)

        cfg = FindexConfig(archive_root=str(archive), data_dir=str(data_dir))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)

        # Nasimulujeme dříve uložený roztažený širokoúhlý náhled (360x202) a prohozené width/height v DB
        stretched = Image.new("RGB", (360, 202), (120, 40, 200))
        cover_rel = save_webp_thumbnail(stretched, cfg.thumbs_dir, "vid_cover_seed", max_size=360)
        frame_rel = save_webp_thumbnail(stretched, cfg.thumbs_dir, "vid_frame_seed", max_size=360)

        with Image.open(cfg.thumbs_dir / cover_rel) as im:
            assert im.size[0] > im.size[1]  # původně roztažené na šířku

        media_id = db.upsert_media(
            {
                "source_id": 1,
                "rel_path": "VID_portrait.mp4",
                "folder": "",
                "filename": "VID_portrait.mp4",
                "media_type": "video",
                "file_size": mp4.stat().st_size,
                "mtime": mp4.stat().st_mtime,
                "width": 320,
                "height": 180,
                "duration_sec": 1.5,
                "thumb_rel_path": cover_rel,
                "status": "ok",
            }
        )
        db.insert_video_frame(
            media_id=media_id, timestamp_sec=0.5, end_timestamp_sec=1.0, thumb_rel_path=frame_rel, embedding_idx=None
        )

        res = repair_portrait_video_thumbnails(db, cfg)
        assert res["repaired"] == 1
        assert res["offline"] == 0

        row = db._get_conn().execute("SELECT width, height FROM media_files WHERE id = ?", (media_id,)).fetchone()
        assert (int(row["width"]), int(row["height"])) == (180, 320)

        with Image.open(cfg.thumbs_dir / cover_rel) as im_cover:
            assert im_cover.size[1] > im_cover.size[0]
        with Image.open(cfg.thumbs_dir / frame_rel) as im_frame:
            assert im_frame.size[1] > im_frame.size[0]
        db.close()


def test_multi_device_camera_filter_api() -> None:
    """API /api/search, /api/map/points a /api/search/export podporují výběr více zařízení najednou."""
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "archive"
        data_dir = Path(td) / "data"
        archive.mkdir()
        cfg = FindexConfig(archive_root=str(archive), data_dir=str(data_dir))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)

        rows = [
            ("moto.jpg", "motorola edge 60 pro", 50.08, 14.43),
            ("sony.jpg", "Sony ILCE-6300", 49.19, 16.60),
            ("iphone.jpg", "Apple iPhone 15 Pro", 45.88, 10.84),
            ("unknown.jpg", None, 48.20, 16.37),
        ]
        for idx, (fn, cam, lat, lon) in enumerate(rows, start=1):
            db.upsert_media(
                {
                    "rel_path": fn,
                    "folder": "",
                    "filename": fn,
                    "media_type": "photo",
                    "file_size": 1000 + idx,
                    "mtime": 1710000000.0 + idx,
                    "taken_at": f"2026-07-0{idx} 10:00:00",
                    "camera_model": cam,
                    "gps_lat": lat,
                    "gps_lon": lon,
                    "status": "ok",
                }
            )
        db.close()

        app = create_app(cfg, mock_ai=True)
        with TestClient(app) as client:
            # Všechna zařízení (bez filtru)
            r_all = client.get("/api/search").json()
            assert r_all["total"] == 4

            # Jedno zařízení (zpětná kompatibilita)
            r_one = client.get("/api/search", params={"camera": "Sony ILCE-6300"}).json()
            assert {it["filename"] for it in r_one["items"]} == {"sony.jpg"}

            # Více zakliknutých zařízení (motorola + sony)
            r_two = client.get(
                "/api/search",
                params=[("camera", "motorola edge 60 pro"), ("camera", "Sony ILCE-6300")],
            ).json()
            assert {it["filename"] for it in r_two["items"]} == {"moto.jpg", "sony.jpg"}

            # Kombinace konkrétního zařízení a fotek bez údaje o zařízení
            r_mix = client.get(
                "/api/search",
                params=[("camera", "motorola edge 60 pro"), ("camera", "__unknown__")],
            ).json()
            assert {it["filename"] for it in r_mix["items"]} == {"moto.jpg", "unknown.jpg"}

            # Mapa respektuje vícenásobný filtr zařízení
            r_map = client.get(
                "/api/map/points",
                params=[("camera", "motorola edge 60 pro"), ("camera", "Sony ILCE-6300")],
            ).json()
            assert r_map["total"] == 2

            # Export respektuje vícenásobný filtr zařízení
            r_exp = client.get(
                "/api/search/export",
                params=[("fmt", "ids"), ("camera", "motorola edge 60 pro"), ("camera", "Sony ILCE-6300")],
            ).json()
            assert len(r_exp["ids"]) == 2


def test_frontend_bw_mode_and_camera_checklist_markup() -> None:
    """Ověří přítomnost tlačítka ČB náhledu v lightboxu a zaklikávacího seznamu zařízení v UI."""
    root = Path(__file__).resolve().parent.parent / "findex" / "static"
    html = (root / "index.html").read_text(encoding="utf-8")
    css = (root / "styles.css").read_text(encoding="utf-8")
    js = (root / "app.js").read_text(encoding="utf-8")

    assert 'id="lb-bw-btn"' in html
    assert 'id="filter-cameras"' in html
    assert ".lb-stage.lb-bw #lb-preview-img" in css
    assert "grayscale(100%)" in css
    assert "function setLightboxBw(" in js
    assert "function renderSidebarCameras(" in js
