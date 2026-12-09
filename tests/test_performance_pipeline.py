"""Testy výkonnostních optimalizací indexeru: os.scandir, DCT draft, GPU OCR pool, FaceEngine modules, dávkování."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from findex.config import FindexConfig
from findex.faces import FaceEngine
from findex.indexer import ArchiveIndexer
from findex.metadata import OcrEngine, extract_photo_metadata, open_image_for_indexing


def test_scandir_discovery_order_and_filtering():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archive"
        (arch / "2024" / "A_Dovca").mkdir(parents=True)
        (arch / "2024" / "B_Vylet").mkdir(parents=True)
        (arch / ".hidden_dir").mkdir(parents=True)
        (arch / "$RECYCLE.BIN").mkdir(parents=True)
        (arch / "@eaDir").mkdir(parents=True)

        # Vytvořit soubory v různém pořadí
        (arch / "root_b.jpg").write_bytes(b"123")
        (arch / "root_a.jpg").write_bytes(b"123")
        (arch / ".dotfile.jpg").write_bytes(b"123")
        (arch / "ignore.txt").write_text("x", encoding="utf-8")
        (arch / "2024" / "A_Dovca" / "img_02.jpg").write_bytes(b"1234")
        (arch / "2024" / "A_Dovca" / "img_01.jpg").write_bytes(b"1234")
        (arch / "2024" / "B_Vylet" / "clip.mp4").write_bytes(b"12345")
        (arch / ".hidden_dir" / "nope.jpg").write_bytes(b"123")
        (arch / "$RECYCLE.BIN" / "trash.jpg").write_bytes(b"123")
        (arch / "@eaDir" / "thumb.jpg").write_bytes(b"123")

        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"))
        idx = ArchiveIndexer(cfg, mock_ai=True)

        photos, videos, skipped = idx.discover_pending_files(arch)
        assert skipped == 0
        assert [p.rel_path for p in photos] == [
            "root_a.jpg",
            "root_b.jpg",
            "2024/A_Dovca/img_01.jpg",
            "2024/A_Dovca/img_02.jpg",
        ]
        assert [p.folder for p in photos] == ["", "", "2024/A_Dovca", "2024/A_Dovca"]
        assert [v.rel_path for v in videos] == ["2024/B_Vylet/clip.mp4"]
        assert videos[0].folder == "2024/B_Vylet"

        # Respektuje limit
        p_lim, v_lim, _ = idx.discover_pending_files(arch, limit=2)
        assert len(p_lim) + len(v_lim) == 2


def test_open_image_for_indexing_preserves_full_exif_dimensions():
    img = Image.new("RGB", (3200, 2400), (60, 120, 190))
    ex = img.getexif()
    ex[274] = 6  # Rotate 90 CW -> skutečné rozměry po otočení jsou 2400x3200
    ex[271] = "Nikon"
    ex[272] = "Z8"
    ex[306] = "2025:06:15 09:30:00"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, exif=ex.tobytes())
    raw = buf.getvalue()

    orig, rgb, (full_w, full_h) = open_image_for_indexing(raw, max_side=1024)
    try:
        meta = extract_photo_metadata(orig, filename="DSC_0001.jpg", mtime=1700000000.0)
    finally:
        orig.close()

    assert (full_w, full_h) == (2400, 3200)
    assert max(rgb.size) <= 1024
    assert rgb.width < rgb.height  # EXIF rotace byla aplikována na výstupní RGB
    assert meta["camera_model"] == "Nikon Z8"
    assert meta["taken_at"] == "2025-06-15 09:30:00"


def test_config_auto_upgrades_unmodified_legacy_v1_defaults():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        p_legacy = tmp / "legacy.json"
        p_legacy.write_text(
            json.dumps(
                {
                    "archive_root": "/mnt/hdd",
                    "siglip_batch_size": 32,
                    "yolo_batch_size": 16,
                    "cpu_workers": 6,
                    "hdd_read_queue_size": 96,
                    "commit_batch_size": 50,
                }
            ),
            encoding="utf-8",
        )
        upgraded = FindexConfig.load(p_legacy)
        assert upgraded.siglip_batch_size == 64
        assert upgraded.yolo_batch_size == 32
        assert upgraded.cpu_workers == 8
        assert upgraded.hdd_read_queue_size == 128
        assert upgraded.commit_batch_size == 64

        # Pokud uživatel ručně změnil alespoň jednu hodnotu, zachová se beze změny
        p_custom = tmp / "custom.json"
        p_custom.write_text(
            json.dumps(
                {
                    "archive_root": "/mnt/hdd",
                    "siglip_batch_size": 32,
                    "yolo_batch_size": 16,
                    "cpu_workers": 4,
                    "hdd_read_queue_size": 96,
                    "commit_batch_size": 50,
                }
            ),
            encoding="utf-8",
        )
        custom = FindexConfig.load(p_custom)
        assert custom.cpu_workers == 4
        assert custom.siglip_batch_size == 32
        assert custom.commit_batch_size == 50


def test_ocr_engine_gpu_pool_concurrency_and_unload(monkeypatch):
    from findex import gpu_runtime

    monkeypatch.setattr(gpu_runtime, "ort_cuda_available", lambda: True)
    monkeypatch.setattr(gpu_runtime, "session_uses_cuda", lambda sess: True)

    created_kwargs: list[dict] = []
    active_lock = threading.Lock()
    active_now = 0
    max_concurrent = 0

    class FakeRapidOCR:
        def __init__(self, **kwargs):
            created_kwargs.append(kwargs)
            self.text_det = types.SimpleNamespace(infer=types.SimpleNamespace(session=object()))

        def __call__(self, arr, use_cls=None):
            nonlocal active_now, max_concurrent
            with active_lock:
                active_now += 1
                max_concurrent = max(max_concurrent, active_now)
            try:
                time.sleep(0.08)
                return [([[0, 0], [10, 0], [10, 10], [0, 10]], "FAKTURA 2026", 0.96)], [0.01]
            finally:
                with active_lock:
                    active_now -= 1

    fake_mod = types.SimpleNamespace(RapidOCR=FakeRapidOCR)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_mod)

    ocr = OcrEngine(gpu_pool_size=3)
    img = Image.new("RGB", (1400, 900), (255, 255, 255))

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: ocr.extract_text(img), range(6)))

    assert results == ["FAKTURA 2026"] * 6
    assert ocr.active_device == "cuda"
    # Pool umožňuje skutečný souběh více vláken (žádný jediný globální zámek) a nepřekročí limit 3
    assert max_concurrent >= 2
    assert len(created_kwargs) <= 3
    assert all(kw.get("use_cls") is False and kw.get("cls_use_cuda") is False for kw in created_kwargs)

    ocr.unload()
    assert ocr._gpu_created == 0
    assert ocr.active_device == "cuda"


def test_face_engine_requests_only_detection_and_recognition_modules(monkeypatch):
    captured: dict = {}

    class FakeFaceAnalysis:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = {}

        def prepare(self, **kwargs):
            captured["prepare"] = kwargs

    fake_app_mod = types.SimpleNamespace(FaceAnalysis=FakeFaceAnalysis)
    fake_pkg = types.SimpleNamespace(app=fake_app_mod)
    monkeypatch.setitem(sys.modules, "insightface", fake_pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_app_mod)

    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(data_dir=t, device="cpu")
        fe = FaceEngine(cfg, mock_ai=False)
        fe.load()

    assert captured.get("allowed_modules") == ["detection", "recognition"]


def test_fast_first_batch_and_final_remainder_emit_in_photo_pipeline():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archive"
        arch.mkdir()
        for i in range(20):
            im = Image.new("RGB", (120, 90), ((i * 17) % 255, 100, 180))
            im.save(arch / f"p_{i:02d}.jpg", format="JPEG")

        cfg = FindexConfig(
            archive_root=str(arch),
            data_dir=str(tmp / "data"),
            cpu_workers=2,
            commit_batch_size=64,
            enable_ocr=False,
        )
        events: list[dict] = []
        idx = ArchiveIndexer(cfg, mock_ai=True, progress_callback=events.append)

        batch_sizes: list[int] = []
        orig_commit = idx._commit_photo_batch

        def _spy_commit(batch):
            batch_sizes.append(len(batch))
            return orig_commit(batch)

        idx._commit_photo_batch = _spy_commit  # type: ignore[method-assign]
        res = idx.run(show_progress=False, install_signal_handlers=False)

        assert res["photos_indexed"] == 20
        assert res["photos_errors"] == 0
        # První dávka se odešle brzy (16 fotek), zbytek (4 fotky) ve finálním commitu
        assert batch_sizes == [16, 4]
        photo_events = [e for e in events if e.get("stage") == "photos"]
        assert photo_events[-1]["done"] == 20
        assert photo_events[-1]["total"] == 20


def test_overlapped_video_decode_propagates_errors_cleanly(monkeypatch):
    from findex import indexer as idx_mod

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archive"
        arch.mkdir()
        bad_vid = arch / "broken.mp4"
        bad_vid.write_bytes(b"not-a-video")

        def _failing_gen(*args, **kwargs):
            yield 0.0, Image.new("RGB", (64, 64), (10, 20, 30))
            raise RuntimeError("Dekodér selhal uprostřed videa")

        monkeypatch.setattr(idx_mod, "iter_video_frames_1fps", _failing_gen)

        cfg = FindexConfig(
            archive_root=str(arch),
            data_dir=str(tmp / "data"),
            enable_ocr=False,
        )
        idx = ArchiveIndexer(cfg, mock_ai=True)
        res = idx.run(show_progress=False, install_signal_handlers=False)
        assert res["videos_indexed"] == 0
        assert res["videos_errors"] == 1


def test_videos_prefetch_next_decode_and_offload_cpu_work(monkeypatch):
    """Další video se dekóduje dopředu, náhledy/OCR běží v CPU poolu a výsledky sedí jako dřív."""
    from findex import indexer as idx_mod
    from findex.db import FindexDB

    events = []
    lock = threading.Lock()

    def _gen(path, **kwargs):
        name = Path(path).name
        with lock:
            events.append(("start", name))
        colors = [(200, 30, 30), (200, 30, 30), (30, 200, 30), (30, 30, 200)]
        for i, c in enumerate(colors):
            yield float(i), Image.new("RGB", (96, 64), c)
        with lock:
            events.append(("decoded", name))

    class _FakeOcr:
        active_device = "cpu"
        calls = 0

        def extract_text(self, im):
            _FakeOcr.calls += 1
            time.sleep(0.01)
            r, g, b = im.getpixel((0, 0))
            return "CERVENA" if r > 150 else ("ZELENA" if g > 150 else "MODRA")

        def unload(self):
            pass

    monkeypatch.setattr(idx_mod, "iter_video_frames_1fps", _gen)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archive"
        arch.mkdir()
        for n in ("a.mp4", "b.mp4", "c.mp4"):
            (arch / n).write_bytes(b"\x00" * 64)
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), enable_ocr=False)
        idx = ArchiveIndexer(cfg, mock_ai=True)
        cfg.enable_ocr = True
        idx.ocr = _FakeOcr()

        orig_index = idx._index_single_video

        def _wrapped(cand, frame_pbar=None, decode=None):
            res = orig_index(cand, frame_pbar=frame_pbar, decode=decode)
            with lock:
                events.append(("committed", cand.filename))
            return res

        idx._index_single_video = _wrapped
        orig_start = idx._start_video_decode

        def _start(cand, on_decoded=None):
            with lock:
                events.append(("open", cand.filename))
            return orig_start(cand, on_decoded=on_decoded)

        idx._start_video_decode = _start
        res = idx.run(show_progress=False, install_signal_handlers=False)
        assert res["videos_indexed"] == 3 and res["videos_errors"] == 0
        assert res["video_frames_indexed"] == 12
        assert idx._cpu_pool is None  # pool po běhu uklizen

        # Předčítání: dekódování b.mp4 začalo dřív, než byl a.mp4 zapsaný do DB
        assert events.index(("open", "b.mp4")) < events.index(("committed", "a.mp4"))
        assert events.index(("open", "c.mp4")) < events.index(("committed", "b.mp4"))
        # …ale až po dočtení předchozího (disk nečte dva soubory naráz)
        assert events.index(("decoded", "a.mp4")) < events.index(("open", "b.mp4"))
        assert sum(1 for e in events if e[0] == "open") == 3

        db = FindexDB(cfg.db_path)
        conn = db._get_conn()
        for name in ("a.mp4", "b.mp4", "c.mp4"):
            m = conn.execute("SELECT id, thumb_rel_path, ocr_text FROM media_files WHERE filename=?", (name,)).fetchone()
            assert m["ocr_text"].split("\n") == ["CERVENA", "ZELENA", "MODRA"]
            assert (cfg.thumbs_dir / m["thumb_rel_path"]).is_file()
            frames = conn.execute(
                "SELECT thumb_rel_path, ocr_text, scene_rep_frame_id FROM video_frames WHERE media_id=? ORDER BY timestamp_sec",
                (m["id"],),
            ).fetchall()
            assert len(frames) == 4
            assert all(isinstance(f["thumb_rel_path"], str) and (cfg.thumbs_dir / f["thumb_rel_path"]).is_file() for f in frames)
            # 2. snímek je stejná scéna jako 1. → sdílí náhled, OCR jen na klíčových snímcích
            assert frames[0]["thumb_rel_path"] == frames[1]["thumb_rel_path"]
            assert frames[1]["scene_rep_frame_id"] is not None
            assert [f["ocr_text"] for f in frames] == ["CERVENA", "", "ZELENA", "MODRA"]
        assert _FakeOcr.calls == 9


def test_vector_store_ram_cache_gives_identical_results(monkeypatch):
    import numpy as np

    from findex.vectors import VectorStore

    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "v.f16"
        writer = VectorStore(path)
        writer.append(rng.standard_normal((3000, 64)).astype(np.float32))
        q = rng.standard_normal(64).astype(np.float32)
        allowed = rng.choice(3000, 900, replace=False)
        small = rng.choice(3000, 40, replace=False)

        monkeypatch.setenv("FINDEX_VECTOR_RAM_MB", "0")
        disk = VectorStore(path)
        monkeypatch.delenv("FINDEX_VECTOR_RAM_MB")
        ram = VectorStore(path)
        assert ram.warm() and not disk.warm()
        for kwargs in ({}, {"allowed_indices": allowed}, {"allowed_indices": small}, {"min_score": 0.1}):
            i1, s1 = disk.search(q, top_k=50, **kwargs)
            i2, s2 = ram.search(q, top_k=50, **kwargs)
            assert i1.tolist() == i2.tolist()
            assert np.allclose(s1, s2, atol=1e-6)

        # Jiný proces (indexer) připíše vektory → cache dočte jen nové řádky
        writer.append(np.tile(q, (2, 1)))
        idx, sc = ram.search(q, top_k=2)
        assert sorted(idx.tolist()) == [3000, 3001] and sc[0] > 0.999
        assert ram._cache_n == 3002
        # Úložiště smazané a založené znovu → cache se nepoužije stará
        writer.reset()
        writer.append(rng.standard_normal((3100, 64)).astype(np.float32))
        fresh = VectorStore(path)
        i1, _ = fresh.search(q, top_k=20)
        i2, _ = ram.search(q, top_k=20)
        assert i1.tolist() == i2.tolist()
        # get_all_float32 vrací kopii
        allv = ram.get_all_float32()
        allv[:] = 0
        assert ram.search(q, top_k=1)[1][0] != 0
