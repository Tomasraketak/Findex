"""Testy plynulého používání aplikace (vyhledávání, filtry, API) během běžící indexace."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.nl_query import QueryParser
from findex.priority import InteractiveGate
from findex.search import SearchEngine, SearchQuery
from findex.server import _is_interactive_api_path, create_app
from findex.vectors import VectorStore
from findex.vision import Siglip2Encoder


def test_interactive_gate_fast_path_yield_and_max_wait():
    gate = InteractiveGate(default_max_wait=0.5, cooldown_sec=0.05)
    # V klidu bez zpoždění
    t0 = time.monotonic()
    assert gate.yield_if_interactive() is False
    assert (time.monotonic() - t0) < 0.05

    # Při aktivním požadavku pozadí počká na jeho dokončení
    resumed = threading.Event()
    started = threading.Event()

    def bg() -> None:
        started.set()
        assert gate.yield_if_interactive(max_wait=1.0) is True
        resumed.set()

    with gate.request():
        t = threading.Thread(target=bg)
        t.start()
        started.wait(1.0)
        time.sleep(0.08)
        assert not resumed.is_set()
    t.join(timeout=1.0)
    assert resumed.is_set()
    assert gate.yield_count == 1

    # Dlouhý požadavek nesmí indexaci zablokovat navždy (respektuje max_wait)
    with gate.request():
        t1 = time.monotonic()
        assert gate.yield_if_interactive(max_wait=0.08) is True
        dt = time.monotonic() - t1
        assert 0.05 <= dt < 0.4

    # stop_event probudí čekající vlákno bez zbytečného čekání
    stop = threading.Event()
    with gate.request():
        threading.Timer(0.04, stop.set).start()
        t2 = time.monotonic()
        gate.yield_if_interactive(stop_event=stop, max_wait=1.0)
        assert (time.monotonic() - t2) < 0.4


def test_interactive_api_path_classification():
    assert _is_interactive_api_path("/api/search") is True
    assert _is_interactive_api_path("/api/similar") is True
    assert _is_interactive_api_path("/api/facets") is True
    assert _is_interactive_api_path("/api/media/42") is True
    assert _is_interactive_api_path("/api/persons") is True
    # Pasivní polling a dlouhé streamy/exporty indexaci nepauzují
    assert _is_interactive_api_path("/api/index/status") is False
    assert _is_interactive_api_path("/api/ai-text/status") is False
    assert _is_interactive_api_path("/api/analysis/status") is False
    assert _is_interactive_api_path("/api/media/42/original") is False
    assert _is_interactive_api_path("/api/search/export") is False
    assert _is_interactive_api_path("/thumbs/ab/cd.webp") is False


def test_vector_store_in_place_cache_append_and_concurrent_search():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "visual.f16"
        store = VectorStore(path, expected_dim=32, model_name="test-32d")
        v0 = rng.standard_normal((20, 32)).astype(np.float32)
        store.append(v0)
        assert store.warm() is True
        assert store._cache is not None and store._cache_n == 20

        # Další append aktualizuje RAM cache přímo v paměti a neotevírá zbytečně memmap
        v1 = rng.standard_normal((15, 32)).astype(np.float32)
        idxs = store.append(v1)
        assert idxs == list(range(20, 35))
        assert store._cache_n == 35
        assert store._memmap is None

        # Vyhledávání použije rychlou RAM cache bez otevírání memmapu a najde i nově přidaný vektor
        got_idx, got_sc = store.search(v1[3], top_k=3)
        assert int(got_idx[0]) == 23
        assert float(got_sc[0]) > 0.99
        assert store._memmap is None

        # Souběžné vyhledávání a přepisování s růstem kapacity cache
        errors: list[BaseException] = []
        stop = threading.Event()

        def reader() -> None:
            try:
                while not stop.is_set():
                    q = rng.standard_normal(32).astype(np.float32)
                    idx_r, sc_r = store.search(q, top_k=10)
                    assert idx_r.shape == sc_r.shape
                    assert idx_r.size > 0
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        rt = threading.Thread(target=reader)
        rt.start()
        try:
            for _ in range(40):
                store.append(rng.standard_normal((40, 32)).astype(np.float32))
        finally:
            stop.set()
            rt.join(timeout=5.0)
        assert not errors, errors
        assert store.count == 35 + 40 * 40

        # Externí proces zapíše do stejného souboru → cache se po změně mtime korektně přenačte
        other = VectorStore(path, expected_dim=32, model_name="test-32d")
        v_ext = rng.standard_normal((5, 32)).astype(np.float32)
        time.sleep(0.02)
        other.append(v_ext)
        other.close()
        got_idx2, got_sc2 = store.search(v_ext[2], top_k=1)
        assert int(got_idx2[0]) == store.count - 3
        assert float(got_sc2[0]) > 0.99
        store.close()


def test_frame_index_incremental_append_and_delete_fallback():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(data_dir=str(tmp / "data"))
        db = FindexDB(cfg.db_path)
        vs = VectorStore(cfg.visual_vectors_path, expected_dim=16, model_name="mock-vision-64d")
        eng = SearchEngine(cfg, db, vs, mock_ai=True)
        conn = db._get_conn()

        rng = np.random.default_rng(1)
        e0 = vs.append(rng.standard_normal((2, 16)).astype(np.float32))
        m1 = db.upsert_media({"rel_path": "a.jpg", "filename": "a.jpg", "media_type": "photo", "embedding_idx": e0[0]})
        m2 = db.upsert_media({"rel_path": "b.jpg", "filename": "b.jpg", "media_type": "photo", "embedding_idx": e0[1]})

        fi1 = eng._frames(conn)
        buf_ref = fi1._buf_media
        assert list(fi1.media) == [m1, m2]

        # Přírůstkové přidání fotky i snímku videa — znovupoužije buffer bez plného skenu
        e1 = vs.append(rng.standard_normal((2, 16)).astype(np.float32))
        m3 = db.upsert_media({"rel_path": "c.jpg", "filename": "c.jpg", "media_type": "photo", "embedding_idx": e1[0]})
        v1 = db.upsert_media({"rel_path": "v.mp4", "filename": "v.mp4", "media_type": "video", "embedding_idx": None})
        f1 = db.insert_video_frame(v1, 3.0, 4.0, "t.webp", e1[1])

        fi2 = eng._frames(conn)
        assert fi2._buf_media is buf_ref
        assert list(fi2.media) == [m1, m2, m3, v1]
        assert int(fi2.frame[3]) == f1
        assert float(fi2.ts[3]) == 3.0

        # Smazání fotky vyvolá plné přestavení a uvolněný slot se vynuluje na -1
        with db.transaction() as tx:
            tx.execute("DELETE FROM media_files WHERE id = ?", (m2,))
        fi3 = eng._frames(conn)
        assert fi3._buf_media is not buf_ref
        assert list(fi3.media) == [m1, -1, m3, v1]
        db.close()
        vs.close()


def test_query_parser_incremental_places_refresh():
    with tempfile.TemporaryDirectory() as t:
        db = FindexDB(Path(t) / "findex.db")
        qp = QueryParser(db)
        db.upsert_media({"rel_path": "1.jpg", "filename": "1.jpg", "media_type": "photo", "city": "Praha", "country": "Česko"})
        u1 = qp.parse("pes v Praze")
        assert u1.location == "Praha"

        # Nově zaindexované město je okamžitě rozpoznáno přírůstkovou cestou
        m2 = db.upsert_media({"rel_path": "2.jpg", "filename": "2.jpg", "media_type": "photo", "city": "Ostrava", "country": "Česko"})
        u2 = qp.parse("koncert v Ostravě")
        assert u2.location == "Ostrava"

        # Smazání vrátí plný rebuild a odstraní zaniklé město
        with db.transaction() as tx:
            tx.execute("DELETE FROM media_files WHERE id = ?", (m2,))
        u3 = qp.parse("koncert v Ostravě")
        assert u3.location is None
        db.close()


def test_siglip_text_query_preempts_image_batches(monkeypatch):
    events: list[str] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to(self, *_a, **_kw):
            return self

        def float(self):
            return self

        def norm(self, **_kw):
            n = np.linalg.norm(self._arr, axis=-1, keepdims=True)
            return _FakeTensor(n)

        def clamp_min(self, val: float):
            return _FakeTensor(np.maximum(self._arr, val))

        def __truediv__(self, other):
            return _FakeTensor(self._arr / other._arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _NoOpCtx:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch = types.SimpleNamespace(
        inference_mode=lambda: _NoOpCtx(),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="f32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(data_dir=t, device="cpu", siglip_batch_size=2)
        enc = Siglip2Encoder(cfg)
        enc.device = "cpu"
        enc.dtype = None

        first_batch_entered = threading.Event()

        def fake_processor(images=None, text=None, **_kw):
            if images is not None:
                return {"x": _FakeTensor(np.ones((len(images), 8), dtype=np.float32))}
            return {"x": _FakeTensor(np.ones((len(text), 8), dtype=np.float32))}

        class _FakeModel:
            def get_image_features(self, x):
                events.append("img")
                first_batch_entered.set()
                time.sleep(0.06)
                return x

            def get_text_features(self, x):
                events.append("text")
                return x

        enc._processor = fake_processor
        enc._model = _FakeModel()

        imgs = [Image.new("RGB", (32, 32), (10, 20, 30)) for _ in range(8)]  # 4 dávky po 2

        img_thread = threading.Thread(target=lambda: enc.encode_images(imgs, batch_size=2))
        img_thread.start()
        assert first_batch_entered.wait(1.0)
        # Dotaz přijde během 1. dávky — musí předběhnout zbývající 3 dávky obrázků
        vec = enc.encode_text("pes na pláži")
        img_thread.join(timeout=5.0)

        assert vec.shape == (8,)
        assert events.index("text") < len(events) - 1, f"Text query waited for all batches: {events}"


def test_search_and_basic_endpoints_work_during_active_indexing(monkeypatch):
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        archive.mkdir()
        for i in range(12):
            color = (30, 80, 220) if i % 2 == 0 else (40, 180, 50)
            Image.new("RGB", (240, 180), color).save(archive / f"foto_{i:02d}.jpg", format="JPEG", quality=85)

        cfg = FindexConfig(
            archive_root=str(archive),
            data_dir=str(tmp / "data"),
            cpu_workers=2,
            commit_batch_size=2,
            enable_ocr=False,
            enable_shot_analysis=False,
            enable_captions=False,
            enable_transcripts=False,
        )
        cfg.save(tmp / "config.json")
        app = create_app(cfg, mock_ai=True)

        # Mírně zpomalit dávky indexeru, aby vyhledávání běželo spolehlivě souběžně s indexací
        from findex.indexer import ArchiveIndexer

        orig_commit = ArchiveIndexer._commit_photo_batch

        def slow_commit(self, batch):
            self._yield_if_interactive(max_wait=0.5)
            time.sleep(0.05)
            return orig_commit(self, batch)

        monkeypatch.setattr(ArchiveIndexer, "_commit_photo_batch", slow_commit)

        with TestClient(app) as client:
            st = client.post("/api/index/start", json={"with_post": False}).json()
            assert st["running"] is True

            # Počkat, až se zaindexuje alespoň první dávka, zatímco zbytek ještě běží
            seen_mid_search = False
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                cur = client.get("/api/index/status").json()
                if cur["photos_done"] >= 2 and cur["running"]:
                    r_search = client.get("/api/search", params={"q": "modre nebe", "limit": 2, "offset": 0})
                    assert r_search.status_code == 200
                    body = r_search.json()
                    assert body["visual_active"] is True
                    assert body["total"] >= 1
                    # Hledání sdílelo enkodér běžící indexace — nenačetlo druhou vlastní VisionPipeline
                    assert app.state.search_engine._vision is None

                    # Stránkování (offset > 0), fasety, stav i detail média fungují během indexace
                    r_page2 = client.get("/api/search", params={"q": "modre nebe", "limit": 2, "offset": 1})
                    assert r_page2.status_code == 200
                    assert client.get("/api/facets").status_code == 200
                    assert client.get("/api/status").status_code == 200
                    assert client.get("/api/map/points").status_code == 200
                    if body["items"]:
                        mid = body["items"][0]["id"]
                        assert client.get(f"/api/media/{mid}").status_code == 200

                    # Ověřit, že běžící indexer opravdu ustoupí při aktivním interaktivním požadavku
                    with app.state.interactive_gate.request():
                        time.sleep(0.12)
                    seen_mid_search = True
                    break
                if not cur["running"]:
                    break
                time.sleep(0.02)

            assert seen_mid_search, "Nepodařilo se zachytit vyhledávání uprostřed běžící indexace"

            # Počkat na doběhnutí indexace
            while time.monotonic() < deadline:
                if not client.get("/api/index/status").json()["running"]:
                    break
                time.sleep(0.05)

            final = client.get("/api/index/status").json()
            assert final["stage"] == "done"
            assert final["result"]["photos_indexed"] == 12
            assert client.get("/api/search").json()["total"] == 12
            assert app.state.interactive_gate.yield_count >= 1
