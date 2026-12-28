"""AI popisy fotek a videí + přepis řeči: úloha na pozadí, detail média, hledání s časem ve videu."""

from __future__ import annotations

import sqlite3
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.hf_models import clean_segments
from findex.server import create_app

from smoke_test import _create_test_video_mp4


class FakeTranscriber:
    model_id = "fake-whisper"
    is_loaded = True

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def transcribe(self, path: str):
        segs = [
            {"start": 0.4, "end": 2.0, "text": "Tady startuje moje raketa."},
            {"start": 3.5, "end": 5.0, "text": "A teď přistává na louce."},
        ]
        return {"segments": segs, "text": " ".join(s["text"] for s in segs), "has_audio": True, "language": "cs"}


def _wait(client: TestClient, url: str, timeout: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(url).json()
        if not st["running"]:
            return st
        time.sleep(0.15)
    raise AssertionError(f"{url} nedoběhlo")


def _find(items, name):
    return next(it for it in items if it["filename"] == name)


def test_captions_transcripts_and_search():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        archive.mkdir()
        Image.new("RGB", (640, 480), (200, 40, 40)).save(archive / "cervena.jpg")
        Image.new("RGB", (640, 480), (40, 70, 200)).save(archive / "modra.jpg")
        _create_test_video_mp4(archive / "vylet.mp4")

        cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        app.state.ai_engine._transcriber = FakeTranscriber()
        client = TestClient(app)

        client.post("/api/index/start", json={"with_post": False})
        assert _wait(client, "/api/index/status")["stage"] == "done"

        st = client.get("/api/ai-text/status").json()
        # Po indexaci se úloha spustí sama (nebo už doběhla)
        if st["running"] or st["totals"]["pending"]:
            client.post("/api/ai-text/start")
            st = _wait(client, "/api/ai-text/status")
        assert st["totals"]["pending"] == 0, st

        items = client.get("/api/search", params={"limit": 50}).json()["items"]
        red = _find(items, "cervena.jpg")
        vid = _find(items, "vylet.mp4")

        d = client.get(f"/api/media/{red['id']}").json()
        assert "červená" in d["ai"]["caption"] and d["ai"]["caption_done"]

        dv = client.get(f"/api/media/{vid['id']}").json()["ai"]
        assert dv["transcript_done"] and dv["has_audio"]
        assert [s["text"] for s in dv["transcript"]][0].startswith("Tady startuje")
        assert dv["scenes"], dv
        assert dv["caption"].startswith("Video") and "raketa" in dv["caption"]

        # Hledání v popisu (bez diakritiky i s ní)
        res = client.get("/api/search", params={"q": "cervena", "limit": 50}).json()["items"]
        hit = _find(res, "cervena.jpg")
        assert "AI popis" in hit["match_reasons"]

        # Hledání v mluveném slově skočí na správný čas videa
        res = client.get("/api/search", params={"q": "přistává", "limit": 50}).json()["items"]
        hv = _find(res, "vylet.mp4")
        assert "Řeč ve videu" in hv["match_reasons"]
        assert abs(hv["matched_segment"]["start_sec"] - 3.5) < 0.6, hv["matched_segment"]

        # Ruční „popsat znovu“
        again = client.post(f"/api/media/{red['id']}/describe", params={"force": True}).json()
        assert again["caption_done"]

        # Pozastavení uživatelem přežije restart (meta) a vrací stejnou strukturu včetně `enabled`
        stopped = client.post("/api/ai-text/stop").json()
        assert stopped["paused_by_user"] is True
        assert "captions" in stopped["enabled"] and "transcripts" in stopped["enabled"]
        assert app.state.db.get_meta("ai_text_paused") == "1"
        started = client.post("/api/ai-text/start").json()
        assert "captions" in started["enabled"] and "transcripts" in started["enabled"]


def test_whisper_cleanup_drops_hallucinations():
    segs = [
        {"start": 0.0, "end": 2.0, "text": " Ahoj, jak se máš?"},
        {"start": 2.0, "end": 4.0, "text": "Titulky vytvořil JohnyX"},
        {"start": 4.0, "end": 6.0, "text": "Ahoj, jak se máš?"},
        {"start": 6.0, "end": 8.0, "text": "Jdeme na výlet."},
    ]
    out = clean_segments(segs, None)
    assert [s["text"] for s in out] == ["Ahoj, jak se máš?", "Jdeme na výlet."]


def test_old_database_gets_ai_text_column():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "findex.db"
        con = sqlite3.connect(p)
        con.execute("CREATE VIRTUAL TABLE media_fts USING fts5(media_id UNINDEXED, filename, ocr_text)")
        con.commit()
        con.close()
        db = FindexDB(str(p))
        cols = [r[1] for r in db._get_conn().execute("PRAGMA table_info(media_fts)")]
        assert "ai_text" in cols


def test_ai_text_job_manager_computes_elapsed_and_eta(monkeypatch):
    from findex.jobs import AiTextJobManager

    class _DummyEngine:
        def totals(self):
            return {"pending": 10}

        def pending_count(self):
            return 10

    now = [1000.0]
    monkeypatch.setattr("findex.jobs.time.time", lambda: now[0])

    mgr = AiTextJobManager(_DummyEngine())
    assert mgr.status()["eta_sec"] is None
    assert mgr.status()["elapsed_sec"] == 0.0

    # Simulujeme běžící úlohu: start v t=1000, načtení modelu 15 s, pak 1 položka / 2 s
    mgr._state.update(running=True, stage="starting", started_at=1000.0)
    now[0] = 1005.0
    mgr._on_progress({"done": 0, "total": 10, "current": "a.jpg"})
    assert mgr.status()["eta_sec"] is None

    # První dokončená položka (t=1020) nastaví referenční bod po načtení modelu
    now[0] = 1020.0
    mgr._on_progress({"done": 1, "total": 10, "current": "b.jpg"})
    # Fallback z work_started_at: 15s / 1 * 9 = 135s
    assert mgr.status()["eta_sec"] == 135.0
    assert mgr.status()["elapsed_sec"] == 20.0

    # Další 3 položky za 6 s -> rychlost 2 s/položka, zbývá 6 položek -> ETA = 12 s
    now[0] = 1026.0
    mgr._on_progress({"done": 4, "total": 10, "current": "e.jpg"})
    st = mgr.status()
    assert st["eta_sec"] == 12.0
    assert st["elapsed_sec"] == 26.0

    # Po dokončení je ETA None a elapsed_sec zafixované na finished_at - started_at
    mgr._state.update(running=False, stage="done", finished_at=1038.0)
    now[0] = 1100.0
    st_done = mgr.status()
    assert st_done["eta_sec"] is None
    assert st_done["elapsed_sec"] == 38.0


def test_speech_transcriber_load_avoids_pipeline_local_files_only_collision(monkeypatch, tmp_path):
    import sys
    import types
    from findex.config import FindexConfig
    from findex.hf_models import SpeechTranscriber

    calls = {}

    class _FakeModel:
        def to(self, dev):
            calls["device"] = dev
            return self

        def eval(self):
            calls["eval"] = True
            return self

    class _FakeProcessor:
        tokenizer = object()
        feature_extractor = object()

    class _AutoModelForSpeechSeq2Seq:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model_id"] = model_id
            calls["model_kwargs"] = kwargs
            return _FakeModel()

    class _AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["proc_id"] = model_id
            calls["proc_kwargs"] = kwargs
            return _FakeProcessor()

    def _fake_pipeline(task, **kwargs):
        assert "model_kwargs" not in kwargs, "pipeline() nesmí dostat model_kwargs s local_files_only"
        assert not isinstance(kwargs.get("model"), str), "pipeline() má dostat už načtený model"
        calls["pipeline_task"] = task
        calls["pipeline_kwargs"] = kwargs
        return "PIPE_OK"

    fake_torch = types.SimpleNamespace(float16="fp16", float32="fp32")
    fake_transformers = types.SimpleNamespace(
        AutoModelForSpeechSeq2Seq=_AutoModelForSpeechSeq2Seq,
        AutoProcessor=_AutoProcessor,
        pipeline=_fake_pipeline,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr("findex.hf_models._device_and_dtype", lambda cfg: ("cpu", "fp32"))

    cfg = FindexConfig(data_dir=str(tmp_path / "data"), models_cache_dir=str(tmp_path / "models"))
    st = SpeechTranscriber(cfg)
    st.load()
    assert st.is_loaded
    assert calls["pipeline_task"] == "automatic-speech-recognition"
    assert calls["model_id"] == cfg.whisper_model
    assert calls["eval"] is True


def test_index_job_manager_weights_video_size_in_eta(monkeypatch, tmp_path):
    from findex.config import FindexConfig
    from findex.jobs import IndexJobManager, AiTextJobManager

    now = [2000.0]
    monkeypatch.setattr("findex.jobs.time.time", lambda: now[0])

    cfg = FindexConfig(data_dir=str(tmp_path / "data"))
    jm = IndexJobManager(cfg, db=None, visual_store=None, face_store=None, mock_ai=True)
    jm._state.update(running=True, stage="starting", started_at=2000.0)

    # 100 fotek + 2 videa: krátké 10 MB (~3 s) a dlouhé 600 MB (~3 min)
    short_b = 10 * 1024 * 1024
    long_b = 600 * 1024 * 1024
    jm._on_progress({"stage": "discovered", "photos": 100, "videos": 2, "videos_bytes": short_b + long_b, "skipped": 0})

    # Rychlé fotky: 50 fotek za 5 s (0.1 s/fotka) -> nesmí předpovědět 5 s, protože čeká 610 MB videí
    jm._on_progress({"stage": "photos", "done": 0, "errors": 0})
    now[0] = 2005.0
    jm._on_progress({"stage": "photos", "done": 50, "errors": 0})
    st_photos = jm.status()
    assert st_photos["eta_sec"] is not None
    assert st_photos["eta_sec"] > 35.0  # zbývajících 50 fotek (5 s) + realistický odhad pro 610 MB videí

    # Krátké 10 MB video hotové za 4 s -> na zbývající 600 MB video musí odhadnout ~240 s (ne 4 s!)
    now[0] = 2010.0
    jm._on_progress({"stage": "photos", "done": 100, "errors": 0})
    jm._on_progress({"stage": "videos", "done": 0, "frames": 0, "videos_bytes_done": 0, "video_bytes": short_b, "errors": 0})
    now[0] = 2014.0
    jm._on_progress({"stage": "videos", "done": 1, "frames": 3, "videos_bytes_done": short_b, "video_bytes": long_b, "errors": 0})
    st_vid = jm.status()
    assert st_vid["eta_sec"] == 240.0

    # AiTextJobManager plynule odpočítává engine eta_sec během dlouhého videa
    class _Dummy:
        def totals(self):
            return {"pending": 2}

    ai = AiTextJobManager(_Dummy())
    ai._state.update(running=True, stage="starting", started_at=2000.0)
    now[0] = 2020.0
    ai._on_progress({"done": 1, "total": 2, "work_done": 5.0, "work_total": 187.0, "eta_sec": 120.0, "current": "long.mp4"})
    assert ai.status()["eta_sec"] == 120.0
    now[0] = 2035.0
    assert ai.status()["eta_sec"] == 105.0


def test_vision_captioner_batch_and_oom_halving(monkeypatch, tmp_path):
    import contextlib
    import sys
    import types
    import numpy as np
    from findex.hf_models import VisionCaptioner

    batch_sizes_seen = []

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape

        def to(self, _dev):
            return self

        def __getitem__(self, item):
            return _FakeTensor(self._arr[item])

    class _FakeTokenizer:
        padding_side = "right"
        pad_token_id = None
        eos_token_id = 2

    class _FakeProcessor:
        tokenizer = _FakeTokenizer()

        def apply_chat_template(self, messages, **kwargs):
            n = len(messages)
            assert kwargs.get("padding") is True
            assert self.tokenizer.padding_side == "left"
            return {"input_ids": _FakeTensor(np.zeros((n, 5), dtype=np.int64))}

        def batch_decode(self, new_tokens, skip_special_tokens=True):
            return [f"Popis #{i}" for i in range(new_tokens.shape[0])]

    class _FakeModel:
        def generate(self, **kwargs):
            n = kwargs["input_ids"].shape[0]
            batch_sizes_seen.append(n)
            if n > 2:
                raise RuntimeError("CUDA out of memory")
            return _FakeTensor(np.zeros((n, 8), dtype=np.int64))

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(inference_mode=contextlib.nullcontext))
    monkeypatch.setattr("findex.hf_models._release_cuda", lambda: None)

    cfg = FindexConfig(data_dir=str(tmp_path / "data"), caption_batch_size=4)
    cap = VisionCaptioner(cfg)
    cap._model = _FakeModel()
    cap._processor = _FakeProcessor()
    cap.device = "cuda"

    imgs = [(Image.new("RGB", (64, 64), (i * 50, 20, 20)), "") for i in range(4)]
    out = cap.describe_photos_batch(imgs)
    assert len(out) == 4
    # Zkusilo 4 -> OOM -> rozpůlilo na 2 + 2 a obě uspěly
    assert batch_sizes_seen == [4, 2, 2]
    assert cap._batch_supported is True


def test_ai_text_engine_batches_photos_and_video_scenes(tmp_path):
    from findex.ai_text import AiTextEngine
    from findex.hf_models import MockCaptioner

    archive = tmp_path / "archive"
    archive.mkdir()
    for i, color in enumerate([(200, 40, 40), (40, 160, 60), (40, 70, 200), (230, 210, 40)]):
        Image.new("RGB", (320, 240), color).save(archive / f"img_{i}.jpg")
    _create_test_video_mp4(archive / "clip.mp4")

    cfg = FindexConfig(
        archive_root=str(archive),
        data_dir=str(tmp_path / "data"),
        cpu_workers=2,
        enable_ocr=False,
        caption_batch_size=3,
    )
    app = create_app(cfg, mock_ai=True)
    app.state.ai_engine._transcriber = FakeTranscriber()

    photo_batches = []
    scene_batches = []

    class _SpyCaptioner(MockCaptioner):
        def describe_photos_batch(self, items):
            photo_batches.append(len(items))
            return super().describe_photos_batch(items)

        def describe_scenes_batch(self, images):
            scene_batches.append(len(images))
            return super().describe_scenes_batch(images)

    app.state.ai_engine._captioner = _SpyCaptioner()
    client = TestClient(app)
    client.post("/api/index/start", json={"with_post": False})
    assert _wait(client, "/api/index/status")["stage"] == "done"

    engine: AiTextEngine = app.state.ai_engine
    res = engine.run_pending()
    assert res["failed"] == 0
    assert engine.pending_count() == 0
    # 4 fotky při caption_batch_size=3 -> jedna dávka 3 fotky (a 1 samostatná fotka)
    assert 3 in photo_batches
    # Scény videa zpracovány dávkově jedním voláním
    assert len(scene_batches) >= 1 and scene_batches[0] >= 2


def test_whisper_cleanup_kills_intra_segment_loops_and_cleans_db(tmp_path):
    import json
    from findex.ai_text import clean_existing_transcripts

    crazy_loop = (
        "Köszönöm, " + "hogy megtaláltad, " * 30 + "Sorry. " * 6
    ).strip()
    segs = [
        {"start": 2.0, "end": 5.0, "text": "Tady jsme dorazili na kopec, je krásný výhled."},
        {"start": 25.0, "end": 26.0, "text": crazy_loop},
        {"start": 26.0, "end": 26.5, "text": "Sorry."},
        {"start": 30.0, "end": 33.0, "text": "Tak jedem dál dolů."},
    ]
    cleaned = clean_segments(segs, None)
    assert [s["text"] for s in cleaned] == [
        "Tady jsme dorazili na kopec, je krásný výhled.",
        "Tak jedem dál dolů.",
    ]

    # Také musí vyhodit čisté opakování jednoho slova v jednom segmentu
    assert clean_segments([{"start": 0.0, "end": 3.0, "text": "Sorry. Sorry. Sorry. Sorry."}], None) == []

    # Pročištění už uložených přepisů v SQLite DB
    db = FindexDB(str(tmp_path / "findex.db"))
    mid = db.upsert_media({
        "rel_path": "v.mp4",
        "filename": "v.mp4",
        "folder": "",
        "media_type": "video",
        "file_size": 100,
        "mtime": 1.0,
        "status": "ok",
    })
    with db.transaction() as tx:
        tx.execute(
            "INSERT INTO media_ai_text(media_id, transcript, transcript_json, transcript_at) VALUES (?, ?, ?, '2025-01-01')",
            (mid, crazy_loop + " Sorry.", json.dumps(segs[1:3], ensure_ascii=False)),
        )
    assert clean_existing_transcripts(db) == 1
    row = db._get_conn().execute("SELECT transcript, transcript_json FROM media_ai_text WHERE media_id = ?", (mid,)).fetchone()
    assert row["transcript"] == ""
    assert json.loads(row["transcript_json"]) == []







def test_missing_originals_do_not_block_background_queues():
    """Soubory, jejichž originál zmizel z disku, nesmí zablokovat frontu AI popisů ani analýzy záběrů.

    Dřív smyčka brala pořád prvních 100 (resp. 64) čekajících; když všechny zůstaly čekat (originál
    chybí), úloha po pár sekundách skončila „Hotovo“ a zbytek archivu se nikdy nezpracoval.
    """
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        archive = tmp / "archive"
        archive.mkdir()
        Image.new("RGB", (320, 240), (200, 40, 40)).save(archive / "cervena.jpg")
        _create_test_video_mp4(archive / "vylet.mp4")

        cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        app.state.ai_engine._transcriber = FakeTranscriber()
        client = TestClient(app)
        client.post("/api/ai-text/stop")
        client.post("/api/analysis/stop")

        client.post("/api/index/start", json={"with_post": False})
        assert _wait(client, "/api/index/status")["stage"] == "done"

        db = app.state.ai_engine.db
        conn = db._get_conn()
        video = dict(conn.execute("SELECT * FROM media_files WHERE media_type = 'video'").fetchone())
        cols = [k for k in video if k != "id"]
        ghosts = 150  # víc než jedna dávka obou front, a seřazené před skutečnými soubory
        with db.transaction() as tx:
            for i in range(ghosts):
                r = dict(video, rel_path=f"zmizelo/v{i}.mp4", filename=f"v{i}.mp4", taken_at="2099-01-01T00:00:00")
                tx.execute(
                    f"INSERT INTO media_files({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [r[k] for k in cols],
                )

        st = client.post("/api/ai-text/start").json()
        st = _wait(client, "/api/ai-text/status")
        assert st["stage"] == "done", st
        assert st["result"]["skipped"] == ghosts, st["result"]
        assert st["totals"]["pending"] == ghosts, st["totals"]
        red_id = conn.execute("SELECT id FROM media_files WHERE filename = 'cervena.jpg'").fetchone()[0]
        assert app.state.ai_engine.media_ai(red_id)["caption_done"]
        assert app.state.ai_engine.media_ai(video["id"])["transcript_done"]

        client.post("/api/analysis/start")
        st = _wait(client, "/api/analysis/status")
        assert st["stage"] == "done", st
        assert st["result"]["skipped"] == ghosts, st["result"]
        assert st["totals"]["analyzed"] >= 2, st["totals"]
        assert st["totals"]["pending"] == ghosts, st["totals"]


_REAL_CUDA_OOM_MSG = (
    "CUDA error: out of memory Search for `cudaErrorMemoryAllocation' in "
    "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information. "
    "CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace "
    "below might be incorrect. For debugging cons"
)


def test_past_cuda_oom_errors_are_automatically_retried_and_permanent_errors_stay_skipped(tmp_path):
    """Všechny dřívější chyby CUDA out of memory v DB se automaticky zařadí zpět a zkusí znovu."""
    archive = tmp_path / "archive"
    archive.mkdir()
    Image.new("RGB", (320, 240), (200, 40, 40)).save(archive / "cervena.jpg")
    Image.new("RGB", (320, 240), (40, 160, 60)).save(archive / "trvala_chyba.jpg")
    _create_test_video_mp4(archive / "video_oom_popis.mp4")
    _create_test_video_mp4(archive / "video_oom_prepis.mp4")

    cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp_path / "data"), cpu_workers=2, enable_ocr=False)
    app = create_app(cfg, mock_ai=True)
    app.state.ai_engine._transcriber = FakeTranscriber()
    app.state.ai_engine.cuda_retry_delay_sec = 0.0
    client = TestClient(app)
    client.post("/api/ai-text/stop")

    client.post("/api/index/start", json={"with_post": False})
    assert _wait(client, "/api/index/status")["stage"] == "done"

    engine = app.state.ai_engine
    conn = engine.db._get_conn()
    ids = {r["filename"]: int(r["id"]) for r in conn.execute("SELECT id, filename FROM media_files").fetchall()}

    # Simulujeme starý stav databáze: fotka a video s CUDA OOM v caption_error, video s CUDA OOM v transcript_error
    # a jednu fotku s trvalou chybou (chybějící soubor).
    with engine.db.transaction() as tx:
        tx.execute(
            "INSERT OR REPLACE INTO media_ai_text(media_id, caption_at, caption_error) VALUES (?, NULL, ?)",
            (ids["cervena.jpg"], _REAL_CUDA_OOM_MSG),
        )
        tx.execute(
            "INSERT OR REPLACE INTO media_ai_text(media_id, caption_at, caption_error) VALUES (?, NULL, ?)",
            (ids["trvala_chyba.jpg"], "Obrázek nejde načíst (odpojený disk a chybí náhled)."),
        )
        tx.execute(
            "INSERT OR REPLACE INTO media_ai_text(media_id, transcript, transcript_json, transcript_at, caption_at, caption_error) "
            "VALUES (?, 'Ahoj světe', '[]', '2026-01-01', NULL, ?)",
            (ids["video_oom_popis.mp4"], _REAL_CUDA_OOM_MSG),
        )
        tx.execute(
            "INSERT OR REPLACE INTO media_ai_text(media_id, caption, caption_at, transcript_at, transcript_error) "
            "VALUES (?, 'Hotový popis', '2026-01-01', NULL, ?)",
            (ids["video_oom_prepis.mp4"], "CUDA out of memory. Tried to allocate 1.50 GiB."),
        )

    assert engine.pending_count() == 3
    assert set(engine.pending_ids(None)) == {
        ids["cervena.jpg"],
        ids["video_oom_popis.mp4"],
        ids["video_oom_prepis.mp4"],
    }
    assert engine.media_ai(ids["cervena.jpg"])["error_retryable"] is True
    assert engine.media_ai(ids["video_oom_popis.mp4"])["error_retryable"] is True
    assert engine.media_ai(ids["video_oom_prepis.mp4"])["error_retryable"] is True
    assert engine.media_ai(ids["trvala_chyba.jpg"])["error_retryable"] is False

    res = engine.run_pending()
    assert res["failed"] == 0, res
    assert engine.pending_count() == 0

    ai_red = engine.media_ai(ids["cervena.jpg"])
    assert ai_red["caption_done"] is True
    assert ai_red["caption_error"] is None
    assert ai_red["error_retryable"] is False
    assert "červená" in ai_red["caption"]

    ai_vcap = engine.media_ai(ids["video_oom_popis.mp4"])
    assert ai_vcap["caption_done"] is True
    assert ai_vcap["caption_error"] is None
    assert ai_vcap["caption"]

    ai_vasr = engine.media_ai(ids["video_oom_prepis.mp4"])
    assert ai_vasr["transcript_done"] is True
    assert ai_vasr["transcript_error"] is None
    assert ai_vasr["transcript"]

    # Trvalá chyba nebyla zbytečně opakována
    ai_perm = engine.media_ai(ids["trvala_chyba.jpg"])
    assert ai_perm["caption_done"] is False
    assert "Obrázek nejde načíst" in (ai_perm["caption_error"] or "")


def test_future_cuda_oom_triggers_vram_recovery_and_immediate_retry(tmp_path):
    """Při budoucí chybě CUDA OOM engine uvolní konkurenční model i VRAM hledání a soubor hned zkusí znovu."""
    from findex.hf_models import MockCaptioner

    archive = tmp_path / "archive"
    archive.mkdir()
    Image.new("RGB", (320, 240), (200, 40, 40)).save(archive / "fotka.jpg")
    _create_test_video_mp4(archive / "video.mp4")

    cfg = FindexConfig(archive_root=str(archive), data_dir=str(tmp_path / "data"), cpu_workers=2, enable_ocr=False)
    app = create_app(cfg, mock_ai=True)
    engine = app.state.ai_engine
    engine.cuda_retry_delay_sec = 0.0

    vram_pressure_calls = []
    transcriber_unloads = []
    captioner_unloads = []
    engine.on_vram_pressure = lambda: vram_pressure_calls.append(1)

    class _FlakyCaptioner(MockCaptioner):
        def __init__(self):
            self.photo_calls = 0
            self.video_calls = 0

        def unload(self):
            captioner_unloads.append(1)

        def describe_photo(self, img, context=""):
            self.photo_calls += 1
            if self.photo_calls == 1:
                raise RuntimeError(_REAL_CUDA_OOM_MSG)
            return super().describe_photo(img, context=context)

        def describe_video(self, frames, speech="", context=""):
            self.video_calls += 1
            if self.video_calls == 1:
                raise RuntimeError(_REAL_CUDA_OOM_MSG)
            return super().describe_video(frames, speech=speech, context=context)

    class _FlakyTranscriber(FakeTranscriber):
        def __init__(self):
            self.calls = 0

        def unload(self):
            transcriber_unloads.append(1)

        def transcribe(self, path: str):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("CUDA out of memory")
            return super().transcribe(path)

    cap = _FlakyCaptioner()
    tr = _FlakyTranscriber()
    engine._captioner = cap
    engine._transcriber = tr

    client = TestClient(app)
    client.post("/api/ai-text/stop")
    client.post("/api/index/start", json={"with_post": False})
    assert _wait(client, "/api/index/status")["stage"] == "done"

    res = engine.run_pending()
    assert res["failed"] == 0, res
    assert engine.pending_count() == 0
    assert cap.photo_calls == 2
    assert cap.video_calls == 2
    assert tr.calls == 2
    assert len(vram_pressure_calls) >= 3
    assert len(transcriber_unloads) >= 2
    assert len(captioner_unloads) >= 1


def test_deferred_cuda_retry_and_next_run_recovery(tmp_path):
    """Pokud OOM přetrvá i při okamžitých pokusech, zkusí se na konci běhu a případně v příštím běhu."""
    from findex.hf_models import MockCaptioner

    archive = tmp_path / "archive"
    archive.mkdir()
    Image.new("RGB", (320, 240), (40, 70, 200)).save(archive / "modra.jpg")

    cfg = FindexConfig(
        archive_root=str(archive), data_dir=str(tmp_path / "data"), cpu_workers=2, enable_ocr=False, enable_transcripts=False
    )
    app = create_app(cfg, mock_ai=True)
    engine = app.state.ai_engine
    engine.cuda_retry_attempts = 2
    engine.cuda_retry_delay_sec = 0.0

    # A) Selžou oba okamžité pokusy v hlavním průchodu, ale závěrečný opakovací průchod už uspěje
    class _PassTwoCaptioner(MockCaptioner):
        def __init__(self):
            self.calls = 0

        def describe_photo(self, img, context=""):
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError(_REAL_CUDA_OOM_MSG)
            return super().describe_photo(img, context=context)

    cap = _PassTwoCaptioner()
    engine._captioner = cap

    client = TestClient(app)
    client.post("/api/ai-text/stop")
    client.post("/api/index/start", json={"with_post": False})
    assert _wait(client, "/api/index/status")["stage"] == "done"

    res = engine.run_pending()
    assert res["failed"] == 0, res
    assert engine.pending_count() == 0
    assert cap.calls == 3

    # B) GPU zůstane plná celý první běh -> nespadne do nekonečné smyčky, zůstane pending a uspěje v dalším běhu
    mid = engine.db._get_conn().execute("SELECT id FROM media_files WHERE filename = 'modra.jpg'").fetchone()[0]
    with engine.db.transaction() as tx:
        tx.execute("UPDATE media_ai_text SET caption = '', caption_at = NULL, caption_error = NULL WHERE media_id = ?", (mid,))

    allow_ok = {"ok": False}

    class _BusyThenFreeCaptioner(MockCaptioner):
        def describe_photo(self, img, context=""):
            if not allow_ok["ok"]:
                raise RuntimeError(_REAL_CUDA_OOM_MSG)
            return super().describe_photo(img, context=context)

    engine._captioner = _BusyThenFreeCaptioner()
    res1 = engine.run_pending()
    assert res1["failed"] == 1
    assert engine.pending_count() == 1
    assert engine.media_ai(mid)["error_retryable"] is True

    allow_ok["ok"] = True
    res2 = engine.run_pending()
    assert res2["failed"] == 0, res2
    assert engine.pending_count() == 0
    assert engine.media_ai(mid)["caption_done"] is True
    assert engine.media_ai(mid)["caption_error"] is None


def test_vision_captioner_and_whisper_oom_fallbacks(monkeypatch, tmp_path):
    """VisionCaptioner při OOM zmenší fotku / ubere snímky videa a Whisper rozpůlí batch_size."""
    import numpy as np
    from findex.hf_models import SpeechTranscriber, VisionCaptioner

    cfg = FindexConfig(data_dir=str(tmp_path / "data"))
    cap = VisionCaptioner(cfg)
    photo_sides = []

    def _fake_gen_photo(images, prompt, max_new_tokens):
        side = max(images[0].size)
        photo_sides.append(side)
        if side > 512:
            raise RuntimeError(_REAL_CUDA_OOM_MSG)
        return "Fotka v menším rozlišení."

    monkeypatch.setattr("findex.hf_models._release_cuda", lambda: None)
    monkeypatch.setattr(cap, "_generate", _fake_gen_photo)
    assert cap.describe_photo(Image.new("RGB", (1200, 900), (10, 20, 30))) == "Fotka v menším rozlišení."
    assert photo_sides == [896, 512]

    video_attempts = []

    def _fake_gen_video(images, prompt, max_new_tokens):
        video_attempts.append((len(images), max(images[0].size)))
        if len(images) > 2:
            raise RuntimeError("CUDA error: out of memory")
        return "Shrnutí ze 2 snímků."

    monkeypatch.setattr(cap, "_generate", _fake_gen_video)
    frames = [Image.new("RGB", (600, 400), (i * 30, 10, 10)) for i in range(6)]
    assert cap.describe_video(frames) == "Shrnutí ze 2 snímků."
    assert video_attempts == [(6, 448), (4, 336), (2, 280)]

    # Whisper batch_size halving 8 -> 4 -> 2
    st = SpeechTranscriber(cfg)
    whisper_batches = []

    def _fake_pipe(inp, **kwargs):
        bs = kwargs["batch_size"]
        whisper_batches.append(bs)
        if bs > 2:
            raise RuntimeError("CUDA error: out of memory")
        return {"chunks": [{"timestamp": (0.0, 2.0), "text": "Ahoj tady test."}]}

    st._pipe = _fake_pipe
    monkeypatch.setattr(st, "detect_language", lambda audio: "cs")
    audio = np.full(16000 * 2, 0.2, dtype=np.float32)
    out = st.transcribe_audio(audio)
    assert whisper_batches == [8, 4, 2]
    assert st._adaptive_batch_cap == 2
    assert "Ahoj tady test." in out["text"]

