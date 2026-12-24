"""Sloučení duplicit pevnými odkazy: data jednou, soubor ve všech složkách, při jakékoli pochybnosti beze změny."""

from __future__ import annotations

import csv
import hashlib
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex import link_duplicates as ld
from findex.config import FindexConfig
from findex.db import FindexDB
from findex.server import create_app

OLD, NEW = 1_600_000_000, 1_700_000_000


def _write(p: Path, data: bytes, mtime: int = OLD) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.utime(p, (mtime, mtime))
    return p


def _contents(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _wait(job, timeout=30.0):
    deadline = time.time() + timeout
    while job.busy and time.time() < deadline:
        time.sleep(0.02)
    assert not job.busy
    return job.status()


@pytest.fixture()
def env(tmp_path):
    arch = tmp_path / "archiv"
    arch.mkdir()
    probe = _write(tmp_path / "p1", b"x")
    try:
        os.link(probe, tmp_path / "p2")
    except OSError:
        pytest.skip("Dočasný disk neumí pevné odkazy")
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    yield arch, cfg, db
    db.close()


def test_links_all_kinds_and_keeps_every_path(env):
    arch, cfg, db = env
    photo, video, raw = b"\xff\xd8" + b"p" * 200_000, b"v" * 900_000, b"r" * 300_000
    _write(arch / "Mobil/a.jpg", photo, NEW)
    _write(arch / "Vylet/a.jpg", photo, OLD)  # nejstarší datum → tahle data zůstanou
    _write(arch / "Zaloha/jine jmeno.JPG", photo, NEW + 5)
    _write(arch / "Mobil/klip.mp4", video)
    _write(arch / "Strih/klip.mp4", video)
    _write(arch / "RAW/x.arw", raw)
    _write(arch / "Zaloha/x.arw", raw)
    # Stejná velikost, začátek i konec, liší se jediný bajt uprostřed → nesmí se sloučit
    _write(arch / "Mobil/b.jpg", b"s" * 500_000)
    _write(arch / "Vylet/b.jpg", b"s" * 250_000 + b"X" + b"s" * 249_999)
    _write(arch / "poznamky.txt", b"t" * 100)
    _write(arch / "Vylet/poznamky.txt", b"t" * 100)
    before = _contents(arch)

    job = ld.LinkDuplicatesJob(cfg, db)
    job.analyze()
    st = _wait(job)
    assert st["stage"] == "ready", st
    assert _contents(arch) == before
    assert not os.path.samefile(arch / "Mobil/a.jpg", arch / "Vylet/a.jpg"), "Hledání nesmí nic změnit"
    assert st["plan"]["videos"] == 1

    with pytest.raises(ld.LinkError):
        job.link("cizi-plan")
    job.link(st["plan_id"])
    st = _wait(job)
    assert st["stage"] == "done" and st["result"]["skipped"] == 0, st
    assert _contents(arch) == before, "Každá cesta musí mít dál stejný obsah"
    assert st["result"]["linked"] == 4
    assert st["result"]["freed_bytes"] == 2 * len(photo) + len(video) + len(raw)
    assert (arch / "Mobil/a.jpg").stat().st_nlink == 3
    assert int((arch / "Mobil/a.jpg").stat().st_mtime) == OLD
    assert os.path.samefile(arch / "Mobil/klip.mp4", arch / "Strih/klip.mp4")
    assert os.path.samefile(arch / "RAW/x.arw", arch / "Zaloha/x.arw")
    assert not os.path.samefile(arch / "Mobil/b.jpg", arch / "Vylet/b.jpg")
    assert not os.path.samefile(arch / "poznamky.txt", arch / "Vylet/poznamky.txt")
    assert not list(arch.rglob(ld.TMP_PREFIX + "*"))
    with open(st["result"]["log"], encoding="utf-8-sig") as f:
        assert len(list(csv.reader(f, delimiter=";"))) == 1 + 4

    # Smazání jednoho jména ostatní nechá být
    (arch / "Vylet/a.jpg").unlink()
    assert (arch / "Mobil/a.jpg").read_bytes() == photo

    # Podruhé už není co slučovat (kromě dvojice, která se liší uvnitř)
    job.analyze()
    st = _wait(job)
    assert st["plan"]["files"] == 1 and st["plan"]["already_linked_files"] == 3


def test_file_changed_after_analysis_is_left_alone(env):
    arch, cfg, db = env
    a, b = _write(arch / "a/f.jpg", b"1" * 5000), _write(arch / "b/f.jpg", b"1" * 5000, NEW)
    job = ld.LinkDuplicatesJob(cfg, db)
    job.analyze()
    plan_id = _wait(job)["plan_id"]
    _write(b, b"2" * 5000, NEW + 60)
    job.link(plan_id)
    st = _wait(job)
    assert st["result"]["linked"] == 0 and st["result"]["skipped"] == 1
    assert a.read_bytes() == b"1" * 5000 and b.read_bytes() == b"2" * 5000


@pytest.mark.parametrize("broken", ["link", "replace"])
def test_failure_leaves_original_untouched(env, monkeypatch, broken):
    arch, cfg, db = env
    a, b = _write(arch / "a/f.jpg", b"1" * 5000), _write(arch / "b/f.jpg", b"1" * 5000, NEW)
    job = ld.LinkDuplicatesJob(cfg, db)
    job.analyze()
    plan_id = _wait(job)["plan_id"]

    real = getattr(os, broken)

    def boom(src, dst, **k):
        if str(arch) in str(dst):
            raise PermissionError(13, "otevřeno jinde")
        return real(src, dst, **k)

    monkeypatch.setattr(ld.os, broken, boom)
    job.link(plan_id)
    st = _wait(job)
    monkeypatch.undo()
    assert st["result"]["linked"] == 0 and st["result"]["freed_bytes"] == 0
    assert "otevřený" in st["result"]["skipped_list"][0]["reason"]
    assert b.read_bytes() == b"1" * 5000 and b.stat().st_nlink == 1 and int(b.stat().st_mtime) == NEW
    assert a.stat().st_nlink == 1
    assert not list(arch.rglob(ld.TMP_PREFIX + "*"))


def test_unsupported_disk_is_only_reported_and_crash_leftover_is_cleaned(env, monkeypatch):
    arch, cfg, db = env
    a = _write(arch / "a/f.jpg", b"1" * 5000)
    _write(arch / "b/f.jpg", b"1" * 5000)
    left = arch / "b" / f"{ld.TMP_PREFIX}abc{ld.TMP_SUFFIX}"
    os.link(a, left)  # jako po pádu mezi vytvořením odkazu a přejmenováním
    job = ld.LinkDuplicatesJob(cfg, db)

    real = ld.volume_info
    monkeypatch.setattr(ld, "volume_info", lambda p: {**real(p), "fs": "exFAT", "supports_hardlinks": False})
    job.analyze()
    st = _wait(job)
    assert st["plan_id"] is None and st["plan"]["files"] == 0 and st["plan"]["unsupported_files"] == 1
    monkeypatch.setattr(ld, "volume_info", real)

    job.analyze()
    job.link(_wait(job)["plan_id"])
    assert _wait(job)["result"]["linked"] == 1
    assert not left.exists() and a.stat().st_nlink == 2


def test_api_flow_updates_duplicates_and_does_not_reindex(env):
    arch, cfg, db = env
    db.close()
    for i, name in enumerate(("a/x.jpg", "b/x.jpg", "c/x.jpg")):
        (arch / name).parent.mkdir()
        Image.new("RGB", (320, 240), (200, 40, 40)).save(arch / name, quality=90)
        os.utime(arch / name, (OLD + i * 10 ** 6, OLD + i * 10 ** 6))
    app = create_app(cfg, mock_ai=True)
    c = TestClient(app)

    def index():
        c.post("/api/index/start", json={"with_post": True})
        time.sleep(0.2)
        while c.get("/api/index/status").json()["running"]:
            time.sleep(0.1)
        return c.get("/api/index/status").json()

    index()
    assert c.get("/api/duplicates").json()["summary"]["wasted_bytes"] > 0
    assert c.post("/api/duplicates/link/start", json={"plan_id": "x", "confirm": True}).status_code == 409
    c.post("/api/duplicates/link/analyze")
    st = _wait(app.state.link_job)
    assert c.post("/api/duplicates/link/start", json={"plan_id": st["plan_id"]}).status_code == 400, "bez potvrzení ne"
    c.post("/api/duplicates/link/start", json={"plan_id": st["plan_id"], "confirm": True})
    assert _wait(app.state.link_job)["result"]["linked"] == 2

    d = c.get("/api/duplicates").json()
    assert d["summary"]["group_count"] == 0 and d["summary"]["wasted_bytes"] == 0 and d["groups"] == []
    assert d["summary"]["linked_groups"] == 1 and d["summary"]["linked_bytes"] > 0
    assert c.get("/api/status").json()["stats"]["duplicate_groups"] == 0
    # Sloučené soubory mají jiný čas změny, ale znovu se neindexují a všechny tři jsou pořád v galerii
    photos, videos, skipped = [], [], 0
    from findex.indexer import same_file_signature
    for r in app.state.db._get_conn().execute("SELECT rel_path, file_size, mtime FROM media_files").fetchall():
        s = (arch / r["rel_path"]).stat()
        assert same_file_signature(r["file_size"], r["mtime"], s.st_size, s.st_mtime)
        skipped += 1
    assert skipped == 3
