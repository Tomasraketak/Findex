"""
Sloučení duplicit nesmí nikdy přijít o data: pád programu v kterémkoli kroku, chyba disku, soubory lišící se
jediným bajtem. Po každém pokusu musí být na každé původní cestě přesně původní obsah.

Jiný disk k vyzkoušení (třeba NTFS): ``FINDEX_LINK_TEST_DIR=/cesta pytest tests/test_link_safety.py``.
"""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from findex import link_duplicates as ld
from findex.config import FindexConfig
from findex.db import FindexDB

ROOT = Path(__file__).resolve().parents[1]

# Sloučí archiv a při N-tém volání operace na souborech se proces okamžitě ukončí, bez úklidu (jako při pádu)
CHILD = r'''
import os, sys, time
from findex import link_duplicates as ld
from findex.config import FindexConfig
from findex.db import FindexDB
arch, data, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = FindexConfig(archive_root=arch, data_dir=data); cfg.ensure_ssd_dirs()
job = ld.LinkDuplicatesJob(cfg, FindexDB(cfg.db_path))
def wait():
    while job.busy: time.sleep(0.005)
    return job.status()
job.analyze(); plan_id = wait()["plan_id"]
count = 0
def guard(name):
    real = getattr(os, name)
    def f(*a, **k):
        global count
        if ld.TMP_PREFIX not in str(a) and arch not in str(a): return real(*a, **k)
        count += 1
        if count == n: os._exit(77)
        out = real(*a, **k)
        count += 1
        if count == n: os._exit(77)
        return out
    setattr(os, name, f)
for name in ("link", "replace", "unlink", "lstat"): guard(name)
job.link(plan_id); st = wait()
assert st["stage"] == "done" and st["result"]["missing"] == 0, st
print(count, st["result"]["linked"])
'''


@pytest.fixture()
def disk():
    with tempfile.TemporaryDirectory(dir=os.environ.get("FINDEX_LINK_TEST_DIR") or None) as t:
        probe = Path(t) / "p1"
        probe.write_bytes(b"x")
        try:
            os.link(probe, Path(t) / "p2")
        except OSError:
            pytest.skip("Disk neumí pevné odkazy")
        yield Path(t)


def _hashes(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and not p.name.startswith(ld.TMP_PREFIX)}


def _fill(root: Path) -> dict:
    for name, data in {"a/foto.jpg": b"A" * 9000, "b/foto.jpg": b"A" * 9000, "c/kopie.jpg": b"A" * 9000,
                       "a/video.mp4": b"V" * 200_000, "zaloha/video.mp4": b"V" * 200_000,
                       "a/jina.jpg": b"A" * 8999 + b"B"}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return _hashes(root)


def _child(arch: Path, data: Path, n: int) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", CHILD, str(arch), str(data), str(n)], capture_output=True, text=True,
                          cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}, timeout=120)


def test_crash_at_any_moment_loses_nothing(disk, tmp_path):
    arch = disk / "cely"
    before = _fill(arch)
    res = _child(arch, tmp_path / "cely", 0)
    assert res.returncode == 0, res.stderr
    steps, linked = map(int, res.stdout.split())
    assert linked == 3 and steps > 20 and _hashes(arch) == before

    def crash(n: int) -> None:
        root = disk / f"pad{n}"
        assert _fill(root) == before
        res = _child(root, tmp_path / f"pad{n}", n)
        assert res.returncode == 77, (n, res.stderr)
        assert _hashes(root) == before, f"po pádu v kroku {n} něco chybí"
        # Nové spuštění po pádu práci dokončí a uklidí
        cfg = FindexConfig(archive_root=str(root), data_dir=str(tmp_path / f"pad{n}"))
        db = FindexDB(cfg.db_path)
        try:
            job = ld.LinkDuplicatesJob(cfg, db)
            _run(job)
            assert _hashes(root) == before, n
            assert (root / "c/kopie.jpg").stat().st_nlink == 3 and (root / "a/video.mp4").stat().st_nlink == 2, n
        finally:
            db.close()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(crash, range(1, steps + 1)))


def _run(job) -> dict:
    job.analyze()
    while job.busy:
        time.sleep(0.005)
    st = job.status()
    if st["plan_id"]:
        job.link(st["plan_id"])
        while job.busy:
            time.sleep(0.005)
    return job.status()


def test_many_random_files_with_disk_errors_and_a_reader(disk, tmp_path, monkeypatch):
    """Stovky souborů, skoro stejné dvojice, náhodné chyby disku a souběžné čtení: každá cesta drží svůj obsah."""
    rng = random.Random(7)
    arch = disk / "archiv"
    base = [rng.randbytes(rng.choice([10, 5000, 70_000, 200_000])) for _ in range(60)]
    for i in range(500):
        data = bytearray(rng.choice(base))
        if rng.random() < 0.3:  # liší se jediným bajtem, často uprostřed (částečný hash to nepozná)
            data[len(data) // 2] ^= 1
        p = arch / f"s{i % 23}" / f"{i}.{rng.choice(['jpg', 'mp4', 'arw'])}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        os.utime(p, (1.6e9 + rng.randrange(10**7),) * 2)
    before = _hashes(arch)

    for name in ("link", "replace"):
        real = getattr(os, name)

        def flaky(*a, _real=real, **k):
            if rng.random() < 0.15:
                raise OSError(5, "chyba disku")
            return _real(*a, **k)

        monkeypatch.setattr(ld.os, name, flaky)

    stop, bad, gaps = threading.Event(), [], []

    def reader() -> None:
        r = random.Random(1)
        names = list(before)
        while not stop.is_set():
            rel = r.choice(names)
            for _ in range(20):
                try:
                    data = (arch / rel).read_bytes()
                    break
                except PermissionError:  # Windows: přesně v okamžiku nahrazení
                    time.sleep(0.005)
                except FileNotFoundError:
                    gaps.append(rel)
                    time.sleep(0.005)
            else:
                bad.append(f"{rel}: nejde otevřít")
                continue
            if hashlib.sha256(data).hexdigest() != before[rel]:
                bad.append(rel)

    t = threading.Thread(target=reader)
    t.start()
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    try:
        first = _run(ld.LinkDuplicatesJob(cfg, db))
        assert first["result"]["linked"] > 50 and first["result"]["skipped"] > 0 and first["result"]["missing"] == 0
        monkeypatch.undo()
        assert _hashes(arch) == before
        stop.set()
        t.join()
        _run(ld.LinkDuplicatesJob(cfg, db))
        assert _hashes(arch) == before and not bad
        if not os.environ.get("FINDEX_LINK_TEST_DIR"):  # linuxový ovladač NTFS jméno na okamžik skryje, Windows nemají
            assert not gaps
        # A opravdu je každý obsah na disku jen jednou
        assert len({p.stat().st_ino for p in arch.rglob("*") if p.is_file()}) == len(set(before.values()))
    finally:
        stop.set()
        t.join()
        db.close()


def test_missing_file_is_reported(disk, tmp_path):
    arch = disk / "archiv"
    _fill(arch)
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp_path / "data"))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    try:
        job = ld.LinkDuplicatesJob(cfg, db)
        job.analyze()
        while job.busy:
            time.sleep(0.005)
        (arch / "b/foto.jpg").unlink()  # smaže někdo jiný mezi kontrolou a sloučením
        job.link(job.status()["plan_id"])
        while job.busy:
            time.sleep(0.005)
        res = job.status()["result"]
        assert res["checked"] == 5 and res["missing"] == 1 and res["missing_list"][0].endswith("foto.jpg")
        assert (arch / "a/foto.jpg").read_bytes() == (arch / "c/kopie.jpg").read_bytes() == b"A" * 9000
    finally:
        db.close()


def _job(arch: Path, data: Path):
    cfg = FindexConfig(archive_root=str(arch), data_dir=str(data))
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    return ld.LinkDuplicatesJob(cfg, db), db


def _analyze(job) -> dict:
    job.analyze()
    while job.busy:
        time.sleep(0.005)
    return job.status()


@pytest.mark.skipif(os.name == "nt", reason="složku s otevřeným souborem Windows nepřejmenují; tam se odpojuje virtuální disk")
@pytest.mark.parametrize("call", ["link", "replace", "lstat", "fsync"])
def test_disk_pulled_out_at_any_step(disk, tmp_path, monkeypatch, call):
    """Celý archiv v půlce práce zmizí. Findex hned přestane, nic nehlásí jako ztracené a po připojení naváže."""
    for n in range(1, 9):
        arch = disk / f"d{n}"
        before = _fill(arch)
        job, db = _job(arch, tmp_path / f"d{n}")
        try:
            plan_id = _analyze(job)["plan_id"]
            real, count = getattr(os, call), [0]

            def pulled(*a, **k):
                count[0] += 1
                if count[0] == n and arch.exists():
                    arch.rename(disk / "odpojeno")
                return real(*a, **k)

            with monkeypatch.context() as m:
                m.setattr(ld.os, call, pulled)
                job.link(plan_id)
                while job.busy:
                    time.sleep(0.005)
            if not (disk / "odpojeno").exists():
                break  # tolik volání už nenastalo
            st = job.status()
            assert st["stage"] == "error" and "odpojil" in st["error"], (n, st)
            assert st["result"]["missing"] == 0 and st["result"]["checked"] == 0
            assert _hashes(disk / "odpojeno") == before, n
            (disk / "odpojeno").rename(arch)
            st = _analyze(job)
            assert st["recovered"]["missing"] == 0 and st["recovered"]["restored"] == [], (n, st)
            if st["plan_id"]:
                job.link(st["plan_id"])
                while job.busy:
                    time.sleep(0.005)
            assert _hashes(arch) == before
            assert (arch / "c/kopie.jpg").stat().st_nlink == 3 and (arch / "a/video.mp4").stat().st_nlink == 2, n
            assert not list((tmp_path / f"d{n}" / "protokoly").glob("rozpracovano*"))
        finally:
            db.close()


@pytest.mark.parametrize("tmp_left", [True, False])
@pytest.mark.parametrize("moved", [True, False])
def test_name_lost_by_power_cut_is_restored(disk, tmp_path, monkeypatch, tmp_left, moved):
    """Nejhorší případ: po výpadku na cestě nic není. Findex soubor vrátí, i když má disk jiné písmeno."""
    arch = disk / "D"
    before = _fill(arch)
    job, db = _job(arch, tmp_path / "data")
    try:
        plan_id = _analyze(job)["plan_id"]

        real = ld._replace_patiently

        def cut(src, dst, retry):
            if ld.TMP_PREFIX not in src.name:  # záznam o rozdělané práci
                return real(src, dst, retry)
            os.unlink(dst)
            if not tmp_left:
                os.unlink(src)
            raise KeyboardInterrupt  # proces skončil

        monkeypatch.setattr(ld, "_replace_patiently", cut)
        monkeypatch.setattr(ld, "_remove_tmp", lambda *_a: None)
        monkeypatch.setattr(ld.LinkDuplicatesJob, "_final_check", lambda *_a: (0, []))
        monkeypatch.setattr(threading, "excepthook", lambda *_a: None)
        job.link(plan_id)
        job._thread.join()
    finally:
        db.close()
    monkeypatch.undo()
    assert len(_hashes(arch)) == len(before) - 1
    if moved:
        arch = arch.rename(disk / "E")
    job, db = _job(arch, tmp_path / "data")
    try:
        st = _analyze(job)
        assert len(st["recovered"]["restored"]) == 1 and st["recovered"]["missing"] == 0, st
        assert _hashes(arch) == before
        assert _analyze(job)["recovered"] is None
    finally:
        db.close()


def test_data_is_forced_to_disk_before_the_copy_goes(disk, tmp_path, monkeypatch):
    """Čerstvě zkopírovaný soubor může být jen v paměti: ponechaná data se musí zapsat dřív, než kopie zmizí."""
    arch = disk / "archiv"
    _fill(arch)
    steps, real_flush, real_replace = [], ld._flush, ld._replace_patiently
    monkeypatch.setattr(ld, "_flush", lambda p: (steps.append(("flush", p.stat().st_ino)), real_flush(p)))

    def replace(src, dst, retry):
        if ld.TMP_PREFIX in src.name:
            steps.append(("replace", src.stat().st_ino))
        real_replace(src, dst, retry)

    monkeypatch.setattr(ld, "_replace_patiently", replace)
    job, db = _job(arch, tmp_path / "data")
    try:
        assert _run(job)["result"]["linked"] == 3
    finally:
        db.close()
    at = [i for i, s in enumerate(steps) if s[0] == "replace"]
    assert len(at) == 3
    for i in at:
        ino = steps[i][1]
        assert steps[i - 2:i] == [("flush", ino)] * 2 and steps[i + 1] == ("flush", ino)
