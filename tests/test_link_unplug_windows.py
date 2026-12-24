"""
Vytržení disku a výpadek proudu na skutečných Windows: archiv je na virtuálním NTFS disku, který se během slučování
odpojí, nebo se uprostřed zápisů pořídí snímek celého disku (tak by vypadal po výpadku proudu).

Připojuje a formátuje virtuální disk (potřebuje správce), proto se spouští jen s ``FINDEX_VHD_TEST=1``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt" or os.environ.get("FINDEX_VHD_TEST") != "1",
                                reason="jen Windows se správcem a FINDEX_VHD_TEST=1")
ROOT = Path(__file__).resolve().parents[1]
DRIVE = "V:"

CHILD = r'''
import json, sys, time
from findex import link_duplicates as ld
from findex.config import FindexConfig
from findex.db import FindexDB
cfg = FindexConfig(archive_root=sys.argv[1], data_dir=sys.argv[2]); cfg.ensure_ssd_dirs()
job = ld.LinkDuplicatesJob(cfg, FindexDB(cfg.db_path))
def wait():
    while job.busy: time.sleep(0.002)
    return job.status()
job.analyze(); st = wait(); recovered = st["recovered"]
print("START", flush=True)
if st["plan_id"]:
    job.link(st["plan_id"]); st = wait()
print(json.dumps({"stage": st["stage"], "error": st["error"], "result": st["result"], "recovered": recovered}), flush=True)
'''


def _diskpart(*lines: str) -> None:
    with tempfile.TemporaryDirectory() as t:
        script = Path(t) / "s.txt"
        script.write_text("\n".join(lines), encoding="ascii")
        for attempt in range(4):
            res = subprocess.run(["diskpart", "/s", str(script)], capture_output=True, text=True, errors="replace")
            if res.returncode == 0:
                return
            time.sleep(1 + attempt)
        raise AssertionError(res.stdout)


def _attach(vhd: Path) -> None:
    _diskpart(f'select vdisk file="{vhd}"', "attach vdisk")
    for _ in range(100):
        if os.path.isdir(DRIVE + "\\"):
            return
        time.sleep(0.1)
    _diskpart(f'select vdisk file="{vhd}"', "select partition 1", f"assign letter={DRIVE[0]}")


def _detach(vhd: Path) -> None:
    _diskpart(f'select vdisk file="{vhd}"', "detach vdisk")


@pytest.fixture(scope="module")
def vhd(tmp_path_factory):
    path = tmp_path_factory.mktemp("vhd") / "disk.vhd"
    _diskpart(f'create vdisk file="{path}" maximum=200 type=fixed', f'select vdisk file="{path}"', "attach vdisk",
              "create partition primary", "format fs=ntfs quick", f"assign letter={DRIVE[0]}")
    yield path
    _detach(path)


def _fill(arch: Path, seed: int) -> dict:
    rng = random.Random(seed)
    for i in range(150):
        data = rng.randbytes(rng.choice([700, 9000, 60_000]))  # 700 B leží na NTFS přímo v záznamu souboru
        for folder in ("a", "b", "c"):
            p = arch / folder / f"{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    return _hashes(arch)


def _hashes(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.blake2b(p.read_bytes(), digest_size=32).hexdigest()
            for p in root.rglob("*.jpg")}


def _start(arch: Path, data: Path) -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(arch), str(data)], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert p.stdout.readline().strip() == "START", p.stderr.read()
    return p


def _finish(p: subprocess.Popen) -> dict:
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    return json.loads(out.strip().splitlines()[-1])


def _touched(data: Path) -> list:
    rows = []
    for log in (data / "protokoly").glob("propojeni-*.csv"):
        with open(log, encoding="utf-8-sig", newline="") as fo:
            rows += [r for r in csv.DictReader(fo, delimiter=";") if r.get("blake2b")]
    return rows


def _check_after(arch: Path, data: Path, before: dict, fresh: bool) -> None:
    """Po připojení: nic nechybí. U právě zapsaných souborů odpovídá Findex jen za ty, kterých se dotkl."""
    if fresh:
        for row in _touched(data):
            for key in ("nahrazeno_odkazem", "data_sdili_s"):
                got = hashlib.blake2b(Path(row[key]).read_bytes(), digest_size=32).hexdigest()
                assert got == row["blake2b"], row
    else:
        assert _hashes(arch) == before


def test_disk_is_unplugged_while_merging(vhd, tmp_path):
    hit, linked = 0, []
    for n in range(8):
        arch, data, fresh = Path(f"{DRIVE}\\d{n}"), tmp_path / f"d{n}", n % 2 == 1
        before = _fill(arch, n)
        if not fresh:
            subprocess.run(["powershell", "-Command", f"Write-VolumeCache {DRIVE[0]}"], check=True)
        p = _start(arch, data)
        log_dir = data / "protokoly"
        want = 5 + 30 * n  # odpojit, až bude sloučeno aspoň tolik souborů
        while p.poll() is None and sum(f.read_bytes().count(b"\n") for f in log_dir.glob("*.csv")) < want:
            time.sleep(0.005)
        _detach(vhd)
        res = _finish(p)
        linked.append(res["result"]["linked"] if res["result"] else None)
        _attach(vhd)
        _check_after(arch, data, before, fresh)
        if res["stage"] == "error":
            hit += 1
            assert "odpojil" in res["error"] and res["result"]["missing"] == 0, res
            again = _finish(_start(arch, data))
            assert again["recovered"]["missing"] == 0 and again["recovered"]["checked"] > 0, again
            _check_after(arch, data, before, fresh)
            if not fresh:
                assert len({f.stat().st_ino for f in arch.rglob("*.jpg")}) == 150
        shutil.rmtree(arch)
    print(f"\nVYSLEDEK odpojeni disku za behu: {hit} z 8 zasahlo rozdelanou praci, slouceno pred odpojenim {linked}")
    assert hit >= 3


def test_power_cut_while_merging(vhd, tmp_path):
    """Snímek hostitelského disku zachytí virtuální disk uprostřed zápisů, bez toho, co je teprve v paměti."""
    done = []
    for n in range(3):
        arch, data, fresh = Path(f"{DRIVE}\\p{n}"), tmp_path / f"p{n}", n == 2
        before = _fill(arch, 100 + n)
        if not fresh:
            subprocess.run(["powershell", "-Command", f"Write-VolumeCache {DRIVE[0]}"], check=True)
        host = vhd.drive + "\\"
        p = _start(arch, data)
        res = subprocess.run(["powershell", "-Command",
                              f"$r = (Get-WmiObject -List Win32_ShadowCopy).Create('{host}', 'ClientAccessible'); "
                              "(Get-WmiObject Win32_ShadowCopy | Where-Object { $_.ID -eq $r.ShadowID }).DeviceObject"],
                             capture_output=True, text=True)
        dev = re.search(r"\\\\\?\\GLOBALROOT\\Device\\\S+", res.stdout)
        assert dev, res.stdout + res.stderr
        _finish(p)
        copy, data_copy = tmp_path / f"snimek{n}.vhd", tmp_path / f"snimek-data{n}"
        link = tmp_path / f"stin{n}"
        subprocess.run(["cmd", "/c", "mklink", "/d", str(link), dev.group(0) + "\\"], check=True, capture_output=True)
        shutil.copyfile(link / vhd.relative_to(host), copy)
        shutil.copytree(link / data.relative_to(host), data_copy)
        os.rmdir(link)
        _detach(vhd)
        _attach(copy)
        try:
            # Protokoly ve snímku ukazují na původní datovou složku → vrátit je na její místo
            shutil.rmtree(data)
            shutil.copytree(data_copy, data)
            rows = _touched(data)
            done.append(len(rows))
            _check_after(arch, data, before, fresh)
            again = _finish(_start(arch, data))
            assert not again["recovered"] or again["recovered"]["missing"] == 0, again
            _check_after(arch, data, before, fresh)
        finally:
            _detach(copy)
            _attach(vhd)
        shutil.rmtree(arch)
    print(f"\nVYSLEDEK vypadek proudu: ve snimcich bylo slouceno {done} ze 300 souboru, vse na miste")
    assert any(0 < d < 300 for d in done), done
