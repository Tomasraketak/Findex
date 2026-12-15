"""Kontrola úspory pevnými odkazy: správné počty, rozpoznání už propojených kopií a nulový zápis do archivu."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from findex.config import FindexConfig
from findex.hardlink_check import fs_supports_hardlinks, volume_info
from findex.server import create_app


def _snapshot(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        out[str(p.relative_to(root))] = (
            st.st_ino, st.st_nlink, st.st_size, st.st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
        )
    return out


def test_fs_support_table():
    assert fs_supports_hardlinks("NTFS") is True
    assert fs_supports_hardlinks("apfs") is True
    assert fs_supports_hardlinks("ext4") is True
    assert fs_supports_hardlinks("exFAT") is False
    assert fs_supports_hardlinks("FAT32") is False
    assert fs_supports_hardlinks("vfat") is False
    assert fs_supports_hardlinks("fuseblk") is None
    assert fs_supports_hardlinks("") is None


def test_volume_info_reports_filesystem(tmp_path):
    info = volume_info(tmp_path)
    assert info["fs"]
    assert "supports_hardlinks" in info


def test_hardlink_check_counts_and_never_writes():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "archiv"
        (arch / "a").mkdir(parents=True)
        (arch / "b").mkdir()
        (arch / "c").mkdir()
        # Skupina 1: tři kopie, z toho dvě už propojené pevným odkazem
        Image.new("RGB", (320, 240), (200, 40, 40)).save(arch / "a" / "fotka.jpg", quality=90)
        shutil.copy2(arch / "a" / "fotka.jpg", arch / "b" / "fotka.jpg")
        try:
            os.link(arch / "a" / "fotka.jpg", arch / "c" / "fotka.jpg")
        except OSError:
            pytest.skip("Dočasný disk neumí pevné odkazy")
        # Skupina 2: dvě samostatné kopie
        Image.new("RGB", (320, 240), (40, 40, 200)).save(arch / "a" / "more.jpg", quality=90)
        shutil.copy2(arch / "a" / "more.jpg", arch / "b" / "more.jpg")
        # Bez duplicity
        Image.new("RGB", (320, 240), (40, 200, 40)).save(arch / "sama.jpg", quality=90)
        size1 = (arch / "a" / "fotka.jpg").stat().st_size
        size2 = (arch / "a" / "more.jpg").stat().st_size

        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        c = TestClient(create_app(cfg, mock_ai=True))
        c.post("/api/index/start", json={"with_post": False})
        time.sleep(0.2)
        t0 = time.time()
        while c.get("/api/index/status").json()["running"] and time.time() - t0 < 120:
            time.sleep(0.2)
        assert c.post("/api/duplicates/scan", json={"verify_hash": True}).json()["summary"]["exact_binary_groups"] == 2

        before = _snapshot(arch)
        res = c.get("/api/duplicates/hardlink-check").json()
        assert _snapshot(arch) == before, "Kontrola nesmí v archivu nic změnit"

        assert res["read_only"] is True
        assert res["group_count"] == 2
        # fotka.jpg: 3 cesty, 2 různá data → ušetřit jde 1× velikost; 1× už propojená
        # more.jpg: 2 cesty, 2 různá data → ušetřit jde 1× velikost
        assert res["savings_bytes"] == size1 + size2
        assert res["already_linked_bytes"] == size1
        assert res["linkable_groups"] == 2
        assert res["offline_files"] == 0 and res["changed_files"] == 0
        statuses = sorted(g["status"] for g in res["groups"].values())
        assert statuses == ["linkable", "partly_linked"]
        partly = next(g for g in res["groups"].values() if g["status"] == "partly_linked")
        assert len(partly["linked_sets"]) == 1 and len(partly["linked_sets"][0]) == 2
        assert res["volumes"] and res["volumes"][0]["files"] == 5

        # Po smazání jedné kopie (mimo Findex) se to pozná jako změna / nedostupnost, ne jako úspora
        (arch / "b" / "more.jpg").unlink()
        res2 = c.get("/api/duplicates/hardlink-check").json()
        assert res2["savings_bytes"] == size1
        assert res2["offline_files"] == 1
