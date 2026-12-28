"""Rychlostní a bezpečnostní testy kontroly duplicit při importu a opakovaném importu."""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from findex import phone_import as pm
from findex.config import FindexConfig
from findex.db import FindexDB
from findex.metadata import compute_partial_hash_from_file
from tests.test_phone_import import _snapshot, _wait, _write


def test_stream_hasher_matches_partial_hash_and_metadata_across_boundary_sizes(tmp_path):
    """StreamHasher a partial_hash musí dávat bitově stejný výsledek jako media_files.content_hash pro všechny velikosti."""
    chunk = pm._PARTIAL_CHUNK
    sizes = [0, 1, 17, chunk - 1, chunk, chunk + 1, chunk * 2 - 1, chunk * 2, chunk * 2 + 1, chunk * 4 + 123]
    for idx, sz in enumerate(sizes):
        data = bytes(((i * 31 + idx * 7) & 0xFF) for i in range(sz))
        p = tmp_path / f"f_{sz}.bin"
        p.write_bytes(data)

        expected_partial = compute_partial_hash_from_file(p, chunk_kb=64)
        assert pm.partial_hash(p) == expected_partial, f"partial_hash mismatch for size {sz}"

        expected_full = pm.full_hash(p)
        # Test s různými velikostmi čtecích bloků (malé, střední i větší než chunk)
        for step in (7, 4096, chunk, chunk * 3):
            sh = pm.StreamHasher()
            for off in range(0, len(data), step):
                sh.update(data[off : off + step])
            got_p, got_f = sh.finish()
            assert got_p == expected_partial, f"StreamHasher partial mismatch for size {sz}, step {step}"
            assert got_f == expected_full, f"StreamHasher full mismatch for size {sz}, step {step}"


def test_fs_duplicate_check_zero_copy_catches_mid_file_difference(tmp_path):
    """FS kontrola nekopíruje duplicity do staging, ale chytí i 1-bajtovou změnu uprostřed souboru."""
    phone = tmp_path / "phone"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")

    # Soubor > 128 KB (přesáhne partial_hash) — 1 bajt jiný přesně uprostřed!
    base = bytearray(b"A" * 200_000)
    modified = bytearray(base)
    modified[100_000] = ord("Z")

    _write(disk / "Archiv/IMG_20240812_101010.jpg", bytes(base))
    _write(phone / "DCIM/Camera/IMG_20240812_101010.jpg", bytes(modified))  # stejný název, velikost i mtime, jiný střed!
    _write(phone / "DCIM/Camera/IMG_20240812_101011.jpg", bytes(base))  # skutečná binární duplicita

    job = pm.PhoneImportJob(db)
    try:
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Karta"})
        _wait(job)
        fetched: list[str] = []
        orig_fetch = job._backend.fetch
        job._backend.fetch = lambda f, *a, **k: fetched.append(f.rel_path) or orig_fetch(f, *a, **k)

        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st = _wait(job)
        assert st["stage"] == "done", st
        assert st["errors"] == 0
        # Modifikovaný soubor se MUSÍ zkopírovat; binární duplicita se NESMÍ ani číst přes fetch()!
        assert st["copied"] == 1 and st["skipped_duplicates"] == 1
        assert fetched == ["DCIM/Camera/IMG_20240812_101010.jpg"]
        copied = list(dest.rglob("*.jpg"))
        assert len(copied) == 1 and copied[0].read_bytes() == bytes(modified)
    finally:
        job.shutdown()
        db.close()


def test_large_video_sampled_check_detects_mid_corruption_and_skips_exact(tmp_path, monkeypatch):
    """Velké video (> práh): při shodném názvu/velikosti/čase ověří 9 bloků a zachytí chybu uprostřed."""
    # Snížíme práh jen pro rychlost testu na 1 MB (místo 16 MB)
    monkeypatch.setattr(pm, "_SAMPLED_VERIFY_MIN_BYTES", 1024 * 1024)
    phone = tmp_path / "phone"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")

    vid_ok = bytes((i % 251) for i in range(1_200_000))
    vid_corrupt = bytearray(vid_ok)
    vid_corrupt[600_000] ^= 0xFF  # změna přesně v 50 % délky

    _write(disk / "Videa/VID_20240901_120000.mp4", vid_ok)
    _write(disk / "Videa/VID_20240901_120001.mp4", vid_ok)
    _write(phone / "DCIM/VID_20240901_120000.mp4", vid_ok)  # stejný obsah → přeskočit rychle
    _write(phone / "DCIM/VID_20240901_120001.mp4", bytes(vid_corrupt))  # poškozený střed → zkopírovat!

    job = pm.PhoneImportJob(db)
    try:
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Karta"})
        _wait(job)
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st = _wait(job)
        assert st["stage"] == "done" and st["errors"] == 0, st
        assert st["skipped_duplicates"] == 1 and st["copied"] == 1
        out_files = list(dest.rglob("*.mp4"))
        assert len(out_files) == 1 and out_files[0].name == "VID_20240901_120001.mp4"
    finally:
        job.shutdown()
        db.close()


def test_persistent_disk_hash_cache_invalidates_when_disk_file_changes(tmp_path):
    """Trvalá SQLite keš disk_file_hashes se automaticky zneplatní, pokud se soubor na disku změní."""
    db = FindexDB(tmp_path / "findex.db")
    pm.ensure_schema(db)
    p = tmp_path / "photo.jpg"
    _write(p, b"A" * 200_000, mtime=1723457410.0)

    hc1 = pm.HashCache(persist=True)
    h1 = hc1.full(p, is_disk=True)
    assert hc1.flush(db) == 1

    # Načtení z DB keše bez opětovného čtení souboru
    hc2 = pm.HashCache(persist=True)
    hc2.preload(db, [200_000])
    st1 = p.stat()
    assert hc2.has_cached_full(p, st1.st_size, st1.st_mtime_ns)
    assert hc2.full(p, size_hint=st1.st_size, mtime_ns_hint=st1.st_mtime_ns, is_disk=True) == h1

    # Změna obsahu i mtime při stejné velikosti → keš se nesmí použít!
    _write(p, b"B" * 200_000, mtime=1723457420.0)
    st2 = p.stat()
    hc3 = pm.HashCache(persist=True)
    hc3.preload(db, [200_000])
    assert not hc3.has_cached_full(p, st2.st_size, st2.st_mtime_ns)
    h2 = hc3.full(p, size_hint=st2.st_size, mtime_ns_hint=st2.st_mtime_ns, is_disk=True)
    assert h2 != h1
    db.close()


def test_moved_file_on_disk_is_recognized_without_fetching_from_device(tmp_path):
    """Soubor dříve importovaný ze stejného zařízení a později přesunutý na disku se pozná bez přenášení ze zařízení."""
    phone = tmp_path / "phone"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")

    data = b"\xff\xd8" + bytes((i * 13) % 251 for i in range(180_000))
    _write(phone / "DCIM/Camera/IMG_20240812_101010.jpg", data)

    job = pm.PhoneImportJob(db)
    try:
        # 1) První import
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
        _wait(job)
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st1 = _wait(job)
        assert st1["copied"] == 1 and st1["errors"] == 0

        # Uživatel soubor přesune do jiné složky na témže disku
        orig = dest / "2024/2024-08/IMG_20240812_101010.jpg"
        moved = disk / "Dovolena/prejmenovano.jpg"
        moved.parent.mkdir(parents=True, exist_ok=True)
        orig.rename(moved)

        # 2) Opakovaný import: soubor se najde podle plného hashe z historie, ze zařízení se nepřenáší
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
        _wait(job)
        fetches = []
        orig_fetch = job._backend.fetch
        job._backend.fetch = lambda *a, **k: fetches.append(a[0]) or orig_fetch(*a, **k)

        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st2 = _wait(job)
        assert st2["stage"] == "done" and st2["copied"] == 0 and st2["skipped_known"] == 1
        assert fetches == []
    finally:
        job.shutdown()
        db.close()


def test_iphone_transcoded_heic_is_known_on_repeat_import(tmp_path, monkeypatch):
    """iPhone převede HEIC na větší JPG — opakovaný import ho musí poznat podle dest_size a znovu nepřenášet."""
    phone = tmp_path / "iphone"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")
    heic_bytes = b"heic-data" * 500
    jpg_bytes = b"\xff\xd8jpg-transcoded" * 700  # jiná velikost než na telefonu!
    _write(phone / "DCIM/IMG_20240812_101010.heic", heic_bytes)

    helper_code = textwrap.dedent(f"""
        import json, os, sys
        heic_size = {len(heic_bytes)}
        jpg_data = {jpg_bytes!r}
        mtime = 1723457410
        copies = 0
        def send(o):
            sys.stdout.write(json.dumps(o) + "\\n"); sys.stdout.flush()
        send({{"ready": True}})
        for line in sys.stdin:
            cmd = json.loads(line)
            c = cmd["cmd"]
            if c == "scan":
                known = set(open(cmd["known_file"], encoding="utf-8").read().splitlines()) if cmd.get("known_file") else set()
                rel = "DCIM/IMG_20240812_101010.heic"
                item = {{"i": "1", "p": rel, "k": 1}} if rel in known else {{"i": "1", "p": rel, "s": heic_size, "t": mtime}}
                send({{"f": [item], "dirs": 1, "n": 1}})
                send({{"done": True, "n": 1}})
            elif c == "copy":
                copies += 1
                with open(os.environ["COPY_COUNT_FILE"], "w") as cf:
                    cf.write(str(copies))
                dst = os.path.join(cmd["dest"], "IMG_20240812_101010.jpg")
                with open(dst, "wb") as fo:
                    fo.write(jpg_data)
                send({{"done": True}})
            elif c == "quit":
                send({{"done": True}}); break
    """)
    script = tmp_path / "iphone_helper.py"
    script.write_text(helper_code, encoding="utf-8")
    cnt_file = tmp_path / "copies.txt"
    cnt_file.write_text("0", encoding="utf-8")
    monkeypatch.setenv("COPY_COUNT_FILE", str(cnt_file))

    factory = lambda: pm.PsHelper(cmd=[sys.executable, "-u", str(script)], start_timeout=20)
    spec = {"kind": "mtp", "device_path": "x", "device_name": "iPhone 15", "storage": "Internal Storage"}
    job = pm.PhoneImportJob(db, helper_factory=factory)
    try:
        job.scan(spec)
        _wait(job)
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st1 = _wait(job)
        assert st1["stage"] == "done" and st1["copied"] == 1
        assert cnt_file.read_text() == "1"

        # Opakovaný import: pozná se podle dest_size a z iPhonu se už nekopíruje
        job.scan(spec)
        st_ready = _wait(job)
        assert st_ready["summary"]["known"] == 1
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st2 = _wait(job)
        assert st2["stage"] == "done" and st2["copied"] == 0 and st2["skipped_known"] == 1
        assert cnt_file.read_text() == "1"
    finally:
        job.shutdown()
        db.close()


def test_mtp_fast_disk_match_skips_already_on_disk_without_usb_transfer_and_respects_safety(tmp_path, monkeypatch):
    """MTP kontrola bez přenášení: přeskočí stovky existujících souborů >10/s, ale RAW a jiné názvy ověří obsahem."""
    phone = tmp_path / "phone"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")

    n_existing = 120
    mtime = 1723457410.0
    for i in range(n_existing):
        name = f"IMG_20240812_{100000 + i:06d}.jpg"
        payload = f"photo-{i:04d}-".encode() + bytes([(i * 19) % 251]) * (5000 + i)
        _write(phone / "DCIM/Camera" / name, payload, mtime=mtime + i)
        # Na disku už leží (dokonce s posunem času +1 hodina jako po přechodu na letní čas!)
        _write(disk / "Stare" / name, payload, mtime=mtime + i + 3600.0)

    # 1 soubor s jiným mtime na disku, ale s EXIF taken_at v media_files
    exif_name = "IMG_20240915_143022.jpg"
    exif_payload = b"\xff\xd8exif-photo" + b"e" * 6000
    _write(phone / "DCIM/Camera" / exif_name, exif_payload, mtime=1726410622.0)
    exif_disk_path = disk / "Stare" / exif_name
    _write(exif_disk_path, exif_payload, mtime=1730000000.0)  # jiný mtime (Explorer ho přepsal)

    # 1 malinký soubor (< 4 KB) se stejným názvem a mtime → bezpečnostní pravidlo ho musí ověřit hashem
    tiny_name = "IMG_20240812_090000.jpg"
    tiny_payload = b"\xff\xd8tiny" + b"t" * 200
    _write(phone / "DCIM/Camera" / tiny_name, tiny_payload, mtime=mtime)
    _write(disk / "Stare" / tiny_name, tiny_payload, mtime=mtime)

    # 1 soubor se stejným obsahem, ale jiným názvem → musí se stáhnout na SSD temp a ověřit hashem
    renamed_payload = b"\xff\xd8renamed" + b"r" * 6200
    _write(phone / "Pictures/WhatsApp/IMG-20240812-WA0099.jpg", renamed_payload, mtime=mtime)
    _write(disk / "Stare/stary_nazev.jpg", renamed_payload, mtime=mtime)

    # 1 opravdu nový soubor → musí se zkopírovat
    new_payload = b"\xff\xd8novinka" + b"n" * 6300
    _write(phone / "DCIM/Camera/IMG_20241224_180000.jpg", new_payload, mtime=1735063200.0)

    helper_code = textwrap.dedent("""
        import json, os, sys
        root = os.environ["FAKE_PHONE_DIR"]
        log_path = os.environ["COPY_LOG"]
        items = {}
        def send(o):
            sys.stdout.write(json.dumps(o) + "\\n"); sys.stdout.flush()
        send({"ready": True})
        for line in sys.stdin:
            cmd = json.loads(line)
            c = cmd["cmd"]
            if c == "scan":
                batch = []
                for dp, _dn, fn in os.walk(root):
                    for f in fn:
                        full = os.path.join(dp, f)
                        rel = os.path.relpath(full, root).replace(os.sep, "/")
                        i = str(len(items)); items[i] = full
                        batch.append({"i": i, "p": rel, "s": os.path.getsize(full), "t": int(os.path.getmtime(full))})
                send({"f": batch, "dirs": 2, "n": len(batch)})
                send({"done": True, "n": len(batch)})
            elif c == "copy":
                src = items[cmd["id"]]
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(os.path.basename(src) + "\\n")
                dst = os.path.join(cmd["dest"], os.path.basename(src))
                with open(src, "rb") as fi, open(dst, "wb") as fo:
                    fo.write(fi.read())
                send({"done": True})
            elif c == "quit":
                send({"done": True}); break
    """)
    script = tmp_path / "mtp_fast_helper.py"
    script.write_text(helper_code, encoding="utf-8")
    copy_log = tmp_path / "copies.log"
    copy_log.write_text("", encoding="utf-8")
    monkeypatch.setenv("FAKE_PHONE_DIR", str(phone))
    monkeypatch.setenv("COPY_LOG", str(copy_log))

    def indexed_info(sizes):
        nk = pm._norm_key(exif_disk_path)
        return {nk: (len(exif_payload), 1730000000.0, compute_partial_hash_from_file(exif_disk_path), "2024-09-15 14:30:22")}

    factory = lambda: pm.PsHelper(cmd=[sys.executable, "-u", str(script)], start_timeout=20)
    spec = {"kind": "mtp", "device_path": "x", "device_name": "Galaxy S24", "storage": "Interní úložiště"}
    job = pm.PhoneImportJob(db, helper_factory=factory, temp_dir=tmp_path / "ssd_tmp", indexed_disk_info=indexed_info)
    try:
        job.scan(spec)
        _wait(job)
        t0 = time.monotonic()
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st = _wait(job)
        elapsed = time.monotonic() - t0
        assert st["stage"] == "done" and st["errors"] == 0, st
        assert st["copied"] == 1
        assert st["skipped_duplicates"] == n_existing + 3  # 120 mtime + 1 EXIF + 1 malý (<4KB) + 1 přejmenovaný
        copied_over_mtp = [line for line in copy_log.read_text(encoding="utf-8").splitlines() if line]
        # Přes USB MTP se směly přenést jen 3 soubory (malinký <4KB, přejmenovaný a 1 nový)!
        assert set(copied_over_mtp) == {tiny_name, "IMG-20240812-WA0099.jpg", "IMG_20241224_180000.jpg"}
        rate = (n_existing + 4) / max(elapsed, 1e-4)
        assert rate >= 30.0, f"MTP kontrola byla moc pomalá: {rate:.1f}/s ({elapsed:.2f}s)"
    finally:
        job.shutdown()
        db.close()


def test_speed_benchmark_fs_first_and_repeat_import_exceeds_target(tmp_path):
    """Benchmark FS: kontrola 200 fotek už na disku (první i opakovaný import) musí zvládnout vysoce nad 10/s bez chyb."""
    phone = tmp_path / "sd_card"
    disk = tmp_path / "disk"
    dest = disk / "Import"
    db = FindexDB(tmp_path / "findex.db")

    n_files = 200
    mtime = 1723457410.0
    for i in range(n_files):
        # Každý soubor ~160 KB (> 128 KB, takže se vynutí plné hashování i přes partial_hash!)
        payload = (f"img-{i:04d}-".encode() + bytes(((i + j) % 251) for j in range(256))) * 610
        name = f"IMG_20240812_{100000 + i:06d}.jpg"
        _write(phone / "DCIM/100MSDCF" / name, payload, mtime=mtime + i)
        _write(disk / "Archiv/2024" / name, payload, mtime=mtime + i)

    before = _snapshot(phone)
    job = pm.PhoneImportJob(db)
    try:
        # 1) První import (prázdná historie i prázdná hash keš, plná binární kontrola bez kopírování do staging)
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Karta"})
        _wait(job)
        fetches_1 = []
        orig_fetch = job._backend.fetch
        job._backend.fetch = lambda *a, **k: fetches_1.append(a[0]) or orig_fetch(*a, **k)

        t0 = time.monotonic()
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st1 = _wait(job)
        dt1 = time.monotonic() - t0
        rate1 = n_files / max(dt1, 1e-4)
        assert st1["stage"] == "done" and st1["errors"] == 0, st1
        assert st1["copied"] == 0 and st1["skipped_duplicates"] == n_files
        assert fetches_1 == []  # žádný soubor se zbytečně nekopíroval do staging!
        assert rate1 >= 30.0, f"První FS kontrola byla moc pomalá: {rate1:.1f}/s ({dt1:.2f}s)"

        # 2) Opakovaný import ze stejného zařízení (historie + dávkový scandir)
        t1 = time.monotonic()
        job.scan({"kind": "fs", "path": str(phone), "device_name": "Karta"})
        st_ready = _wait(job)
        assert st_ready["summary"]["known"] == n_files
        job.start(str(dest), skip_duplicates=True, scan_root=str(disk))
        st2 = _wait(job)
        dt2 = time.monotonic() - t1
        rate2 = n_files / max(dt2, 1e-4)
        assert st2["stage"] == "done" and st2["errors"] == 0, st2
        assert st2["copied"] == 0 and st2["skipped_known"] == n_files
        assert rate2 >= 50.0, f"Opakovaný FS import byl moc pomalý: {rate2:.1f}/s ({dt2:.2f}s)"
        assert _snapshot(phone) == before
    finally:
        job.shutdown()
        db.close()


def test_phone_mtp_ps1_is_pure_ascii():
    """PowerShell 5.1 čte skripty bez BOM jako ANSI — phone_mtp.ps1 musí zůstat čistě ASCII."""
    raw = pm.PS_SCRIPT.read_bytes()
    assert raw.isascii()
    assert b"HideFileExt" in raw
    assert b"CopyHere" in raw
