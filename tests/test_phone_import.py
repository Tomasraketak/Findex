"""Import z telefonu: kopírování, telefon zůstane beze změny, duplicity se nekopírují / nabídnou ke smazání."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from findex import phone_import as pm
from findex.db import FindexDB

A = b"\xff\xd8 fotka A " + b"a" * 5000
B = b"video B " + b"b" * 20000
C = b"\x89PNG screenshot C " + b"c" * 3000
D = b"\x89PNG screenshot D " + b"d" * 3000  # stejná velikost jako C, jiný obsah


def _write(p: Path, data: bytes, mtime: float = 1723457410.0) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.utime(p, (mtime, mtime))


def _make_phone(root: Path) -> None:
    _write(root / "DCIM/Camera/IMG_20240812_101010.jpg", A)
    _write(root / "DCIM/Camera/VID_20240901_120000.mp4", B)
    _write(root / "Pictures/WhatsApp/IMG-20240812-WA0001.jpg", A)  # duplicita uvnitř telefonu
    _write(root / "Pictures/Screenshots/shot.png", C)  # už je na disku
    _write(root / "Pictures/Screenshots/other.png", D)
    _write(root / "DCIM/.thumbnails/t1.jpg", b"thumb")
    _write(root / "Android/data/com.app/cache/x.jpg", b"appdata")
    _write(root / "DCIM/Camera/.trashed-1700000000-IMG_1.jpg", b"trash")
    _write(root / "Documents/notes.txt", b"text")


def _snapshot(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[p.relative_to(root).as_posix()] = (hashlib.sha1(p.read_bytes()).hexdigest(), st.st_size, int(st.st_mtime))
    return out


def _wait(job: pm.PhoneImportJob, stages=("ready", "done", "error", "stopped"), timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = job.status()
        if st["stage"] in stages and not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError(f"Import nedoběhl: {job.status()}")


@pytest.fixture()
def env():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        phone = tmp / "phone"
        disk = tmp / "disk"
        _make_phone(phone)
        _write(disk / "Stare/existing.png", C)
        _write(disk / "Stare/same_size_other.png", b"\x89PNG jina vec XY " + b"x" * 3000)
        db = FindexDB(tmp / "findex.db")
        calls = {"source": [], "index": []}

        def ensure_source(dest):
            calls["source"].append(Path(dest))
            return 7

        def start_index(sid):
            calls["index"].append(sid)
            return True

        job = pm.PhoneImportJob(db, ensure_source=ensure_source, start_index=start_index)
        yield {"tmp": tmp, "phone": phone, "disk": disk, "dest": disk / "Fotky" / "Z telefonu", "db": db, "job": job, "calls": calls}
        job.shutdown()
        db.close()  # Windows otevřenou databázi nesmaže


def test_import_skips_duplicates_and_keeps_phone_intact(env):
    job, phone, dest = env["job"], env["phone"], env["dest"]
    before = _snapshot(phone)

    st = job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
    st = _wait(job)
    assert st["stage"] == "ready", st
    assert st["summary"]["files"] == 5 and st["summary"]["photos"] == 4 and st["summary"]["videos"] == 1
    folders = {g["folder"]: g["files"] for g in st["folders"]}
    assert folders == {"DCIM/Camera": 2, "Pictures/WhatsApp": 1, "Pictures/Screenshots": 2}

    job.start(str(dest), layout="date", skip_duplicates=True, scan_root=str(env["disk"]))
    st = _wait(job)
    assert st["stage"] == "done", st
    assert st["copied"] == 3 and st["skipped_duplicates"] == 2 and st["errors"] == 0
    assert st["safe_to_disconnect"] is True
    assert st["duplicates_after"] == 0

    # Telefon beze změny (obsah, velikosti i časy)
    assert _snapshot(phone) == before

    got = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert got == ["2024/2024-08/IMG_20240812_101010.jpg", "2024/2024-08/other.png", "2024/2024-09/VID_20240901_120000.mp4"]
    assert (dest / "2024/2024-08/IMG_20240812_101010.jpg").read_bytes() == A
    assert int((dest / "2024/2024-09/VID_20240901_120000.mp4").stat().st_mtime) == 1723457410
    assert not (dest / pm.STAGING_DIR_NAME).exists()
    assert env["calls"]["source"] == [dest] and env["calls"]["index"] == [7]
    assert st["index_started"] is True

    hist = pm.list_imports(env["db"])
    assert hist[0]["status"] == "done" and hist[0]["stats"]["copied"] == 3
    dups = pm.import_duplicates(env["db"], st["import_id"])
    assert dups["items"] == [] and dups["skipped_duplicates"] == 2

    # Druhý import ze stejného telefonu: nic se nepřenáší ani nekopíruje
    job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
    st = _wait(job)
    assert st["summary"]["known"] == 5
    fetches = []
    orig_fetch = job._backend.fetch
    job._backend.fetch = lambda *a, **k: fetches.append(a[0]) or orig_fetch(*a, **k)
    job.start(str(dest), skip_duplicates=True, scan_root=str(env["disk"]))
    st = _wait(job)
    assert st["copied"] == 0 and st["skipped_known"] == 5 and fetches == []
    assert _snapshot(phone) == before


def test_copy_all_then_offer_duplicates_and_delete_only_new_copies(env):
    job, phone, dest, db = env["job"], env["phone"], env["dest"], env["db"]
    before = _snapshot(phone)
    job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
    _wait(job)
    job.start(str(dest), layout="phone", skip_duplicates=False, scan_root=str(env["disk"]))
    st = _wait(job)
    assert st["stage"] == "done" and st["copied"] == 5 and st["skipped_duplicates"] == 0
    assert st["duplicates_after"] == 2
    assert (dest / "DCIM/Camera/IMG_20240812_101010.jpg").is_file()

    dups = pm.import_duplicates(db, st["import_id"])
    by_name = {Path(i["dest_path"]).name: i for i in dups["items"]}
    assert set(by_name) == {"IMG-20240812-WA0001.jpg", "shot.png"}
    assert by_name["shot.png"]["dup_of"] == str(env["disk"] / "Stare/existing.png")
    assert by_name["IMG-20240812-WA0001.jpg"]["dup_of"] == str(dest / "DCIM/Camera/IMG_20240812_101010.jpg")

    forgotten = []
    res = pm.delete_import_duplicates(db, st["import_id"], [i["id"] for i in dups["items"]], forget_media=forgotten.append)
    assert res["deleted"] == 2 and res["errors"] == []
    assert not (dest / "Pictures/WhatsApp/IMG-20240812-WA0001.jpg").exists()
    assert not (dest / "Pictures/Screenshots/shot.png").exists()
    # Původní soubory zůstaly
    assert (env["disk"] / "Stare/existing.png").read_bytes() == C
    assert (dest / "DCIM/Camera/IMG_20240812_101010.jpg").read_bytes() == A
    assert len(forgotten) == 2
    assert pm.import_duplicates(db, st["import_id"])["items"] == []
    assert _snapshot(phone) == before


def test_delete_refuses_when_original_changed(env):
    job, dest, db = env["job"], env["dest"], env["db"]
    job.scan({"kind": "fs", "path": str(env["phone"]), "device_name": "Pixel"})
    _wait(job)
    job.start(str(dest), layout="phone", skip_duplicates=False, scan_root=str(env["disk"]))
    st = _wait(job)
    dups = pm.import_duplicates(db, st["import_id"])["items"]
    shot = next(i for i in dups if i["filename"] == "shot.png")
    # Původní soubor se mezitím změnil → novou kopii nemazat (mohla by být jediná)
    (env["disk"] / "Stare/existing.png").write_bytes(b"\x89PNG upraveno" + b"z" * 3005)
    res = pm.delete_import_duplicates(db, st["import_id"], [shot["id"]])
    assert res["deleted"] == 0 and res["errors"]
    assert (dest / "Pictures/Screenshots/shot.png").read_bytes() == C


def test_stop_midway_keeps_phone_and_partial_results(env):
    job, phone, dest = env["job"], env["phone"], env["dest"]
    for i in range(30):
        _write(phone / f"DCIM/Burst/IMG_20240101_0000{i:02d}.jpg", bytes([i]) * 4000)
    before = _snapshot(phone)
    job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
    _wait(job)
    orig = job._backend.fetch

    def slow(*a, **k):
        time.sleep(0.03)
        return orig(*a, **k)

    job._backend.fetch = slow
    job.start(str(dest), scan_root=str(env["disk"]))
    while job.status()["copied"] < 3:
        time.sleep(0.01)
    job.stop()
    st = _wait(job)
    assert st["stage"] == "stopped" and st["safe_to_disconnect"]
    assert 3 <= st["copied"] < 33
    assert _snapshot(phone) == before
    assert not (dest / pm.STAGING_DIR_NAME).exists()
    assert env["calls"]["index"] == []  # po zastavení se neindexuje
    assert pm.list_imports(env["db"])[0]["status"] == "stopped"


FAKE_HELPER = r'''
import json, os, shutil, sys, threading, time
root = os.environ["FAKE_PHONE_DIR"]
items = {}
def send(o):
    sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
send({"ready": True})
for line in sys.stdin:
    cmd = json.loads(line)
    c = cmd["cmd"]
    if c == "devices":
        send({"done": True, "devices": {"name": "Galaxy S23", "path": "::{20D04FE0}\\\\?\\usb#vid_04e8", "type": "Mobile Phone",
              "storages": {"name": "Interní úložiště"}}})
    elif c == "scan":
        if cmd["storage"] != "Interní úložiště":
            send({"done": True, "error": "STORAGE_NOT_FOUND"}); continue
        batch = []
        for dp, dn, fn in os.walk(root):
            for f in fn:
                full = os.path.join(dp, f)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                i = str(len(items)); items[i] = full
                batch.append({"i": i, "p": rel, "s": os.path.getsize(full), "t": int(os.path.getmtime(full))})
        send({"dirs": 3, "n": len(batch)})
        send({"f": batch, "dirs": 5, "n": len(batch)})
        send({"done": True, "n": len(batch)})
    elif c == "copy":
        src = items[cmd["id"]]; dst = os.path.join(cmd["dest"], os.path.basename(src))
        def worker():
            data = open(src, "rb").read()
            with open(dst, "wb") as fo:
                for k in range(0, len(data), 1000):
                    fo.write(data[k:k+1000]); fo.flush(); time.sleep(0.002)
        threading.Thread(target=worker).start()
        send({"done": True})
    elif c == "quit":
        send({"done": True}); break
'''


def test_mtp_backend_protocol_with_fake_helper(env, monkeypatch):
    script = env["tmp"] / "fake_helper.py"
    script.write_text(textwrap.dedent(FAKE_HELPER), encoding="utf-8")
    monkeypatch.setenv("FAKE_PHONE_DIR", str(env["phone"]))

    def factory():
        return pm.PsHelper(cmd=[sys.executable, "-u", str(script)], start_timeout=20)

    devs = pm.list_devices(helper_factory=factory)
    mtp = [d for d in devs["devices"] if d["kind"] == "mtp"]
    assert mtp and mtp[0]["name"] == "Galaxy S23" and mtp[0]["storages"] == [{"id": "Interní úložiště", "name": "Interní úložiště"}]

    job = pm.PhoneImportJob(env["db"], helper_factory=factory)
    try:
        before = _snapshot(env["phone"])
        job.scan({"kind": "mtp", "device_path": mtp[0]["device_path"], "device_name": "Galaxy S23", "storage": "Interní úložiště"})
        st = _wait(job)
        assert st["stage"] == "ready", st
        assert st["summary"]["files"] == 5  # skryté složky, data aplikací a .txt vynechány
        job.start(str(env["dest"]), skip_duplicates=True, scan_root=str(env["disk"]))
        st = _wait(job)
        assert st["stage"] == "done", st
        assert st["copied"] == 3 and st["skipped_duplicates"] == 2
        assert (env["dest"] / "2024/2024-09/VID_20240901_120000.mp4").read_bytes() == B
        assert _snapshot(env["phone"]) == before
        assert job._backend is None  # spojení s telefonem zavřené → jde odpojit

        # Špatné úložiště → srozumitelná chyba
        job.scan({"kind": "mtp", "device_path": "x", "device_name": "Galaxy S23", "storage": "SD karta"})
        st = _wait(job)
        assert st["stage"] == "error" and "Úložiště telefonu" in st["error"]
    finally:
        job.shutdown()


def test_layout_and_skip_rules():
    f = pm.PhoneFile("k", "DCIM/Camera/PXL_20231224_183000123.jpg", 10, 0)
    assert pm.target_rel_dir(f, "date") == "2023/2023-12"
    assert pm.target_rel_dir(pm.PhoneFile("k", "a/b/x.jpg", 1, 0), "date") == "Bez data"
    assert pm.target_rel_dir(pm.PhoneFile("k", "a/b:c/x.jpg", 1, 0), "phone") == "a/b_c"
    assert pm.skip_phone_dir("DCIM/.thumbnails") and pm.skip_phone_dir("Android/data/com.x")
    assert not pm.skip_phone_dir("Android/media/com.whatsapp/WhatsApp/Media")


def test_import_api_adds_source_and_starts_indexing():
    from fastapi.testclient import TestClient

    from findex.config import FindexConfig
    from findex.server import create_app

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        phone = tmp / "phone"
        _make_phone(phone)
        arch = tmp / "archive"
        arch.mkdir()
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"))
        cfg._config_path = str(tmp / "config.json")
        dest = tmp / "PC" / "Mobil"
        with TestClient(create_app(cfg, mock_ai=True)) as c:
            assert c.get("/api/import/config").json()["layout"] == "date"
            r = c.post("/api/import/start", json={"dest_root": str(dest)})
            assert r.status_code == 409  # nejdřív sken
            assert c.post("/api/import/scan", json={"kind": "fs", "path": str(phone)}).status_code == 200
            for _ in range(200):
                st = c.get("/api/import/status").json()
                if st["stage"] == "ready":
                    break
                time.sleep(0.05)
            assert st["summary"]["files"] == 5
            r = c.post("/api/import/start", json={"dest_root": str(dest), "folders": ["DCIM/Camera", "Pictures/Screenshots"]})
            assert r.status_code == 200, r.text
            for _ in range(400):
                st = c.get("/api/import/status").json()
                if st["stage"] in ("done", "error") and not st["running"]:
                    break
                time.sleep(0.05)
            assert st["stage"] == "done", st
            assert st["copied"] == 4 and st["total"] == 4
            srcs = c.get("/api/sources").json()["sources"]
            new = [s for s in srcs if Path(s["root"]) == dest]
            assert new and new[0]["alias"] == "Mobil"
            assert st["index_source_id"] == new[0]["id"]
            for _ in range(400):
                ist = c.get("/api/index/status").json()
                if not ist.get("running"):
                    break
                time.sleep(0.05)
            # Indexace proběhla nad novým zdrojem (testovací soubory nejsou skutečné obrázky → chyby čtení jsou v pořádku)
            assert ist["result"]["sources_indexed"] == ["Mobil"]
            assert ist["photos_total"] == 3 and ist["videos_total"] == 1
            imps = c.get("/api/imports").json()["imports"]
            assert imps[0]["status"] == "done"
            d = c.get(f"/api/imports/{imps[0]['id']}/duplicates").json()
            assert d["items"] == []
            assert c.post(f"/api/imports/{imps[0]['id']}/delete-duplicates", json={"file_ids": []}).status_code == 400
            assert FindexConfig.load(cfg._config_path).import_dest_root == str(dest)


def test_resume_after_crash_and_disconnect(env):
    """Po pádu/odpojení: import se označí jako přerušený, dočasné soubory zmizí a pokračuje se, kde se skončilo."""
    job, phone, dest, db = env["job"], env["phone"], env["dest"], env["db"]
    for i in range(20):
        _write(phone / f"DCIM/Burst/IMG_20240101_0000{i:02d}.jpg", bytes([i + 1]) * 4000)
    job.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
    st = _wait(job)
    assert st["resume"] is None
    burst = [g["folder"] for g in st["folders"] if g["folder"] == "DCIM/Burst"]
    orig = job._backend.fetch

    def slow(*a, **k):
        time.sleep(0.03)
        return orig(*a, **k)

    job._backend.fetch = slow
    job.start(str(dest), layout="phone", skip_duplicates=False, folders=burst, scan_root=str(env["disk"]))
    while job.status()["copied"] < 5:
        time.sleep(0.01)
    job.stop()
    _wait(job)
    copied_first = len([p for p in dest.rglob("*.jpg")])
    assert 5 <= copied_first < 20

    # Simulace pádu Findexu uprostřed dalšího souboru: import zůstal „running“ a v dočasné složce je půlka souboru
    imp_id = pm.list_imports(db)[0]["id"]
    with db.transaction() as conn:
        conn.execute("UPDATE phone_imports SET status='running', finished_at=NULL WHERE id=?", (imp_id,))
    staging = dest / pm.STAGING_DIR_NAME / str(imp_id)
    staging.mkdir(parents=True)
    (staging / "IMG_polovina.jpg").write_bytes(b"x" * 100)
    job.shutdown()

    job2 = pm.PhoneImportJob(db, ensure_source=lambda d: 7, start_index=lambda s: True)
    try:
        imp = pm.list_imports(db)[0]
        assert imp["status"] == "interrupted" and imp["stats"]["copied"] == copied_first
        assert not (dest / pm.STAGING_DIR_NAME).exists()

        job2.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
        st = _wait(job2)
        r = st["resume"]
        assert r and r["status"] == "interrupted" and r["folders"] == ["DCIM/Burst"]
        assert r["dest_root"] == str(dest) and r["layout"] == "phone" and r["skip_duplicates"] is False
        assert r["done_files"] == copied_first and r["remaining_files"] == 20 - copied_first

        # Pokračování se stejným nastavením: už zkopírované se přeskočí i bez „přeskakovat duplicity“
        job2.start(r["dest_root"], layout=r["layout"], skip_duplicates=r["skip_duplicates"], folders=r["folders"],
                   scan_root=str(env["disk"]))
        st = _wait(job2)
        assert st["stage"] == "done", st
        assert st["skipped_known"] == copied_first and st["copied"] == 20 - copied_first
        names = sorted(p.name for p in dest.rglob("*.jpg"))
        assert len(names) == 20 and not any("(2)" in n for n in names)

        # Hotovo → nic se už nenabízí
        job2.reset()
        job2.scan({"kind": "fs", "path": str(phone), "device_name": "Pixel"})
        assert _wait(job2)["resume"] is None
    finally:
        job2.shutdown()


def test_helper_death_is_remembered():
    """Pomocník zavře výstup dřív, než skončí: ani další příkaz nesmí čekat na odpověď, která už nepřijde."""
    code = ("import os, sys, time\n"
            "print('{\"ready\": true}', flush=True)\n"
            "sys.stdin.readline(); os.close(1); time.sleep(0.4)\n")
    helper = pm.PsHelper(cmd=[sys.executable, "-u", "-c", code], start_timeout=20)
    t0 = time.monotonic()
    for _ in range(2):
        with pytest.raises(pm.PhoneImportError):
            helper.request({"cmd": "copy"}, timeout=20)
        assert helper.proc.poll() is not None
    assert time.monotonic() - t0 < 10


def test_mtp_reconnects_reports_incomplete_folders_and_skips_known_reads(env, monkeypatch):
    """Telefon se v noci odpojí: import počká, naváže a dokončí se. Neúplně přečtená složka se ohlásí."""
    script = env["tmp"] / "fake_helper.py"
    helper = textwrap.dedent(FAKE_HELPER)
    # Druhé kopírování shodí pomocníka (jen jednou), telefon se pak „nenajde“ ještě při prvním novém pokusu
    helper = helper.replace('    elif c == "copy":\n', '''    elif c == "copy":
        log = open(os.environ["FAKE_LOG"], "a"); log.write("c"); log.close()
        if os.path.getsize(os.environ["FAKE_LOG"]) == 2: sys.exit(1)
''').replace('        batch = []\n', '''        n = os.environ["FAKE_LOG"] + ".scan"
        with open(n, "a") as fo: fo.write("s")
        if os.path.getsize(n) == 2:
            send({"done": True, "error": "DEVICE_NOT_FOUND"}); continue
        known = open(cmd["known_file"], encoding="utf-8").read().split("\\n") if cmd.get("known_file") else []
        batch = []
''').replace('                batch.append({"i"', '''                if rel in known:
                    batch.append({"i": i, "p": rel, "k": 1}); continue
                batch.append({"i"''').replace('        send({"dirs": 3,', '        send({"bad": "DCIM/Camera", "got": 2, "expect": 9})\n        send({"dirs": 3,')
    script.write_text(helper, encoding="utf-8")
    log = env["tmp"] / "log"
    log.write_text("")
    monkeypatch.setenv("FAKE_PHONE_DIR", str(env["phone"]))
    monkeypatch.setenv("FAKE_LOG", str(log))
    before = _snapshot(env["phone"])
    job = pm.PhoneImportJob(env["db"], helper_factory=lambda: pm.PsHelper(cmd=[sys.executable, "-u", str(script)], start_timeout=20))
    job.reconnect_wait = 0.05
    spec = {"kind": "mtp", "device_path": "x", "device_name": "Redmi", "storage": "Interní úložiště"}
    try:
        job.scan(spec)
        st = _wait(job)
        assert st["incomplete"] == [{"folder": "DCIM/Camera", "got": 2, "expect": 9}]
        job.start(str(env["dest"]), scan_root=str(env["disk"]))
        st = _wait(job)
        assert st["stage"] == "done" and st["reconnects"] == 1 and st["errors"] == 0, st
        assert st["copied"] == 3 and st["skipped_duplicates"] == 2 and st["done"] == st["total"] == 5
        # Podruhé: známé soubory s datem v názvu přijdou bez velikosti a doplní se z historie
        job.scan(spec)
        st = _wait(job)
        assert st["summary"]["known"] == 5 and st["summary"]["bytes"] == sum(v[1] for k, v in before.items() if k.startswith(
            ("DCIM/Camera/IMG", "DCIM/Camera/VID", "Pictures/")))
        assert _snapshot(env["phone"]) == before
    finally:
        job.shutdown()


def test_known_files_survive_time_shift_and_disk_is_not_scanned_again(env, monkeypatch):
    job, phone, dest = env["job"], env["phone"], env["dest"]
    spec = {"kind": "fs", "path": str(phone), "device_name": "Pixel"}
    job.scan(spec)
    _wait(job)
    job.start(str(dest), scan_root=str(env["disk"]))
    _wait(job)
    for p in phone.rglob("*"):  # změna letního času: všechny časy o hodinu jinak
        if p.is_file():
            os.utime(p, (p.stat().st_mtime + 3600,) * 2)
    job.scan(spec)
    assert _wait(job)["summary"]["known"] == 5
    monkeypatch.setattr(pm.DiskIndex, "scan", lambda *a, **k: pytest.fail("disk se nemá procházet"))
    job.start(str(dest), scan_root=str(env["disk"]))
    st = _wait(job)
    assert st["stage"] == "done" and st["skipped_known"] == 5 and st["copied"] == 0
    f = pm.PhoneFile("", "a.jpg", 10, 1000.0)
    (env["tmp"] / "a.jpg").write_bytes(b"x" * 10)
    where = str(env["tmp"] / "a.jpg")
    assert job._is_known(f, {"a.jpg": (10, 1000.0 + 1800, where)}) is None  # půlhodina není změna pásma
    assert job._is_known(pm.PhoneFile("", "a.jpg", -1, 1000.0), {"a.jpg": (10, 1000.0, where)}) == where
    assert job._is_known(f, {"a.jpg": (11, 1000.0, where)}) is None


def test_files_outside_findex_are_reported_and_findable(env):
    db, phone, dest, disk = env["db"], env["phone"], env["dest"], env["disk"]
    started = []

    def visibility(paths):
        return {p: ("outside", None) if "Stare" in p else ("unindexed", 3) for p in paths}

    job = pm.PhoneImportJob(db, start_index=lambda s: started.append(s) or True, visibility=visibility)
    try:
        spec = {"kind": "fs", "path": str(phone), "device_name": "Pixel"}
        job.scan(spec)
        st = _wait(job)
        assert {m["month"]: (m["files"], m["known"]) for m in st["summary"]["months"]} == {"2024-08": (4, 0), "2024-09": (1, 0)}
        assert "ještě se nekopírovala" in job.find_file("shot.png")["items"][0]["verdict"]
        job.start(str(dest), scan_root=str(disk))
        st = _wait(job)
        # shot.png byl přeskočen jako duplicita souboru ve složce, kterou Findex neprochází
        assert st["hidden"]["outside"] == 1 and st["hidden"]["folders"] == [{"folder": str(disk / "Stare"), "files": 1}]
        assert started == [3]
        res = job.find_file("shot.png")
        assert "Findex neprochází" in res["items"][0]["verdict"] and res["items"][0]["where"].endswith("existing.png")
        assert "zaindexovaná" in job.find_file("DCIM/Camera/img_20240812_101010.JPG")["items"][0]["verdict"]
        assert job.find_file("IMG_20190101_000000.jpg")["note"].startswith("Telefon takový soubor")
        with pytest.raises(pm.PhoneImportError):
            job.find_file("a")
    finally:
        job.shutdown()
