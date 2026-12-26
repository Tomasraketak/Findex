"""Import z dronu DJI Mini 2 SE (microSD karta i přímé připojení dronu přes USB):
fotky JPG + RAW (.DNG), videa (.MP4) včetně doprovodné GPS telemetrie (.SRT), panoramata nepředvybraná,
miniatury v MISC a .LRF vynechané, karta beze změny, automatická registrace zdroje a indexace."""

from __future__ import annotations

import textwrap

import pytest

from findex import geo as geo_mod
from findex import phone_import as pm
from tests.test_phone_import import _snapshot, _wait, _write, env  # noqa: F401

SRT_1 = (
    b"1\n00:00:00,000 --> 00:00:01,000\n"
    b"[iso : 100] [latitude: 50.08750] [longitude: 14.42125] [altitude: 120.5]\n"
)
SRT_2 = (
    b"1\n00:00:00,000 --> 00:00:01,000\n"
    b"[iso : 200] [latitude: 49.19506] [longitude: 16.60684] [altitude: 85.0]\n"
)

MEDIA_FILES = {
    "DCIM/100MEDIA/DJI_0001.JPG": b"\xff\xd8dji-jpg" + b"a" * 1200,
    "DCIM/100MEDIA/DJI_0001.DNG": b"II*\x00dji-dng" + b"b" * 8000,
    "DCIM/100MEDIA/DJI_0002.MP4": b"ftypmp42dji-vid1" + b"c" * 9000,
    "DCIM/101MEDIA/DJI_20240915123000_0001_D.MP4": b"ftypmp42dji-vid2" + b"d" * 7000,
}
PANO_FILES = {
    "DCIM/PANORAMA/100_0001/PANO0001.JPG": b"\xff\xd8pano1" + b"p" * 1000,
    "DCIM/PANORAMA/100_0001/PANO0002.JPG": b"\xff\xd8pano2" + b"q" * 1000,
}
JUNK_FILES = [
    "DCIM/100MEDIA/DJI_0002.LRF",
    "DCIM/100MEDIA/DJI_0002.THM",
    "MISC/THM/100/DJI_0002.JPG",
    "MISC/THM/100/DJI_0002.THM",
    "MISC/IDX/dji.idx",
    "MISC/LOG/flight.log",
    "MISC/GIS/map.bin",
]


@pytest.fixture()
def dji_card(tmp_path):
    root = tmp_path / "dji_sd"
    for rel, data in {**MEDIA_FILES, **PANO_FILES}.items():
        _write(root / rel, data)
    _write(root / "DCIM/100MEDIA/DJI_0002.SRT", SRT_1)
    for rel in JUNK_FILES:
        _write(root / rel, b"junk-thumbnail")
    return root


@pytest.mark.parametrize("picked", ["", "DCIM", "DCIM/100MEDIA", "DCIM/PANORAMA/100_0001"])
def test_whole_dji_card_detected_whatever_folder_was_picked(env, dji_card, picked):  # noqa: F811
    env["job"].scan({"kind": "fs", "path": str(dji_card / picked)})
    st = _wait(env["job"])
    assert st["stage"] == "ready", st
    assert st["drone"] is True and st["camera"] is False and st["mode"] == "drone"
    assert st["device"] == "Dron DJI"
    # 1 JPG + 1 DNG + 2 PANO JPG = 4 fotky (z toho 1 RAW); 2 MP4 videa (z toho 1 s .SRT); MISC/THM JPG vynecháno
    assert st["summary"]["photos"] == 4
    assert st["summary"]["raw"] == 1
    assert st["summary"]["videos"] == 2
    assert st["summary"]["srt"] == 1
    assert st["loc_offer"] is None

    by_folder = {g["folder"]: g for g in st["folders"]}
    assert set(by_folder) == {"DCIM/100MEDIA", "DCIM/101MEDIA", "DCIM/PANORAMA/100_0001"}
    assert by_folder["DCIM/100MEDIA"]["preselect"] is True
    assert by_folder["DCIM/101MEDIA"]["preselect"] is True
    assert by_folder["DCIM/PANORAMA/100_0001"]["preselect"] is False
    assert "panoramatu" in by_folder["DCIM/PANORAMA/100_0001"]["note"]


def test_dji_import_copies_media_and_srt_keeps_card_and_handles_reformat(env, dji_card):  # noqa: F811
    job, dest, before = env["job"], env["dest"], _snapshot(dji_card)

    # 1) První import (jen předvybrané složky, tj. bez dlaždic PANORAMA)
    job.scan({"kind": "fs", "path": str(dji_card)})
    st_ready = _wait(job)
    preselected = [g["folder"] for g in st_ready["folders"] if g["preselect"]]
    job.start(str(dest), folders=preselected, scan_root=str(env["disk"]))
    st = _wait(job)
    assert st["stage"] == "done" and st["copied"] == len(MEDIA_FILES) and st["errors"] == 0, st
    assert st["safe_to_disconnect"] is True
    assert env["calls"]["source"] == [dest] and env["calls"]["index"] == [7]
    assert _snapshot(dji_card) == before

    # Všechny hlavní soubory + doprovodný .SRT zkopírovány na správná data; žádný junk z MISC nebo .LRF
    vid1 = dest / "2024/2024-08/DJI_0002.MP4"
    srt1 = dest / "2024/2024-08/DJI_0002.SRT"
    assert vid1.read_bytes() == MEDIA_FILES["DCIM/100MEDIA/DJI_0002.MP4"]
    assert srt1.read_bytes() == SRT_1
    assert (dest / "2024/2024-08/DJI_0001.JPG").read_bytes() == MEDIA_FILES["DCIM/100MEDIA/DJI_0001.JPG"]
    assert (dest / "2024/2024-08/DJI_0001.DNG").read_bytes() == MEDIA_FILES["DCIM/100MEDIA/DJI_0001.DNG"]
    assert (dest / "2024/2024-09/DJI_20240915123000_0001_D.MP4").is_file()
    assert not list(dest.rglob("*.LRF")) and not list(dest.rglob("*.THM"))
    lat, lon, sc = geo_mod.gps_from_sidecars(vid1, [p.name for p in vid1.parent.iterdir()])
    assert sc == "DJI_0002.SRT" and pytest.approx((lat, lon), abs=1e-4) == (50.0875, 14.42125)

    # 2) Stejná karta připojená pod jinou cestou (např. USB kabel dronu vs čtečka SD karet): nic se nekopíruje znovu
    moved_card = dji_card.with_name("dji_pres_usb_kabel")
    dji_card.rename(moved_card)
    job.scan({"kind": "fs", "path": str(moved_card)})
    _wait(job)
    job.start(str(dest), folders=preselected, scan_root=str(env["disk"]))
    st2 = _wait(job)
    assert st2["stage"] == "done" and st2["copied"] == 0 and st2["skipped_known"] == len(MEDIA_FILES)

    # 3) Po naformátování karty dron znovu čísluje od DJI_0002.MP4 + DJI_0002.SRT: nic se nepřepíše a .SRT sedí k _1
    _write(moved_card / "DCIM/100MEDIA/DJI_0002.MP4", b"nove-video-dji" * 700, 1723457410.0 + 86400)
    _write(moved_card / "DCIM/100MEDIA/DJI_0002.SRT", SRT_2, 1723457410.0 + 86400)
    job.scan({"kind": "fs", "path": str(moved_card)})
    _wait(job)
    job.start(str(dest), folders=preselected, scan_root=str(env["disk"]))
    st3 = _wait(job)
    assert st3["stage"] == "done" and st3["copied"] == 1
    vid1_new = dest / "2024/2024-08/DJI_0002_1.MP4"
    srt1_new = dest / "2024/2024-08/DJI_0002_1.SRT"
    assert vid1.read_bytes() == MEDIA_FILES["DCIM/100MEDIA/DJI_0002.MP4"]
    assert srt1.read_bytes() == SRT_1
    assert vid1_new.read_bytes() == b"nove-video-dji" * 700
    assert srt1_new.read_bytes() == SRT_2
    lat2, lon2, sc2 = geo_mod.gps_from_sidecars(vid1_new, [p.name for p in vid1_new.parent.iterdir()])
    assert sc2 == "DJI_0002_1.SRT" and pytest.approx((lat2, lon2), abs=1e-4) == (49.19506, 16.60684)


def test_dji_detection_edges_and_wrong_folder_refused(env, dji_card, tmp_path):  # noqa: F811
    # Prázdná čerstvě naformátovaná karta DJI Mini 2 SE (DCIM/100MEDIA + MISC/THM)
    empty_card = tmp_path / "empty_dji"
    (empty_card / "DCIM/100MEDIA").mkdir(parents=True)
    (empty_card / "MISC/THM").mkdir(parents=True)
    assert pm.is_dji_card(empty_card) is True

    # Novější DJI pojmenování (DCIM/DJI_001)
    newer_card = tmp_path / "newer_dji"
    (newer_card / "DCIM/DJI_001").mkdir(parents=True)
    assert pm.is_dji_card(newer_card) is True

    # Android telefon s aplikací DJI Fly (DCIM/Camera + DCIM/DJI Album) se NESMÍ splést s kartou dronu
    android = tmp_path / "android_with_dji_app"
    _write(android / "DCIM/Camera/IMG_20240812_101010.jpg", b"jpg")
    _write(android / "DCIM/DJI Album/DJI_0001.mp4", b"mp4")
    assert pm.is_dji_card(android) is False

    # Odmítnutí špatné složky v režimu Dron DJI i křížová kontrola Sony ↔ DJI
    with pytest.raises(pm.PhoneImportError, match="DJI"):
        env["job"].scan({"kind": "fs", "path": str(env["disk"]), "drone_expected": True})

    with pytest.raises(pm.PhoneImportError, match="DJI"):
        env["job"].scan({"kind": "fs", "path": str(dji_card), "camera_expected": True})

    sony_card = tmp_path / "sony"
    _write(sony_card / "DCIM/100MSDCF/DSC00001.JPG", b"jpg")
    with pytest.raises(pm.PhoneImportError, match="Sony"):
        env["job"].scan({"kind": "fs", "path": str(sony_card), "drone_expected": True})


def test_drone_name_detection_and_no_phone_false_positives():
    for name in ("DJI Mini 2 SE", "Mini 2 SE", "DJI MINI 3 PRO", "DJI Mavic 3", "DJI Avata 2", "FC7303"):
        assert pm._DRONE_NAME.search(name), name
    for phone in ("iPhone 13 mini", "Galaxy Z Flip 5", "iPad Air", "Motorola Edge 50 Neo", "Pixel 8"):
        assert not pm._DRONE_NAME.search(phone), phone


def test_dji_unplugged_mid_import_stops_cleanly(env, dji_card):  # noqa: F811
    env["job"].scan({"kind": "fs", "path": str(dji_card)})
    _wait(env["job"])
    dji_card.rename(dji_card.with_name("odpojeny_dron"))
    env["job"].start(str(env["dest"]), scan_root=str(env["disk"]))
    st = _wait(env["job"])
    assert st["stage"] == "error" and "odpojily" in st["error"]


FAKE_DJI_MTP = r'''
import json, os, sys
root = os.environ["FAKE_DJI_DIR"]
items = {}
def send(o):
    sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
send({"ready": True})
for line in sys.stdin:
    cmd = json.loads(line)
    c = cmd["cmd"]
    if c == "devices":
        send({"done": True, "devices": {"name": "DJI Mini 2 SE", "path": "::{20D04FE0}\\\\?\\usb#vid_2ca3",
              "type": "Portable Device", "storages": {"name": "SD Card"}}})
    elif c == "scan":
        exts = set(cmd.get("exts") or [])
        batch = []
        for dp, dn, fn in os.walk(root):
            for f in fn:
                full = os.path.join(dp, f)
                ext = os.path.splitext(f)[1].lower()
                if exts and ext not in exts:
                    continue
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                i = str(len(items)); items[i] = full
                batch.append({"i": i, "p": rel, "s": os.path.getsize(full), "t": int(os.path.getmtime(full))})
        send({"f": batch, "dirs": 4, "n": len(batch)})
        send({"done": True, "n": len(batch)})
    elif c == "copy":
        src = items[cmd["id"]]
        dst = os.path.join(cmd["dest"], os.path.basename(src))
        open(dst, "wb").write(open(src, "rb").read())
        send({"done": True})
    elif c == "quit":
        send({"done": True}); break
'''


def test_dji_mtp_connection_lists_scans_and_copies_srt(env, dji_card, monkeypatch):  # noqa: F811
    import sys

    script = env["tmp"] / "fake_dji_mtp.py"
    script.write_text(textwrap.dedent(FAKE_DJI_MTP), encoding="utf-8")
    monkeypatch.setenv("FAKE_DJI_DIR", str(dji_card))
    factory = lambda: pm.PsHelper(cmd=[sys.executable, str(script)])

    listed = pm.list_devices(helper_factory=factory)
    mtp_devs = [d for d in listed["devices"] if d["kind"] == "mtp"]
    assert len(mtp_devs) == 1
    assert mtp_devs[0]["drone"] is True and mtp_devs[0]["mode"] == "drone"

    job = pm.PhoneImportJob(env["db"], helper_factory=factory)
    try:
        job.scan({
            "kind": "mtp",
            "device_path": mtp_devs[0]["device_path"],
            "device_name": mtp_devs[0]["name"],
            "storage": "SD Card",
        })
        st = _wait(job)
        assert st["stage"] == "ready" and st["drone"] is True and st["device"] == "Dron DJI"
        assert st["summary"]["raw"] == 1 and st["summary"]["srt"] == 1
        preselected = [g["folder"] for g in st["folders"] if g["preselect"]]
        job.start(str(env["dest"]), folders=preselected, scan_root=str(env["disk"]))
        st2 = _wait(job)
        assert st2["stage"] == "done" and st2["copied"] == len(MEDIA_FILES)
        assert (env["dest"] / "2024/2024-08/DJI_0002.SRT").read_bytes() == SRT_1
    finally:
        job.shutdown()


def test_dji_import_api_registers_source_and_starts_indexing(dji_card, tmp_path):
    from fastapi.testclient import TestClient

    from findex.config import FindexConfig
    from findex.server import create_app

    cfg = FindexConfig(data_dir=str(tmp_path / "data"), archive_root="")
    cfg.save(tmp_path / "config.json")
    app = create_app(cfg)
    dest = tmp_path / "archiv" / "Dron DJI"
    indexed = []
    app.state.index_jobs.start = lambda source_ids=None, **kw: indexed.append(source_ids) or {}

    with TestClient(app) as client:
        r = client.post("/api/import/scan", json={"kind": "fs", "path": str(dji_card), "drone_expected": True, "mode": "drone"})
        assert r.status_code == 200, r.text
        st = _wait(app.state.phone_job)
        assert st["stage"] == "ready" and st["drone"] is True and st["mode"] == "drone"
        preselected = [g["folder"] for g in st["folders"] if g["preselect"]]

        r = client.post("/api/import/start", json={
            "dest_root": str(dest), "layout": "date", "skip_duplicates": True,
            "index_after": True, "folders": preselected,
        })
        assert r.status_code == 200, r.text
        st2 = _wait(app.state.phone_job)
        assert st2["stage"] == "done" and st2["copied"] == len(MEDIA_FILES)
        assert st2["index_started"] is True
        assert any(s["root"] == str(dest) for s in cfg.get_sources())
        assert len(indexed) == 1
