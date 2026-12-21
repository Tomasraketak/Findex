"""Čtení polohy z nestandardních souborů, kopie téže fotky, doplnění jen poloh z telefonu, přehled příčin."""

from __future__ import annotations

import os
import struct
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from findex import geo, phone_geo
from findex import phone_import as pm
from findex.config import FindexConfig
from findex.db import FindexDB
from findex.gps_reader import hash_distance, image_file_hash, read_photo_gps
from findex.metadata import (
    extract_photo_metadata,
    gps_from_video_tags,
    gps_value_to_decimal,
    parse_date_from_filename,
)
from tests.test_phone_import import FAKE_HELPER, _snapshot, _wait

PRAHA = (50.0866, 14.42)


def _picture(seed: int, size=(400, 300)) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (400, 300), tuple(int(x) for x in rng.integers(0, 255, 3)))
    d = ImageDraw.Draw(img)
    for _ in range(14):
        x, y, w, h = (int(v) for v in rng.integers(0, 260, 4))
        d.rectangle((x, y, x + w, y + h), fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return img.resize(size)


def _exif_bytes(lat=None, lon=None, when="2024:08:12 10:10:10", gps_block=True, break_exif=False) -> bytes:
    """EXIF složený ručně — jde tak vyrobit i zápisy, které knihovny samy nezapíšou. lat/lon: [(čitatel, jmenovatel)…]"""
    data = bytearray()
    base = 8 + 2 + 3 * 12 + 4

    def put(raw: bytes) -> int:
        off = base + len(data)
        data.extend(raw + b"\x00" * (len(raw) % 2))
        return off

    dt_off = put(when.encode() + b"\x00")
    exif_entries = [struct.pack("<HHII", 36867, 2, 20, dt_off)]
    if break_exif:
        exif_entries.append(struct.pack("<HHII", 33434, 5, 1, 0xFFFFFF0))  # expozice ukazuje mimo soubor
    exif_ifd = put(struct.pack("<H", len(exif_entries)) + b"".join(exif_entries) + b"\x00" * 4)
    gps_entries = [struct.pack("<HHI4s", 0, 1, 4, b"\x02\x03\x00\x00")]
    if lat is not None:
        la = put(b"".join(struct.pack("<II", *r) for r in lat))
        lo = put(b"".join(struct.pack("<II", *r) for r in lon))
        gps_entries += [struct.pack("<HHI4s", 1, 2, 2, b"N\x00\x00\x00"), struct.pack("<HHII", 2, 5, len(lat), la),
                        struct.pack("<HHI4s", 3, 2, 2, b"E\x00\x00\x00"), struct.pack("<HHII", 4, 5, len(lon), lo)]
    gps_ifd = put(struct.pack("<H", len(gps_entries)) + b"".join(gps_entries) + b"\x00" * 4)
    ifd0 = [struct.pack("<HHII", 306, 2, 20, dt_off), struct.pack("<HHII", 0x8769, 4, 1, exif_ifd)]
    if gps_block:
        ifd0.append(struct.pack("<HHII", 0x8825, 4, 1, gps_ifd))
    head = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(ifd0)) + b"".join(ifd0) + b"\x00" * 4
    return b"Exif\x00\x00" + head.ljust(base, b"\x00") + bytes(data)


def _dms(v: float):
    d = int(v)
    m = int((v - d) * 60)
    return [(d, 1), (m, 1), (int(round(((v - d) * 60 - m) * 60 * 100)), 100)]


def _save(path: Path, img: Image.Image, exif: bytes = b"", quality=92) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=quality, **({"exif": exif} if exif else {}))
    return path


GPS = dict(lat=_dms(PRAHA[0]), lon=_dms(PRAHA[1]))


def test_unusual_gps_encodings(tmp_path):
    img = _picture(1)
    cases = {
        "bezna": GPS,
        "sekundy_0_0": dict(lat=[(50, 1), (51960, 10000), (0, 0)], lon=[(14, 1), (252, 10), (0, 0)]),
        "stupne_minuty": dict(lat=[(50, 1), (51960, 10000)], lon=[(14, 1), (252, 10)]),
        "jen_stupne": dict(lat=[(500866, 10000)], lon=[(1442, 100)]),
        "rozbity_exif": dict(GPS, break_exif=True),
    }
    for name, kw in cases.items():
        p = _save(tmp_path / f"{name}.jpg", img, _exif_bytes(**kw))
        got = read_photo_gps(p)
        assert got.state == "found", name
        assert abs(got.lat - PRAHA[0]) < 1e-3 and abs(got.lon - PRAHA[1]) < 1e-3, name
        assert got.taken_at == "2024-08-12 10:10:10"
        meta = extract_photo_metadata(Image.open(p), p.name, 1.0)
        assert meta["gps_lat"] is not None and abs(meta["gps_lat"] - PRAHA[0]) < 1e-3, name
    assert gps_value_to_decimal((50.0,), "N") is None  # celé stupně nejsou poloha
    assert gps_value_to_decimal((33.0, 30.0, 0.0), "S") == -33.5


def test_reasons_and_other_containers(tmp_path):
    img = _picture(2)
    zero = [(0, 0)] * 3
    assert read_photo_gps(_save(tmp_path / "w.jpg", img, _exif_bytes(zero, zero))).state == "wiped"
    assert read_photo_gps(_save(tmp_path / "e.jpg", img, _exif_bytes())).state == "empty"
    assert read_photo_gps(_save(tmp_path / "n.jpg", img, _exif_bytes(gps_block=False))).state == "none"
    assert read_photo_gps(_save(tmp_path / "n2.jpg", img)).state == "none"
    assert read_photo_gps(tmp_path / "neni.jpg").state == "error"
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe1\x00\x20Exif\x00\x00II*\x00\xff\xff\xff\x7f" + b"\x00" * 9)
    assert read_photo_gps(bad).state in ("none", "error")
    # WebP a PNG
    ex = _exif_bytes(**GPS)
    img.save(tmp_path / "a.webp", exif=ex)
    img.save(tmp_path / "a.png", exif=ex)
    # Poloha jen v XMP
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description exif:GPSLatitude="50,5.196N" '
           b'exif:GPSLongitude="14,25.2E"/></x:xmpmeta>')
    raw = _save(tmp_path / "x0.jpg", img, _exif_bytes(gps_block=False)).read_bytes()
    seg = b"http://ns.adobe.com/xap/1.0/\x00" + xmp
    (tmp_path / "x.jpg").write_bytes(raw[:2] + b"\xff\xe1" + struct.pack(">H", len(seg) + 2) + seg + raw[2:])
    for n in ("a.webp", "a.png", "x.jpg"):
        got = read_photo_gps(tmp_path / n)
        assert got.lat is not None and abs(got.lat - PRAHA[0]) < 1e-3, n


def test_heic(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    heif.register_heif_opener()
    p = tmp_path / "a.heic"
    try:
        _picture(3).save(p, exif=_exif_bytes(**GPS))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"HEIC nejde zapsat: {exc}")
    got = read_photo_gps(p)
    assert got.lat is not None and abs(got.lat - PRAHA[0]) < 1e-3


def test_video_tags_and_names():
    assert gps_from_video_tags({"location": "+00.0000+000.0000/", "location-ces": "+50.0866+014.4200/"}) == PRAHA
    lat, lon = gps_from_video_tags({"com.apple.quicktime.location.ISO6709": "+5005.196+01425.200/"})
    assert abs(lat - PRAHA[0]) < 1e-3 and abs(lon - PRAHA[1]) < 1e-3
    lat, lon = gps_from_video_tags({"location": "-335230.5-0704000/"})
    assert abs(lat + 33.8751) < 1e-3 and abs(lon + 70.6667) < 1e-3
    assert gps_from_video_tags({"title": "+50.1+014.4/"}) == (None, None)
    assert parse_date_from_filename("IMG_20240812_101010123.jpg") == "2024-08-12 10:10:10"  # Motorola


def test_takeout_names():
    def hit(photo, js):
        return geo.sidecar_candidates(photo, [js]) == [(js, "takeout")]

    assert hit("IMG_1(1).jpg", "IMG_1.jpg(1).json")
    assert hit("IMG_1(1).jpg", "IMG_1.jpg.supplemental-metadata(1).json")
    assert hit("IMG_1-edited.jpg", "IMG_1.jpg.json")
    assert hit("IMG_1-upraveno.jpg", "IMG_1.jpg.supplemental-metadata.json")
    assert hit("IMG_20240812_101010123_HDR.jpg", "IMG_20240812_101010123_HDR.jpg.supplemental-me.json")
    long = "Screenshot_2024-08-12-10-10-10-123_com.android.jpg"
    assert hit(long, long[:46] + ".json")
    assert not hit("IMG_1.jpg", "IMG_1.jpg(1).json")
    assert not hit("IMG_1(1).jpg", "IMG_1.jpg.json")
    assert not hit("IMG_1.jpg", "IMG_10.jpg.json")


def _add(db: FindexDB, cfg: FindexConfig, path: Path, root: Path, **kw) -> int:
    img = Image.open(path)
    thumb = cfg.thumbs_dir / "t" / f"{path.stem}.webp"
    thumb.parent.mkdir(parents=True, exist_ok=True)
    small = img.convert("RGB")
    small.thumbnail((360, 360))
    small.save(thumb)
    meta = extract_photo_metadata(img, path.name, path.stat().st_mtime)
    rel = path.relative_to(root).as_posix()
    return int(db.upsert_media({
        **meta, "rel_path": rel, "folder": os.path.dirname(rel), "filename": path.name, "media_type": "photo", "source_id": 1,
        "file_size": path.stat().st_size, "mtime": path.stat().st_mtime, "thumb_rel_path": f"t/{path.stem}.webp", **kw,
    }))


@pytest.fixture()
def arch(tmp_path):
    root = tmp_path / "arch"
    root.mkdir()
    cfg = FindexConfig(archive_root=str(root), data_dir=str(tmp_path / "data"))
    cfg.thumbs_dir.mkdir(parents=True, exist_ok=True)
    db = FindexDB(tmp_path / "data" / "findex.db")
    yield root, cfg, db
    db.close()


def _row(db, mid):
    return dict(db._get_conn().execute("SELECT * FROM media_files WHERE id=?", (mid,)).fetchone())


def test_reprobe_fills_old_index_and_explains_the_rest(arch):
    root, cfg, db = arch
    p = _save(root / "a.jpg", _picture(1), _exif_bytes(**GPS))
    # Jako by ji starší verze zaindexovala bez polohy a už jednou prohledala
    a = _add(db, cfg, p, root, gps_lat=None, gps_lon=None, gps_source=None)
    zero = [(0, 0)] * 3
    _add(db, cfg, _save(root / "w.jpg", _picture(2), _exif_bytes(zero, zero)), root, camera_model="Redmi Note 12S")
    _add(db, cfg, _save(root / "IMG-20240812-WA0001.jpg", _picture(3)), root)
    _add(db, cfg, _save(root / "Screenshots/Screenshot_1.jpg", _picture(4)), root)
    with db.transaction() as tx:
        tx.execute("INSERT INTO media_geo_probe(media_id, version, mtime, probed_at) SELECT id, 1, mtime, '' FROM media_files")
    assert {r["id"]: r["count"] for r in geo.location_diagnosis(db)["reasons"]}["unchecked"] == 2
    res = geo.probe_files(db, cfg)
    assert res["found"]["exif"] == 1 and res["checked"] == 4
    assert _row(db, a)["gps_source"] == "exif" and abs(_row(db, a)["gps_lat"] - PRAHA[0]) < 1e-3
    d = geo.location_diagnosis(db)
    assert {r["id"]: r["count"] for r in d["reasons"]} == {"screenshot": 1, "chat": 1, "wiped": 1}
    assert d["cameras"][0]["camera"] == "Redmi Note 12S" and d["cameras"][0]["wiped"] == 1
    assert geo.probe_files(db, cfg)["checked"] == 0  # podruhé už se nic nečte


def test_copy_takes_location_from_the_original(arch):
    root, cfg, db = arch
    orig = _add(db, cfg, _save(root / "o.jpg", _picture(1, (1600, 1200)), _exif_bytes(**GPS)), root, embedding_idx=0)
    copy = _add(db, cfg, _save(root / "IMG-20240812-WA0001.jpg", _picture(1, (800, 600)), quality=55), root, embedding_idx=1)
    other = _add(db, cfg, _save(root / "IMG-20240812-WA0002.jpg", _picture(9, (800, 600))), root, embedding_idx=2)
    vecs = np.array([[1, 0], [0.99, 0.1], [0.99, 0.12]], dtype=np.float32)

    def get(idx):
        return vecs[list(idx)]

    res = geo.infer_locations(db, get, thumbs_dir=cfg.thumbs_dir)
    assert res["by_source"].get("copy") == 1
    c = _row(db, copy)
    assert c["gps_source"] == "copy" and c["gps_lat"] == _row(db, orig)["gps_lat"] and "o.jpg" in c["gps_note"]
    assert _row(db, other)["gps_lat"] is None  # podobný vektor nestačí, je to jiná fotka
    assert geo.infer_locations(db, get)["changed"] == 0  # rychlý přepočet kopie nezahodí


def _phone_env(root: Path, cfg, db, phone: Path):
    """Archiv bez poloh a telefon s originály."""
    a, b, c = _picture(1, (1600, 1200)), _picture(2, (1600, 1200)), _picture(3, (1600, 1200))
    zero = [(0, 0)] * 3
    ids = {
        # stejná fotka i název, poloha cestou vynulovaná
        "same": _add(db, cfg, _save(root / "IMG_20240812_101010.jpg", a, _exif_bytes(zero, zero)), root),
        # přejmenovaná a zmenšená kopie, sedí čas z EXIFu a vzhled
        "renamed": _add(db, cfg, _save(root / "dovolena 7.jpg", b.resize((800, 600)),
                                       _exif_bytes(gps_block=False, when="2024:08:13 12:00:00")), root),
        # obecný název, ale úplně jiná fotka
        "clash": _add(db, cfg, _save(root / "IMG_0001.jpg", _picture(7), _exif_bytes(gps_block=False, when="2019:01:01 08:00:00")), root),
        "manual": _add(db, cfg, _save(root / "IMG_20240814_090000.jpg", c), root),
        "nogps": _add(db, cfg, _save(root / "IMG_20240815_090000.jpg", _picture(5)), root),
    }
    geo.set_manual_location(db, [ids["manual"]], 49.0, 16.0)
    cam = phone / "DCIM/Camera"
    _save(cam / "IMG_20240812_101010.jpg", a, _exif_bytes(**GPS))
    _save(cam / "IMG_20240813_120001.jpg", b, _exif_bytes(**GPS, when="2024:08:13 12:00:00"))
    _save(cam / "IMG_0001.jpg", _picture(8), _exif_bytes(**GPS, when="2023:05:05 08:00:00"))
    _save(cam / "IMG_20240814_090000.jpg", c, _exif_bytes(**GPS))
    _save(cam / "IMG_20240815_090000.jpg", _picture(5), _exif_bytes(when="2024:08:15 09:00:00"))
    _save(cam / "IMG_20250101_000000.jpg", _picture(6), _exif_bytes(**GPS))  # v archivu není
    return ids


@pytest.mark.parametrize("kind", ["fs", "mtp"])
def test_only_locations_from_phone(arch, tmp_path, monkeypatch, kind):
    root, cfg, db = arch
    phone = tmp_path / "phone"
    ids = _phone_env(root, cfg, db, phone)
    before_phone, before_disk = _snapshot(phone), _snapshot(root)
    script = tmp_path / "fake_helper.py"
    script.write_text(textwrap.dedent(FAKE_HELPER), encoding="utf-8")
    monkeypatch.setenv("FAKE_PHONE_DIR", str(phone))
    called = []
    job = pm.PhoneImportJob(
        db, helper_factory=lambda: pm.PsHelper(cmd=[sys.executable, "-u", str(script)], start_timeout=20),
        thumbs_dir=cfg.thumbs_dir, temp_dir=tmp_path / "data" / "tmp", on_locations=lambda: called.append(1))
    try:
        spec = ({"kind": "fs", "path": str(phone), "device_name": "Redmi"} if kind == "fs" else
                {"kind": "mtp", "device_path": "x", "device_name": "Redmi", "storage": "Interní úložiště"})
        job.scan(spec)
        st = _wait(job)
        assert st["loc_offer"]["photo"]["files"] == 4 and st["loc_offer"]["photo"]["archive"] == 4
        job.start_locations()
        st = _wait(job)
        r = st["loc_result"]
        assert r["error"] is None and r["filled"] == 2 and r["different"] == 1 and r["no_gps"] == 1, r
        for k in ("same", "renamed"):
            m = _row(db, ids[k])
            assert m["gps_source"] == "phone" and abs(m["gps_lat"] - PRAHA[0]) < 1e-3 and "Redmi" in m["gps_note"]
        assert _row(db, ids["clash"])["gps_lat"] is None
        assert _row(db, ids["manual"])["gps_lat"] == 49.0
        assert called == [1]
        assert _snapshot(phone) == before_phone and _snapshot(root) == before_disk
        assert not list((tmp_path / "data" / "tmp").iterdir())  # dočasné kopie smazané
        assert st["loc_offer"]["photo"]["files"] == 1  # co polohu nemá, se znovu nenabízí
        # po doplnění jde normálně importovat dál
        assert st["stage"] == "ready" and job._backend is not None
    finally:
        job.shutdown()
    # Přepočet ani přeindexování doplněnou polohu nesmažou, ručně opravit ale jde
    geo.infer_locations(db)
    p = root / "IMG_20240812_101010.jpg"
    os.utime(p, (time.time(), time.time()))
    _add(db, cfg, p, root)
    assert _row(db, ids["same"])["gps_source"] == "phone"
    geo.set_manual_location(db, [ids["same"]], 48.0, 15.0)
    assert _row(db, ids["same"])["gps_source"] == "manual"


def test_same_name_on_two_phones_is_not_mixed(tmp_path):
    p1, p2 = _save(tmp_path / "1.jpg", _picture(1)), _save(tmp_path / "2.jpg", _picture(2))
    h1, h2 = image_file_hash(p1), image_file_hash(p2)
    assert hash_distance(h1[0], h2[0]) >= phone_geo.DIFFERENT_LOOK
    when = phone_geo.name_stamp("IMG_20240812_101010.jpg")
    t = phone_geo.Target(1, "IMG_20240812_101010.jpg", 10, when, "photo", None)
    f = pm.PhoneFile("k", "DCIM/IMG_20240812_101010.jpg", 11, 0)
    assert phone_geo.is_same_shot(t, f, when, h1, h1)
    assert not phone_geo.is_same_shot(t, f, when, h2, h1)
    assert phone_geo.norm_name("IMG_20240812_101010_1.jpg") == phone_geo.norm_name("IMG_20240812_101010 (2).JPG")
    assert phone_geo.norm_name("IMG_12.jpg") != phone_geo.norm_name("IMG_13.jpg")
