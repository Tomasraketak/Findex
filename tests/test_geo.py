"""Poloha: sidecar soubory, telemetrie GoPro, import tras (GPX, Google, KML) a odhad podle času."""

from __future__ import annotations

import datetime as dt
import io
import json
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from findex import geo
from findex.config import FindexConfig
from findex.db import FindexDB


# --- sidecary -----------------------------------------------------------------


def test_parse_xmp_variants():
    attr = '<rdf:Description exif:GPSLatitude="50,5.052N" exif:GPSLongitude="14,25.26E"/>'
    lat, lon = geo.parse_xmp_gps(attr)
    assert abs(lat - 50.0842) < 1e-3 and abs(lon - 14.421) < 1e-3
    elem = "<exif:GPSLatitude>49,11,30.5S</exif:GPSLatitude><exif:GPSLongitude>16,36,0W</exif:GPSLongitude>"
    lat, lon = geo.parse_xmp_gps(elem)
    assert lat < 0 and lon < 0 and abs(lat + 49.1918) < 1e-3


def test_parse_takeout_dji_sony():
    tk = json.dumps({"geoData": {"latitude": 0.0, "longitude": 0.0}, "geoDataExif": {"latitude": 48.85, "longitude": 2.29}})
    assert geo.parse_google_takeout_json(tk) == (48.85, 2.29)
    srt = "1\n00:00:00,000 --> 00:00:00,033\n[iso : 100] [latitude: 0.000000] [longitude: 0.000000]\n" \
          "2\n[iso : 100] [latitude: 49.195060] [longitude: 16.606837] [altitude: 250]\n"
    assert geo.parse_dji_srt(srt) == (49.19506, 16.606837)
    assert geo.parse_dji_srt("GPS(16.6068,49.1950,19) BAROMETER:1.9") == (49.195, 16.6068)
    sony = ('<Group name="ExifGPS"><Item name="LatitudeRef" value="N"/><Item name="Latitude" value="50:5:3.12"/>'
            '<Item name="LongitudeRef" value="E"/><Item name="Longitude" value="14:25:15.6"/></Group>')
    lat, lon = geo.parse_sony_xml(sony)
    assert abs(lat - 50.08420) < 1e-4 and abs(lon - 14.42100) < 1e-4


def test_sidecar_candidates():
    sibs = ["DSC_0001.JPG", "DSC_0001.xmp", "IMG_1.jpg.supplemental-metadata.json", "IMG_1.jpg",
            "DJI_0005.MP4", "DJI_0005.SRT", "C0001.MP4", "C0001M01.XML", "other.json"]
    assert geo.sidecar_candidates("DSC_0001.JPG", sibs) == [("DSC_0001.xmp", "xmp")]
    assert geo.sidecar_candidates("IMG_1.jpg", sibs) == [("IMG_1.jpg.supplemental-metadata.json", "takeout")]
    assert geo.sidecar_candidates("DJI_0005.MP4", sibs) == [("DJI_0005.SRT", "srt")]
    assert geo.sidecar_candidates("C0001.MP4", sibs) == [("C0001M01.XML", "sony")]


# --- GoPro GPMF ---------------------------------------------------------------


def _klv(key: bytes, typ: str, size: int, repeat: int, payload: bytes) -> bytes:
    out = key + typ.encode() + bytes([size]) + struct.pack(">H", repeat) + payload
    return out + b"\x00" * ((4 - len(payload) % 4) % 4)


def test_gpmf_gps5_parse():
    scal = struct.pack(">5i", 10_000_000, 10_000_000, 1000, 1000, 100)
    rows = b"".join(struct.pack(">5i", int(50.0842 * 1e7) + k, int(14.421 * 1e7), 250_000, 1000, 1000) for k in range(3))
    strm = (
        _klv(b"STNM", "c", 1, 3, b"GPS")
        + _klv(b"GPSF", "L", 4, 1, struct.pack(">I", 3))
        + _klv(b"GPSU", "U", 16, 1, b"240715123022.500")
        + _klv(b"GPSP", "S", 2, 1, struct.pack(">H", 150))
        + _klv(b"SCAL", "l", 4, 5, scal)
        + _klv(b"GPS5", "l", 20, 3, rows)
    )
    devc = _klv(b"DEVC", "\x00", 1, 0, b"")[:0]  # (jen pro čitelnost)
    strm_klv = b"STRM\x00" + bytes([1]) + struct.pack(">H", len(strm)) + strm
    devc = b"DEVC\x00" + bytes([1]) + struct.pack(">H", len(strm_klv)) + strm_klv
    samples = geo.parse_gpmf_gps(devc)
    assert len(samples) == 3 and samples[0]["fix"] == 3
    lat, lon, utc = geo.gpmf_first_fix(samples)
    assert abs(lat - 50.0842) < 1e-5 and abs(lon - 14.421) < 1e-5
    assert utc == dt.datetime(2024, 7, 15, 12, 30, 22, tzinfo=dt.timezone.utc).timestamp()
    # Bez fixu (GPSF = 0) se nic nevrátí
    no_fix = devc.replace(struct.pack(">I", 3), struct.pack(">I", 0), 1)
    assert geo.gpmf_first_fix(geo.parse_gpmf_gps(no_fix))[0] is None


# --- trasy --------------------------------------------------------------------


def test_track_formats():
    gpx = b"""<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
      <trkpt lat="50.1" lon="14.4"><time>2024-07-15T10:00:00Z</time></trkpt>
      <trkpt lat="50.2" lon="14.5"><time>2024-07-15T10:10:00Z</time></trkpt></trkseg></trk></gpx>"""
    kind, pts = geo.parse_track_bytes("a.gpx", gpx)
    assert kind == "gpx" and len(pts) == 2 and pts[0].lat == 50.1

    records = {"locations": [{"latitudeE7": 501000000, "longitudeE7": 144000000, "timestamp": "2024-07-15T10:00:00.123Z", "accuracy": 12},
                             {"latitudeE7": 501000000, "longitudeE7": 144000000, "timestampMs": "1721037900000"}]}
    kind, pts = geo.parse_track_bytes("Records.json", json.dumps(records).encode())
    assert kind == "google-records" and len(pts) == 2 and pts[0].acc == 12

    semantic = {"timelineObjects": [
        {"placeVisit": {"location": {"latitudeE7": 491950000, "longitudeE7": 166060000},
                        "duration": {"startTimestamp": "2024-07-15T08:00:00Z", "endTimestamp": "2024-07-15T09:00:00Z"}}},
        {"activitySegment": {"startLocation": {"latitudeE7": 491950000, "longitudeE7": 166060000},
                             "endLocation": {"latitudeE7": 500870000, "longitudeE7": 144210000},
                             "duration": {"startTimestamp": "2024-07-15T09:00:00Z", "endTimestamp": "2024-07-15T11:00:00Z"}}},
    ]}
    kind, pts = geo.parse_track_bytes("2024_JULY.json", json.dumps(semantic).encode())
    assert kind == "google-semantic" and len(pts) >= 7  # pobyt po 10 min + začátek/konec cesty

    android = {"semanticSegments": [
        {"startTime": "2024-07-15T10:00:00.000+02:00", "endTime": "2024-07-15T10:30:00.000+02:00",
         "visit": {"topCandidate": {"placeLocation": {"latLng": "50.0870°, 14.4210°"}}}},
        {"startTime": "2024-07-15T10:30:00.000+02:00", "endTime": "2024-07-15T11:00:00.000+02:00",
         "timelinePath": [{"point": "50.1°, 14.5°", "time": "2024-07-15T10:40:00.000+02:00"}]},
    ], "rawSignals": [{"position": {"LatLng": "50.2°, 14.6°", "accuracyMeters": 9, "timestamp": "2024-07-15T12:00:00.000+02:00"}}]}
    kind, pts = geo.parse_track_bytes("Timeline.json", json.dumps(android).encode())
    assert kind == "google-timeline"
    assert pts[0].t == dt.datetime(2024, 7, 15, 8, 0, tzinfo=dt.timezone.utc).timestamp()
    assert any(abs(p.lat - 50.2) < 1e-9 and p.acc == 9 for p in pts)

    ios = [{"startTime": "2024-07-15T10:00:00.000+02:00", "endTime": "2024-07-15T10:20:00.000+02:00",
            "visit": {"topCandidate": {"placeLocation": "geo:50.087000,14.421000"}}},
           {"startTime": "2024-07-15T11:00:00.000+02:00", "endTime": "2024-07-15T12:00:00.000+02:00",
            "timelinePath": [{"point": "geo:50.1,14.5", "durationMinutesOffsetFromStartTime": "30"}]}]
    kind, pts = geo.parse_track_bytes("location-history.json", json.dumps(ios).encode())
    assert kind == "google-timeline" and any(abs(p.lon - 14.5) < 1e-9 for p in pts)

    kml = b"""<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2"><Document>
      <Placemark><gx:Track><when>2024-07-15T10:00:00Z</when><gx:coord>14.4 50.1 0</gx:coord>
      <when>2024-07-15T10:05:00Z</when><gx:coord>14.41 50.11 0</gx:coord></gx:Track></Placemark></Document></kml>"""
    kind, pts = geo.parse_track_bytes("history.kml", kml)
    assert kind == "kml" and len(pts) == 2 and pts[0].lat == 50.1 and pts[0].lon == 14.4

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Takeout/Location History/Records.json", json.dumps(records))
        zf.writestr("Takeout/Google Photos/foto.jpg.json", json.dumps({"geoData": {}}))
    kind, pts = geo.parse_track_bytes("takeout.zip", buf.getvalue())
    assert "google-records" in kind and len(pts) == 2


# --- odhad polohy -------------------------------------------------------------


def _db(tmp: Path) -> FindexDB:
    return FindexDB(tmp / "f.sqlite")


def _add(db: FindexDB, name: str, taken: str, cam: str, lat=None, lon=None, src="exif", tsrc="exif", emb=None, tz=None) -> int:
    rec = {
        "rel_path": name, "folder": "", "filename": name, "media_type": "photo", "file_size": 1, "mtime": 1.0,
        "taken_at": taken, "taken_at_source": tsrc, "camera_model": cam, "gps_lat": lat, "gps_lon": lon,
        "gps_source": src if lat is not None else None, "embedding_idx": emb, "tz_offset_min": tz,
    }
    return db.upsert_media(rec)


def _row(db: FindexDB, mid: int) -> dict:
    return dict(db._get_conn().execute("SELECT * FROM media_files WHERE id = ?", (mid,)).fetchone())


def test_infer_nearby_interp_stay_area_and_mtime():
    with tempfile.TemporaryDirectory() as t:
        db = _db(Path(t))
        # Telefon s GPS: 10:00 Praha, 10:20 o kus dál, 18:00 zpátky na stejném místě, druhý den jinde
        _add(db, "p1.jpg", "2024-07-15 10:00:00", "iPhone", 50.0870, 14.4210)
        _add(db, "p2.jpg", "2024-07-15 10:20:00", "iPhone", 50.0890, 14.4250)
        _add(db, "p3.jpg", "2024-07-15 13:00:00", "iPhone", 50.0880, 14.4230)
        _add(db, "p4.jpg", "2024-07-16 08:00:00", "iPhone", 50.0700, 14.4000)
        _add(db, "p5.jpg", "2024-07-16 15:00:00", "iPhone", 50.1200, 14.4600)
        cam_interp = _add(db, "c1.jpg", "2024-07-15 10:10:00", "Sony A7")
        cam_near = _add(db, "c2.jpg", "2024-07-15 10:35:00", "Sony A7")
        cam_stay = _add(db, "c3.jpg", "2024-07-15 11:40:00", "Sony A7")
        cam_area = _add(db, "c4.jpg", "2024-07-16 11:30:00", "Sony A7")
        cam_none = _add(db, "c5.jpg", "2024-07-20 12:00:00", "Sony A7")
        cam_mtime = _add(db, "c6.jpg", "2024-07-15 10:10:00", "Sony A7", tsrc="mtime")

        res = geo.infer_locations(db)
        assert res["assigned"] == 4, res

        r = _row(db, cam_interp)
        assert r["gps_source"] == "nearby" and abs(r["gps_lat"] - 50.088) < 1e-3
        assert r["gps_accuracy_m"] < 500 and "p1.jpg" in r["gps_note"] and "p2.jpg" in r["gps_note"]
        r = _row(db, cam_near)
        assert r["gps_source"] == "nearby" and abs(r["gps_lat"] - 50.0890) < 1e-6
        r = _row(db, cam_stay)
        assert r["gps_source"] == "nearby" and 300 <= r["gps_accuracy_m"] < 1500
        r = _row(db, cam_area)
        assert r["gps_source"] == "area" and r["gps_accuracy_m"] >= 1500
        assert _row(db, cam_none)["gps_lat"] is None
        assert _row(db, cam_mtime)["gps_lat"] is None

        # Opakovaný běh nic nemění; po smazání kotvy se odvozená poloha zase odebere
        assert geo.infer_locations(db)["changed"] == 0
        with db.transaction() as tx:
            tx.execute("DELETE FROM media_files WHERE filename IN ('p1.jpg', 'p2.jpg', 'p3.jpg')")
        geo.infer_locations(db)
        assert _row(db, cam_interp)["gps_lat"] is None


def test_infer_rejects_impossible_speed_and_never_overwrites_file_gps():
    with tempfile.TemporaryDirectory() as t:
        db = _db(Path(t))
        _add(db, "p1.jpg", "2024-07-15 10:00:00", "iPhone", 50.0870, 14.4210)
        _add(db, "p2.jpg", "2024-07-15 10:30:00", "Pixel", 48.8566, 2.3522)  # Paříž o 30 min později
        mid = _add(db, "c1.jpg", "2024-07-15 10:15:00", "Sony A7")
        exif = _add(db, "c2.jpg", "2024-07-15 10:01:00", "Sony A7", 49.0, 16.0)
        geo.infer_locations(db)
        r = _row(db, mid)
        # Praha → Paříž za 30 min nejde: jeden z přístrojů má špatný čas, takže raději žádný odhad
        assert r["gps_lat"] is None and r["gps_source"] is None, r
        assert _row(db, exif)["gps_lat"] == 49.0 and _row(db, exif)["gps_source"] == "exif"


def test_clock_offset_from_similar_shots():
    """Fotoaparát má hodiny o hodinu napřed — pozná se z vizuálně stejných záběrů z telefonu."""
    with tempfile.TemporaryDirectory() as t:
        db = _db(Path(t))
        rng = np.random.default_rng(1)
        vecs = rng.standard_normal((40, 32)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        get = lambda idx: vecs[np.asarray(idx, dtype=int)]  # noqa: E731
        base = dt.datetime(2024, 7, 15, 9, 0, 0)
        cam_ids = []
        for k in range(5):
            when = base + dt.timedelta(minutes=50 * k)
            # Telefon: každou scénu na jiném místě (posun ~3 km); fotoaparát stejný záběr, ale hodiny +1 h
            _add(db, f"p{k}.jpg", when.strftime("%Y-%m-%d %H:%M:%S"), "iPhone", 50.0 + 0.03 * k, 14.4, emb=k)
            cam_ids.append(_add(db, f"c{k}.jpg", (when + dt.timedelta(hours=1, seconds=20)).strftime("%Y-%m-%d %H:%M:%S"),
                                "Canon EOS", emb=k))
        res = geo.infer_locations(db, get_vectors=get)
        assert res["clock_shifted_devices"] == 1, res
        for k, mid in enumerate(cam_ids):
            r = _row(db, mid)
            assert abs(r["gps_lat"] - (50.0 + 0.03 * k)) < 1e-4, (k, r)
            assert "posun hodin" in r["gps_note"]


def test_track_assignment_uses_utc():
    with tempfile.TemporaryDirectory() as t:
        db = _db(Path(t))
        gpx = b"""<gpx><trk><trkseg>
          <trkpt lat="45.0" lon="13.0"><time>2024-07-15T08:00:00Z</time></trkpt>
          <trkpt lat="45.1" lon="13.1"><time>2024-07-15T08:10:00Z</time></trkpt></trkseg></trk></gpx>"""
        geo.import_track(db, "jizda.gpx", gpx)
        # 10:05 místního času s pásmem +02:00 = 08:05 UTC → doprostřed mezi body
        mid = _add(db, "c1.jpg", "2024-07-15 10:05:00", "GoPro", tz=120)
        far = _add(db, "c2.jpg", "2024-07-15 14:00:00", "GoPro", tz=120)
        geo.infer_locations(db)
        r = _row(db, mid)
        assert r["gps_source"] == "track" and abs(r["gps_lat"] - 45.05) < 1e-3
        assert _row(db, far)["gps_lat"] is None
        assert len(geo.list_tracks(db)) == 1


def test_manual_location_survives_reindex_and_scopes():
    with tempfile.TemporaryDirectory() as t:
        db = _db(Path(t))
        a = _add(db, "a.jpg", "2024-07-15 10:00:00", "Sony A7")
        b = _add(db, "b.jpg", "2024-07-15 11:00:00", "Sony A7")
        c = _add(db, "c.jpg", "2024-07-15 12:00:00", "Sony A7", 49.0, 16.0)
        ids = geo.scope_media_ids(db, a, "day")
        assert sorted(ids) == sorted([a, b])  # c má polohu ze souboru
        geo.set_manual_location(db, ids, 50.0, 14.0)
        assert _row(db, b)["gps_source"] == "manual"
        # Přeindexování změněného souboru bez GPS ruční polohu nesmaže
        _add(db, "a.jpg", "2024-07-15 10:00:00", "Sony A7")
        assert _row(db, a)["gps_source"] == "manual" and _row(db, a)["gps_lat"] == 50.0
        geo.set_manual_location(db, [a], None, None)
        assert _row(db, a)["gps_lat"] is None
        assert _row(db, c)["gps_source"] == "exif"
        tot = geo.location_totals(db)
        assert tot["manual"] == 1 and tot["from_file"] == 1 and tot["without"] == 1


def test_probe_reads_sidecars_from_disk():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arch = tmp / "arch"
        arch.mkdir()
        from PIL import Image

        Image.new("RGB", (32, 32)).save(arch / "DSC_1.JPG")
        (arch / "DSC_1.xmp").write_text('<x exif:GPSLatitude="50,5.052N" exif:GPSLongitude="14,25.26E"/>', encoding="utf-8")
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"))
        db = _db(tmp)
        mid = _add(db, "DSC_1.JPG", "2024-07-15 10:00:00", "Nikon")
        res = geo.probe_files(db, cfg)
        assert res["found"]["sidecar"] == 1, res
        r = _row(db, mid)
        assert r["gps_source"] == "sidecar" and abs(r["gps_lat"] - 50.0842) < 1e-3
        assert geo.probe_files(db, cfg)["checked"] == 0  # podruhé už se nečte


def _jpeg_with_exif(path: Path, when: str, model: str, gps=None, color=(120, 80, 40)) -> None:
    from PIL import Image

    img = Image.new("RGB", (160, 120), color)
    exif = Image.Exif()
    exif[272] = model
    exif[306] = when.replace("-", ":")
    exif.get_ifd(0x8769)[36867] = when.replace("-", ":")
    if gps:
        def dms(v):
            v = abs(v)
            d = int(v)
            m = int((v - d) * 60)
            s = round(((v - d) * 60 - m) * 60, 2)
            return (float(d), float(m), float(s))
        g = exif.get_ifd(0x8825)
        g[1] = "N" if gps[0] >= 0 else "S"
        g[2] = dms(gps[0])
        g[3] = "E" if gps[1] >= 0 else "W"
        g[4] = dms(gps[1])
    img.save(path, exif=exif)


def test_api_end_to_end():
    import time

    from fastapi.testclient import TestClient

    from findex.server import create_app

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        arch = tmp / "arch"
        arch.mkdir()
        _jpeg_with_exif(arch / "IMG_1.jpg", "2024-07-15 10:00:00", "iPhone 13", gps=(50.0870, 14.4210))
        _jpeg_with_exif(arch / "IMG_2.jpg", "2024-07-15 10:20:00", "iPhone 13", gps=(50.0890, 14.4250), color=(30, 90, 200))
        _jpeg_with_exif(arch / "DSC_1.jpg", "2024-07-15 10:10:00", "ILCE-7M3", color=(200, 30, 30))
        _jpeg_with_exif(arch / "DSC_2.jpg", "2024-08-01 12:00:00", "ILCE-7M3", color=(20, 200, 30))
        cfg = FindexConfig(archive_root=str(arch), data_dir=str(tmp / "data"), cpu_workers=2, enable_ocr=False)
        app = create_app(cfg, mock_ai=True)
        c = TestClient(app)
        c.post("/api/ai-text/stop")
        c.post("/api/analysis/stop")
        c.post("/api/index/start", json={"with_post": False})

        def wait(url):
            for _ in range(600):
                st = c.get(url).json()
                if not st["running"]:
                    return st
                time.sleep(0.1)
            raise AssertionError(url)

        wait("/api/index/status")
        time.sleep(0.3)
        st = wait("/api/geo/status")
        assert st["totals"]["from_file"] == 2, st
        ids = {r["filename"]: r["id"] for r in (dict(x) for x in app.state.db._get_conn().execute("SELECT id, filename FROM media_files"))}
        d = c.get(f"/api/media/{ids['DSC_1.jpg']}").json()
        assert d["gps_source"] == "nearby" and abs(d["gps_lat"] - 50.088) < 1e-3, d
        assert "IMG_1.jpg" in d["gps_note"]
        assert c.get(f"/api/media/{ids['IMG_1.jpg']}").json()["gps_source"] == "exif"
        pts = c.get("/api/map/points").json()
        assert pts["approx"] == 1 and len(pts["points"][0]) == 7

        # Import trasy pro druhý den (bez fotek z telefonu)
        gpx = b"""<gpx><trk><trkseg>
          <trkpt lat="45.80" lon="15.97"><time>2024-08-01T09:55:00Z</time></trkpt>
          <trkpt lat="45.81" lon="15.98"><time>2024-08-01T10:05:00Z</time></trkpt></trkseg></trk></gpx>"""
        r = c.post("/api/geo/tracks", files={"file": ("vylet.gpx", gpx, "application/gpx+xml")})
        assert r.status_code == 200, r.text
        st = wait("/api/geo/status")
        assert len(st["tracks"]) == 1
        d2 = c.get(f"/api/media/{ids['DSC_2.jpg']}").json()
        # 12:00 místního času = 10:00 UTC jen při středoevropském letním čase; jinak bez polohy
        from findex.metadata import local_tz_offset_min

        if local_tz_offset_min("2024-08-01 12:00:00") == 120:
            assert d2["gps_source"] == "track" and abs(d2["gps_lat"] - 45.805) < 1e-3, d2
        elif d2["gps_lat"] is not None:
            assert d2["gps_source"] == "track"
        bad = c.post("/api/geo/tracks", files={"file": ("x.json", b"{\"foo\": 1}", "application/json")})
        assert bad.status_code == 400 and "Neznámý formát" in bad.json()["detail"]

        # Ruční poloha pro celý den ze stejného přístroje + smazání
        sc = c.get(f"/api/media/{ids['DSC_2.jpg']}/location-scopes").json()
        assert sc["single"] == 1 and sc["day"] == 1
        r = c.post(f"/api/media/{ids['DSC_2.jpg']}/location", json={"lat": 48.2, "lon": 16.37, "scope": "single"}).json()
        assert r["media"]["gps_source"] == "manual"
        if geo.reverse_geocode_offline(48.2, 16.37):  # offline geocoder nemusí být nainstalovaný
            assert r["media"]["country"]
        # Polohu ze souboru ruční zápis nepřepíše
        c.post(f"/api/media/{ids['IMG_1.jpg']}/location", json={"lat": 1.0, "lon": 1.0})
        assert c.get(f"/api/media/{ids['IMG_1.jpg']}").json()["gps_source"] == "exif"
        wait("/api/geo/status")
        r = c.post(f"/api/media/{ids['DSC_2.jpg']}/location", json={"lat": None, "lon": None}).json()
        assert r["media"]["gps_source"] != "manual"
        tr_id = c.get("/api/geo/status").json()["tracks"][0]["id"]
        assert c.delete(f"/api/geo/tracks/{tr_id}").status_code == 200
        wait("/api/geo/status")
        time.sleep(0.5)  # přepočet akcí běží na pozadí ve vlastním vlákně
