"""Akce tvoří jen vlastní záběry, ne screenshoty a přijaté soubory."""

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.events import list_events, rebuild_events, rename_event


def test_received_files_and_screenshots_do_not_make_events(tmp_path):
    db = FindexDB(FindexConfig(archive_root=tmp_path, data_dir=tmp_path / "data").db_path)

    def add(day, pattern, camera=None, folder="", src="exif", n=4):
        return [db.upsert_media({
            "rel_path": f"{folder}/{day}/{pattern % k}", "folder": folder, "filename": pattern % k, "media_type": "photo",
            "status": "ok", "camera_model": camera, "taken_at": f"{day} 12:0{k}:00", "taken_at_source": src}) for k in range(n)]

    def members(day):
        return {int(r[0]) for r in db._get_conn().execute(
            "SELECT e.media_id FROM event_media e JOIN media_files m ON m.id = e.media_id WHERE m.taken_at LIKE ?", (day + "%",))}

    own = add("2024-01-01", "DSC_%d.jpg", "NIKON Z 9")
    add("2024-01-01", "IMG-20240101-WA000%d.jpg")  # přijaté během vlastní akce
    add("2024-01-01", "Screenshot_%d.png")
    add("2024-02-01", "IMG-20240201-WA000%d.jpg")
    add("2024-03-01", "Screenshot_%d.png")
    add("2024-04-01", "a%d.jpg", folder="Instagram")
    add("2024-05-01", "stazeno%d.jpg", src="mtime")
    old = add("2024-06-01", "sken%d.jpg")  # bez foťáku, ale s datem pořízení
    # Vlastní záběry + pár neurčitých: akce zůstává celá
    mix = add("2024-07-01", "DSC_%d.jpg", "NIKON Z 9") + add("2024-07-01", "uprava%d.jpg", src="mtime", n=2)
    rebuild_events(db)
    assert members("2024-01-01") == set(own)
    assert members("2024-06-01") == set(old) and members("2024-07-01") == set(mix)
    assert len(list_events(db)) == 3


def test_existing_received_event_disappears_unless_renamed(tmp_path):
    db = FindexDB(FindexConfig(archive_root=tmp_path, data_dir=tmp_path / "data").db_path)
    ids = {}
    with db.transaction() as tx:  # akce z předchozí verze
        for eid, day in ((1, "2024-02-01"), (2, "2024-03-01")):
            tx.execute("INSERT INTO events(id, name, media_count, updated_at) VALUES (?, 'x', 4, '')", (eid,))
            ids[eid] = day
    for eid, day in ids.items():
        for k in range(4):
            mid = db.upsert_media({"rel_path": f"{day}/IMG-20240201-WA000{k}.jpg", "filename": f"IMG-20240201-WA000{k}.jpg",
                                   "media_type": "photo", "status": "ok", "taken_at": f"{day} 12:0{k}:00"})
            with db.transaction() as tx:
                tx.execute("INSERT INTO event_media(media_id, event_id) VALUES (?, ?)", (mid, eid))
    rename_event(db, 2, "Oslava od kamarádů")
    for _ in range(2):
        rebuild_events(db)
        assert [(e["name"], e["media_count"]) for e in list_events(db)] == [("Oslava od kamarádů", 4)]


def test_merge_into_big_person_only_rewrites_sources(tmp_path, monkeypatch):
    """Rychlé slučování: fotky cílové osoby se ve fulltextu přepisují, jen když se jí mění jméno."""
    db = FindexDB(FindexConfig(archive_root=tmp_path, data_dir=tmp_path / "data").db_path)
    with db.transaction() as tx:
        for pid, name, named in ((1, "Pepa", 1), (2, "Osoba 2", 0), (3, "Osoba 3", 0), (4, "Eva", 1)):
            tx.execute("INSERT INTO persons(id, name, is_named, created_at, updated_at) VALUES (?, ?, ?, '', '')", (pid, name, named))
    media = {}
    for pid, n in ((1, 5), (2, 1), (3, 1), (4, 1)):
        for k in range(n):
            mid = db.upsert_media({"rel_path": f"{pid}_{k}.jpg", "filename": f"{pid}_{k}.jpg", "media_type": "photo", "status": "ok"})
            media.setdefault(pid, []).append(mid)
            with db.transaction() as tx:
                tx.execute("INSERT INTO faces(media_id, person_id, det_score, bbox_json, embedding_idx) VALUES (?, ?, 1, '[]', 0)", (mid, pid))
    db.sync_fts_for_media_ids([m for ms in media.values() for m in ms])

    def found(q):
        return {int(r[0]) for r in db._get_conn().execute("SELECT media_id FROM media_fts WHERE media_fts MATCH ?", (f"persons_text:{q}",))}

    assert db.merge_persons(1, [2])["affected_media"] == 1
    assert found("Pepa") == {*media[1], *media[2]}
    assert db.merge_persons(3, [4])["target_name"] == "Eva"  # cíl převzal jméno: přepíše se i on
    assert found("Eva") == {*media[3], *media[4]}
