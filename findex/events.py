"""
Akce — fotky a videa automaticky seskupené podle času a místa („Start rakety · Kunovice · 14. 7. 2024“).

Nová akce začíná, když mezi dvěma po sobě jdoucími záběry uplyne víc než ``event_gap_hours``
nebo když jsou (podle GPS) dál než ``event_max_km``. Přepočítává se po každé indexaci; ručně
přejmenované akce si název nechají (pozná se podle toho, že sdílí většinu souborů).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from findex.ai_text import folder_context
from findex.db import FindexDB, utc_now_iso

MIN_EVENT_MEDIA = 3


def _parse(ts: Any) -> Optional[dt.datetime]:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(str(ts).replace("T", " ")[:19])
    except ValueError:
        try:
            return dt.datetime.fromisoformat(str(ts)[:10])
        except ValueError:
            return None


def _km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(h)))


def date_range_cz(start: dt.datetime, end: dt.datetime) -> str:
    """14. 7. 2024 · 14.–16. 7. 2024 · 30. 6. – 2. 7. 2024 · 30. 12. 2023 – 2. 1. 2024"""
    if start.date() == end.date():
        return f"{start.day}. {start.month}. {start.year}"
    if start.year == end.year and start.month == end.month:
        return f"{start.day}.–{end.day}. {start.month}. {start.year}"
    if start.year == end.year:
        return f"{start.day}. {start.month}. – {end.day}. {end.month}. {start.year}"
    return f"{start.day}. {start.month}. {start.year} – {end.day}. {end.month}. {end.year}"


def cluster_media(rows: List[Dict[str, Any]], gap_hours: float, max_km: float) -> List[List[Dict[str, Any]]]:
    """Seřazená média (s časem) → skupiny. Vstup: dicty s klíči t (datetime), lat, lon."""
    clusters: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    last_t: Optional[dt.datetime] = None
    last_gps: Optional[Tuple[float, float]] = None
    for r in rows:
        gps = (r["lat"], r["lon"]) if r.get("lat") is not None and r.get("lon") is not None else None
        split = False
        if last_t is not None and (r["t"] - last_t).total_seconds() > gap_hours * 3600:
            split = True
        elif gps and last_gps and _km(gps, last_gps) > max_km:
            split = True
        if split and cur:
            clusters.append(cur)
            cur = []
            last_gps = None
        cur.append(r)
        last_t = r["t"]
        if gps:
            last_gps = gps
    if cur:
        clusters.append(cur)
    return clusters


def event_name(cluster: List[Dict[str, Any]]) -> Tuple[str, Optional[str], Optional[str]]:
    cities = Counter(r["city"] for r in cluster if r.get("city"))
    countries = Counter(r["country"] for r in cluster if r.get("country"))
    city = cities.most_common(1)[0][0] if cities else None
    country = countries.most_common(1)[0][0] if countries else None
    folders = Counter(folder_context(r.get("folder")).split(" / ")[-1] for r in cluster if folder_context(r.get("folder")))
    place = folders.most_common(1)[0][0] if folders else ""
    parts = [p for p in (place, city if city and city.lower() not in place.lower() else "") if p]
    when = date_range_cz(cluster[0]["t"], cluster[-1]["t"])
    return " · ".join(parts + [when]), city, country


def rebuild_events(db: FindexDB, gap_hours: float = 6.0, max_km: float = 40.0) -> Dict[str, Any]:
    conn = db._get_conn()
    raw = conn.execute(
        """
        SELECT m.id, m.taken_at, m.gps_lat, m.gps_lon, m.city, m.country, m.folder, m.media_type,
               COALESCE(m.duration_sec, 0) AS dur, a.quality
        FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id
        WHERE m.status = 'ok' AND m.taken_at IS NOT NULL AND m.taken_at != ''
        """
    ).fetchall()
    rows = []
    for r in raw:
        t = _parse(r["taken_at"])
        if t is None:
            continue
        rows.append({"id": int(r["id"]), "t": t, "lat": r["gps_lat"], "lon": r["gps_lon"], "city": r["city"],
                     "country": r["country"], "folder": r["folder"], "type": r["media_type"], "dur": float(r["dur"] or 0),
                     "quality": r["quality"]})
    rows.sort(key=lambda r: (r["t"], r["id"]))
    clusters = [c for c in cluster_media(rows, gap_hours, max_km) if len(c) >= MIN_EVENT_MEDIA]

    old_of: Dict[int, int] = {int(r["media_id"]): int(r["event_id"]) for r in conn.execute("SELECT media_id, event_id FROM event_media")}
    old_events = {int(r["id"]): r for r in conn.execute("SELECT * FROM events")}
    used: set = set()
    now = utc_now_iso()
    kept_custom = 0
    with db.transaction() as tx:
        tx.execute("DELETE FROM event_media")
        for cl in clusters:
            name, city, country = event_name(cl)
            votes = Counter(old_of[r["id"]] for r in cl if r["id"] in old_of)
            reuse = None
            for eid, n in votes.most_common():
                if eid not in used and eid in old_events and n >= len(cl) * 0.5:
                    reuse = eid
                    break
            videos = [r for r in cl if r["type"] == "video"]
            cover_pool = videos or cl
            cover = max(cover_pool, key=lambda r: (r["quality"] or 0.0, r["dur"]))["id"]
            vals = (city, country, cover, len(cl), len(cl) - len(videos), len(videos), round(sum(r["dur"] for r in videos), 1),
                    cl[0]["t"].isoformat(sep=" "), cl[-1]["t"].isoformat(sep=" "), now)
            if reuse is not None:
                used.add(reuse)
                custom = bool(old_events[reuse]["custom_name"])
                kept_custom += int(custom)
                tx.execute(
                    """UPDATE events SET city=?, country=?, cover_media_id=?, media_count=?, photo_count=?, video_count=?,
                       video_sec=?, start_at=?, end_at=?, updated_at=?, name=CASE WHEN custom_name=1 THEN name ELSE ? END
                       WHERE id=?""",
                    vals + (name, reuse),
                )
                eid = reuse
            else:
                cur = tx.execute(
                    """INSERT INTO events(city, country, cover_media_id, media_count, photo_count, video_count, video_sec,
                       start_at, end_at, updated_at, name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    vals + (name,),
                )
                eid = int(cur.lastrowid)
            tx.executemany("INSERT INTO event_media(media_id, event_id) VALUES (?, ?)", [(r["id"], eid) for r in cl])
        stale = [eid for eid in old_events if eid not in used]
        for i in range(0, len(stale), 500):
            chunk = stale[i : i + 500]
            tx.execute(f"DELETE FROM events WHERE id IN ({','.join('?' for _ in chunk)})", chunk)
    return {"events": len(clusters), "kept_custom_names": kept_custom, "media_in_events": sum(len(c) for c in clusters)}


def list_events(db: FindexDB, q: str = "", limit: int = 500) -> List[Dict[str, Any]]:
    conn = db._get_conn()
    params: List[Any] = []
    where = ""
    if q.strip():
        where = "WHERE LOWER(e.name) LIKE LOWER(?) OR LOWER(COALESCE(e.city, '')) LIKE LOWER(?)"
        params += [f"%{q.strip()}%", f"%{q.strip()}%"]
    rows = conn.execute(
        f"""
        SELECT e.*, m.thumb_rel_path AS cover_thumb FROM events e
        LEFT JOIN media_files m ON m.id = e.cover_media_id
        {where} ORDER BY e.start_at DESC LIMIT ?
        """,
        params + [int(limit)],
    ).fetchall()
    return [event_dict(r) for r in rows]


def event_dict(r: Any) -> Dict[str, Any]:
    a, b = _parse(r["start_at"]), _parse(r["end_at"])
    return {
        "date_range": date_range_cz(a, b) if a and b else "",
        "id": int(r["id"]),
        "name": str(r["name"]),
        "custom_name": bool(r["custom_name"]),
        "start_at": r["start_at"],
        "end_at": r["end_at"],
        "city": r["city"],
        "country": r["country"],
        "cover_media_id": r["cover_media_id"],
        "cover_thumb": r["cover_thumb"] if "cover_thumb" in r.keys() else None,
        "media_count": int(r["media_count"] or 0),
        "photo_count": int(r["photo_count"] or 0),
        "video_count": int(r["video_count"] or 0),
        "video_sec": float(r["video_sec"] or 0),
    }


def get_event(db: FindexDB, event_id: int) -> Optional[Dict[str, Any]]:
    r = db._get_conn().execute(
        "SELECT e.*, m.thumb_rel_path AS cover_thumb FROM events e LEFT JOIN media_files m ON m.id = e.cover_media_id WHERE e.id = ?",
        (int(event_id),),
    ).fetchone()
    return event_dict(r) if r else None


def rename_event(db: FindexDB, event_id: int, name: str) -> bool:
    with db.transaction() as tx:
        return tx.execute("UPDATE events SET name = ?, custom_name = 1 WHERE id = ?", (name.strip(), int(event_id))).rowcount > 0

