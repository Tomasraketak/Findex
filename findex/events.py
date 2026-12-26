"""
Akce — fotky a videa automaticky seskupené podle času a místa („Start rakety · Kunovice · 14. 7. 2024“).

Pravidla seskupování:
1. Základní akce: nová akce začíná, když mezi dvěma po sobě jdoucími záběry uplyne víc než
   ``event_gap_hours`` nebo když jsou (podle GPS) dál než ``event_max_km``.
2. Vícedenní akce na stejném místě: pokud je v po sobě jdoucích dnech pořízeno alespoň
   ``event_multiday_min_per_day`` (výchozí 5) fotek/videí za den ve stejném okruhu
   ``event_same_place_km`` (výchozí 30 km), sloučí se do jedné vícedenní akce.
3. Zahraniční trip: jakmile záběry opustí domovskou zemi (``event_home_country``, výchozí ``CZ``),
   všechny navazující zahraniční dny (i přes více zemí, např. Nizozemsko → Francie → Švýcarsko)
   se počítají jako jedna akce/trip, dokud se nevrátíte zpět do domovské země (nebo nenastane
   pauza delší než ``event_trip_max_gap_days``).

Akce vzniká z vlastních záběrů: screenshoty a soubory z WhatsAppu, Instagramu apod. (``origin.py``) se
nepočítají. Skupina hlavně z fotek bez foťáku, bez data pořízení i bez polohy (stažené) akcí také není.

Přepočítává se po každé indexaci; ručně přejmenované akce si název nechají (pozná se podle toho,
že sdílí většinu souborů).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from findex.ai_text import folder_context
from findex.coco_cz import strip_diacritics
from findex.czech import fold
from findex.db import DEDUP_KEY_SQL, FindexDB, utc_now_iso

MIN_EVENT_MEDIA = 3
NOT_EVENT_ORIGINS = ("screenshot", "chat", "social")

_CZ_ALIASES = {"cz", "cesko", "ceska republika", "czechia", "czech republic"}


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


def _normalize_country(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    low = strip_diacritics(raw).lower()
    if low in _CZ_ALIASES:
        return "CZ"
    if len(raw) == 2 and raw.isalpha():
        return raw.upper()
    return low


def _row_country_key(r: Dict[str, Any]) -> Optional[str]:
    return _normalize_country(r.get("country_code")) or _normalize_country(r.get("country"))


def _resolve_home_country(rows: List[Dict[str, Any]], home_country: Optional[str]) -> Optional[str]:
    if not home_country:
        return None
    low = str(home_country).strip().lower()
    if low in ("", "none", "off"):
        return None
    if low == "auto":
        counts = Counter(k for k in (_row_country_key(r) for r in rows) if k)
        return counts.most_common(1)[0][0] if counts else "CZ"
    return _normalize_country(home_country)


def _cluster_zone(cl: List[Dict[str, Any]], home_key: Optional[str]) -> str:
    if not home_key:
        return "unknown"
    keys = [k for k in (_row_country_key(r) for r in cl) if k]
    if not keys:
        return "unknown"
    return "home" if home_key in keys else "abroad"


def _day_gps_and_city(cl: List[Dict[str, Any]], day: dt.date) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
    sub = [r for r in cl if r["t"].date() == day] or cl
    pts = [(r["lat"], r["lon"]) for r in sub if r.get("lat") is not None and r.get("lon") is not None]
    if not pts:
        pts = [(r["lat"], r["lon"]) for r in cl if r.get("lat") is not None and r.get("lon") is not None]
    gps = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None
    cities = Counter(str(r["city"]).strip() for r in sub if r.get("city") and str(r["city"]).strip())
    if not cities:
        cities = Counter(str(r["city"]).strip() for r in cl if r.get("city") and str(r["city"]).strip())
    city = cities.most_common(1)[0][0] if cities else None
    return gps, city


def _same_place(a: List[Dict[str, Any]], b: List[Dict[str, Any]], radius_km: float) -> bool:
    gps_a, city_a = _day_gps_and_city(a, a[-1]["t"].date())
    gps_b, city_b = _day_gps_and_city(b, b[0]["t"].date())
    if gps_a is not None and gps_b is not None:
        return _km(gps_a, gps_b) <= radius_km
    if city_a and city_b:
        return strip_diacritics(city_a).lower() == strip_diacritics(city_b).lower()
    return False


def _zones_compatible(za: str, zb: str) -> bool:
    return not ((za == "home" and zb == "abroad") or (za == "abroad" and zb == "home"))


def date_range_cz(start: dt.datetime, end: dt.datetime) -> str:
    """14. 7. 2024 · 14.–16. 7. 2024 · 30. 6. – 2. 7. 2024 · 30. 12. 2023 – 2. 1. 2024"""
    if start.date() == end.date():
        return f"{start.day}. {start.month}. {start.year}"
    if start.year == end.year and start.month == end.month:
        return f"{start.day}.–{end.day}. {start.month}. {start.year}"
    if start.year == end.year:
        return f"{start.day}. {start.month}. – {end.day}. {end.month}. {start.year}"
    return f"{start.day}. {start.month}. {start.year} – {end.day}. {end.month}. {end.year}"


def cluster_media(
    rows: List[Dict[str, Any]],
    gap_hours: float = 6.0,
    max_km: float = 40.0,
    *,
    same_place_km: float = 30.0,
    multiday_min_per_day: int = 5,
    home_country: Optional[str] = "CZ",
    trip_max_gap_days: float = 10.0,
) -> List[List[Dict[str, Any]]]:
    """Seřazená média (s časem) → skupiny (jednodenní, vícedenní na stejném místě i zahraniční tripy)."""
    home_key = _resolve_home_country(rows, home_country)

    # 1. Základní seskupení podle časové mezery, vzdálenosti a přechodu domů/zahraničí
    clusters: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    last_t: Optional[dt.datetime] = None
    last_gps: Optional[Tuple[float, float]] = None
    cur_zone = "unknown"
    for r in rows:
        gps = (r["lat"], r["lon"]) if r.get("lat") is not None and r.get("lon") is not None else None
        rk = _row_country_key(r)
        r_zone = ("home" if rk == home_key else "abroad") if (home_key and rk) else "unknown"
        split = False
        if last_t is not None and (r["t"] - last_t).total_seconds() > gap_hours * 3600:
            split = True
        elif gps and last_gps and _km(gps, last_gps) > max_km:
            split = True
        elif not _zones_compatible(cur_zone, r_zone):
            split = True
        if split and cur:
            clusters.append(cur)
            cur = []
            last_gps = None
            cur_zone = "unknown"
        cur.append(r)
        last_t = r["t"]
        if gps:
            last_gps = gps
        if r_zone != "unknown":
            cur_zone = r_zone
    if cur:
        clusters.append(cur)

    if len(clusters) <= 1:
        return clusters

    # 2a. Sloučení bloků ze stejného dne na stejném místě (v okruhu same_place_km), aby se denní počty sčítaly
    if same_place_km > 0:
        same_day: List[List[Dict[str, Any]]] = [clusters[0]]
        for nxt in clusters[1:]:
            prev = same_day[-1]
            if (
                prev[-1]["t"].date() == nxt[0]["t"].date()
                and _zones_compatible(_cluster_zone(prev, home_key), _cluster_zone(nxt, home_key))
                and _same_place(prev, nxt, same_place_km)
            ):
                prev.extend(nxt)
            else:
                same_day.append(nxt)
        clusters = same_day

    # 2b. Vícedenní akce na stejném místě: po sobě jdoucí dny, v každém >= multiday_min_per_day záběrů v okruhu same_place_km
    if same_place_km > 0 and multiday_min_per_day > 0:
        multiday: List[List[Dict[str, Any]]] = [clusters[0]]
        for nxt in clusters[1:]:
            prev = multiday[-1]
            day_a = prev[-1]["t"].date()
            day_b = nxt[0]["t"].date()
            if (
                (day_b - day_a).days == 1
                and _zones_compatible(_cluster_zone(prev, home_key), _cluster_zone(nxt, home_key))
                and sum(1 for r in prev if r["t"].date() == day_a) >= multiday_min_per_day
                and sum(1 for r in nxt if r["t"].date() == day_b) >= multiday_min_per_day
                and _same_place(prev, nxt, same_place_km)
            ):
                prev.extend(nxt)
            else:
                multiday.append(nxt)
        clusters = multiday

    # 3. Zahraniční trip: vše mimo domovskou zemi (včetně fotek bez GPS uvnitř tripu) až do návratu domů
    if home_key and trip_max_gap_days > 0:
        max_gap_sec = trip_max_gap_days * 86400.0
        zones = [_cluster_zone(cl, home_key) for cl in clusters]
        merged: List[List[Dict[str, Any]]] = []
        i = 0
        n = len(clusters)
        while i < n:
            if zones[i] != "abroad":
                merged.append(clusters[i])
                i += 1
                continue
            trip = list(clusters[i])
            j = i + 1
            while j < n:
                if zones[j] == "home":
                    break
                if zones[j] == "abroad":
                    if (clusters[j][0]["t"] - trip[-1]["t"]).total_seconds() <= max_gap_sec:
                        trip.extend(clusters[j])
                        j += 1
                        continue
                    break
                # zones[j] == "unknown": pohltit jen pokud je sevřeno uvnitř zahraničního tripu před dalším "abroad"
                k = j
                prev_end = trip[-1]["t"]
                ok_chain = True
                while k < n and zones[k] == "unknown":
                    if (clusters[k][0]["t"] - prev_end).total_seconds() > max_gap_sec:
                        ok_chain = False
                        break
                    prev_end = clusters[k][-1]["t"]
                    k += 1
                if (
                    ok_chain
                    and k < n
                    and zones[k] == "abroad"
                    and (clusters[k][0]["t"] - prev_end).total_seconds() <= max_gap_sec
                ):
                    for idx in range(j, k + 1):
                        trip.extend(clusters[idx])
                    j = k + 1
                else:
                    break
            merged.append(trip)
            i = j
        clusters = merged

    return clusters


def event_name(cluster: List[Dict[str, Any]]) -> Tuple[str, Optional[str], Optional[str]]:
    cities = Counter(r["city"] for r in cluster if r.get("city"))
    countries = Counter(r["country"] for r in cluster if r.get("country"))
    city = cities.most_common(1)[0][0] if cities else None
    country = countries.most_common(1)[0][0] if countries else None
    ordered_countries: List[str] = []
    seen_c: set = set()
    for r in cluster:
        c = str(r.get("country") or "").strip()
        if c:
            ck = strip_diacritics(c).lower()
            if ck not in seen_c:
                seen_c.add(ck)
                ordered_countries.append(c)
    folders = Counter(folder_context(r.get("folder")).split(" / ")[-1] for r in cluster if folder_context(r.get("folder")))
    place = folders.most_common(1)[0][0] if folders else ""
    if len(ordered_countries) >= 2:
        loc_label = ", ".join(ordered_countries[:4])
        if len(ordered_countries) > 4:
            loc_label += f" (+{len(ordered_countries) - 4})"
    else:
        loc_label = city or ""
    parts = [p for p in (place, loc_label if loc_label and loc_label.lower() not in place.lower() else "") if p]
    when = date_range_cz(cluster[0]["t"], cluster[-1]["t"])
    return " · ".join(parts + [when]), city, country


def rebuild_events(
    db: FindexDB,
    gap_hours: float = 6.0,
    max_km: float = 40.0,
    *,
    same_place_km: float = 30.0,
    multiday_min_per_day: int = 5,
    home_country: Optional[str] = "CZ",
    trip_max_gap_days: float = 10.0,
) -> Dict[str, Any]:
    conn = db._get_conn()
    dismissed_media = {int(r[0]) for r in conn.execute("SELECT media_id FROM event_dismissed_media")}
    old_of: Dict[int, int] = {int(r["media_id"]): int(r["event_id"]) for r in conn.execute("SELECT media_id, event_id FROM event_media")}
    old_events = {int(r["id"]): r for r in conn.execute("SELECT * FROM events WHERE COALESCE(dismissed, 0) = 0")}
    raw = conn.execute(
        f"""
        SELECT m.id, m.taken_at, m.gps_lat, m.gps_lon, m.city, m.country, m.country_code, m.folder, m.media_type,
               COALESCE(m.duration_sec, 0) AS dur, a.quality, m.taken_at_source,
               media_origin(m.filename, m.folder, m.camera_model, m.media_type) AS origin,
               {DEDUP_KEY_SQL} AS dkey
        FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id
        WHERE m.status = 'ok' AND m.taken_at IS NOT NULL AND m.taken_at != ''
        """
    ).fetchall()
    # Akci, kterou uživatel přejmenoval nebo sloučil, chtěl: když stojí jen na přijatých souborech, zůstane
    own_count = Counter(old_of.get(int(r["id"])) for r in raw if r["origin"] not in NOT_EVENT_ORIGINS)
    wanted = {eid for eid, e in old_events.items() if e["custom_name"] or e["manual_merged"]}
    foreign_ok = {eid for eid in wanted if own_count[eid] < MIN_EVENT_MEDIA}
    rows = []
    for r in raw:
        mid = int(r["id"])
        if mid in dismissed_media:
            continue
        if r["origin"] in NOT_EVENT_ORIGINS and old_of.get(mid) not in foreign_ok:
            continue
        t = _parse(r["taken_at"])
        if t is None:
            continue
        rows.append({
            "id": mid,
            "dkey": str(r["dkey"]),
            "t": t,
            "lat": r["gps_lat"],
            "lon": r["gps_lon"],
            "city": r["city"],
            "country": r["country"],
            "country_code": r["country_code"],
            "folder": r["folder"],
            "type": r["media_type"],
            "dur": float(r["dur"] or 0),
            "quality": r["quality"],
            "unsure": r["origin"] == "other" and r["taken_at_source"] == "mtime" and r["media_type"] == "photo"
            and r["gps_lat"] is None and not r["city"],
        })
    rows.sort(key=lambda r: (r["t"], r["id"]))

    def _uniq_cluster(cl: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: set = set()
        out_u: List[Dict[str, Any]] = []
        for r in cl:
            dk = r["dkey"]
            if dk not in seen:
                seen.add(dk)
                out_u.append(r)
        return out_u

    clusters = [
        c
        for c in cluster_media(
            rows,
            gap_hours,
            max_km,
            same_place_km=same_place_km,
            multiday_min_per_day=multiday_min_per_day,
            home_country=home_country,
            trip_max_gap_days=trip_max_gap_days,
        )
        if len(_uniq_cluster(c)) >= MIN_EVENT_MEDIA
        and (2 * sum(r["unsure"] for r in _uniq_cluster(c)) <= len(_uniq_cluster(c)) or any(old_of.get(r["id"]) in wanted for r in c))
    ]

    # Ručně sloučené akce si svoje spojení uchovají i po budoucí indexaci / přepočtu
    locked_eids = {eid for eid, r in old_events.items() if "manual_merged" in r.keys() and r["manual_merged"]}
    if locked_eids and len(clusters) > 1:
        parent = list(range(len(clusters)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        owner_cluster: Dict[int, int] = {}
        for idx, cl in enumerate(clusters):
            for r in cl:
                oeid = old_of.get(r["id"])
                if oeid in locked_eids:
                    if oeid in owner_cluster:
                        ra, rb = _find(owner_cluster[oeid]), _find(idx)
                        if ra != rb:
                            parent[rb] = ra
                    else:
                        owner_cluster[oeid] = idx
        grouped: Dict[int, List[Dict[str, Any]]] = {}
        for idx, cl in enumerate(clusters):
            grouped.setdefault(_find(idx), []).extend(cl)
        clusters = [sorted(cl, key=lambda r: (r["t"], r["id"])) for cl in grouped.values()]
        clusters.sort(key=lambda cl: (cl[0]["t"], cl[0]["id"]))

    used: set = set()
    now = utc_now_iso()
    kept_custom = 0
    with db.transaction() as tx:
        tx.execute("DELETE FROM event_media")
        for cl in clusters:
            ucl = _uniq_cluster(cl)
            name, city, country = event_name(ucl)
            votes = Counter(old_of[r["id"]] for r in cl if r["id"] in old_of)
            reuse = None
            # Nejdřív preferuj ručně sloučenou akci, jinak většinovou shodu >= 50 %
            for eid, n in votes.most_common():
                if eid not in used and eid in locked_eids:
                    reuse = eid
                    break
            if reuse is None:
                for eid, n in votes.most_common():
                    if eid not in used and eid in old_events and n >= len(cl) * 0.5:
                        reuse = eid
                        break
            videos = [r for r in ucl if r["type"] == "video"]
            cover_pool = videos or ucl
            cover = max(cover_pool, key=lambda r: (r["quality"] or 0.0, r["dur"]))["id"]
            vals = (city, country, cover, len(ucl), len(ucl) - len(videos), len(videos), round(sum(r["dur"] for r in videos), 1),
                    ucl[0]["t"].isoformat(sep=" "), ucl[-1]["t"].isoformat(sep=" "), now)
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
        tx.execute(
            "DELETE FROM events WHERE COALESCE(dismissed, 0) = 1 "
            "AND id NOT IN (SELECT DISTINCT event_id FROM event_dismissed_media WHERE event_id IS NOT NULL)"
        )
    return {"events": len(clusters), "kept_custom_names": kept_custom, "media_in_events": sum(len(c) for c in clusters)}


def list_events(db: FindexDB, q: str = "", limit: int = 500, *, dismissed: bool = False) -> List[Dict[str, Any]]:
    conn = db._get_conn()
    params: List[Any] = [1 if dismissed else 0]
    where = "WHERE COALESCE(e.dismissed, 0) = ?"
    if q.strip():
        where += " AND (fold(e.name) LIKE ? OR fold(e.city) LIKE ?)"
        params += [f"%{fold(q.strip())}%"] * 2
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
    keys = r.keys()
    return {
        "date_range": date_range_cz(a, b) if a and b else "",
        "id": int(r["id"]),
        "name": str(r["name"]),
        "custom_name": bool(r["custom_name"]),
        "manual_merged": bool(r["manual_merged"]) if "manual_merged" in keys else False,
        "dismissed": bool(r["dismissed"]) if "dismissed" in keys else False,
        "start_at": r["start_at"],
        "end_at": r["end_at"],
        "city": r["city"],
        "country": r["country"],
        "cover_media_id": r["cover_media_id"],
        "cover_thumb": r["cover_thumb"] if "cover_thumb" in keys else None,
        "media_count": int(r["media_count"] or 0),
        "photo_count": int(r["photo_count"] or 0),
        "video_count": int(r["video_count"] or 0),
        "video_sec": float(r["video_sec"] or 0),
    }


def get_event(db: FindexDB, event_id: int, *, include_dismissed: bool = False) -> Optional[Dict[str, Any]]:
    extra = "" if include_dismissed else " AND COALESCE(e.dismissed, 0) = 0"
    r = db._get_conn().execute(
        f"SELECT e.*, m.thumb_rel_path AS cover_thumb FROM events e "
        f"LEFT JOIN media_files m ON m.id = e.cover_media_id WHERE e.id = ?{extra}",
        (int(event_id),),
    ).fetchone()
    return event_dict(r) if r else None


def rename_event(db: FindexDB, event_id: int, name: str) -> bool:
    with db.transaction() as tx:
        return (
            tx.execute(
                "UPDATE events SET name = ?, custom_name = 1 WHERE id = ? AND COALESCE(dismissed, 0) = 0",
                (name.strip(), int(event_id)),
            ).rowcount
            > 0
        )


def dismiss_event(db: FindexDB, event_id: int) -> Optional[Dict[str, Any]]:
    """Odebere skupině status akce a uloží její média, aby se po přepočtu znovu nevrátila."""
    eid = int(event_id)
    row = db._get_conn().execute("SELECT id FROM events WHERE id = ? AND COALESCE(dismissed, 0) = 0", (eid,)).fetchone()
    if not row:
        return None
    now = utc_now_iso()
    with db.transaction() as tx:
        media_ids = [int(r[0]) for r in tx.execute("SELECT media_id FROM event_media WHERE event_id = ?", (eid,)).fetchall()]
        if media_ids:
            tx.executemany(
                "INSERT OR REPLACE INTO event_dismissed_media(media_id, event_id, dismissed_at) VALUES (?, ?, ?)",
                [(mid, eid, now) for mid in media_ids],
            )
        tx.execute("DELETE FROM event_media WHERE event_id = ?", (eid,))
        tx.execute("UPDATE events SET dismissed = 1, manual_merged = 0, updated_at = ? WHERE id = ?", (now, eid))
    return {"event": get_event(db, eid, include_dismissed=True), "removed_media": len(media_ids)}


def restore_event(db: FindexDB, event_id: int) -> Optional[Dict[str, Any]]:
    """Obnoví zrušenou akci zpět mezi aktivní akce a vrátí jí její média."""
    eid = int(event_id)
    ev = db._get_conn().execute("SELECT * FROM events WHERE id = ? AND COALESCE(dismissed, 0) = 1", (eid,)).fetchone()
    if not ev:
        return None
    now = utc_now_iso()
    with db.transaction() as tx:
        rows = tx.execute(
            """
            SELECT m.id, m.taken_at, m.city, m.country, m.media_type,
                   COALESCE(m.duration_sec, 0) AS dur, a.quality
            FROM event_dismissed_media dm
            JOIN media_files m ON m.id = dm.media_id
            LEFT JOIN media_analysis a ON a.media_id = m.id
            WHERE dm.event_id = ? AND m.status = 'ok'
            """,
            (eid,),
        ).fetchall()
        tx.execute("DELETE FROM event_dismissed_media WHERE event_id = ?", (eid,))
        if not rows:
            tx.execute("DELETE FROM events WHERE id = ?", (eid,))
            return None
        cl: List[Dict[str, Any]] = []
        for r in rows:
            t = _parse(r["taken_at"]) or dt.datetime(1970, 1, 1)
            cl.append({
                "id": int(r["id"]),
                "t": t,
                "city": r["city"],
                "country": r["country"],
                "type": r["media_type"],
                "dur": float(r["dur"] or 0),
                "quality": r["quality"],
            })
        cl.sort(key=lambda r: (r["t"], r["id"]))
        videos = [r for r in cl if r["type"] == "video"]
        cover_pool = videos or cl
        cover = max(cover_pool, key=lambda r: (r["quality"] or 0.0, r["dur"]))["id"]
        start_at = cl[0]["t"].isoformat(sep=" ")
        end_at = cl[-1]["t"].isoformat(sep=" ")
        tx.executemany(
            "INSERT OR REPLACE INTO event_media(media_id, event_id) VALUES (?, ?)",
            [(r["id"], eid) for r in cl],
        )
        tx.execute(
            """
            UPDATE events
            SET dismissed = 0, cover_media_id = ?, media_count = ?, photo_count = ?,
                video_count = ?, video_sec = ?, start_at = ?, end_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                cover,
                len(cl),
                len(cl) - len(videos),
                len(videos),
                round(sum(r["dur"] for r in videos), 1),
                start_at,
                end_at,
                now,
                eid,
            ),
        )
    return {"event": get_event(db, eid)}


def merge_events(
    db: FindexDB,
    target_id: int,
    source_ids: List[int],
    name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Sloučí více akcí do ``target_id``, přepočítá metadata a označí akci jako ručně sloučenou."""
    tid = int(target_id)
    src_ids = list(dict.fromkeys(int(s) for s in source_ids if int(s) != tid))
    if not src_ids:
        return None
    all_ids = [tid] + src_ids
    ph = ",".join("?" for _ in all_ids)
    conn = db._get_conn()
    ev_rows = {
        int(r["id"]): r
        for r in conn.execute(f"SELECT * FROM events WHERE id IN ({ph}) AND COALESCE(dismissed, 0) = 0", all_ids).fetchall()
    }
    if tid not in ev_rows:
        return None
    present_src = [sid for sid in src_ids if sid in ev_rows]
    if not present_src:
        return None

    media_raw = conn.execute(
        f"""
        SELECT m.id, m.taken_at, m.gps_lat, m.gps_lon, m.city, m.country, m.country_code, m.folder, m.media_type,
               COALESCE(m.duration_sec, 0) AS dur, a.quality
        FROM event_media em
        JOIN media_files m ON m.id = em.media_id
        LEFT JOIN media_analysis a ON a.media_id = m.id
        WHERE em.event_id IN ({ph})
        """,
        all_ids,
    ).fetchall()
    cl: List[Dict[str, Any]] = []
    for r in media_raw:
        t = _parse(r["taken_at"]) or dt.datetime(1970, 1, 1)
        cl.append({
            "id": int(r["id"]),
            "t": t,
            "lat": r["gps_lat"],
            "lon": r["gps_lon"],
            "city": r["city"],
            "country": r["country"],
            "country_code": r["country_code"],
            "folder": r["folder"],
            "type": r["media_type"],
            "dur": float(r["dur"] or 0),
            "quality": r["quality"],
        })
    cl.sort(key=lambda r: (r["t"], r["id"]))

    auto_name, city, country = event_name(cl) if cl else (str(ev_rows[tid]["name"]), ev_rows[tid]["city"], ev_rows[tid]["country"])
    explicit = (name or "").strip()
    if explicit:
        final_name = explicit
        custom_flag = 1
    elif bool(ev_rows[tid]["custom_name"]):
        final_name = str(ev_rows[tid]["name"])
        custom_flag = 1
    else:
        custom_src = next((str(ev_rows[sid]["name"]) for sid in present_src if bool(ev_rows[sid]["custom_name"])), None)
        if custom_src:
            final_name = custom_src
            custom_flag = 1
        else:
            final_name = auto_name
            custom_flag = 0

    videos = [r for r in cl if r["type"] == "video"]
    cover_pool = videos or cl
    cover = max(cover_pool, key=lambda r: (r["quality"] or 0.0, r["dur"]))["id"] if cover_pool else ev_rows[tid]["cover_media_id"]
    start_at = cl[0]["t"].isoformat(sep=" ") if cl else ev_rows[tid]["start_at"]
    end_at = cl[-1]["t"].isoformat(sep=" ") if cl else ev_rows[tid]["end_at"]
    now = utc_now_iso()

    src_ph = ",".join("?" for _ in present_src)
    with db.transaction() as tx:
        tx.execute(f"UPDATE event_media SET event_id = ? WHERE event_id IN ({src_ph})", [tid] + present_src)
        tx.execute(
            """
            UPDATE events
            SET name = ?, custom_name = ?, manual_merged = 1, city = ?, country = ?, cover_media_id = ?,
                media_count = ?, photo_count = ?, video_count = ?, video_sec = ?,
                start_at = ?, end_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                final_name,
                custom_flag,
                city,
                country,
                cover,
                len(cl),
                len(cl) - len(videos),
                len(videos),
                round(sum(r["dur"] for r in videos), 1),
                start_at,
                end_at,
                now,
                tid,
            ),
        )
        tx.execute(f"DELETE FROM events WHERE id IN ({src_ph})", present_src)
    return {"event": get_event(db, tid), "merged_count": len(present_src)}


