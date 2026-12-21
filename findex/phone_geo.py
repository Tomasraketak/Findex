"""
„Doplnit jen polohy z telefonu“ — archiv už fotky má, ale bez polohy; originály v telefonu ji mít můžou.

Ke každému souboru archivu bez přesné polohy se podle názvu a času pořízení najde originál v telefonu.
Ten se dočasně načte, přečte se z něj poloha a dočasná kopie se hned smaže. Poloha se zapíše jen do
databáze Findexu (``gps_source = 'phone'``) — soubory na disku ani v telefonu se nemění.

Shoda se ověřuje na obsahu (čas z EXIFu, vzhled náhledu), protože stejný název ani stejný čas nestačí:
„IMG_0001.jpg“ má každý telefon a dva telefony můžou fotit ve stejné vteřině každý jinde.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from findex.db import FindexDB, utc_now_iso
from findex.geo import _NOT_ANCHOR_SQL, _place_fields, read_video_tags
from findex.gps_reader import hash_distance, image_file_hash, read_photo_gps
from findex.metadata import gps_from_video_tags, video_local_time

logger = logging.getLogger(__name__)

TIME_TOLERANCE_SEC = 2.0
SAME_LOOK = 10        # bitů z 64: nejvýš tolik se smí lišit náhledy téže fotky
DIFFERENT_LOOK = 22   # od tolika je to určitě jiná fotka

SCHEMA = """
CREATE TABLE IF NOT EXISTS phone_geo_files (
    device_key TEXT NOT NULL,
    phone_path TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    gps_state TEXT NOT NULL,
    lat REAL,
    lon REAL,
    taken_at TEXT,
    look TEXT,
    checked_at TEXT NOT NULL,
    PRIMARY KEY (device_key, phone_path)
);
"""

_STAMP_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])[-_ T.]?"
    r"([01]\d|2[0-3])[-_.]?([0-5]\d)[-_.]?([0-5]\d)(?:\d{3})?(?!\d)"
)
_COPY_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|\s*[-–]\s*(?:kopie|copy)|[-_](?:edited|upraveno))+$", re.I)


def ensure_schema(db: FindexDB) -> None:
    with db.transaction() as conn:
        conn.executescript(SCHEMA)


def name_stamp(name: str) -> Optional[dt.datetime]:
    """Úplné datum a čas z názvu (IMG_20240812_101010.jpg)."""
    m = _STAMP_RE.search(name)
    if not m:
        return None
    try:
        return dt.datetime(*(int(x) for x in m.groups()))
    except ValueError:
        return None


def norm_name(name: str) -> str:
    """Název bez přípony a bez dodatků, které přidává kopírování: „IMG_1 (2)“, „… – kopie“, „…_1“."""
    stem = _COPY_SUFFIX_RE.sub("", name.rsplit(".", 1)[0]).strip()
    if name_stamp(stem):
        stem = re.sub(r"(\d{6}(?:\d{3})?)_\d{1,2}$", r"\1", stem)  # „_1“ přidává import z telefonu
    return stem.lower()


def _parse(ts: Any) -> Optional[dt.datetime]:
    try:
        return dt.datetime.fromisoformat(str(ts)[:19])
    except ValueError:
        return None


@dataclass
class Target:
    """Soubor archivu bez přesné polohy."""

    id: int
    filename: str
    size: int
    taken: Optional[dt.datetime]
    media_type: str
    thumb: Optional[str]
    look: Optional[Tuple[Optional[int], Optional[float]]] = None


@dataclass
class Match:
    file: Any  # PhoneFile
    targets: List[Target] = field(default_factory=list)
    strength: int = 0


def load_targets(db: FindexDB) -> List[Target]:
    rows = db._get_conn().execute(
        f"""
        SELECT id, filename, file_size, taken_at, taken_at_source, media_type, thumb_rel_path
        FROM media_files
        WHERE status = 'ok' AND (gps_lat IS NULL OR {_NOT_ANCHOR_SQL}) AND COALESCE(gps_source, '') <> 'copy'
        """
    ).fetchall()
    out = []
    for r in rows:
        taken = _parse(r["taken_at"]) if r["taken_at_source"] in ("exif", "video_meta") else name_stamp(r["filename"])
        out.append(Target(int(r["id"]), str(r["filename"]), int(r["file_size"] or 0), taken, str(r["media_type"]),
                          r["thumb_rel_path"]))
    return out


def without_gps(db: FindexDB, device_key: str) -> Dict[str, Tuple[int, float]]:
    """Soubory telefonu, u kterých se už zjistilo, že polohu nemají (cesta → velikost, čas)."""
    ensure_schema(db)
    return {
        str(r["phone_path"]): (int(r["size"]), float(r["mtime"]))
        for r in db._get_conn().execute(
            "SELECT phone_path, size, mtime FROM phone_geo_files WHERE device_key=? AND lat IS NULL", (device_key,))
    }


def plan_matches(targets: Sequence[Target], files: Iterable[Any], kind_of: Callable[[str], Optional[str]]) -> List[Match]:
    """Které soubory telefonu má smysl načíst: stejný název, nebo čas v názvu shodný s časem pořízení."""
    by_name: Dict[Tuple[str, str], List[Target]] = defaultdict(list)
    by_sec: Dict[Tuple[str, dt.datetime], List[Target]] = defaultdict(list)
    for t in targets:
        by_name[(t.media_type, norm_name(t.filename))].append(t)
        if t.taken is not None:
            by_sec[(t.media_type, t.taken)].append(t)
    out: List[Match] = []
    for f in files:
        kind = kind_of(f.name) or ""
        hits: Dict[int, Target] = {t.id: t for t in by_name.get((kind, norm_name(f.name)), ())}
        strength = 0
        if hits:
            strength = 3 if any(t.size == f.size for t in hits.values()) else 2
        stamp = name_stamp(f.name)
        if stamp is not None:
            for d in range(-int(TIME_TOLERANCE_SEC), int(TIME_TOLERANCE_SEC) + 1):
                for t in by_sec.get((kind, stamp + dt.timedelta(seconds=d)), ()):
                    hits.setdefault(t.id, t)
        if hits:
            out.append(Match(f, list(hits.values()), strength or 1))
    out.sort(key=lambda m: (kind_of(m.file.name) != "photo", -m.strength))
    return out


def is_same_shot(
    t: Target, file: Any, taken: Optional[dt.datetime], look: Tuple[Optional[int], Optional[float]],
    target_look: Tuple[Optional[int], Optional[float]],
) -> bool:
    """Je soubor z telefonu originál téhle fotky / videa? V nejistotě raději ne."""
    same_name = norm_name(t.filename) == norm_name(file.name)
    stamp = name_stamp(file.name)
    dist = hash_distance(look[0], target_look[0])
    times = [x for x in (taken, stamp) if x is not None]
    time_ok = t.taken is not None and any(abs((x - t.taken).total_seconds()) <= TIME_TOLERANCE_SEC for x in times)
    if t.media_type != "photo":
        return same_name and (stamp is not None or t.size == file.size or time_ok)
    if dist is not None and dist >= DIFFERENT_LOOK:
        return False  # dva telefony můžou mít fotku se stejným názvem i časem
    alike = dist is not None and dist <= SAME_LOOK
    if same_name:
        return stamp is not None or time_ok or alike
    return time_ok and alike


def _apply(db: FindexDB, ids: Sequence[int], lat: float, lon: float, note: str) -> int:
    place = _place_fields(lat, lon)
    with db.transaction() as tx:
        n = 0
        for i in ids:
            n += tx.execute(
                "UPDATE media_files SET gps_lat=?, gps_lon=?, gps_source='phone', gps_accuracy_m=NULL, gps_note=?, "
                f"city=?, admin1=?, country_code=?, country=? WHERE id=? AND {_NOT_ANCHOR_SQL}",
                (lat, lon, note, place["city"], place["admin1"], place["country_code"], place["country"], int(i)),
            ).rowcount
    db.sync_fts_for_media_ids([int(i) for i in ids])
    return n


def _read_original(path: Path, kind: str) -> Dict[str, Any]:
    if kind == "photo":
        got = read_photo_gps(path)
        look = image_file_hash(path)
        return {"state": got.state, "lat": got.lat, "lon": got.lon, "taken": got.taken_at, "look": look}
    tags = read_video_tags(path)
    if tags is None:
        return {"state": "error", "lat": None, "lon": None, "taken": None, "look": (None, None)}
    lat, lon = gps_from_video_tags(tags)
    taken, _tz = video_local_time(tags, path.name)
    return {"state": "found" if lat is not None else "none", "lat": lat, "lon": lon, "taken": taken, "look": (None, None)}


def _look_text(look: Tuple[Optional[int], Optional[float]]) -> Optional[str]:
    return f"{look[0]:016x}:{look[1] or 0:.4f}" if look[0] is not None else None


def _look_parse(text: Optional[str]) -> Tuple[Optional[int], Optional[float]]:
    if not text:
        return None, None
    h, _, r = text.partition(":")
    return int(h, 16), float(r or 0)


def run(
    db: FindexDB,
    matches: Sequence[Match],
    backend: Any,
    device_key: str,
    device_name: str,
    staging: Path,
    thumbs_dir: Optional[Path],
    kind_of: Callable[[str], Optional[str]],
    stop: threading.Event,
    progress: Callable[[Dict[str, Any]], None],
    stopped_error: type,
) -> Dict[str, Any]:
    """Projde vybrané soubory telefonu a doplní polohy. Vrací souhrn; hotové polohy zůstávají i po přerušení."""
    ensure_schema(db)
    cache = {
        str(r["phone_path"]): r
        for r in db._get_conn().execute("SELECT * FROM phone_geo_files WHERE device_key=?", (device_key,))
    }
    res: Dict[str, Any] = {"filled": 0, "checked": 0, "no_gps": 0, "wiped": 0, "different": 0, "errors": 0,
                           "total": len(matches), "error": None, "stopped": False}
    done: Set[int] = set()
    failed_in_row = 0
    try:
        for i, m in enumerate(matches):
            if stop.is_set():
                raise stopped_error()
            open_targets = [t for t in m.targets if t.id not in done]
            progress({"done": i, "current": m.file.rel_path, **res})
            if not open_targets:
                continue
            f = m.file
            kind = kind_of(f.name) or "photo"
            old = cache.get(f.rel_path)
            if old is not None and int(old["size"]) == int(f.size) and abs(float(old["mtime"]) - float(f.mtime)) <= 2:
                info = {"state": old["gps_state"], "lat": old["lat"], "lon": old["lon"], "taken": old["taken_at"],
                        "look": _look_parse(old["look"])}
            else:
                try:
                    if backend.kind == "fs":  # karta / disk: číst rovnou, nic nekopírovat
                        info = _read_original(backend.root / f.rel_path, kind)
                    else:
                        tmp = backend.fetch(f, staging, stop, lambda _n: None)
                        try:
                            info = _read_original(tmp, kind)
                        finally:
                            try:
                                tmp.unlink()
                            except OSError:
                                pass
                    failed_in_row = 0
                except stopped_error:
                    raise
                except Exception as exc:  # noqa: BLE001
                    failed_in_row += 1
                    res["errors"] += 1
                    logger.info("Poloha z telefonu — %s: %s", f.rel_path, exc)
                    if failed_in_row >= 3:
                        res["error"] = ("Telefon přestal odpovídat. Zkontrolujte kabel, odemkněte ho a spusťte doplnění znovu — "
                                        "co je hotové, se přeskočí.")
                        break
                    continue
                if info["state"] == "error":
                    res["errors"] += 1
                    continue
                with db.transaction() as tx:
                    tx.execute(
                        "INSERT OR REPLACE INTO phone_geo_files(device_key, phone_path, size, mtime, gps_state, lat, lon, "
                        "taken_at, look, checked_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (device_key, f.rel_path, int(f.size), float(f.mtime), info["state"], info["lat"], info["lon"],
                         info["taken"], _look_text(info["look"]), utc_now_iso()),
                    )
            res["checked"] += 1
            if info["lat"] is None:
                res["wiped" if info["state"] == "wiped" else "no_gps"] += 1
                continue
            taken = _parse(info["taken"]) if info["taken"] else None
            ids = []
            for t in open_targets:
                if t.look is None:
                    t.look = image_file_hash(Path(thumbs_dir) / t.thumb) if thumbs_dir and t.thumb and kind == "photo" else (None, None)
                if is_same_shot(t, f, taken, info["look"], t.look):
                    ids.append(t.id)
            if not ids:
                res["different"] += 1
                continue
            res["filled"] += _apply(db, ids, float(info["lat"]), float(info["lon"]), f"{device_name}: {f.rel_path}")
            done.update(ids)
    except stopped_error:
        res["stopped"] = True
    finally:
        if staging.is_dir():
            for p in staging.iterdir():
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                staging.rmdir()
            except OSError:
                pass
    return res
