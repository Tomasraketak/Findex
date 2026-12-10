"""
Hromadný export vyfiltrovaných výsledků vyhledávání (CSV pro Excel, čitelný TXT, JSON).

Ke každé fotce i videu z aktuálního filtru/hledání přibalí úplná metadata z databáze:
název, plnou cestu na disku, datum a čas, místo + GPS, zařízení, akci a kolekce,
rozpoznané osoby, předměty (včetně vlastních), AI popis, přepis řeči, OCR text
i kompletní hodnocení kvality záběru a zvuků.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from findex.analysis import FLAG_LABELS
from findex.config import FindexConfig, source_statuses
from findex.db import FindexDB, format_bytes_human, format_time_mmss


def _pct(val: Any) -> Optional[int]:
    if val is None:
        return None
    return int(round(float(val) * 100.0))


def _pct_str(val: Any) -> str:
    p = _pct(val)
    return "" if p is None else str(p)


def _clean_inline(text: Any) -> str:
    return " ".join(str(text or "").split())


def _source_root_map(cfg: FindexConfig) -> Tuple[Dict[int, str], Dict[int, str]]:
    roots: Dict[int, str] = {}
    aliases: Dict[int, str] = {}
    for src, st in source_statuses(cfg):
        sid = int(src["id"])
        roots[sid] = str(st.resolved_path or src.get("root") or "")
        aliases[sid] = str(src.get("alias") or "")
    return roots, aliases


def _full_disk_path(roots: Dict[int, str], source_id: int, rel_path: str) -> str:
    clean_rel = str(rel_path or "").replace("\\", "/").lstrip("/")
    root = roots.get(source_id) or ""
    if not root:
        return clean_rel
    # Zachová styl oddělovačů kořenové cesty (např. Windows D:\...)
    if "\\" in root and "/" not in root:
        return root.rstrip("\\") + "\\" + clean_rel.replace("/", "\\")
    return str(Path(root) / clean_rel)


def enrich_export_rows(
    db: FindexDB,
    cfg: FindexConfig,
    items: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Doplní k výsledkům hledání kompletní metadata v dávkových SQL dotazech (bez I/O na disk)."""
    if not items:
        return []
    conn = db._get_conn()
    roots, aliases = _source_root_map(cfg)
    unique_ids = list(dict.fromkeys(int(it["id"]) for it in items))

    media_extra: Dict[int, Dict[str, Any]] = {}
    ai_map: Dict[int, Dict[str, Any]] = {}
    analysis_map: Dict[int, Dict[str, Any]] = {}
    sounds_map: Dict[int, List[str]] = defaultdict(list)
    objects_map: Dict[int, List[str]] = defaultdict(list)
    persons_map: Dict[int, List[str]] = defaultdict(list)
    event_map: Dict[int, str] = {}
    collections_map: Dict[int, List[str]] = defaultdict(list)

    for i in range(0, len(unique_ids), 500):
        chunk = unique_ids[i : i + 500]
        ph = ",".join("?" for _ in chunk)

        for r in conn.execute(
            f"""
            SELECT id, gps_lat, gps_lon, gps_source, gps_accuracy_m, ocr_text, taken_at_source
            FROM media_files WHERE id IN ({ph})
            """,
            chunk,
        ).fetchall():
            media_extra[int(r["id"])] = dict(r)

        for r in conn.execute(
            f"SELECT media_id, caption, transcript FROM media_ai_text WHERE media_id IN ({ph})",
            chunk,
        ).fetchall():
            ai_map[int(r["media_id"])] = dict(r)

        for r in conn.execute(
            f"""
            SELECT media_id, quality, sharpness, exposure, stability, activity, flags, shot_type
            FROM media_analysis WHERE media_id IN ({ph})
            """,
            chunk,
        ).fetchall():
            analysis_map[int(r["media_id"])] = dict(r)

        for r in conn.execute(
            f"SELECT media_id, labels FROM audio_segments WHERE media_id IN ({ph}) AND labels != ''",
            chunk,
        ).fetchall():
            mid = int(r["media_id"])
            for lab in str(r["labels"]).split(","):
                lab = lab.strip()
                if lab and lab != "ticho" and lab not in sounds_map[mid]:
                    sounds_map[mid].append(lab)

        for r in conn.execute(
            f"""
            SELECT d.media_id, d.label_cs AS lbl, MAX(d.confidence) AS conf
            FROM detections d
            WHERE d.media_id IN ({ph})
              AND NOT EXISTS (SELECT 1 FROM custom_detection_overrides co WHERE co.detection_id = d.id)
            GROUP BY d.media_id, d.label_cs
            ORDER BY conf DESC
            """,
            chunk,
        ).fetchall():
            mid = int(r["media_id"])
            lbl = str(r["lbl"] or "").strip()
            if lbl and lbl not in objects_map[mid]:
                objects_map[mid].append(lbl)

        for r in conn.execute(
            f"""
            SELECT cm.media_id, o.name AS lbl
            FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.media_id IN ({ph})
              AND (cm.decision = 'confirmed' OR (cm.decision IS NULL AND o.thr_auto IS NOT NULL AND cm.score >= o.thr_auto))
            """,
            chunk,
        ).fetchall():
            mid = int(r["media_id"])
            lbl = str(r["lbl"] or "").strip()
            if lbl and lbl not in objects_map[mid]:
                objects_map[mid].append(lbl)

        for r in conn.execute(
            f"""
            SELECT DISTINCT f.media_id, p.name
            FROM faces f
            JOIN persons p ON p.id = f.person_id
            WHERE f.media_id IN ({ph}) AND p.is_hidden = 0
            ORDER BY p.name
            """,
            chunk,
        ).fetchall():
            mid = int(r["media_id"])
            nm = str(r["name"] or "").strip()
            if nm and nm not in persons_map[mid]:
                persons_map[mid].append(nm)

        for r in conn.execute(
            f"""
            SELECT em.media_id, e.name
            FROM event_media em
            JOIN events e ON e.id = em.event_id
            WHERE em.media_id IN ({ph})
            """,
            chunk,
        ).fetchall():
            event_map[int(r["media_id"])] = str(r["name"] or "")

        for r in conn.execute(
            f"""
            SELECT DISTINCT ci.media_id, c.name
            FROM collection_items ci
            JOIN collections c ON c.id = ci.collection_id
            WHERE ci.media_id IN ({ph})
            ORDER BY c.name
            """,
            chunk,
        ).fetchall():
            mid = int(r["media_id"])
            nm = str(r["name"] or "").strip()
            if nm and nm not in collections_map[mid]:
                collections_map[mid].append(nm)

    rows_out: List[Dict[str, Any]] = []
    for it in items:
        mid = int(it["id"])
        ex = media_extra.get(mid, {})
        ai = ai_map.get(mid, {})
        an = analysis_map.get(mid, {})
        sid = int(it.get("source_id") or 1)
        rel_path = str(it.get("rel_path") or "")
        abs_path = _full_disk_path(roots, sid, rel_path)
        src_alias = str(it.get("source_alias") or aliases.get(sid) or "")

        width = it.get("width")
        height = it.get("height")
        resolution = f"{width}x{height}" if width and height else ""
        dur_sec = it.get("duration_sec")
        duration_str = it.get("duration_str") or (format_time_mmss(dur_sec) if dur_sec is not None else "")
        size_b = int(it.get("file_size") or 0)
        size_h = str(it.get("file_size_human") or format_bytes_human(size_b))

        lat = ex.get("gps_lat")
        lon = ex.get("gps_lon")
        gps_str = f"{float(lat):.5f}, {float(lon):.5f}" if lat is not None and lon is not None else ""
        gps_src = str(ex.get("gps_source") or "") if gps_str else ""

        raw_flags = [f.strip() for f in str(an.get("flags") or "").split(",") if f.strip()]
        flags_cz = [FLAG_LABELS.get(f, f) for f in raw_flags]

        seg = it.get("shot") or it.get("matched_segment")
        seg_str = ""
        if isinstance(seg, dict):
            a = seg.get("in_sec") if seg.get("in_sec") is not None else seg.get("start_sec")
            b = seg.get("out_sec") if seg.get("out_sec") is not None else seg.get("end_sec")
            if a is not None:
                seg_str = f"{format_time_mmss(a)}–{format_time_mmss(b)}" if b is not None else format_time_mmss(a)

        persons = persons_map.get(mid) or [p["name"] for p in (it.get("persons") or []) if isinstance(p, dict) and p.get("name")]
        objects = objects_map.get(mid) or list(it.get("objects") or [])

        rows_out.append({
            "id": mid,
            "filename": str(it.get("filename") or ""),
            "abs_path": abs_path,
            "rel_path": rel_path,
            "source": src_alias,
            "folder": str(it.get("folder") or ""),
            "media_type": "video" if it.get("media_type") == "video" else "fotka",
            "taken_at": str(it.get("taken_at") or ""),
            "duration": duration_str,
            "duration_sec": dur_sec,
            "resolution": resolution,
            "fps": round(float(it["fps"]), 2) if it.get("fps") else None,
            "size_human": size_h,
            "size_bytes": size_b,
            "camera": str(it.get("camera_model") or ""),
            "location": str(it.get("location") or ""),
            "city": str(it.get("city") or ""),
            "country": str(it.get("country") or ""),
            "gps": gps_str,
            "gps_lat": lat,
            "gps_lon": lon,
            "gps_source": gps_src,
            "event": event_map.get(mid, ""),
            "collections": collections_map.get(mid, []),
            "persons": persons,
            "objects": objects,
            "ai_caption": _clean_inline(ai.get("caption")),
            "transcript": _clean_inline(ai.get("transcript")),
            "ocr_text": _clean_inline(ex.get("ocr_text")),
            "quality_pct": _pct(an.get("quality")),
            "sharpness_pct": _pct(an.get("sharpness")),
            "exposure_pct": _pct(an.get("exposure")),
            "stability_pct": _pct(an.get("stability")),
            "activity_pct": _pct(an.get("activity")),
            "quality_flags": flags_cz,
            "shot_type": str(an.get("shot_type") or ""),
            "sounds": sounds_map.get(mid, []),
            "matched_segment": seg_str,
            "match_reasons": list(it.get("match_reasons") or []),
            "score": it.get("score"),
        })
    return rows_out


def format_search_export(
    rows: Sequence[Dict[str, Any]],
    fmt: str = "csv",
    query_note: str = "",
) -> Tuple[bytes, str, str]:
    """Vrátí ``(bytes, media_type, přípona)`` pro stažení v prohlížeči."""
    fmt_clean = (fmt or "csv").lower().strip()
    if fmt_clean == "json":
        payload = {
            "count": len(rows),
            "filter": query_note,
            "items": list(rows),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), "application/json; charset=utf-8", "json"

    if fmt_clean == "txt":
        lines: List[str] = [
            f"Findex — export vyfiltrovaných médií ({len(rows)} položek)",
        ]
        if query_note:
            lines.append(f"Filtr: {query_note}")
        lines.append("=" * 88)
        for idx, r in enumerate(rows, 1):
            head_bits = [r["media_type"], r["taken_at"] or "bez data"]
            if r["duration"]:
                head_bits.append(r["duration"])
            if r["resolution"]:
                head_bits.append(r["resolution"])
            head_bits.append(r["size_human"])
            lines.append(f"[{idx}] {r['filename']}  ({' · '.join(head_bits)})")
            lines.append(f"    Cesta: {r['abs_path']}")
            loc_bits = [b for b in (r["location"], r["gps"]) if b]
            if loc_bits:
                lines.append(f"    Místo: {' · '.join(loc_bits)}")
            if r["camera"]:
                lines.append(f"    Zařízení: {r['camera']}")
            if r["event"]:
                lines.append(f"    Akce: {r['event']}")
            if r["collections"]:
                lines.append(f"    Kolekce: {', '.join(r['collections'])}")
            if r["persons"]:
                lines.append(f"    Osoby: {', '.join(r['persons'])}")
            if r["objects"]:
                lines.append(f"    Předměty: {', '.join(r['objects'])}")
            if r["ai_caption"]:
                lines.append(f"    AI popis: {r['ai_caption']}")
            if r["transcript"]:
                lines.append(f"    Řeč: {r['transcript']}")
            if r["ocr_text"]:
                lines.append(f"    OCR text: {r['ocr_text']}")
            q_bits = []
            if r["quality_pct"] is not None:
                q_bits.append(f"celkem {r['quality_pct']} %")
            if r["sharpness_pct"] is not None:
                q_bits.append(f"ostrost {r['sharpness_pct']} %")
            if r["exposure_pct"] is not None:
                q_bits.append(f"expozice {r['exposure_pct']} %")
            if r["stability_pct"] is not None:
                q_bits.append(f"stabilita {r['stability_pct']} %")
            if r["quality_flags"]:
                q_bits.append(f"vady: {', '.join(r['quality_flags'])}")
            if r["shot_type"]:
                q_bits.append(f"záběr: {r['shot_type']}")
            if r["sounds"]:
                q_bits.append(f"zvuky: {', '.join(r['sounds'])}")
            if q_bits:
                lines.append(f"    Hodnocení: {' · '.join(q_bits)}")
            if r["matched_segment"]:
                lines.append(f"    Úsek: {r['matched_segment']}")
            lines.append("")
        return "\n".join(lines).encode("utf-8"), "text/plain; charset=utf-8", "txt"

    # Výchozí: CSV s UTF-8 BOM a středníkem pro bezproblémové otevření v českém Excelu
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow([
        "Název",
        "Umístění na disku",
        "Relativní cesta",
        "Zdroj",
        "Složka",
        "Typ",
        "Datum a čas",
        "Délka",
        "Rozlišení",
        "FPS",
        "Velikost",
        "Velikost (B)",
        "Zařízení",
        "Místo",
        "GPS",
        "Zdroj polohy",
        "Akce",
        "Kolekce",
        "Osoby",
        "Předměty",
        "AI popis",
        "Přepis řeči",
        "OCR text",
        "Hodnocení (%)",
        "Ostrost (%)",
        "Expozice (%)",
        "Stabilita (%)",
        "Děj (%)",
        "Štítky kvality",
        "Typ záběru",
        "Zvuky",
        "Nalezený úsek",
        "Důvod shody",
    ])
    for r in rows:
        writer.writerow([
            r["filename"],
            r["abs_path"],
            r["rel_path"],
            r["source"],
            r["folder"],
            r["media_type"],
            r["taken_at"],
            r["duration"],
            r["resolution"],
            "" if r["fps"] is None else r["fps"],
            r["size_human"],
            r["size_bytes"],
            r["camera"],
            r["location"],
            r["gps"],
            r["gps_source"],
            r["event"],
            ", ".join(r["collections"]),
            ", ".join(r["persons"]),
            ", ".join(r["objects"]),
            r["ai_caption"],
            r["transcript"],
            r["ocr_text"],
            _pct_str(r["quality_pct"] / 100.0 if r["quality_pct"] is not None else None),
            _pct_str(r["sharpness_pct"] / 100.0 if r["sharpness_pct"] is not None else None),
            _pct_str(r["exposure_pct"] / 100.0 if r["exposure_pct"] is not None else None),
            _pct_str(r["stability_pct"] / 100.0 if r["stability_pct"] is not None else None),
            _pct_str(r["activity_pct"] / 100.0 if r["activity_pct"] is not None else None),
            ", ".join(r["quality_flags"]),
            r["shot_type"],
            ", ".join(r["sounds"]),
            r["matched_segment"],
            ", ".join(r["match_reasons"]),
        ])
    return buf.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", "csv"
