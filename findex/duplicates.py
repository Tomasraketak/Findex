"""
Modul pro detekci duplicitních fotek a videí na externím disku (PŘÍSNĚ READ-ONLY, ŽÁDNÉ MAZÁNÍ).
Slučování duplicit pevnými odkazy je zvlášť v ``link_duplicates.py`` a spouští ho jen uživatel.

Kritéria detekce:
1. Primární shoda: identická velikost souboru v bajtech + shodná klíčová metadata
   (EXIF datum pořízení ``DateTimeOriginal``, rozlišení šířka × výška, model foťáku;
   u fotek bez EXIF velikost + rozlišení).
2. Druhá úroveň ověření: rychlý částečný BLAKE2b hash (velikost + prvních a posledních 64 KB),
   takže UI jasně rozlišuje:
   - ``exact_binary``: „100% binární kopie (velikost + metadata + hash)“
   - ``metadata_size``: „Shoda velikosti a metadat“

Kopie propojené pevným odkazem (stejné číslo souboru) místo navíc nezabírají, do ``wasted_bytes`` se nepočítají.

Výsledky se ukládají do SQLite pro okamžité offline prohlížení i export do CSV/TXT.
"""

from __future__ import annotations

import csv
import io
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, format_bytes_human, utc_now_iso
from findex.metadata import compute_partial_hash_from_file

MATCH_LEVEL_LABELS: Dict[str, str] = {
    "exact_binary": "100% binární kopie (velikost + metadata + hash)",
    "metadata_size": "Shoda velikosti a metadat",
}


def _metadata_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    size = int(row["file_size"])
    w = row["width"]
    h = row["height"]
    if row["taken_at_source"] == "exif" and row["taken_at"]:
        cam = (row["camera_model"] or "").strip().lower()
        return (size, "exif", str(row["taken_at"]), w, h, cam)
    return (size, "noexif", w, h)


def _wasted(group: Dict[str, Any]) -> int:
    """Kolik místa zabírají kopie navíc: propojené pevným odkazem mají jen jedna data."""
    distinct = {it.get("file_key") or f"#{it['id']}" for it in group["items"]}
    return int(group["file_size"]) * (len(distinct) - 1)


def find_duplicates(
    db: FindexDB,
    config: FindexConfig,
    verify_hash: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Vyhledá skupiny duplicitních fotek a videí z lokální databáze (případně dopočítá částečný
    BLAKE2b hash jen pro čtení, pokud je HDD připojen a hash chybí) a uloží je do SQLite.
    Nikdy nic nemaže, nepřesouvá ani nemění na disku.
    """
    do_hash = config.duplicate_verify_partial_hash if verify_hash is None else bool(verify_hash)
    chunk_kb = int(config.duplicate_partial_hash_kb or 64)

    conn = db._get_conn()
    # Načíst jen soubory, jejichž velikost se vyskytuje alespoň 2×
    rows = conn.execute(
        """
        SELECT
            id, source_id, rel_path, folder, filename, file_size, width, height,
            taken_at, taken_at_source, camera_model, content_hash, file_key
        FROM media_files
        WHERE status = 'ok'
          AND file_size > 0
          AND file_size IN (
              SELECT file_size
              FROM media_files
              WHERE status = 'ok' AND file_size > 0
              GROUP BY file_size
              HAVING COUNT(*) >= 2
          )
        ORDER BY file_size DESC, rel_path ASC
        """
    ).fetchall()

    # Seskupit podle primárních metadat + velikosti
    meta_buckets: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        item = dict(r)
        meta_buckets[_metadata_key(item)].append(item)

    candidate_groups = [items for items in meta_buckets.values() if len(items) >= 2]

    # Číslo souboru na disku: stejné mají kopie propojené pevným odkazem (odpojený disk → poslední známé)
    key_updates: List[Tuple[str, int]] = []
    paths: Dict[int, Path] = {}
    for items in candidate_groups:
        for item in items:
            abs_path = resolve_media_abs_path(config, item["rel_path"], item.get("source_id"))
            if abs_path is None:
                continue
            try:
                st = os.stat(abs_path)
            except OSError:
                continue
            paths[int(item["id"])] = abs_path
            key = f"{st.st_dev}:{st.st_ino}" if st.st_ino else None
            if key != item.get("file_key"):
                item["file_key"] = key
                key_updates.append((key, int(item["id"])))

    # Volitelné doplnění částečného hashe pro kandidáty (striktně read-only, jen pokud chybí a HDD je připojen)
    hash_updates: List[Tuple[str, int]] = []
    if do_hash:
        for items in candidate_groups:
            for item in items:
                if item.get("content_hash"):
                    continue
                abs_path = paths.get(int(item["id"]))
                if abs_path is not None:
                    try:
                        h = compute_partial_hash_from_file(abs_path, chunk_kb=chunk_kb)
                        item["content_hash"] = h
                        hash_updates.append((h, int(item["id"])))
                    except OSError:
                        pass

    # Klasifikace finálních skupin
    final_groups: List[Dict[str, Any]] = []
    for items in candidate_groups:
        first = items[0]
        file_size = int(first["file_size"])
        taken_at = first["taken_at"] if first["taken_at_source"] == "exif" else None
        width = first["width"]
        height = first["height"]
        camera_model = first["camera_model"]

        if do_hash:
            by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            unhashed: List[Dict[str, Any]] = []
            for it in items:
                h = (it.get("content_hash") or "").strip()
                if h:
                    by_hash[h].append(it)
                else:
                    unhashed.append(it)

            matched_ids: set[int] = set()
            for h_val, h_items in by_hash.items():
                if len(h_items) >= 2:
                    final_groups.append(
                        {
                            "group_key": f"exact:{file_size}:{h_val}",
                            "match_level": "exact_binary",
                            "file_size": file_size,
                            "items": h_items,
                            "taken_at": taken_at,
                            "width": width,
                            "height": height,
                            "camera_model": camera_model,
                            "content_hash": h_val,
                        }
                    )
                    matched_ids.update(int(x["id"]) for x in h_items)

            # Zbývající položky se stejnou velikostí a metadaty, které nemají společný hash
            leftovers = [it for it in items if int(it["id"]) not in matched_ids]
            if len(leftovers) >= 2:
                final_groups.append(
                    {
                        "group_key": f"meta:{file_size}:{taken_at or 'none'}:{width}x{height}:{camera_model or ''}",
                        "match_level": "metadata_size",
                        "file_size": file_size,
                        "items": leftovers,
                        "taken_at": taken_at,
                        "width": width,
                        "height": height,
                        "camera_model": camera_model,
                        "content_hash": None,
                    }
                )
        else:
            final_groups.append(
                {
                    "group_key": f"meta:{file_size}:{taken_at or 'none'}:{width}x{height}:{camera_model or ''}",
                    "match_level": "metadata_size",
                    "file_size": file_size,
                    "items": items,
                    "taken_at": taken_at,
                    "width": width,
                    "height": height,
                    "camera_model": camera_model,
                    "content_hash": None,
                }
            )

    # Seřadit podle obsazeného místa navíc (sestupně)
    final_groups.sort(
        key=lambda g: (_wasted(g), len(g["items"])),
        reverse=True,
    )

    now_iso = utc_now_iso()
    exact_count = 0
    meta_only_count = 0
    linked_count = 0
    total_files = 0
    total_wasted = 0

    with db.transaction() as tx:
        if hash_updates:
            tx.executemany("UPDATE media_files SET content_hash = ? WHERE id = ?", hash_updates)

        if key_updates:
            tx.executemany("UPDATE media_files SET file_key = ? WHERE id = ?", key_updates)

        tx.execute("DELETE FROM duplicate_items")
        tx.execute("DELETE FROM duplicate_groups")

        for grp in final_groups:
            n_items = len(grp["items"])
            wasted = _wasted(grp)
            total_files += n_items if wasted else 0
            total_wasted += wasted
            if not wasted:
                linked_count += 1
            elif grp["match_level"] == "exact_binary":
                exact_count += 1
            else:
                meta_only_count += 1

            cur = tx.execute(
                """
                INSERT INTO duplicate_groups (
                    group_key, match_level, file_size, item_count, wasted_bytes,
                    taken_at, width, height, camera_model, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    grp["group_key"],
                    grp["match_level"],
                    int(grp["file_size"]),
                    n_items,
                    wasted,
                    grp["taken_at"],
                    grp["width"],
                    grp["height"],
                    grp["camera_model"],
                    grp["content_hash"],
                    now_iso,
                ),
            )
            gid = int(cur.lastrowid)
            tx.executemany(
                "INSERT INTO duplicate_items (group_id, media_id) VALUES (?, ?)",
                [(gid, int(it["id"])) for it in grp["items"]],
            )

    return {
        "group_count": exact_count + meta_only_count,
        "linked_groups": linked_count,
        "exact_binary_groups": exact_count,
        "metadata_size_groups": meta_only_count,
        "total_duplicate_files": total_files,
        "wasted_bytes": total_wasted,
        "wasted_human": format_bytes_human(total_wasted),
    }


def list_duplicate_groups(
    db: FindexDB,
    match_level: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    include_linked: bool = False,
) -> Dict[str, Any]:
    """
    Načte uložené skupiny duplicit ze SQLite pro offline prohlížení v UI. Skupiny, jejichž kopie už sdílí
    jedna data (pevné odkazy), jen spočítá v souhrnu — ``include_linked`` je vrátí taky.
    """
    conn = db._get_conn()

    summary_row = conn.execute(
        """
        SELECT
            COUNT(*) AS group_count,
            SUM(CASE WHEN match_level = 'exact_binary' THEN 1 ELSE 0 END) AS exact_groups,
            SUM(CASE WHEN match_level = 'metadata_size' THEN 1 ELSE 0 END) AS meta_groups,
            COALESCE(SUM(item_count), 0) AS total_files,
            COALESCE(SUM(wasted_bytes), 0) AS wasted_bytes
        FROM duplicate_groups WHERE wasted_bytes > 0
        """
    ).fetchone()
    linked_row = conn.execute(
        """
        SELECT COALESCE(SUM(wasted_bytes = 0), 0) AS linked_groups,
               COALESCE(SUM(file_size * (item_count - 1) - wasted_bytes), 0) AS linked_bytes
        FROM duplicate_groups
        """
    ).fetchone()

    conds: List[str] = [] if include_linked else ["wasted_bytes > 0"]
    params: List[Any] = []
    if match_level in ("exact_binary", "metadata_size"):
        conds.append("match_level = ?")
        params.append(match_level)
    where_sql = f"WHERE {' AND '.join(conds)}" if conds else ""

    total_filtered = int(
        conn.execute(f"SELECT COUNT(*) FROM duplicate_groups {where_sql}", tuple(params)).fetchone()[0]
    )

    group_rows = conn.execute(
        f"""
        SELECT *
        FROM duplicate_groups
        {where_sql}
        ORDER BY wasted_bytes DESC, item_count DESC, id ASC
        LIMIT ? OFFSET ?
        """,
        tuple(params) + (int(limit), int(offset)),
    ).fetchall()

    groups_out: List[Dict[str, Any]] = []
    for gr in group_rows:
        gid = int(gr["id"])
        item_rows = conn.execute(
            """
            SELECT
                m.id, m.rel_path, m.folder, m.filename, m.file_size,
                m.width, m.height, m.taken_at, m.taken_at_source,
                m.camera_model, m.city, m.country, m.thumb_rel_path, m.content_hash
            FROM duplicate_items di
            JOIN media_files m ON m.id = di.media_id
            WHERE di.group_id = ?
            ORDER BY m.rel_path ASC
            """,
            (gid,),
        ).fetchall()

        lvl = str(gr["match_level"])
        groups_out.append(
            {
                "id": gid,
                "match_level": lvl,
                "match_label": MATCH_LEVEL_LABELS.get(lvl, lvl),
                "file_size": int(gr["file_size"]),
                "file_size_human": format_bytes_human(int(gr["file_size"])),
                "item_count": int(gr["item_count"]),
                "wasted_bytes": int(gr["wasted_bytes"]),
                "wasted_human": format_bytes_human(int(gr["wasted_bytes"])),
                "taken_at": gr["taken_at"],
                "width": gr["width"],
                "height": gr["height"],
                "camera_model": gr["camera_model"],
                "content_hash": gr["content_hash"],
                "items": [
                    {
                        "id": int(it["id"]),
                        "rel_path": str(it["rel_path"]),
                        "folder": str(it["folder"]),
                        "filename": str(it["filename"]),
                        "file_size": int(it["file_size"]),
                        "file_size_human": format_bytes_human(int(it["file_size"])),
                        "width": it["width"],
                        "height": it["height"],
                        "taken_at": it["taken_at"],
                        "taken_at_source": it["taken_at_source"],
                        "camera_model": it["camera_model"],
                        "location": ", ".join(p for p in (it["city"], it["country"]) if p),
                        "thumb_rel_path": it["thumb_rel_path"],
                        "content_hash": it["content_hash"],
                    }
                    for it in item_rows
                ],
            }
        )

    return {
        "summary": {
            "group_count": int(summary_row["group_count"] or 0),
            "exact_binary_groups": int(summary_row["exact_groups"] or 0),
            "metadata_size_groups": int(summary_row["meta_groups"] or 0),
            "total_duplicate_files": int(summary_row["total_files"] or 0),
            "wasted_bytes": int(summary_row["wasted_bytes"] or 0),
            "wasted_human": format_bytes_human(int(summary_row["wasted_bytes"] or 0)),
            "linked_groups": int(linked_row["linked_groups"]),
            "linked_bytes": int(linked_row["linked_bytes"]),
            "linked_human": format_bytes_human(int(linked_row["linked_bytes"])),
        },
        "total": total_filtered,
        "limit": int(limit),
        "offset": int(offset),
        "groups": groups_out,
    }


def export_duplicates_content(db: FindexDB, fmt: str = "csv") -> str:
    """Vygeneruje read-only textový nebo CSV report všech zjištěných skupin duplicit."""
    data = list_duplicate_groups(db, limit=100000, offset=0, include_linked=True)
    summary = data["summary"]
    groups = data["groups"]
    fmt_clean = (fmt or "csv").lower().strip()

    if fmt_clean == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=";")
        writer.writerow([
            "group_id", "match_level", "match_label", "file_size_bytes", "file_size_human",
            "wasted_bytes", "resolution", "taken_at", "camera_model", "content_hash", "rel_path",
        ])
        for g in groups:
            res = f"{g['width']}x{g['height']}" if g["width"] and g["height"] else ""
            for it in g["items"]:
                writer.writerow([
                    g["id"],
                    g["match_level"],
                    g["match_label"],
                    g["file_size"],
                    g["file_size_human"],
                    g["wasted_bytes"],
                    res,
                    it["taken_at"] or "",
                    it["camera_model"] or "",
                    it["content_hash"] or "",
                    it["rel_path"],
                ])
        return "\ufeff" + buf.getvalue()

    lines: List[str] = [
        "====================================================================",
        "  FINDEX — REPORT DUPLICITNÍCH FOTEK A VIDEÍ (JEN KE ČTENÍ / READ-ONLY)",
        "====================================================================",
        f"Skupin duplicit:       {summary['group_count']}",
        f"  - 100% binární:      {summary['exact_binary_groups']}",
        f"  - Velikost+metadata: {summary['metadata_size_groups']}",
        f"Celkem souborů:        {summary['total_duplicate_files']}",
        f"Obsazené místo navíc:  {summary['wasted_human']} ({summary['wasted_bytes']} B)",
        "",
    ]
    for g in groups:
        res = f"{g['width']}x{g['height']}" if g["width"] and g["height"] else "?"
        lines.append(
            f"Skupina #{g['id']} | {g['match_label']} | {g['item_count']}× {g['file_size_human']} "
            f"(navíc {g['wasted_human']}) | {res} | {g['taken_at'] or '-'} | {g['camera_model'] or '-'}"
        )
        for it in g["items"]:
            lines.append(f"  - {it['rel_path']}")
        lines.append("")
    return "\n".join(lines)
