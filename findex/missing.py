"""
Kontrola originálů: které záznamy v indexu nemají soubor na disku a proč.

Úlohy na pozadí (přepis řeči, hodnocení záběrů) potřebují originál. Když chybí, soubor se
přeskočí. Tady se pro každý záznam zjistí důvod — odpojený disk, smazaná/přejmenovaná složka,
smazaný soubor, nebo jen jinak zapsané jméno (velikost písmen, diakritika) — a jde to napravit:
jména se přepojí, záznamy smazaných souborů se dají odebrat z indexu.

Disk se jen čte: jeden ``listdir`` na složku, žádné otevírání souborů.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import FindexConfig, resolve_source_root
from .db import FindexDB

REASONS = {
    "source_offline": "disk nebo složka zdroje není připojená",
    "moved": "soubor je na disku jinde (jiná složka nebo jiný zdroj) — přepojí se sám, popisy zůstanou",
    "duplicate_record": "soubor je na disku a v indexu je ještě jednou pod jinou cestou — tenhle záznam je jen starý dvojník",
    "folder_missing": "složka už na disku není (smazaná, přejmenovaná nebo přesunutá)",
    "file_missing": "soubor ve složce už není (smazaný nebo přesunutý)",
    "name_differs": "jméno se liší jen velikostí písmen nebo diakritikou — opraví se samo",
}


def _norm(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _list_dir(path: Path) -> Optional[List[str]]:
    try:
        return os.listdir(path)
    except OSError:
        return None


def check_originals(db: FindexDB, config: FindexConfig, sample: int = 200) -> Dict[str, Any]:
    """Projde index a roztřídí chybějící originály podle důvodu (jen čtení z disku)."""
    conn = db._get_conn()
    rows = conn.execute(
        "SELECT id, source_id, rel_path, filename, media_type, file_size FROM media_files ORDER BY source_id, rel_path"
    ).fetchall()

    roots: Dict[int, Optional[Path]] = {}
    labels: Dict[int, str] = {}
    for src in config.get_sources():
        st = resolve_source_root(src)
        sid = int(src["id"])
        roots[sid] = Path(st.resolved_path) if st.connected and st.resolved_path else None
        labels[sid] = str(src.get("alias") or src.get("root") or f"zdroj {sid}")

    dir_cache: Dict[Tuple[int, str], Optional[Dict[str, str]]] = {}
    counts: Dict[str, int] = {k: 0 for k in REASONS}
    by_type: Dict[str, Dict[str, int]] = {}
    folders: Dict[Tuple[int, str, str], int] = {}
    items: List[Dict[str, Any]] = []
    fixes: List[Tuple[int, str, str]] = []  # (media_id, nový rel_path, nové jméno)
    moves: List[Tuple[int, int, str]] = []  # (media_id, nový source_id, nový rel_path)
    lost: List[Tuple[Any, int, str, str, str]] = []  # (row, sid, rel, folder, reason) — ke druhému průchodu
    ok = 0

    def _tally(reason: str) -> None:
        counts[reason] += 1

    def record(r: Any, sid: int, rel: str, folder: str, reason: str) -> None:
        mt = str(r["media_type"] or "photo")
        by_type.setdefault(mt, {}).setdefault(reason, 0)
        by_type[mt][reason] += 1
        fk = (sid, folder, reason)
        folders[fk] = folders.get(fk, 0) + 1
        if len(items) < sample:
            items.append({
                "id": int(r["id"]), "source_id": sid, "source": labels.get(sid, f"zdroj {sid}"), "rel_path": rel,
                "media_type": mt, "reason": reason,
            })

    for r in rows:
        sid = int(r["source_id"] or 1)
        rel = str(r["rel_path"] or "").replace("\\", "/").lstrip("/")
        folder, _, name = rel.rpartition("/")
        reason: Optional[str] = None
        root = roots.get(sid)
        if root is None:
            reason = "source_offline"
        else:
            key = (sid, folder)
            if key not in dir_cache:
                listing = _list_dir(root / folder if folder else root)
                dir_cache[key] = None if listing is None else {n: n for n in listing}
            listing_map = dir_cache[key]
            if listing_map is None:
                reason = "folder_missing"
            elif name in listing_map:
                ok += 1
                continue
            else:
                want = _norm(name)
                real = next((n for n in listing_map if _norm(n) == want), None)
                if real is not None:
                    reason = "name_differs"
                    fixes.append((int(r["id"]), f"{folder}/{real}" if folder else real, real))
                else:
                    reason = "file_missing"
        if reason in ("file_missing", "folder_missing"):
            lost.append((r, sid, rel, folder, reason))
            continue
        _tally(reason)
        record(r, sid, rel, folder, reason)

    # Druhý průchod: nejsou „chybějící“ soubory jen jinde? (stejné jméno a velikost kdekoli v připojených zdrojích)
    if lost:
        indexed = {(int(x["source_id"] or 1), str(x["rel_path"]).replace("\\", "/")) for x in rows}
        disk = _disk_by_name_size(roots)
        claimed: set = set()
        for r, sid, rel, folder, reason in lost:
            key = (_norm(str(r["filename"] or rel.rpartition("/")[2])), int(r["file_size"] or -1))
            hits = disk.get(key, [])
            free = [h for h in hits if h not in indexed and h not in claimed]
            if free:
                claimed.add(free[0])
                moves.append((int(r["id"]), free[0][0], free[0][1]))
                reason = "moved"
            elif hits:
                reason = "duplicate_record"
            _tally(reason)
            record(r, sid, rel, folder, reason)

    top_folders = sorted(folders.items(), key=lambda kv: -kv[1])[:30]
    return {
        "total": len(rows),
        "ok": ok,
        "missing": len(rows) - ok,
        "counts": counts,
        "by_type": by_type,
        "reasons": REASONS,
        "folders": [
            {"source": labels.get(s, f"zdroj {s}"), "folder": f or "(kořen)", "reason": why, "count": n}
            for (s, f, why), n in top_folders
        ],
        "items": items,
        "removable": counts["folder_missing"] + counts["file_missing"] + counts["duplicate_record"],
        "_fixes": fixes,
        "_moves": moves,
    }


_SKIP_DIRS = {"$RECYCLE.BIN", "System Volume Information", "@eaDir", "__pycache__"}


def _disk_by_name_size(roots: Dict[int, Optional[Path]]) -> Dict[Tuple[str, int], List[Tuple[int, str]]]:
    """Všechny soubory v připojených zdrojích podle (jméno, velikost) — jen výpis složek, nic se neotevírá."""
    out: Dict[Tuple[str, int], List[Tuple[int, str]]] = {}
    for sid, root in roots.items():
        if root is None:
            continue
        stack = [(str(root), "")]
        while stack:
            cur, rel_dir = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for e in it:
                        if e.name.startswith("."):
                            continue
                        try:
                            if e.is_dir(follow_symlinks=False):
                                if e.name not in _SKIP_DIRS:
                                    stack.append((e.path, f"{rel_dir}/{e.name}" if rel_dir else e.name))
                            elif e.is_file():
                                rel = f"{rel_dir}/{e.name}" if rel_dir else e.name
                                out.setdefault((_norm(e.name), int(e.stat().st_size)), []).append((sid, rel))
                        except OSError:
                            continue
            except OSError:
                continue
    return out


def relink_moved(db: FindexDB, moves: List[Tuple[int, int, str]]) -> int:
    """Přepojí záznamy na soubor, který se našel jinde (popisy, obličeje i vektory zůstanou)."""
    done = 0
    for mid, sid, rel in moves:
        folder, _, name = rel.rpartition("/")
        try:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE media_files SET source_id = ?, rel_path = ?, folder = ?, filename = ? WHERE id = ?",
                    (sid, rel, folder, name, mid),
                )
            db.sync_fts_for_media_ids([mid])
            done += 1
        except Exception:  # noqa: BLE001 — mezitím ho zaindexovala indexace (UNIQUE) → zůstane dvojníkem
            continue
    return done


def fix_names(db: FindexDB, fixes: List[Tuple[int, str, str]]) -> int:
    """Přepojí záznamy, kde se jméno na disku liší jen zápisem (nic se znovu nepočítá)."""
    if not fixes:
        return 0
    with db.transaction() as tx:
        for mid, rel, name in fixes:
            tx.execute("UPDATE media_files SET rel_path = ?, filename = ? WHERE id = ?", (rel, name, mid))
    return len(fixes)


def remove_missing(
    db: FindexDB, config: FindexConfig, forget: Callable[[int, str], None]
) -> Dict[str, Any]:
    """
    Odebere z indexu záznamy souborů, které na *připojeném* disku už nejsou.
    Záznamy z odpojených zdrojů zůstávají — disk se může vrátit. Originály se nikdy nemažou.
    """
    conn = db._get_conn()
    n_rows = int(conn.execute("SELECT COUNT(*) FROM media_files").fetchone()[0])
    full = check_originals(db, config, sample=n_rows + 1)
    fixed = fix_names(db, full["_fixes"]) + relink_moved(db, full["_moves"])
    removed = 0
    for it in full["items"]:
        if it["reason"] in ("folder_missing", "file_missing", "duplicate_record"):
            forget(it["source_id"], it["rel_path"])
            removed += 1
    return {"removed": removed, "renamed": fixed, "kept_offline": full["counts"]["source_offline"]}
