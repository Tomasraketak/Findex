"""
Kontrola, kolik místa by ušetřilo propojení duplicit pevnými odkazy (hard link) — PŘÍSNĚ READ-ONLY.

Nic se nepropojuje, nemaže ani nezapisuje. Findex jen přečte metadata souborů (``os.stat``)
a formát disku a odpoví:

- kolik místa by se reálně uvolnilo (jen u 100% binárních kopií na stejném disku),
- které kopie už pevným odkazem propojené jsou (stejné ID souboru → místo nezabírají dvakrát),
- jestli formát disku pevné odkazy vůbec umí (NTFS / APFS / ext4 ano, FAT32 / exFAT ne),
- které kopie leží na jiném disku (ty propojit nejde).

Odhad vychází z uložených skupin duplicit (velikost + metadata + částečný BLAKE2b hash).
Případné propojení by před každým souborem porovnalo celý obsah.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, format_bytes_human

# Formáty disku, které pevné odkazy umí / neumí (malými písmeny)
_HARDLINK_FS = {
    "ntfs", "ntfs3", "refs", "apfs", "hfs", "hfsplus", "hfs+", "ext2", "ext3", "ext4",
    "btrfs", "xfs", "zfs", "f2fs", "jfs", "reiserfs", "ufs", "tmpfs", "overlay",
}
_NO_HARDLINK_FS = {"fat", "fat12", "fat16", "fat32", "vfat", "msdos", "exfat", "msdosfs", "udf", "iso9660", "cdfs"}

STATUS_LABELS: Dict[str, str] = {
    "linkable": "Lze ušetřit propojením",
    "already_linked": "Už propojeno — nezabírá místo navíc",
    "partly_linked": "Část už propojená, zbytek lze ušetřit",
    "cross_volume": "Kopie jsou na různých discích — propojit nejde",
    "unsupported_fs": "Formát disku pevné odkazy neumí",
    "uncertain": "Jen shoda velikosti a metadat — nepočítá se",
    "offline": "Disk není připojený",
    "changed": "Soubor se od indexace změnil — znovu zkontrolujte duplicity",
}


def fs_supports_hardlinks(fs_type: Optional[str]) -> Optional[bool]:
    """True / False podle formátu disku; None, když formát neznáme (např. síťový disk, FUSE)."""
    fs = (fs_type or "").strip().lower()
    if not fs:
        return None
    if fs in _HARDLINK_FS:
        return True
    if fs in _NO_HARDLINK_FS:
        return False
    if fs.startswith("fuse"):
        # ntfs-3g a exfat-fuse se hlásí jako „fuseblk“ — bez dalšího zjišťování nevíme
        return None
    return None


def _windows_volume_info(path: Path) -> Dict[str, Any]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    buf = ctypes.create_unicode_buffer(1024)
    if not kernel32.GetVolumePathNameW(str(path), buf, len(buf)):
        return {}
    root = buf.value
    name_buf = ctypes.create_unicode_buffer(261)
    fs_buf = ctypes.create_unicode_buffer(261)
    serial = wintypes.DWORD()
    max_len = wintypes.DWORD()
    flags = wintypes.DWORD()
    ok = kernel32.GetVolumeInformationW(
        root, name_buf, len(name_buf), ctypes.byref(serial), ctypes.byref(max_len),
        ctypes.byref(flags), fs_buf, len(fs_buf),
    )
    if not ok:
        return {"root": root}
    # FILE_SUPPORTS_HARD_LINKS = 0x00400000 (Windows 7+)
    return {
        "root": root,
        "fs": fs_buf.value,
        "label": name_buf.value,
        "flag_hardlinks": bool(flags.value & 0x00400000),
    }


def _unescape_mount(s: str) -> str:
    return s.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")


def _linux_volume_info(path: Path) -> Dict[str, Any]:
    real = os.path.realpath(str(path))
    best: Tuple[str, str] = ("", "")
    try:
        with open("/proc/self/mounts", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt, fs = _unescape_mount(parts[1]), parts[2]
                prefix = mnt.rstrip("/") + "/"
                if (real == mnt or real.startswith(prefix) or mnt == "/") and len(mnt) >= len(best[0]):
                    best = (mnt, fs)
    except OSError:
        return {}
    return {"root": best[0], "fs": best[1]} if best[0] else {}


def _mac_volume_info(path: Path) -> Dict[str, Any]:
    real = os.path.realpath(str(path))
    try:
        out = subprocess.run(["mount"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    best: Tuple[str, str] = ("", "")
    for line in out.splitlines():
        # /dev/disk3s1 on /Volumes/Archiv (apfs, local, journaled)
        if " on " not in line or " (" not in line:
            continue
        mnt = line.split(" on ", 1)[1].rsplit(" (", 1)[0]
        fs = line.rsplit(" (", 1)[1].split(",")[0].strip(" )")
        prefix = mnt.rstrip("/") + "/"
        if (real == mnt or real.startswith(prefix) or mnt == "/") and len(mnt) >= len(best[0]):
            best = (mnt, fs)
    return {"root": best[0], "fs": best[1]} if best[0] else {}


def volume_info(path: Path | str) -> Dict[str, Any]:
    """Kořen svazku, formát disku a (ve Windows) jmenovka. Jen čte informace o svazku."""
    p = Path(path)
    try:
        if sys.platform == "win32":
            info = _windows_volume_info(p)
        elif sys.platform == "darwin":
            info = _mac_volume_info(p)
        else:
            info = _linux_volume_info(p)
    except Exception:  # noqa: BLE001 — zjištění formátu nesmí shodit kontrolu
        info = {}
    fs = info.get("fs") or ""
    supports = fs_supports_hardlinks(fs)
    if info.get("flag_hardlinks") is not None:
        supports = bool(info["flag_hardlinks"])
    return {
        "root": info.get("root") or "",
        "fs": fs or "neznámý",
        "label": info.get("label") or "",
        "supports_hardlinks": supports,
    }


def analyze_hardlink_savings(db: FindexDB, config: FindexConfig) -> Dict[str, Any]:
    """
    Projde uložené skupiny duplicit a spočítá, kolik místa by uvolnilo propojení pevnými odkazy.
    Čte jen metadata souborů (velikost, ID souboru, počet odkazů) a formát disku — nic nemění.
    """
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT dg.id AS group_id, dg.match_level, dg.file_size,
               m.id AS media_id, m.source_id, m.rel_path
        FROM duplicate_groups dg
        JOIN duplicate_items di ON di.group_id = dg.id
        JOIN media_files m ON m.id = di.media_id
        ORDER BY dg.id, m.rel_path
        """
    ).fetchall()

    groups: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        g = groups.setdefault(
            int(r["group_id"]),
            {"match_level": str(r["match_level"]), "file_size": int(r["file_size"]), "items": []},
        )
        g["items"].append({"media_id": int(r["media_id"]), "source_id": r["source_id"], "rel_path": str(r["rel_path"])})

    volumes: Dict[Any, Dict[str, Any]] = {}

    def vol_for(dev: Any, abs_path: Path) -> Dict[str, Any]:
        v = volumes.get(dev)
        if v is None:
            v = volume_info(abs_path)
            v.update({"files": 0, "savings_bytes": 0, "already_linked_bytes": 0, "linkable_groups": 0})
            volumes[dev] = v
        return v

    totals = {
        "savings_bytes": 0,
        "already_linked_bytes": 0,
        "linkable_groups": 0,
        "already_linked_groups": 0,
        "cross_volume_groups": 0,
        "unsupported_groups": 0,
        "uncertain_groups": 0,
        "offline_files": 0,
        "changed_files": 0,
        "checked_files": 0,
    }
    group_out: Dict[str, Dict[str, Any]] = {}

    for gid, g in groups.items():
        size = int(g["file_size"])
        stats: List[Tuple[Dict[str, Any], os.stat_result, Path]] = []
        offline = changed = 0
        for it in g["items"]:
            abs_path = resolve_media_abs_path(config, it["rel_path"], it["source_id"])
            if abs_path is None:
                offline += 1
                continue
            try:
                st = os.stat(abs_path)
            except OSError:
                offline += 1
                continue
            if int(st.st_size) != size:
                changed += 1
                continue
            stats.append((it, st, abs_path))
        totals["offline_files"] += offline
        totals["changed_files"] += changed
        totals["checked_files"] += len(stats)

        # Rozdělit podle disku, v rámci disku podle ID souboru (stejné ID = už propojené)
        by_dev: Dict[Any, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        dev_path: Dict[Any, Path] = {}
        for it, st, abs_path in stats:
            by_dev[st.st_dev][int(st.st_ino)].append(it["media_id"])
            dev_path.setdefault(st.st_dev, abs_path)

        savings = 0
        already = 0
        linked_sets: List[List[int]] = []
        supported_any = False
        unsupported_any = False
        is_exact = g["match_level"] == "exact_binary"
        for dev, inodes in by_dev.items():
            vol = vol_for(dev, dev_path[dev])
            vol["files"] += sum(len(v) for v in inodes.values())
            for ids in inodes.values():
                if len(ids) >= 2:
                    linked_sets.append(sorted(ids))
                    already += size * (len(ids) - 1)
            vol["already_linked_bytes"] += size * sum(len(v) - 1 for v in inodes.values())
            if len(inodes) < 2 or not is_exact:
                continue
            if vol["supports_hardlinks"] is False:
                unsupported_any = True
                continue
            supported_any = True
            dev_savings = size * (len(inodes) - 1)
            savings += dev_savings
            vol["savings_bytes"] += dev_savings
            vol["linkable_groups"] += 1

        distinct_dev = len(by_dev)
        if not stats or (offline and len(stats) < 2):
            status = "changed" if changed and not offline else "offline"
        elif not is_exact:
            status = "uncertain"
            totals["uncertain_groups"] += 1
        elif savings > 0 and already > 0:
            status = "partly_linked"
        elif savings > 0:
            status = "linkable"
        elif already > 0:
            status = "already_linked"
            totals["already_linked_groups"] += 1
        elif unsupported_any and not supported_any:
            status = "unsupported_fs"
            totals["unsupported_groups"] += 1
        elif distinct_dev >= 2:
            status = "cross_volume"
            totals["cross_volume_groups"] += 1
        elif changed:
            status = "changed"
        else:
            status = "offline"
        if savings > 0:
            totals["linkable_groups"] += 1
        totals["savings_bytes"] += savings
        totals["already_linked_bytes"] += already
        group_out[str(gid)] = {
            "status": status,
            "label": STATUS_LABELS[status],
            "savings_bytes": savings,
            "savings_human": format_bytes_human(savings),
            "already_linked_bytes": already,
            "linked_sets": linked_sets,
            "volumes": distinct_dev,
            "offline_files": offline,
            "changed_files": changed,
        }

    vol_list = [
        {
            **{k: v for k, v in vol.items()},
            "savings_human": format_bytes_human(int(vol["savings_bytes"])),
            "already_linked_human": format_bytes_human(int(vol["already_linked_bytes"])),
        }
        for vol in volumes.values()
    ]
    vol_list.sort(key=lambda v: -int(v["savings_bytes"]))

    return {
        "read_only": True,
        "group_count": len(groups),
        **totals,
        "savings_human": format_bytes_human(int(totals["savings_bytes"])),
        "already_linked_human": format_bytes_human(int(totals["already_linked_bytes"])),
        "volumes": vol_list,
        "groups": group_out,
        "note": (
            "Odhad podle 100% binárních kopií (velikost + metadata + částečný hash). "
            "Nic se nepropojilo ani nezměnilo. Případné propojení by před každým souborem porovnalo celý obsah."
        ),
    }
