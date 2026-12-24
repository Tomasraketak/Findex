"""
Sloučení duplicit pevnými odkazy (hard link): data jsou na disku jen jednou, soubor zůstane ve všech složkách.

Pevný odkaz není zástupce: všechna jména jsou rovnocenná, otevřou se z každé složky v každém programu
a smazání jednoho ostatní nechá být. Jde to jen v rámci jednoho disku a jen na formátu, který to umí (NTFS).

Bezpečnost — v žádném okamžiku nechybí na disku soubor ani data:
1. ``analyze`` jen čte: projde složky Findexu (fotky, videa i RAW) a najde kandidáty podle velikosti a částečného hashe.
2. ``link`` každou kopii před nahrazením přečte **celou** (BLAKE2b, 256 bitů). Liší-li se jediný bajt, nechá ji být.
3. Nejdřív vznikne nový odkaz pod dočasným jménem ve stejné složce, ověří se, že ukazuje na ponechaná data
   a že se mezitím ani jeden soubor nezměnil. Teprve pak se kopie jedním atomickým přejmenováním nahradí
   (``os.replace``). Když cokoli selže, původní soubor zůstane, jak byl.
4. Po skončení (i po zastavení nebo chybě) se projdou všechny dotčené cesty a ohlásí se, jestli některá nechybí.
5. Vytržení disku nebo výpadek proudu: ponechaná data se před nahrazením vynuceně zapíšou až na disk (čerstvá kopie
   může být jen v paměti), stejně tak každý krok. Rozdělaný soubor je poznamenaný v ``rozpracovano-*.json`` v datové
   složce; po připojení disku se nejdřív zkontroluje přerušená práce a případně chybějící jméno se vrátí.
6. O každém nahrazeném souboru je řádek v CSV protokolu (``<data>/protokoly/propojeni-*.csv``).
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import logging
import os
import stat
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from findex.config import RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS, FindexConfig, relative_subpath, source_statuses
from findex.db import FindexDB, format_bytes_human
from findex.hardlink_check import volume_info
from findex.indexer import _IGNORED_DIRS_LOWER

logger = logging.getLogger(__name__)

LINK_EXTENSIONS = SUPPORTED_EXTENSIONS | RAW_EXTENSIONS
TMP_PREFIX = ".findex-link-"
TMP_SUFFIX = ".tmp"
MAX_LINKS = 1000  # NTFS dovolí 1024 jmen na soubor
MAX_CONSECUTIVE_ERRORS = 25

# Windows: soubor jen v cloudu (OneDrive), odkaz nebo jiný zvláštní soubor — nechat být (čtení by ho stahovalo)
_ATTR_SPECIAL = 0x400 | 0x1000 | 0x40000 | 0x400000  # REPARSE_POINT | OFFLINE | RECALL_ON_OPEN | RECALL_ON_DATA_ACCESS
_TAG_MOUNT_POINT = 0xA0000003

STAGE_LABELS = {
    "idle": "Nespuštěno",
    "scanning": "Procházím složky…",
    "comparing": "Porovnávám soubory stejné velikosti…",
    "ready": "Připraveno ke sloučení",
    "linking": "Ověřuji obsah a slučuji…",
    "checking": "Kontroluji, že jsou všechny soubory na svém místě…",
    "done": "Hotovo",
    "stopped": "Zastaveno",
    "error": "Chyba",
}


class LinkError(RuntimeError):
    """Chyba s českou zprávou pro uživatele."""


class _Stopped(RuntimeError):
    pass


class DiskGone(LinkError):
    """Disk během práce zmizel (vytržený kabel, uspání)."""

    def __init__(self) -> None:
        super().__init__("Disk se během slučování odpojil. Hotové zůstává a ostatní soubory jsou beze změny. "
                         "Připojte ho a klikněte znovu na „Najít, co jde sloučit“: Findex nejdřív zkontroluje přerušenou práci.")


Ref = Tuple[int, str]  # (id zdroje, relativní cesta) — záznam v indexu


@dataclass
class DiskFile:
    """Jeden soubor na disku (jedna data) a všechna jména, pod kterými ho Findex vidí."""

    size: int
    mtime_ns: int
    ino: int
    dev: int
    nlink: int
    paths: List[Path] = field(default_factory=list)
    refs: Dict[str, List[Ref]] = field(default_factory=dict)  # cesta → záznamy v indexu


@dataclass
class PlanGroup:
    size: int
    dev: int
    files: List[DiskFile]

    @property
    def savings(self) -> int:
        return self.size * (len(self.files) - 1)


def full_digest(path: Path, stop: Optional[threading.Event] = None, on_bytes: Optional[Callable[[int], None]] = None) -> bytes:
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as f:
        while True:
            if stop is not None and stop.is_set():
                raise _Stopped()
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                return h.digest()
            h.update(buf)
            if on_bytes is not None:
                on_bytes(len(buf))


def _quick_digest(path: Path, size: int, chunk: int = 64 * 1024) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return h.digest()


def _same_state(st: os.stat_result, f: DiskFile) -> bool:
    return (stat.S_ISREG(st.st_mode) and st.st_ino == f.ino and st.st_dev == f.dev
            and st.st_size == f.size and st.st_mtime_ns == f.mtime_ns)


def _keeper_order(f: DiskFile) -> Tuple[Any, ...]:
    """Ponechají se data s nejstarším datem změny (kopie mívá pozdější), nesmyslná data (1970, 1980) až nakonec."""
    sane = f.mtime_ns > 631_152_000 * 10**9  # 1. 1. 1990
    first = min(str(p) for p in f.paths)
    return (not sane, f.mtime_ns if sane else 0, -f.nlink, len(first), first)


def _is_junction(entry: "os.DirEntry[str]") -> bool:
    try:
        return getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0) == _TAG_MOUNT_POINT
    except OSError:
        return True


def _flush(path: Path) -> None:
    """Počká, až je soubor (obsah i jména) opravdu zapsaný na disku, ne jen v paměti počítače."""
    if os.name != "nt":
        for target in (path, path.parent):
            fd = os.open(target, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return
    mode = os.lstat(path).st_mode  # Windows zapisují vynuceně jen soubor otevřený pro zápis
    read_only = not mode & stat.S_IWRITE
    if read_only:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    try:
        fd = os.open(path, os.O_RDWR | os.O_BINARY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if read_only:
            os.chmod(path, stat.S_IMODE(mode))


def _remove_tmp(tmp: Path, keeper: Path) -> None:
    """Uklidí dočasné jméno. Nikdy nesmaže poslední jméno dat."""
    try:
        st = os.lstat(tmp)
    except OSError:
        return
    if st.st_nlink < 2:
        return
    try:
        os.unlink(tmp)
    except PermissionError:
        # Windows: soubor jen pro čtení. Atribut je společný pro všechna jména → hned vrátit.
        try:
            os.chmod(tmp, stat.S_IWRITE | stat.S_IREAD)
            os.unlink(tmp)
        except OSError:
            logger.warning("Dočasné jméno %s nejde odstranit", tmp)
        finally:
            try:
                os.chmod(keeper, stat.S_IMODE(st.st_mode))
            except OSError:
                pass
    except OSError as exc:
        logger.warning("Dočasné jméno %s nejde odstranit: %s", tmp, exc)


def _replace_patiently(src: Path, dst: Path, retry: bool) -> None:
    """Windows: soubor může mít na okamžik otevřený antivirus nebo náhled v Průzkumníku → zkusit víckrát."""
    for wait in (0.1, 0.3, 0.6, None) if os.name == "nt" and retry else (None,):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def replace_with_link(keeper: Path, keep: DiskFile, victim: Path, vict: DiskFile,
                      before: Optional[Callable[[Path], None]] = None) -> None:
    """
    Nahradí ``victim`` pevným odkazem na ``keeper``. Shodu obsahu už ověřil volající; tady se hlídá,
    že se od té doby žádný ze souborů nezměnil. Při jakékoli chybě zůstane ``victim`` beze změny.
    ``before`` dostane dočasné jméno dřív, než se na disku cokoli změní.
    """
    tmp = victim.with_name(f"{TMP_PREFIX}{uuid.uuid4().hex[:12]}{TMP_SUFFIX}")
    if before is not None:
        before(tmp)
    _flush(keeper)
    os.link(keeper, tmp)
    try:
        _flush(tmp)
        linked = os.lstat(tmp)
        if not _same_state(linked, keep):
            raise LinkError("ponechaný soubor se během práce změnil")
        now = os.lstat(victim)
        if not _same_state(now, vict):
            raise LinkError("soubor se během práce změnil")
        try:
            _replace_patiently(tmp, victim, retry=bool(now.st_mode & stat.S_IWRITE))
        except PermissionError:
            if os.name != "nt" or now.st_mode & stat.S_IWRITE:
                raise
            os.chmod(victim, stat.S_IWRITE | stat.S_IREAD)  # Windows nepřepíše soubor jen pro čtení
            try:
                os.replace(tmp, victim)
            except OSError:
                os.chmod(victim, stat.S_IMODE(now.st_mode))
                raise
    finally:
        _remove_tmp(tmp, keeper)
    done = os.lstat(victim)
    if done.st_ino != keep.ino or done.st_size != keep.size:
        raise LinkError("výsledek neodpovídá ponechanému souboru")
    _flush(victim)


class LinkDuplicatesJob:
    """Prohledání (jen čtení) → náhled → sloučení po výslovném potvrzení. Běží ve vlákně, UI čte ``status()``."""

    def __init__(self, config: FindexConfig, db: FindexDB, on_finished: Optional[Callable[[], None]] = None) -> None:
        self.config = config
        self.db = db
        self.on_finished = on_finished
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._plan: List[PlanGroup] = []
        self._plan_id: Optional[str] = None
        self._leftovers: List[Path] = []
        self._roots_seen: List[Tuple[int, Path]] = []  # složky Findexu při posledním hledání
        self._journal: Optional[Path] = None
        self._state = self._blank()

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "stage": "idle", "running": False, "error": None, "plan_id": None, "plan": None, "result": None, "recovered": None,
            "scanned": 0, "done": 0, "total": 0, "bytes_done": 0, "bytes_total": 0, "current": None,
            "linked": 0, "freed_bytes": 0, "skipped": 0, "eta_sec": None,
        }

    def _set(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        st["stage_label"] = STAGE_LABELS.get(st["stage"], st["stage"])
        st["freed_human"] = format_bytes_human(int(st["freed_bytes"]))
        return st

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._state["running"])

    @property
    def linking(self) -> bool:
        with self._lock:
            return bool(self._state["running"]) and self._state["stage"] in ("linking", "checking")

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 30.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _launch(self, target: Callable[..., None], *args: Any) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=target, args=args, daemon=True, name="findex-link-duplicates")
        self._thread.start()

    # --- 1) hledání (jen čtení) ---

    def analyze(self) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise LinkError("Kontrola nebo slučování duplicit už běží.")
            self._plan, self._plan_id, self._leftovers = [], None, []
            self._state = self._blank()
            self._state.update(stage="scanning", running=True)
            self._launch(self._run_analyze)
        return self.status()

    def _roots(self) -> List[Tuple[int, Path]]:
        return [(int(src["id"]), Path(st.resolved_path).resolve())
                for src, st in source_statuses(self.config) if st.connected and st.resolved_path]

    def _walk(self, roots: Iterable[Tuple[int, Path]]) -> Dict[int, List[DiskFile]]:
        """
        Velikost → různá data té velikosti. Číslo souboru a počet odkazů umí ve Windows zjistit jen ``os.lstat``,
        který soubor otevírá; proto se volá jen u velikostí, které jsou na disku aspoň dvakrát.
        """
        own = []
        for p in (self.config.data_path, self.config.thumbs_dir, self.config.models_cache_path):
            try:
                own.append(str(Path(p).resolve()))
            except OSError:
                pass
        by_size: Dict[int, Dict[str, Tuple[str, List[Ref]]]] = defaultdict(dict)
        n = 0
        for sid, root in roots:
            stack: List[Tuple[str, str]] = [(str(root), "")]
            while stack:
                if self._stop.is_set():
                    raise _Stopped()
                cur, rel_dir = stack.pop()
                try:
                    with os.scandir(cur) as it:
                        entries = list(it)
                except OSError as exc:
                    logger.debug("Složka %s nejde přečíst: %s", cur, exc)
                    continue
                for e in entries:
                    name = e.name
                    rel = f"{rel_dir}/{name}" if rel_dir else name
                    try:
                        if name.startswith("."):
                            if name.startswith(TMP_PREFIX) and name.endswith(TMP_SUFFIX):
                                self._leftovers.append(Path(e.path))  # po pádu; uklidí se až při slučování
                            continue
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            if (name.lower() in _IGNORED_DIRS_LOWER or _is_junction(e)
                                    or any(relative_subpath(e.path, o) == "" for o in own)):
                                continue
                            stack.append((e.path, rel))
                            continue
                        if os.path.splitext(name)[1].lower() not in LINK_EXTENSIONS:
                            continue
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                        continue
                    if getattr(st, "st_file_attributes", 0) & _ATTR_SPECIAL:
                        continue
                    n += 1
                    if n % 500 == 0:
                        self._set(scanned=n)
                    # Zdroje se můžou překrývat: stejná cesta dvakrát je pořád jeden soubor
                    by_size[int(st.st_size)].setdefault(os.path.normcase(e.path), (e.path, []))[1].append((sid, rel))
        self._set(scanned=n)

        candidates = [names for names in by_size.values() if len(names) >= 2]
        self._set(stage="comparing", total=sum(len(c) for c in candidates), done=0)
        out: Dict[int, List[DiskFile]] = {}
        done = 0
        for names in candidates:
            found: Dict[Tuple[int, int], DiskFile] = {}
            for path, refs in names.values():
                if self._stop.is_set():
                    raise _Stopped()
                done += 1
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not st.st_ino or not stat.S_ISREG(st.st_mode) or getattr(st, "st_file_attributes", 0) & _ATTR_SPECIAL:
                    continue
                f = found.setdefault((st.st_dev, st.st_ino), DiskFile(
                    size=int(st.st_size), mtime_ns=int(st.st_mtime_ns), ino=int(st.st_ino), dev=int(st.st_dev),
                    nlink=int(st.st_nlink)))
                f.paths.append(Path(path))
                f.refs[path] = refs
            for f in found.values():
                out.setdefault(f.size, []).append(f)
            self._set(done=done)
        return out

    def _run_analyze(self) -> None:
        try:
            roots = self._roots()
            if not roots:
                raise LinkError("Žádná složka Findexu není připojená — připojte disk a zkuste to znovu.")
            self._roots_seen = roots
            for journal in sorted((self.config.data_path / "protokoly").glob("rozpracovano-*.json")):
                self._recover(journal)
            by_size = self._walk(roots)
            candidates = [fs for fs in by_size.values() if len(fs) >= 2]
            total = sum(len(fs) for fs in candidates)
            self._set(stage="comparing", total=total, done=0)

            volumes: Dict[int, Dict[str, Any]] = {}
            plan: List[PlanGroup] = []
            unsupported = cross = unsupported_bytes = done = 0
            for fs in candidates:
                same: Dict[bytes, List[DiskFile]] = defaultdict(list)
                for f in fs:
                    if self._stop.is_set():
                        raise _Stopped()
                    done += 1
                    if done % 20 == 0:
                        self._set(done=done, current=f.paths[0].name)
                    try:
                        same[_quick_digest(f.paths[0], f.size)].append(f)
                    except OSError:
                        continue
                for twins in same.values():
                    by_dev: Dict[int, List[DiskFile]] = defaultdict(list)
                    for f in twins:
                        by_dev[f.dev].append(f)
                    cross += len(by_dev) - 1
                    for dev, items in by_dev.items():
                        if len(items) < 2:
                            continue
                        vol = volumes.get(dev)
                        if vol is None:
                            vol = volumes[dev] = {**volume_info(items[0].paths[0]), "savings_bytes": 0}
                        group = PlanGroup(size=items[0].size, dev=dev, files=sorted(items, key=_keeper_order))
                        vol["savings_bytes"] += group.savings
                        if vol["supports_hardlinks"] is False:
                            unsupported += len(items) - 1
                            unsupported_bytes += group.savings
                        else:
                            plan.append(group)
            plan.sort(key=lambda g: -g.savings)
            shared = [f for fs in by_size.values() for f in fs if len(f.paths) > 1]
            with self._lock:
                self._plan = plan
                self._plan_id = uuid.uuid4().hex if plan else None
            self._set(stage="ready", running=False, done=total, current=None, plan_id=self._plan_id,
                      plan=self._describe(plan, volumes, unsupported, unsupported_bytes, cross, shared))
        except _Stopped:
            self._set(stage="stopped", running=False, current=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Kontrola duplicit ke sloučení selhala: %s", exc)
            self._set(stage="error", running=False, error=str(exc), current=None)

    @staticmethod
    def _describe(plan: List[PlanGroup], volumes: Dict[int, Dict[str, Any]], unsupported: int, unsupported_bytes: int,
                  cross: int, shared: List[DiskFile]) -> Dict[str, Any]:
        files = [p for g in plan for f in g.files[1:] for p in f.paths]
        savings = sum(g.savings for g in plan)
        already = sum(f.size * (len(f.paths) - 1) for f in shared)
        return {
            "groups": len(plan),
            "files": len(files),
            "videos": sum(1 for p in files if p.suffix.lower() in VIDEO_EXTENSIONS),
            "savings_bytes": savings,
            "savings_human": format_bytes_human(savings),
            "read_human": format_bytes_human(sum(g.size * len(g.files) for g in plan)),
            "unsupported_files": unsupported,
            "unsupported_human": format_bytes_human(unsupported_bytes),
            "cross_volume_files": cross,
            "already_linked_files": sum(len(f.paths) - 1 for f in shared),
            "already_linked_human": format_bytes_human(already),
            "volumes": [
                {"root": v["root"], "label": v["label"], "fs": v["fs"], "supports_hardlinks": v["supports_hardlinks"],
                 "savings_human": format_bytes_human(int(v["savings_bytes"]))}
                for v in sorted(volumes.values(), key=lambda v: -int(v["savings_bytes"]))
            ],
            "examples": [
                {"size_human": format_bytes_human(g.size), "savings_human": format_bytes_human(g.savings),
                 "paths": [str(p) for f in g.files for p in f.paths][:12]}
                for g in plan[:30]
            ],
        }

    # --- přerušená práce ---

    def _write_journal(self, log_path: Path, current: Optional[Dict[str, Any]] = None) -> None:
        self._journal = log_path.with_name(f"rozpracovano-{log_path.stem}.json")
        data = {"log": str(log_path), "roots": {str(sid): str(root) for sid, root in self._roots_seen}, "current": current}
        tmp = self._journal.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fo:
            json.dump(data, fo, ensure_ascii=False)
            fo.flush()
            os.fsync(fo.fileno())
        _replace_patiently(tmp, self._journal, retry=True)

    def _root_of(self, path: Path) -> Optional[Path]:
        return next((r for _sid, r in self._roots_seen if relative_subpath(str(path), str(r)) is not None), None)

    def _disk_gone(self, path: Path) -> bool:
        root = self._root_of(path)
        return root is not None and not os.path.isdir(root)

    def _recover(self, journal: Path) -> None:
        """
        Minulé slučování přerušil pád nebo odpojený disk: zkontroluje, co se stihlo, a rozdělaný soubor dá do pořádku.
        Když na jeho cestě nic není (jiný souborový systém než NTFS to při výpadku může způsobit), vrátí ho odkazem na
        ponechaná data, ovšem jen pokud mají přesně zaznamenaný obsah. Existující soubor se nikdy nepřepisuje.
        """
        try:
            data = json.loads(journal.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Záznam o přerušeném slučování nejde přečíst: %s", exc)
            return
        now = {str(sid): root for sid, root in self._roots_seen}

        def here(path: str) -> Optional[Path]:
            """Cesta na dnešním místě: disk mohl po připojení dostat jiné písmeno."""
            for sid, old in data["roots"].items():
                rel = relative_subpath(path, old)
                if rel is not None and sid in now:
                    return now[sid].joinpath(*rel.split("/"))
            return None

        done: List[Tuple[Optional[Path], Optional[Path], int, str]] = []
        try:
            with open(data["log"], encoding="utf-8-sig", newline="") as fo:
                for row in csv.DictReader(fo, delimiter=";"):
                    if row.get("blake2b"):  # poslední řádek nemusí být po výpadku proudu celý
                        done.append((here(row["nahrazeno_odkazem"]), here(row["data_sdili_s"]), int(row["velikost_b"]), row["blake2b"]))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            logger.warning("Protokol přerušeného slučování nejde přečíst: %s", exc)
        cur = data.get("current")
        if cur:
            done.append((here(cur["victim"]), here(cur["keeper"]), int(cur["size"]), str(cur["blake2b"])))
        if any(p is None for row in done for p in row[:2]):
            return  # ten disk teď připojený není → zkontroluje se příště

        restored: List[str] = []
        if cur:
            victim, keeper, size, digest = done[-1]
            tmp = victim.with_name(str(cur["tmp"]))
            for source in (keeper, tmp):
                if os.path.lexists(victim):
                    break
                try:
                    if os.lstat(source).st_size == size and full_digest(source, self._stop).hex() == digest:
                        victim.parent.mkdir(parents=True, exist_ok=True)
                        os.link(source, victim)  # existující soubor nepřepíše, skončí chybou
                        _flush(victim)
                        restored.append(str(victim))
                except OSError as exc:
                    logger.warning("Soubor %s se nepodařilo vrátit: %s", victim, exc)

        bad: Dict[str, None] = {}
        for i, (victim, keeper, size, digest) in enumerate(done):
            for path in (victim, keeper):
                try:
                    ok = os.lstat(path).st_size == size
                    # Naposledy zpracované soubory přečíst celé: u nich by se výpadek projevil
                    if ok and i >= len(done) - 20:
                        ok = full_digest(path, self._stop).hex() == digest
                except OSError:
                    ok = False
                if not ok:
                    bad[str(path)] = None
                    if self._disk_gone(path):
                        raise DiskGone()
        total = self._state["recovered"] or {"checked": 0, "restored": [], "missing": 0, "missing_list": []}
        self._set(recovered={
            "checked": total["checked"] + len({str(p) for row in done for p in row[:2]}),
            "restored": total["restored"] + restored,
            "missing": total["missing"] + len(bad), "missing_list": (total["missing_list"] + list(bad))[:50]})
        if bad:
            logger.warning("Po přerušeném slučování chybí nebo se změnilo %d souborů, první: %s", len(bad), next(iter(bad)))
        journal.unlink(missing_ok=True)

    # --- 2) sloučení ---

    def link(self, plan_id: str) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise LinkError("Kontrola nebo slučování duplicit už běží.")
            if self._state["stage"] != "ready" or not self._plan or plan_id != self._plan_id:
                raise LinkError("Nejdřív nechte najít duplicity ke sloučení.")
            plan, leftovers = self._plan, self._leftovers
            self._plan, self._plan_id, self._leftovers = [], None, []
            self._state.update(
                stage="linking", running=True, plan_id=None, error=None, recovered=None, done=0, total=sum(len(g.files) - 1 for g in plan),
                bytes_done=0, bytes_total=sum(g.size * len(g.files) for g in plan), linked=0, freed_bytes=0, skipped=0,
            )
            self._launch(self._run_link, plan, leftovers)
        return self.status()

    def _run_link(self, plan: List[PlanGroup], leftovers: List[Path]) -> None:
        skipped: List[Dict[str, str]] = []
        stage, error = "done", None
        log_path = self.config.data_path / "protokoly" / f"propojeni-{datetime.datetime.now():%Y-%m-%d-%H%M%S}.csv"
        try:
            for tmp in leftovers:
                try:
                    if os.lstat(tmp).st_nlink >= 2:  # jen další jméno dat, která jsou i jinde
                        os.unlink(tmp)
                except OSError:
                    pass
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_journal(log_path)
            with open(log_path, "w", encoding="utf-8-sig", newline="") as fo:
                log = csv.writer(fo, delimiter=";")
                log.writerow(["cas", "nahrazeno_odkazem", "data_sdili_s", "velikost_b", "puvodni_cas_zmeny", "blake2b"])
                self._link_groups(plan, log, fo, skipped, log_path)
        except _Stopped:
            stage = "stopped"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Slučování duplicit se přerušilo: %s", exc)
            stage, error = "error", str(exc)
        checked, missing = self._final_check(plan)
        if checked and not missing and self._journal is not None:  # disk je připojený a prošel → není co dokončovat
            self._journal.unlink(missing_ok=True)
        try:
            if self._state["linked"] and self.on_finished is not None:
                self.on_finished()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Obnovení seznamu duplicit selhalo: %s", exc)
        finally:
            self.db.close()
            with self._lock:
                st = self._state
                result = {
                    "linked": st["linked"], "freed_bytes": st["freed_bytes"], "freed_human": format_bytes_human(int(st["freed_bytes"])),
                    "skipped": len(skipped), "skipped_list": skipped[:50], "log": str(log_path) if log_path.is_file() else None,
                    "checked": checked, "missing": len(missing), "missing_list": missing[:50],
                }
            self._set(stage=stage, running=False, error=error, result=result, current=None, eta_sec=None)

    def _final_check(self, plan: List[PlanGroup]) -> Tuple[int, List[str]]:
        """Je každý soubor z plánu pořád na svém místě a stejně velký? Jen čte. (0, []) = disk není připojený."""
        self._set(stage="checking", current=None, eta_sec=None)
        paths = [p for g in plan for f in g.files for p in f.paths]
        if any(not os.path.isdir(r) for r in {self._root_of(p) for p in paths} if r is not None):
            return 0, []
        checked, missing = 0, []
        for g in plan:
            for path in (p for f in g.files for p in f.paths):
                checked += 1
                try:
                    st = os.lstat(path)
                    ok = stat.S_ISREG(st.st_mode) and st.st_size == g.size
                except OSError:
                    ok = False
                if not ok:
                    missing.append(str(path))
        if missing and self._disk_gone(Path(missing[-1])):  # odpojil se až teď
            return 0, []
        if missing:
            logger.warning("Po sloučení chybí nebo se změnilo %d souborů, první: %s", len(missing), missing[0])
        return checked, missing

    def _link_groups(self, plan: List[PlanGroup], log: Any, fo: Any, skipped: List[Dict[str, str]], log_path: Path) -> None:
        started = time.monotonic()
        errors_in_row = 0
        base = 0

        def skip(path: Path, why: str) -> None:
            skipped.append({"path": str(path), "reason": why})
            self._set(skipped=len(skipped))

        def on_bytes(n: int) -> None:
            with self._lock:
                st = self._state
                st["bytes_done"] += n
                elapsed = time.monotonic() - started
                if elapsed > 3 and st["bytes_done"]:
                    st["eta_sec"] = int(elapsed / st["bytes_done"] * max(0, st["bytes_total"] - st["bytes_done"]))

        for g in plan:
            by_digest: Dict[bytes, List[DiskFile]] = defaultdict(list)
            for f in g.files:
                if self._stop.is_set():
                    raise _Stopped()
                path = f.paths[0]
                self._set(current=str(path))
                try:
                    if not _same_state(os.lstat(path), f):
                        raise LinkError("soubor se od kontroly změnil")
                    by_digest[full_digest(path, self._stop, on_bytes)].append(f)
                    errors_in_row = 0
                except (OSError, LinkError) as exc:
                    if self._disk_gone(path):
                        raise DiskGone() from exc
                    skip(path, _reason(exc))
                    errors_in_row += 1
                    self._check_disk(errors_in_row)
            for digest, twins in by_digest.items():
                keep = twins[0]  # pořadí z plánu: první jsou data, která se ponechají
                for f in twins[1:]:
                    replaced = 0
                    for victim in f.paths:
                        if self._stop.is_set():
                            raise _Stopped()
                        try:
                            if os.lstat(keep.paths[0]).st_nlink >= MAX_LINKS:
                                raise LinkError("soubor už má příliš mnoho odkazů")
                            replace_with_link(keep.paths[0], keep, victim, f, before=lambda tmp: self._write_journal(log_path, {
                                "victim": str(victim), "keeper": str(keep.paths[0]), "tmp": tmp.name,
                                "size": f.size, "blake2b": digest.hex()}))
                        except (OSError, LinkError) as exc:
                            if self._disk_gone(victim):
                                raise DiskGone() from exc
                            skip(victim, _reason(exc))
                            errors_in_row += 1
                            self._check_disk(errors_in_row)
                            continue
                        errors_in_row = 0
                        replaced += 1
                        log.writerow([datetime.datetime.now().isoformat(timespec="seconds"), str(victim), str(keep.paths[0]),
                                      f.size, datetime.datetime.fromtimestamp(f.mtime_ns / 1e9).isoformat(timespec="seconds"),
                                      digest.hex()])
                        fo.flush()
                        os.fsync(fo.fileno())
                        self._update_index(f.refs.get(str(victim), []), keep.mtime_ns)
                        with self._lock:
                            self._state["linked"] += 1
                    # Místo se uvolní, až když na stará data neukazuje žádné jméno (ani mimo složky Findexu)
                    if replaced == len(f.paths) and f.nlink <= len(f.paths):
                        with self._lock:
                            self._state["freed_bytes"] += f.size
            base += len(g.files) - 1
            self._set(done=base)

    @staticmethod
    def _check_disk(errors_in_row: int) -> None:
        if errors_in_row >= MAX_CONSECUTIVE_ERRORS:
            raise LinkError("Soubory se po sobě nedaří zpracovat — není disk odpojený nebo jen pro čtení? "
                            "Hotové zůstává, zbytek je beze změny.")

    def _update_index(self, refs: List[Ref], mtime_ns: int) -> None:
        """Odkaz má čas změny ponechaných dat → zapsat ho, jinak by se soubor zbytečně indexoval znovu."""
        try:
            with self.db.transaction() as conn:
                conn.executemany("UPDATE media_files SET mtime=? WHERE source_id=? AND rel_path=?",
                                 [(round(mtime_ns / 1e9, 3), sid, rel) for sid, rel in refs])
        except Exception as exc:  # noqa: BLE001 — nejhůř se soubor zaindexuje znovu
            logger.warning("Zápis času do indexu selhal: %s", exc)


def _reason(exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return "soubor je otevřený v jiném programu nebo k němu není přístup"
    if isinstance(exc, FileNotFoundError):
        return "soubor už neexistuje"
    return str(exc)
