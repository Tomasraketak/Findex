"""
Export výběru (vyfiltrované výsledky / vybrané fotky / album) do složky nebo do jednoho ZIPu.

Režimy:
- ``folder`` — kopie souborů,
- ``zip`` — jeden ZIP bez komprese,
- ``link`` — odkazy na originály (nezabírají místo; typicky složka pro Media Pool v DaVinci Resolve).
  Zkouší symbolický odkaz, pak pevný odkaz (jen na stejném disku) a nakonec kopii.

Archiv zůstává jen ke čtení: soubory se pouze čtou, cílová složka nesmí ležet uvnitř žádného zdroje.
Kopíruje se do dočasného ``*.part`` a teprve hotový soubor se přejmenuje (přerušení nenechá polovičatý soubor
pod pravým jménem). Úloha běží na pozadí, UI se ptá na průběh.

U alba se do cílové složky ukládá ``.findex_album.json`` (co Findex vytvořil). Opakovaný export do stejné
složky pak jen doplní nové položky a — je-li zapnuté ``prune`` — odebere jen ty soubory/odkazy, které
sám dřív vytvořil a které už v albu nejsou. Cizích souborů ve složce se nikdy nedotkne.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, format_bytes_human

logger = logging.getLogger(__name__)

MODES = ("folder", "zip", "link")
LAYOUTS = ("flat", "folders", "by_type")
MANIFEST_NAME = ".findex_album.json"
SUMMARY_NAME = "_findex_album.txt"
TYPE_DIRS = {"photo": "Fotky", "video": "Videa"}
COPY_CHUNK = 4 << 20


class ExportError(RuntimeError):
    pass


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _lex_inside(child: Path, parent: Path) -> bool:
    """Jako ``_inside``, ale bez následování odkazů (cíl symbolického odkazu leží schválně mimo)."""
    try:
        Path(os.path.abspath(child)).relative_to(Path(os.path.abspath(parent)))
        return True
    except ValueError:
        return False


def safe_folder_name(name: str, fallback: str = "Album") -> str:
    """Název složky použitelný ve Windows i jinde (bez ``<>:"/\\|?*`` a koncových teček/mezer)."""
    bad = '<>:"/\\|?*'
    out = "".join("_" if (ch in bad or ord(ch) < 32) else ch for ch in str(name or "")).strip().rstrip(". ")
    if out.upper() in {"CON", "PRN", "AUX", "NUL"} or not out:
        out = fallback
    return out[:120]


def _fmt_tc(sec: Optional[float]) -> str:
    if sec is None:
        return ""
    s = max(0.0, float(sec))
    h, rem = divmod(int(s), 3600)
    m, x = divmod(rem, 60)
    frac = int(round((s - int(s)) * 10))
    return (f"{h}:{m:02d}:{x:02d}" if h else f"{m:02d}:{x:02d}") + (f",{frac}" if frac else "")


def _same_source(target: Path, src: Optional[Path], size: int, kind: str) -> bool:
    """Je ``target`` pořád ten soubor, který Findex dřív pro tuhle položku vytvořil?"""
    try:
        if os.path.islink(target):
            if src is None:
                return kind == "symlink"  # disk odpojený — odkaz necháme být
            return os.path.normcase(os.path.realpath(target)) == os.path.normcase(os.path.realpath(src))
        if not target.is_file():
            return False
        if src is not None and kind == "hardlink":
            try:
                if os.path.samefile(target, src):
                    return True
            except OSError:
                pass
        return target.stat().st_size == int(size)
    except OSError:
        return False


def _unique(path: Path, taken: set) -> Path:
    stem, suffix = path.stem, path.suffix
    cand, n = path, 2
    while str(cand).lower() in taken or os.path.lexists(cand):
        cand = path.with_name(f"{stem} ({n}){suffix}")
        n += 1
    taken.add(str(cand).lower())
    return cand


def _unique_arc(name: str, taken: set) -> str:
    base, dot, ext = name.rpartition(".")
    if not dot:
        base, ext = name, ""
    cand, n = name, 2
    while cand.lower() in taken:
        cand = f"{base} ({n}).{ext}" if ext else f"{base} ({n})"
        n += 1
    taken.add(cand.lower())
    return cand


class FileExportJob:
    def __init__(self, config: FindexConfig, db: FindexDB) -> None:
        self.config = config
        self.db = db
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {"running": False, "stage": "idle"}
        self._symlink_ok: Optional[bool] = None

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        st["bytes_done_human"] = format_bytes_human(int(st.get("bytes_done") or 0))
        st["bytes_total_human"] = format_bytes_human(int(st.get("bytes_total") or 0))
        return st

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        return self.status()

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _plan(self, media_ids: Sequence[int]) -> List[Dict[str, Any]]:
        conn = self.db._get_conn()
        aliases = {int(s["id"]): str(s.get("alias") or f"zdroj {s['id']}") for s in self.config.get_sources()}
        out: List[Dict[str, Any]] = []
        ids = list(dict.fromkeys(int(i) for i in media_ids))
        for i in range(0, len(ids), 900):
            sub = ids[i : i + 900]
            ph = ",".join("?" for _ in sub)
            rows = {int(r["id"]): r for r in conn.execute(
                f"SELECT id, source_id, rel_path, filename, file_size, media_type FROM media_files WHERE id IN ({ph})",
                tuple(sub),
            )}
            for mid in sub:
                r = rows.get(mid)
                if r is not None:
                    out.append({"id": mid, "source_id": int(r["source_id"]), "rel_path": str(r["rel_path"]),
                                "filename": str(r["filename"]), "size": int(r["file_size"] or 0),
                                "media_type": str(r["media_type"] or ""),
                                "alias": aliases.get(int(r["source_id"]), "")})
        return out

    @staticmethod
    def _load_manifest(dest: Path) -> Dict[str, Dict[str, Any]]:
        try:
            data = json.loads((dest / MANIFEST_NAME).read_text(encoding="utf-8"))
            files = data.get("files") or {}
            return {str(k): v for k, v in files.items() if isinstance(v, dict) and v.get("path")}
        except (OSError, ValueError, AttributeError):
            return {}

    def _probe_symlink(self, dest: Path) -> bool:
        """Umí tenhle počítač vytvořit symbolický odkaz? (Windows: Režim pro vývojáře nebo správce.)"""
        probe = dest / ".findex_link_probe"
        try:
            if os.path.lexists(probe):
                probe.unlink()
            os.symlink("findex_link_probe_target", probe)
            probe.unlink()
            return True
        except (OSError, NotImplementedError, AttributeError):
            return False

    def start(
        self,
        media_ids: Sequence[int],
        dest_dir: str,
        mode: str = "folder",
        layout: str = "flat",
        album: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """``album`` = ``{"name", "items": [{media_id, in_sec, out_sec, note}], "prune": bool}`` — synchronizace složky."""
        if mode not in MODES or layout not in LAYOUTS:
            raise ExportError("Neznámý způsob exportu.")
        if album is not None and mode == "zip":
            raise ExportError("Album se exportuje do složky (odkazy nebo kopie), ne do ZIPu.")
        if not media_ids:
            raise ExportError("Nejsou vybrané žádné soubory.")
        dest = Path(os.path.abspath(os.path.expanduser(dest_dir.strip().strip('"')))) if dest_dir.strip() else None
        if dest is None:
            stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M")
            dest = self.config.data_path / "exports" / f"vyber_{stamp}"
        for src in self.config.get_sources():
            root = str(src.get("root") or "")
            if root and _inside(dest, Path(root)):
                raise ExportError("Do složky s archivem Findex nezapisuje — vyberte jinou cílovou složku.")
        with self._lock:
            if self._state.get("running"):
                raise ExportError("Export už běží — počkejte nebo ho zastavte.")
            plan = self._plan(media_ids)
            if not plan:
                raise ExportError("Vybrané soubory nejsou v indexu.")
            total = sum(p["size"] for p in plan)
            try:
                dest.mkdir(parents=True, exist_ok=True)
                free = shutil.disk_usage(dest).free
            except OSError as exc:
                raise ExportError(f"Cílová složka není dostupná: {exc}") from exc
            symlink_ok = self._probe_symlink(dest) if mode == "link" else False
            self._symlink_ok = symlink_ok
            if mode != "link":
                manifest = self._load_manifest(dest) if album is not None else {}
                need = sum(p["size"] for p in plan if str(p["id"]) not in manifest)
                if free < need + (64 << 20):
                    raise ExportError(
                        f"Na cílovém disku je volných {format_bytes_human(free)}, export potřebuje {format_bytes_human(need)}."
                    )
            self._stop.clear()
            self._state = {
                "running": True, "stage": "copying", "mode": mode, "layout": layout, "dest": str(dest),
                "out_path": None, "total": len(plan), "done": 0, "copied": 0, "missing": 0,
                "linked": 0, "hardlinked": 0, "kept": 0, "removed": 0, "symlink_ok": symlink_ok,
                "album": (album or {}).get("name"),
                "bytes_total": total, "bytes_done": 0, "current": "", "errors": [], "started_at": time.time(),
                "finished_at": None,
            }
            self._thread = threading.Thread(target=self._run, args=(plan, dest, mode, layout, album),
                                            name="findex-file-export", daemon=True)
            self._thread.start()
        return self.status()

    def _target_name(self, p: Dict[str, Any], layout: str) -> str:
        if layout == "folders":
            alias = (p["alias"] or "archiv").replace("/", "_").replace("\\", "_").strip(". ") or "archiv"
            parts = [x for x in str(p["rel_path"]).replace("\\", "/").split("/") if x not in ("", ".", "..")]
            return "/".join([alias] + parts)
        name = p["filename"].replace("/", "_").replace("\\", "_")
        if layout == "by_type":
            return f"{TYPE_DIRS.get(p.get('media_type') or '', 'Ostatní')}/{name}"
        return name

    def _update(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)

    def _bump(self, key: str) -> None:
        with self._lock:
            self._state[key] = int(self._state.get(key) or 0) + 1

    def _error(self, msg: str) -> None:
        with self._lock:
            errs = self._state.setdefault("errors", [])
            if len(errs) < 50:
                errs.append(msg)

    def _copy(self, src: Path, target: Path) -> bool:
        """Kopie přes ``*.part``. Vrací False, když ji přerušilo zastavení."""
        part = target.with_name(target.name + ".part")
        with open(src, "rb") as fi, open(part, "wb") as fo:
            while True:
                if self._stop.is_set():
                    break
                buf = fi.read(COPY_CHUNK)
                if not buf:
                    break
                fo.write(buf)
        if self._stop.is_set():
            part.unlink(missing_ok=True)
            return False
        shutil.copystat(src, part)
        os.replace(part, target)
        return True

    def _place(self, src: Path, target: Path, mode: str, size: int) -> Optional[str]:
        """Vytvoří ``target`` podle režimu. Vrací druh (symlink/hardlink/copy) nebo None při zastavení."""
        if mode == "link":
            if self._symlink_ok:
                try:
                    os.symlink(src, target)
                    return "symlink"
                except (OSError, NotImplementedError):
                    self._symlink_ok = False
                    self._update(symlink_ok=False)
            try:
                os.link(src, target)  # jen na stejném disku; obsah ani umístění originálu se nemění
                return "hardlink"
            except (OSError, NotImplementedError, AttributeError):
                pass
            if shutil.disk_usage(target.parent).free < size + (64 << 20):
                raise OSError("na cílovém disku došlo místo (odkaz nešel vytvořit, kopie se nevejde)")
        return "copy" if self._copy(src, target) else None

    def _write_album_files(self, dest: Path, album: Dict[str, Any], manifest: Dict[str, Dict[str, Any]],
                           plan: List[Dict[str, Any]]) -> None:
        payload = {"findex_album": album.get("name") or "", "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                   "files": manifest}
        tmp = dest / (MANIFEST_NAME + ".part")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, dest / MANIFEST_NAME)
        ranges: Dict[int, List[str]] = {}
        notes: Dict[int, List[str]] = {}
        for it in album.get("items") or []:
            mid = int(it.get("media_id") or 0)
            if it.get("in_sec") is not None:
                ranges.setdefault(mid, []).append(f"{_fmt_tc(it.get('in_sec'))}–{_fmt_tc(it.get('out_sec'))}")
            if (it.get("note") or "").strip():
                notes.setdefault(mid, []).append(str(it["note"]).strip())
        lines = [f"Album: {album.get('name') or ''}",
                 f"Vytvořil Findex {_dt.datetime.now().strftime('%d.%m.%Y %H:%M')} · {len(manifest)} souborů",
                 "Úseky videí = in/out, které jste si v albu označili (do DaVinci se vkládá celý soubor).", ""]
        for p in plan:
            ent = manifest.get(str(p["id"]))
            if not ent:
                continue
            extra = []
            if ranges.get(p["id"]):
                extra.append("úseky " + ", ".join(ranges[p["id"]]))
            if notes.get(p["id"]):
                extra.append("pozn. " + "; ".join(notes[p["id"]]))
            lines.append(f"{ent['path']}" + (f"  ({' · '.join(extra)})" if extra else "") + f"  ← {p['alias']}/{p['rel_path']}")
        (dest / SUMMARY_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _prune(self, dest: Path, old: Dict[str, Dict[str, Any]], keep_ids: set) -> None:
        """Odebere jen to, co Findex do složky sám dřív dal a co už v albu není."""
        for mid, ent in old.items():
            if mid in keep_ids:
                continue
            target = dest / str(ent.get("path") or "")
            if not _lex_inside(target, dest) or target == dest or not os.path.lexists(target):
                continue
            try:
                kind = ent.get("kind")
                if os.path.islink(target):
                    if kind != "symlink":
                        continue
                elif not (target.is_file() and target.stat().st_size == int(ent.get("size") or -1)):
                    continue  # soubor někdo mezitím změnil — nemažeme
                target.unlink()
                self._bump("removed")
                parent = target.parent
                while parent != dest and _lex_inside(parent, dest):
                    try:
                        parent.rmdir()  # jen prázdné podsložky (Fotky/Videa)
                    except OSError:
                        break
                    parent = parent.parent
            except OSError as exc:
                self._error(f"{ent.get('path')}: nelze odebrat ({exc})")

    def _run(self, plan: List[Dict[str, Any]], dest: Path, mode: str, layout: str,
             album: Optional[Dict[str, Any]] = None) -> None:
        taken: set = set()
        done_bytes = 0
        zf: Optional[zipfile.ZipFile] = None
        zip_tmp: Optional[Path] = None
        zip_final: Optional[Path] = None
        old_manifest = self._load_manifest(dest) if album is not None else {}
        manifest: Dict[str, Dict[str, Any]] = {}
        try:
            if mode == "zip":
                stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
                zip_final = _unique(dest / f"findex_vyber_{stamp}.zip", set())
                zip_tmp = zip_final.with_name(zip_final.name + ".part")
                # Fotky a videa jsou už komprimované — ZIP bez komprese je stejně malý a mnohem rychlejší
                zf = zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
            for n, p in enumerate(plan, start=1):
                if self._stop.is_set():
                    break
                self._update(current=p["filename"])
                src = resolve_media_abs_path(self.config, p["rel_path"], p["source_id"])
                if src is not None and not src.is_file():
                    src = None
                prev = old_manifest.get(str(p["id"]))
                if prev is not None:
                    prev_target = dest / str(prev["path"])
                    if (_lex_inside(prev_target, dest) and os.path.lexists(prev_target)
                            and _same_source(prev_target, src, p["size"], str(prev.get("kind") or ""))):
                        manifest[str(p["id"])] = prev
                        taken.add(str(prev_target).lower())
                        self._bump("kept")
                        done_bytes += p["size"]
                        self._update(done=n, bytes_done=done_bytes)
                        continue
                if src is None:
                    self._bump("missing")
                    self._error(f"{p['rel_path']}: disk odpojený nebo soubor chybí")
                else:
                    try:
                        name = self._target_name(p, layout)
                        if zf is not None:
                            zf.write(src, _unique_arc(name, taken))
                            self._bump("copied")
                        else:
                            target = _unique(dest / name, taken)
                            if not _lex_inside(target, dest):
                                raise OSError("neplatná cílová cesta")
                            target.parent.mkdir(parents=True, exist_ok=True)
                            kind = self._place(src, target, mode, p["size"])
                            if kind is None:
                                break
                            self._bump({"symlink": "linked", "hardlink": "hardlinked"}.get(kind, "copied"))
                            manifest[str(p["id"])] = {"path": target.relative_to(dest).as_posix(), "kind": kind,
                                                      "size": p["size"]}
                    except OSError as exc:
                        self._error(f"{p['rel_path']}: {exc}")
                done_bytes += p["size"]
                self._update(done=n, bytes_done=done_bytes)
            if zf is not None:
                zf.close()
                zf = None
                if self._stop.is_set():
                    zip_tmp.unlink(missing_ok=True)  # type: ignore[union-attr]
                else:
                    os.replace(zip_tmp, zip_final)  # type: ignore[arg-type]
                    self._update(out_path=str(zip_final))
            else:
                self._update(out_path=str(dest))
            if album is not None:
                if self._stop.is_set():
                    # Přerušeno: v manifestu nechat i staré položky, ať je příště jde uklidit
                    for k, v in old_manifest.items():
                        manifest.setdefault(k, v)
                else:
                    if album.get("prune", True):
                        self._prune(dest, old_manifest, set(manifest))
                    else:
                        for k, v in old_manifest.items():
                            manifest.setdefault(k, v)
                self._write_album_files(dest, album, manifest, plan)
            self._update(stage="stopped" if self._stop.is_set() else "done")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Export souborů selhal")
            self._update(stage="error", error=str(exc))
            if zf is not None:
                try:
                    zf.close()
                except Exception:  # noqa: BLE001
                    pass
            if zip_tmp is not None:
                zip_tmp.unlink(missing_ok=True)
        finally:
            self._update(running=False, finished_at=time.time(), current="")
            self.db.close()
