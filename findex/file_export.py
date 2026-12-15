"""
Export výběru (vyfiltrované výsledky / vybrané fotky) jako KOPIE do složky nebo do jednoho ZIPu.

Archiv zůstává jen ke čtení: soubory se pouze čtou, cílová složka nesmí ležet uvnitř žádného zdroje.
Kopíruje se do dočasného ``*.part`` a teprve hotový soubor se přejmenuje (přerušení nenechá polovičatý soubor
pod pravým jménem). Úloha běží na pozadí, UI se ptá na průběh.
"""

from __future__ import annotations

import datetime as _dt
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

MODES = ("folder", "zip")
LAYOUTS = ("flat", "folders")
COPY_CHUNK = 4 << 20


class ExportError(RuntimeError):
    pass


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _unique(path: Path, taken: set) -> Path:
    stem, suffix = path.stem, path.suffix
    cand, n = path, 2
    while str(cand).lower() in taken or cand.exists():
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
                f"SELECT id, source_id, rel_path, filename, file_size FROM media_files WHERE id IN ({ph})", tuple(sub)
            )}
            for mid in sub:
                r = rows.get(mid)
                if r is not None:
                    out.append({"id": mid, "source_id": int(r["source_id"]), "rel_path": str(r["rel_path"]),
                                "filename": str(r["filename"]), "size": int(r["file_size"] or 0),
                                "alias": aliases.get(int(r["source_id"]), "")})
        return out

    def start(self, media_ids: Sequence[int], dest_dir: str, mode: str = "folder", layout: str = "flat") -> Dict[str, Any]:
        if mode not in MODES or layout not in LAYOUTS:
            raise ExportError("Neznámý způsob exportu.")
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
            if free < total + (64 << 20):
                raise ExportError(
                    f"Na cílovém disku je volných {format_bytes_human(free)}, export potřebuje {format_bytes_human(total)}."
                )
            self._stop.clear()
            self._state = {
                "running": True, "stage": "copying", "mode": mode, "layout": layout, "dest": str(dest),
                "out_path": None, "total": len(plan), "done": 0, "copied": 0, "missing": 0,
                "bytes_total": total, "bytes_done": 0, "current": "", "errors": [], "started_at": time.time(),
                "finished_at": None,
            }
            self._thread = threading.Thread(target=self._run, args=(plan, dest, mode, layout), name="findex-file-export",
                                            daemon=True)
            self._thread.start()
        return self.status()

    def _target_name(self, p: Dict[str, Any], layout: str) -> str:
        if layout == "folders":
            alias = (p["alias"] or "archiv").replace("/", "_").replace("\\", "_").strip(". ") or "archiv"
            parts = [x for x in str(p["rel_path"]).replace("\\", "/").split("/") if x not in ("", ".", "..")]
            return "/".join([alias] + parts)
        return p["filename"].replace("/", "_").replace("\\", "_")

    def _update(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)

    def _error(self, msg: str) -> None:
        with self._lock:
            errs = self._state.setdefault("errors", [])
            if len(errs) < 50:
                errs.append(msg)

    def _run(self, plan: List[Dict[str, Any]], dest: Path, mode: str, layout: str) -> None:
        taken: set = set()
        done_bytes = 0
        zf: Optional[zipfile.ZipFile] = None
        zip_tmp: Optional[Path] = None
        zip_final: Optional[Path] = None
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
                if src is None or not src.is_file():
                    with self._lock:
                        self._state["missing"] += 1
                    self._error(f"{p['rel_path']}: disk odpojený nebo soubor chybí")
                else:
                    try:
                        name = self._target_name(p, layout)
                        if zf is not None:
                            zf.write(src, _unique_arc(name, taken))
                        else:
                            target = _unique(dest / name, taken)
                            if not _inside(target, dest):
                                raise OSError("neplatná cílová cesta")
                            target.parent.mkdir(parents=True, exist_ok=True)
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
                                break
                            shutil.copystat(src, part)
                            os.replace(part, target)
                        with self._lock:
                            self._state["copied"] += 1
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
