"""
Nativní dialog „Vybrat složku“ (Průzkumník souborů ve Windows) pro nastavení archivu.

Findex běží lokálně, takže webové UI může požádat server, aby otevřel systémový dialog
na stejném počítači. Dialog (tkinter) běží v samostatném podprocesu — Tk nesmí běžet
ve vláknech uvicornu a podproces zaručí, že se po zavření vše uklidí.
Dialog pouze vrací vybranou cestu; na disk nic nezapisuje.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from findex.config import _windows_volume_label_for_path

_PICKER_SCRIPT = r"""
import json, sys
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception as exc:
    print(json.dumps({"error": "tkinter není k dispozici: %s" % exc}))
    sys.exit(0)
initial = sys.argv[1] if len(sys.argv) > 1 else ""
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)  # dialog musí vyskočit nad prohlížečem
root.update()
path = filedialog.askdirectory(
    parent=root,
    title="Findex — vyberte složku nebo disk s archivem fotek a videí",
    initialdir=initial or None,
    mustexist=True,
)
root.destroy()
print(json.dumps({"path": path or ""}))
"""


class FolderPickerError(RuntimeError):
    pass


def pick_folder(initial_dir: str = "", timeout_sec: float = 900.0) -> Optional[str]:
    """Otevře systémový dialog výběru složky a vrátí vybranou cestu (``None`` = zrušeno)."""
    initial = initial_dir if initial_dir and Path(initial_dir).is_dir() else ""
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PICKER_SCRIPT, initial],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired as exc:
        raise FolderPickerError("Dialog výběru složky vypršel.") from exc
    except OSError as exc:
        raise FolderPickerError(f"Dialog výběru složky nelze spustit: {exc}") from exc

    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        detail = (proc.stderr or "").strip().splitlines()[-1:] or ["neznámá chyba"]
        raise FolderPickerError(f"Dialog výběru složky selhal: {detail[0]}")
    try:
        data = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise FolderPickerError("Neplatná odpověď dialogu výběru složky.") from exc
    if data.get("error"):
        raise FolderPickerError(str(data["error"]))
    path = str(data.get("path") or "").strip()
    return str(Path(path)) if path else None


def describe_picked_folder(path: str) -> Dict[str, Any]:
    """
    Rozloží vybranou cestu na údaje pro konfiguraci: kořen, název svazku a podsložku na svazku.
    Díky názvu svazku Findex disk najde, i když mu Windows příště přidělí jiné písmeno.
    """
    p = Path(path)
    label = _windows_volume_label_for_path(p)
    subpath = ""
    if p.drive:
        anchor = Path(p.anchor)
        try:
            subpath = p.relative_to(anchor).as_posix()
        except ValueError:
            subpath = ""
        if subpath == ".":
            subpath = ""
    return {
        "path": str(p),
        "volume_label": label or "",
        "subpath": subpath if label else "",
    }
