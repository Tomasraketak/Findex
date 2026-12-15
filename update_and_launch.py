"""
Auto-update spouštěč aplikace Findex (inspirovaný projektem AudioExtracter).

Při spuštění tiše zkontroluje aktualizace z GitHubu (pokud je počítač online;
v offline režimu se krok okamžitě přeskočí) a spustí webové rozhraní Findex.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import subprocess
import sys
from typing import Tuple

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(APP_DIR, "auto_update.log")


def _log(msg: str) -> None:
    try:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _file_sha256(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_hidden(cmd: list[str], cwd: str, timeout: int = 20) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=timeout,
    )


_DEPS_REINSTALLED = False


def _dirty_flag(app_dir: str) -> str:
    return os.path.join(app_dir, ".deps_pending")


def _install_requirements(app_dir: str, req_path: str) -> bool:
    """
    Doinstaluje závislosti do .venv. Nový kód už je stažený, takže se to musí povést i při pomalém
    internetu (dřív limit 5 minut: vypršel, výjimka se tvářila jako „offline“ a nová verze pak spadla
    na chybějícím balíčku). Nepovedená instalace se zopakuje při příštím spuštění.
    """
    global _DEPS_REINSTALLED
    pip_exe = (
        os.path.join(app_dir, ".venv", "Scripts", "pip.exe")
        if os.name == "nt"
        else os.path.join(app_dir, ".venv", "bin", "pip")
    )
    if not os.path.isfile(pip_exe):
        return False
    # pip mohl vrátit CPU onnxruntime (závislost RapidOCR) nebo CPU torch z PyPI → po instalaci ověřit GPU
    _DEPS_REINSTALLED = True
    try:
        res = _run_hidden([pip_exe, "install", "-r", req_path], cwd=app_dir, timeout=3600)
        if res.returncode == 0:
            _run_hidden([pip_exe, "install", "--no-deps", "-e", "."], cwd=app_dir, timeout=300)
            try:
                os.remove(_dirty_flag(app_dir))
            except OSError:
                pass
            return True
        _log(f"pip install selhal: {res.stderr.strip()[-400:]}")
    except (subprocess.TimeoutExpired, OSError) as exc:
        _log(f"pip install nedoběhl ({exc}) — zkusí se znovu při příštím spuštění")
    _mark_requirements_dirty(app_dir)
    return False


def _mark_requirements_dirty(app_dir: str) -> None:
    try:
        with open(_dirty_flag(app_dir), "w", encoding="utf-8") as f:
            f.write(datetime.datetime.now().isoformat())
    except OSError:
        pass


def _venv_python(app_dir: str = APP_DIR) -> str:
    if os.name == "nt":
        venv_py = os.path.join(app_dir, ".venv", "Scripts", "python.exe")
    else:
        venv_py = os.path.join(app_dir, ".venv", "bin", "python")
    return venv_py if os.path.isfile(venv_py) else sys.executable


def ensure_gpu_acceleration(py_exec: str, force: bool = False) -> None:
    """
    Jednou (a po každé reinstalaci závislostí) zkontroluje a případně opraví GPU akceleraci:
    PyTorch s CUDA a onnxruntime-gpu místo CPU onnxruntime (který přibalí RapidOCR).
    Běží viditelně v konzoli spouštěče, aby uživatel viděl průběh stahování.
    """
    args = [py_exec, "-m", "findex.gpu_repair"]
    if not force:
        args.append("--if-needed")
    try:
        code = subprocess.call(args, cwd=APP_DIR, timeout=3600)
        if code not in (0, 2):
            _log(f"Oprava GPU skončila kódem {code}")
    except Exception as exc:
        _log(f"Oprava GPU selhala: {exc}")


def _force_sync(git_exe: str, app_dir: str, branch: str) -> bool:
    """
    Záchrana, když běžný ``git pull`` selže (rozpracované slučování, změněný log nebo ikona…).
    Místní úpravy sledovaných souborů se uloží do ``git stash`` (nic se neztratí) a instalace
    se přepne přesně na ``origin/<branch>``. Data (index, náhledy, config.json) jsou v .gitignore
    a git na ně nesahá.
    """
    for cmd in (["merge", "--abort"], ["rebase", "--abort"]):
        _run_hidden([git_exe] + cmd, cwd=app_dir, timeout=10)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    stash = _run_hidden([git_exe, "stash", "push", "-m", f"findex-auto-update {ts}"], cwd=app_dir, timeout=20)
    if stash.returncode != 0:
        _log(f"git stash selhal (pokračuji): {stash.stderr.strip()[:200]}")
    reset = _run_hidden([git_exe, "reset", "--hard", f"origin/{branch}"], cwd=app_dir, timeout=30)
    if reset.returncode != 0:
        _log(f"git reset selhal: {reset.stderr.strip()[:300]}")
        return False
    _log(f"Aktualizace vynucena (místní změny uloženy v git stash „findex-auto-update {ts}“)")
    return True


def check_and_apply_git_update(app_dir: str = APP_DIR, branch: str = "main") -> Tuple[bool, str]:
    if not os.path.isdir(os.path.join(app_dir, ".git")):
        return False, "Lokální instalace bez .git."
    git_exe = shutil.which("git")
    if not git_exe:
        return False, "Git není na PATH — pokračuji offline."

    req_path = os.path.join(app_dir, "requirements.txt")
    req_before = _file_sha256(req_path)
    if os.path.isfile(_dirty_flag(app_dir)):
        # Minule se závislosti nedoinstalovaly (vypršel čas, chyba sítě) → zkusit znovu hned teď,
        # i když na GitHubu nic nového není.
        _install_requirements(app_dir, req_path)

    try:
        fetch_res = _run_hidden([git_exe, "fetch", "origin", branch], cwd=app_dir, timeout=8)
        if fetch_res.returncode != 0:
            return False, "Offline — spouštím lokální verzi."

        local_head = _run_hidden([git_exe, "rev-parse", "HEAD"], cwd=app_dir, timeout=5).stdout.strip()
        remote_head = _run_hidden([git_exe, "rev-parse", f"origin/{branch}"], cwd=app_dir, timeout=5).stdout.strip()
        if not local_head or not remote_head or local_head == remote_head:
            return False, "Findex je aktuální."

        pull_res = _run_hidden([git_exe, "pull", "--ff-only", "origin", branch], cwd=app_dir, timeout=25)
        if pull_res.returncode != 0:
            pull_res = _run_hidden(
                [git_exe, "pull", "--autostash", "--ff-only", "origin", branch],
                cwd=app_dir,
                timeout=25,
            )
        if pull_res.returncode != 0:
            _log(f"Git pull selhal: {pull_res.stderr.strip()[:300]}")
            if not _force_sync(git_exe, app_dir, branch):
                return False, "Aktualizaci nelze automaticky sloučit — spouštím lokální verzi (viz auto_update.log)."

        req_after = _file_sha256(req_path)
        if req_after and req_after != req_before:
            _install_requirements(app_dir, req_path)

        icon_path = os.path.join(app_dir, "app_icon.ico")
        if not os.path.isfile(icon_path):
            py_exe = (
                os.path.join(app_dir, ".venv", "Scripts", "python.exe")
                if os.name == "nt"
                else sys.executable
            )
            gen_script = os.path.join(app_dir, "generate_icon.py")
            if os.path.isfile(py_exe) and os.path.isfile(gen_script):
                _run_hidden([py_exe, gen_script], cwd=app_dir, timeout=20)

        _log(f"Aktualizováno na {remote_head[:7]}")
        return True, f"Aktualizováno na {remote_head[:7]}"
    except Exception as exc:
        _log(f"Auto-update výjimka: {exc}")
        return False, "Offline / chyba aktualizace — spouštím lokální verzi."


def main() -> int:
    updated, msg = check_and_apply_git_update(APP_DIR)
    print(f"[Findex] {msg}")
    app_py = os.path.join(APP_DIR, "app.py")
    py_exec = _venv_python(APP_DIR)
    ensure_gpu_acceleration(py_exec, force=_DEPS_REINSTALLED)

    extra = ["--restart"] if (updated or _DEPS_REINSTALLED) and "--restart" not in sys.argv[1:] else []
    cmd = [py_exec, app_py] + extra + sys.argv[1:]
    return subprocess.call(cmd, cwd=APP_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
