"""Vytvoří zástupce „Findex“ na Plochu Windows s podporou auto-update a ikony."""

from __future__ import annotations

import os
import subprocess


def create_desktop_shortcut() -> None:
    if os.name != "nt":
        print("[INFO] Zástupce na Plochu se vytváří pouze na Windows.")
        return

    app_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = os.path.join(app_dir, ".venv", "Scripts", "python.exe")
    launcher_py = os.path.join(app_dir, "update_and_launch.py")
    run_bat = os.path.join(app_dir, "run.bat")
    icon_path = os.path.join(app_dir, "app_icon.ico")

    if not os.path.exists(icon_path):
        try:
            from generate_icon import create_app_icon

            create_app_icon(icon_path)
        except Exception:
            pass

    if os.path.isfile(python_exe):
        target_path = python_exe
        arguments = f'"{launcher_py}"'
    else:
        target_path = run_bat
        arguments = ""

    def _ps_escape(val: str) -> str:
        return val.replace("'", "''")

    ps_script = f"""
$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop 'Findex.lnk'
$wsh = New-Object -ComObject WScript.Shell
$shortcut = $wsh.CreateShortcut($lnkPath)
$shortcut.TargetPath = '{_ps_escape(target_path)}'
$shortcut.Arguments = '{_ps_escape(arguments)}'
$shortcut.WorkingDirectory = '{_ps_escape(app_dir)}'
$shortcut.Description = 'Findex — Auto-Update z GitHubu a spuštění lokálního AI vyhledávače fotek a videí'
if (Test-Path '{_ps_escape(icon_path)}') {{
    $shortcut.IconLocation = '{_ps_escape(icon_path)},0'
}}
$shortcut.Save()
Write-Output $lnkPath
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode == 0:
        print(f"[OK] Zástupce na ploše vytvořen: {res.stdout.strip()}")
    else:
        print(f"[WARN] Nepodařilo se vytvořit zástupce: {res.stderr}")


if __name__ == "__main__":
    create_desktop_shortcut()
