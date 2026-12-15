"""
Vydání nové verze Findexu: podepsaný tag ``vRRRR.MM.DD`` (případně ``.2``, ``.3``…) na aktuálním ``origin/main``.

Spouštějte na počítači s podpisovým klíčem (``nastavit_podpis.bat``). Auto-update ostatních instalací
přejde jen na verzi s platným podpisem.
"""

from __future__ import annotations

import datetime as _dt
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _git(*args: str, check: bool = True) -> str:
    res = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise SystemExit(f"[CHYBA] git {' '.join(args)}: {res.stderr.strip()}")
    return res.stdout.strip()


def main() -> int:
    if not _git("config", "user.signingkey", check=False):
        print("[CHYBA] Podpisový klíč není nastavený — spusťte nejdřív nastavit_podpis.bat.")
        return 1
    _git("fetch", "origin", "main", "--tags")
    target = _git("rev-parse", "origin/main")
    already = _git("tag", "--points-at", target, "v*", check=False)
    if already:
        print(f"Aktuální main už je vydaný jako {already.split()[0]}.")
        return 0
    base = "v" + _dt.date.today().strftime("%Y.%m.%d")
    tag, n = base, 2
    existing = set(_git("tag", "--list", "v*").split())
    while tag in existing:
        tag, n = f"{base}.{n}", n + 1
    subject = _git("log", "-1", "--format=%s", target)
    print(f"Vydávám {tag} ({target[:7]} — {subject})")
    _git("tag", "-s", tag, target, "-m", f"Findex {tag}\n\n{subject}")
    _git("verify-tag", tag)
    _git("push", "origin", tag)
    print(f"Hotovo — instalace se při příštím spuštění aktualizují na {tag}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
