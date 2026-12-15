"""
Jednorázové nastavení podpisu vydání Findexu (SSH klíč, Git 2.34+).

1. Vytvoří klíč ``~/.ssh/findex_release_ed25519`` (pokud neexistuje) — ssh-keygen se zeptá na heslo (doporučeno).
2. Nastaví tomuto repozitáři podepisování tagů tímto klíčem.
3. Přidá veřejný klíč do ``security/allowed_signers``.

Pak stačí ``security/allowed_signers`` commitnout a pushnout do ``main``. Od příští aktualizace všechny
instalace přijímají jen vydání (tagy) podepsaná tímto klíčem — viz ``vydat_verzi.bat``.
Soukromý klíč nikdy nedávejte do repozitáře ani na GitHub.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SIGNERS = REPO / "security" / "allowed_signers"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()


def main() -> int:
    keygen = shutil.which("ssh-keygen")
    if not keygen:
        print("[CHYBA] Nenašel jsem ssh-keygen (součást Git for Windows i Windows 10/11 OpenSSH).")
        return 1
    key = Path(os.path.expanduser("~")) / ".ssh" / "findex_release_ed25519"
    pub = key.with_suffix(".pub")
    if not key.is_file():
        key.parent.mkdir(parents=True, exist_ok=True)
        print(f"Vytvářím podpisový klíč {key} (zvolte heslo — chrání vydání, když vám někdo ukradne počítač)…")
        if subprocess.call([keygen, "-t", "ed25519", "-C", "findex-release", "-f", str(key)]) != 0:
            return 1
    email = _git("config", "user.email") or "findex-release"
    subprocess.call(["git", "config", "gpg.format", "ssh"], cwd=REPO)
    subprocess.call(["git", "config", "user.signingkey", str(pub)], cwd=REPO)
    subprocess.call(["git", "config", "tag.gpgSign", "true"], cwd=REPO)

    line = f'{email} namespaces="git" {pub.read_text(encoding="utf-8").strip()}'
    SIGNERS.parent.mkdir(parents=True, exist_ok=True)
    existing = SIGNERS.read_text(encoding="utf-8") if SIGNERS.is_file() else ""
    if pub.read_text(encoding="utf-8").split()[1] in existing:
        print("Klíč už v security/allowed_signers je.")
    else:
        with SIGNERS.open("a", encoding="utf-8") as fh:
            if existing and not existing.endswith("\n"):
                fh.write("\n")
            fh.write(line + "\n")
        print("Veřejný klíč přidán do security/allowed_signers.")
    print()
    print("Hotovo. Teď:")
    print("  git add security/allowed_signers && git commit -m \"Podpisový klíč vydání\" && git push origin main")
    print("Od další aktualizace se instalují jen verze vydané přes vydat_verzi.bat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
