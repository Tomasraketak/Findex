"""Auto-update přijme jen vydání podepsaná klíčem z UŽ nainstalované verze."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import update_and_launch as ul  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ssh-keygen") or not shutil.which("git"), reason="chybí git / ssh-keygen")


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    assert res.returncode == 0, res.stderr
    return res.stdout.strip()


def _key(tmp: Path, name: str) -> Path:
    k = tmp / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True)
    return k


def _commit(repo: Path, fname: str, text: str) -> str:
    p = repo / fname
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"zmena {fname}")
    _git(repo, "push", "-q", "origin", "HEAD:main")
    return _git(repo, "rev-parse", "HEAD")


def _signed_tag(repo: Path, tag: str, key: Path) -> None:
    _git(repo, "-c", "gpg.format=ssh", "-c", "gpg.ssh.program=ssh-keygen", "-c", f"user.signingkey={key}.pub", "tag", "-s", tag, "-m", tag)
    _git(repo, "push", "-q", "origin", tag)


def test_only_tags_signed_by_installed_key_are_applied(monkeypatch):
    monkeypatch.setattr(ul, "_log", lambda msg: None)
    monkeypatch.delenv("FINDEX_UPDATE_UNSIGNED", raising=False)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        origin = tmp / "origin.git"
        _git(tmp, "init", "-q", "--bare", "-b", "main", str(origin))
        pub = tmp / "pub"
        _git(tmp, "clone", "-q", str(origin), str(pub))
        _git(pub, "checkout", "-q", "-b", "main")
        _commit(pub, "a.txt", "1")
        inst = tmp / "inst"
        _git(tmp, "clone", "-q", "-b", "main", str(origin), str(inst))

        # 1) Bez klíče: jako dřív (main)
        c2 = _commit(pub, "a.txt", "2")
        assert ul.check_and_apply_git_update(str(inst))[0]
        assert _git(inst, "rev-parse", "HEAD") == c2

        # 2) Vydavatel nastaví klíč (přijde ještě postaru) → od teď jen podepsané tagy
        good = _key(tmp, "dobry")
        evil = _key(tmp, "cizi")
        c3 = _commit(pub, "security/allowed_signers",
                     f'vydavatel namespaces="git" {(good.with_suffix(".pub")).read_text().strip()}\n')
        assert ul.check_and_apply_git_update(str(inst))[0]
        assert _git(inst, "rev-parse", "HEAD") == c3

        # 3) Nepodepsaný commit v main ani tag podepsaný cizím klíčem se nenainstaluje
        c4 = _commit(pub, "a.txt", "zlo")
        _signed_tag(pub, "v2026.01.01", evil)
        updated, msg = ul.check_and_apply_git_update(str(inst))
        assert not updated and _git(inst, "rev-parse", "HEAD") == c3

        # 4) Útočník nemůže ani vyměnit klíč: commit s jeho klíčem + jeho podpis = stále nic
        _commit(pub, "security/allowed_signers", f'zlo namespaces="git" {(evil.with_suffix(".pub")).read_text().strip()}\n')
        _signed_tag(pub, "v2026.01.02", evil)
        assert not ul.check_and_apply_git_update(str(inst))[0]

        # 5) Vydání podepsané správným klíčem projde
        _git(pub, "reset", "-q", "--hard", c4)
        _git(pub, "push", "-q", "--force", "origin", "HEAD:main")
        _signed_tag(pub, "v2026.01.03", good)
        updated, msg = ul.check_and_apply_git_update(str(inst))
        assert updated, msg
        assert _git(inst, "rev-parse", "HEAD") == c4
        # A znovu už nic (aktuální)
        assert not ul.check_and_apply_git_update(str(inst))[0]
