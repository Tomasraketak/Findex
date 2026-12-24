"""
Připojení Findexu k AI agentům jedním klikem (``mcp_pripojit.bat`` / ``python app.py mcp-setup``).

- Claude Code: ``claude mcp add --scope user findex -- <python> -m findex.mcp_server`` (pro všechny projekty).
- Antigravity: doplní ``findex`` do ``~/.gemini/antigravity/mcp_config.json`` (se zálohou původního souboru).
- Vždy vypíše i hotový JSON pro ruční vložení (Claude Desktop, Cursor, VS Code…).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_NAME = "findex"

logger = logging.getLogger(__name__)


def server_command(python: Optional[str] = None) -> Tuple[str, List[str]]:
    return (python or sys.executable), ["-m", "findex.mcp_server"]


def server_entry(python: Optional[str] = None) -> Dict[str, Any]:
    cmd, args = server_command(python)
    return {"command": cmd, "args": args}


def config_snippet(python: Optional[str] = None) -> str:
    return json.dumps({"mcpServers": {SERVER_NAME: server_entry(python)}}, indent=2, ensure_ascii=False)


def antigravity_config_path() -> Path:
    return Path.home() / ".gemini" / "antigravity" / "mcp_config.json"


def claude_desktop_config_path() -> Path:
    import os

    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return base / "Claude" / "claude_desktop_config.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def inspect_json_config(path: Path, python: Optional[str] = None) -> Dict[str, Any]:
    """Zjistí stav registrace Findexu v JSON configu bez jeho úpravy."""
    expected = server_entry(python)
    info: Dict[str, Any] = {
        "config_path": str(path),
        "dir_exists": path.parent.is_dir(),
        "file_exists": path.is_file(),
        "configured": False,
        "matches_current": False,
        "detail": "",
    }
    if not path.is_file():
        info["detail"] = "Složka existuje, soubor se vytvoří při připojení." if info["dir_exists"] else "Aplikace nebyla na tomto počítači nalezena."
        return info
    try:
        raw = path.read_text(encoding="utf-8-sig").strip()
        data = json.loads(raw) if raw else {}
    except Exception as exc:  # noqa: BLE001
        info["detail"] = f"Neplatný JSON: {exc}"
        return info
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    entry = servers.get(SERVER_NAME) if isinstance(servers, dict) else None
    if isinstance(entry, dict):
        info["configured"] = True
        info["matches_current"] = (
            entry.get("command") == expected["command"] and list(entry.get("args") or []) == expected["args"]
        )
        info["detail"] = "Připojeno k aktuálnímu Findexu." if info["matches_current"] else "Připojeno (jiná cesta k Pythonu — doporučujeme aktualizovat)."
    else:
        info["detail"] = "Zatím nepřipojeno."
    return info


def inspect_claude_code(python: Optional[str] = None) -> Dict[str, Any]:
    """Zjistí, jestli je nainstalovaný Claude Code a zda má zaregistrovaný server findex."""
    claude = shutil.which("claude")
    if not claude:
        return {
            "available": False,
            "configured": False,
            "detail": "Příkaz 'claude' není v PATH.",
        }
    configured = False
    claude_json = Path.home() / ".claude.json"
    if claude_json.is_file():
        try:
            data = json.loads(claude_json.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("mcpServers"), dict) and SERVER_NAME in data["mcpServers"]:
                configured = True
        except Exception:  # noqa: BLE001
            pass
    return {
        "available": True,
        "configured": configured,
        "detail": "Zaregistrováno v Claude Code." if configured else "Claude Code je dostupný, Findex zatím nepřipojen.",
    }


def mcp_status(python: Optional[str] = None) -> Dict[str, Any]:
    """Vrátí přehled stavu MCP připojení pro GUI i CLI."""
    cmd, cargs = server_command(python)
    return {
        "server_name": SERVER_NAME,
        "command": cmd,
        "args": cargs,
        "command_line": f'"{cmd}" {" ".join(cargs)}',
        "claude_manual_cmd": f'claude mcp add --scope user {SERVER_NAME} -- "{cmd}" {" ".join(cargs)}',
        "config_snippet": config_snippet(python),
        "claude_code": inspect_claude_code(python),
        "antigravity": inspect_json_config(antigravity_config_path(), python),
        "claude_desktop": inspect_json_config(claude_desktop_config_path(), python),
    }


def install_json_config(path: Path, python: Optional[str] = None) -> str:
    """Doplní/aktualizuje ``mcpServers.findex`` v JSON configu; ostatní servery nechá být. Vrací popis akce."""
    data: Dict[str, Any] = {}
    if path.is_file():
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path} není platný JSON ({exc}) — upravte ho ručně.") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"{path} nemá očekávaný tvar — upravte ho ručně.")
        backup = path.with_name(path.name + f".{time.strftime('%Y%m%d-%H%M%S')}.bak")
        shutil.copy2(path, backup)
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise RuntimeError(f"{path}: mcpServers nemá očekávaný tvar — upravte ho ručně.")
    existed = SERVER_NAME in servers
    servers[SERVER_NAME] = server_entry(python)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ("aktualizováno" if existed else "přidáno") + f": {path}"


def install_claude_code(python: Optional[str] = None) -> str:
    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("příkaz 'claude' není v PATH (Claude Code není nainstalovaný nebo terminál nezná cestu)")
    cmd, args = server_command(python)
    kw: Dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True,
                          "encoding": "utf-8", "errors": "replace", "timeout": 60}
    subprocess.run([claude, "mcp", "remove", "--scope", "user", SERVER_NAME], **kw)  # případná stará verze
    res = subprocess.run([claude, "mcp", "add", "--scope", "user", SERVER_NAME, "--", cmd, *args], **kw)
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "claude mcp add selhal").strip()[-300:])
    return "zaregistrováno pro všechny projekty (claude mcp list ukáže 'findex')"


def run_setup(
    targets: Optional[List[str]] = None,
    python: Optional[str] = None,
    force_create: bool = False,
) -> Dict[str, Any]:
    """
    Spustí připojení MCP serveru pro vybrané AI agenty (stejné jako ``mcp_pripojit.bat``).
    Vrací strukturovaný výsledek pro webové GUI i CLI.
    """
    wanted = set(targets or ["claude_code", "antigravity", "claude_desktop"])
    results: List[Dict[str, str]] = []

    if "claude_code" in wanted:
        try:
            msg = install_claude_code(python)
            results.append({"target": "claude_code", "label": "Claude Code", "status": "ok", "message": msg})
        except RuntimeError as exc:
            results.append({"target": "claude_code", "label": "Claude Code", "status": "skipped", "message": str(exc)})

    if "antigravity" in wanted:
        ag = antigravity_config_path()
        if ag.parent.is_dir() or force_create:
            try:
                msg = install_json_config(ag, python)
                results.append({
                    "target": "antigravity",
                    "label": "Antigravity",
                    "status": "ok",
                    "message": msg + " — v Antigravity klikněte v MCP Servers na Refresh.",
                })
            except RuntimeError as exc:
                results.append({"target": "antigravity", "label": "Antigravity", "status": "error", "message": str(exc)})
        else:
            results.append({
                "target": "antigravity",
                "label": "Antigravity",
                "status": "skipped",
                "message": "Složka s nastavením nenalezena — vložte JSON ručně v Manage MCP Servers → View raw config.",
            })

    if "claude_desktop" in wanted:
        cd = claude_desktop_config_path()
        if cd.parent.is_dir() or force_create:
            try:
                msg = install_json_config(cd, python)
                results.append({
                    "target": "claude_desktop",
                    "label": "Claude Desktop",
                    "status": "ok",
                    "message": msg + " — po uložení restartujte Claude Desktop.",
                })
            except RuntimeError as exc:
                results.append({"target": "claude_desktop", "label": "Claude Desktop", "status": "error", "message": str(exc)})
        else:
            results.append({
                "target": "claude_desktop",
                "label": "Claude Desktop",
                "status": "skipped",
                "message": "Složka Claude Desktop nenalezena.",
            })

    any_ok = any(r["status"] == "ok" for r in results)
    return {
        "ok": any_ok,
        "results": results,
        "status": mcp_status(python),
    }


def auto_connect(done: List[str], python: Optional[str] = None) -> List[str]:
    """
    Připojí Findex k nalezeným AI aplikacím, u kterých to ještě nezkoušel (``done``). Vrací doplněný seznam.
    Každou aplikaci řeší jen jednou: když ji uživatel potom odpojí, Findex se zpátky nevnutí.
    Existující záznam ``findex`` nechává být, i kdyby vedl jinam.
    """
    st = mcp_status(python)
    seen = list(done)
    for target in ("claude_code", "antigravity", "claude_desktop"):
        info = st[target]
        if target in seen or not (info.get("available") or info.get("dir_exists")):
            continue
        if not info["configured"]:
            res = run_setup([target], python)["results"][0]
            logger.info("MCP automaticky — %s: %s", res["label"], res["message"])
            if res["status"] != "ok":
                continue  # třeba rozbitý JSON: zkusit znovu při příštím startu
        seen.append(target)
    return seen


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="findex mcp-setup", description="Připojí Findex k Claude Code a Antigravity")
    parser.add_argument("--print-only", action="store_true", help="Jen vypsat nastavení, nic neměnit")
    args = parser.parse_args(argv)

    cmd, cargs = server_command()
    print("=== Findex MCP — připojení k AI agentům ===\n")
    print("Server se spouští příkazem:")
    print(f'  "{cmd}" {" ".join(cargs)}\n')
    if not args.print_only:
        res = run_setup(["claude_code", "antigravity", "claude_desktop"])
        for item in res["results"]:
            prefix = "" if item["status"] == "ok" else "přeskočeno — " if item["status"] == "skipped" else "chyba — "
            print(f"{item['label']}: {prefix}{item['message']}")
            if item["target"] == "claude_code" and item["status"] != "ok":
                print(f'  Ručně: claude mcp add --scope user findex -- "{cmd}" {" ".join(cargs)}')
    print("\nJSON pro ruční vložení (Antigravity, Claude Desktop, Cursor…):\n")
    print(config_snippet())
    print("\nFindex má běžet (ikona na ploše); když neběží, MCP server ho sám spustí na pozadí.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

