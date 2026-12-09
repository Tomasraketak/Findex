"""
Připojení Findexu k AI agentům jedním klikem (``mcp_pripojit.bat`` / ``python app.py mcp-setup``).

- Claude Code: ``claude mcp add --scope user findex -- <python> -m findex.mcp_server`` (pro všechny projekty).
- Antigravity: doplní ``findex`` do ``~/.gemini/antigravity/mcp_config.json`` (se zálohou původního souboru).
- Vždy vypíše i hotový JSON pro ruční vložení (Claude Desktop, Cursor, VS Code…).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_NAME = "findex"


def server_command(python: Optional[str] = None) -> Tuple[str, List[str]]:
    return (python or sys.executable), ["-m", "findex.mcp_server"]


def server_entry(python: Optional[str] = None) -> Dict[str, Any]:
    cmd, args = server_command(python)
    return {"command": cmd, "args": args}


def config_snippet(python: Optional[str] = None) -> str:
    return json.dumps({"mcpServers": {SERVER_NAME: server_entry(python)}}, indent=2, ensure_ascii=False)


def antigravity_config_path() -> Path:
    return Path.home() / ".gemini" / "antigravity" / "mcp_config.json"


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
        try:
            print("Claude Code: " + install_claude_code())
        except RuntimeError as exc:
            print(f"Claude Code: přeskočeno — {exc}")
            print(f'  Ručně: claude mcp add --scope user findex -- "{cmd}" {" ".join(cargs)}')
        ag = antigravity_config_path()
        if ag.parent.is_dir():
            try:
                print("Antigravity: " + install_json_config(ag))
                print("  V Antigravity otevřete Agent → … → MCP Servers → Manage MCP Servers a dejte Refresh.")
            except RuntimeError as exc:
                print(f"Antigravity: {exc}")
        else:
            print("Antigravity: složka s nastavením nenalezena — v Antigravity otevřete Agent → … → MCP Servers →")
            print("  Manage MCP Servers → View raw config a vložte JSON níže.")
    print("\nJSON pro ruční vložení (Antigravity, Claude Desktop, Cursor…):\n")
    print(config_snippet())
    print("\nFindex má běžet (ikona na ploše); když neběží, MCP server ho sám spustí na pozadí.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

