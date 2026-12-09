#!/usr/bin/env python3
"""
Jednopříkazový spouštěč aplikace Findex.

Použití:
- ``python app.py``                 -> spustí lokální webové rozhraní Findex (http://127.0.0.1:8765)
- ``python app.py index ...``       -> deleguje příkaz přímo do Findex CLI
- ``python app.py cluster-faces``   -> shlukování osob
- ``python app.py find-duplicates`` -> read-only detekce duplicit
- ``python app.py export-txt``      -> export katalogu do TXT/CSV
"""

from __future__ import annotations

import sys

from findex.cli import main as cli_main


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        return cli_main(["serve", "--open-browser", *args])
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
