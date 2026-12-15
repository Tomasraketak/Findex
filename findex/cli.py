"""
Příkazová řádka (CLI) pro Findex:
- ``findex check-env``       — diagnostika prostředí (Python, CUDA/RTX 5060 Ti, onnxruntime-gpu, FFmpeg, FTS5)
- ``findex status``          — přehled archivu, stavu externího HDD a velikosti lokální databáze
- ``findex index``           — inkrementální indexace fotek a videí na 1 FPS (přerušitelná přes Ctrl+C)
- ``findex cluster-faces``   — shlukování detekovaných obličejů do osob
- ``findex find-duplicates`` — přísně read-only detekce duplicitních fotek
- ``findex hardlink-check``  — kolik by ušetřily pevné odkazy (jen kontrola)
- ``findex serve``           — spuštění webového rozhraní FastAPI
- ``findex export-txt``      — export čitelného textového nebo CSV rejstříku celého archivu
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import List, Optional

from findex.config import FindexConfig, resolve_archive_root
from findex.db import FindexDB
from findex.duplicates import find_duplicates
from findex.env_check import format_environment_report
from findex.faces import cluster_faces
from findex.indexer import ArchiveIndexer
from findex.vectors import VectorStore


def _load_config(args: argparse.Namespace) -> FindexConfig:
    cfg = FindexConfig.load(getattr(args, "config", None))
    if getattr(args, "data_dir", None):
        cfg.data_dir = str(args.data_dir)
    if getattr(args, "archive", None):
        cfg.archive_root = str(Path(args.archive).resolve())
    return cfg


def cmd_check_env(args: argparse.Namespace) -> int:
    print(format_environment_report())
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    archive = resolve_archive_root(cfg)
    print("=== Findex — Stav archivu ===")
    print(f"Externí HDD:  {'PŘIPOJEN' if archive.connected else 'ODPOJEN'} — {archive.message}")
    print(f"SSD data:     {cfg.data_path}")
    if cfg.db_path.is_file():
        db = FindexDB(cfg.db_path)
        stats = db.get_stats()
        print(f"Fotky:        {stats['photos']} | Videa: {stats['videos']} (1FPS snímků: {stats['video_frames']})")
        print(f"Objekty:      {stats['detections']} | Obličeje: {stats['faces']} | Osoby: {stats['persons']} (pojmenované: {stats['named_persons']})")
        print(f"Duplicity:    {stats['duplicate_groups']} skupin ({stats['duplicate_files']} souborů, navíc {stats['duplicate_wasted_human']})")
        print(f"Celková data: {stats['total_size_human']} | Poslední indexace: {stats['last_indexed_at'] or 'nikdy'}")
        db.close()
    else:
        print("Databáze ještě nebyla vytvořena. Spusťte: findex index --archive <CESTA_K_ARCHIVU>")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    if args.archive:
        cfg.archive_root = str(Path(args.archive).resolve())
        cfg.save()
    if args.phased:
        cfg.phased_gpu_mode = True
    if args.no_ocr:
        cfg.enable_ocr = False
    if args.no_faces:
        cfg.enable_faces = False
    if args.no_objects:
        cfg.enable_objects = False
    if args.batch_size:
        cfg.siglip_batch_size = int(args.batch_size)
    if args.cpu_workers:
        cfg.cpu_workers = int(args.cpu_workers)

    indexer = ArchiveIndexer(cfg, mock_ai=bool(args.mock_ai))
    try:
        res = indexer.run(
            archive_override=args.archive,
            limit=args.limit,
            reindex_errors=bool(args.reindex_errors),
            show_progress=not args.quiet,
        )
    except Exception as exc:
        print(f"[CHYBA] Indexace selhala: {exc}", file=sys.stderr)
        return 1

    print("\n=== Findex — Výsledek indexace ===")
    print(f"Archiv:           {res['archive_root']}")
    print(f"Přeskočeno:       {res['skipped_unchanged']} nezměněných souborů")
    print(f"Zaindex. fotek:   {res['photos_indexed']} (chyb: {res['photos_errors']})")
    print(f"Zaindex. videí:   {res['videos_indexed']} (1FPS snímků: {res['video_frames_indexed']}, chyb: {res['videos_errors']})")
    print(f"Čas běhu:         {res['elapsed_sec']} s" + (" [přerušeno uživatelem]" if res["interrupted"] else ""))

    if args.with_post and not res["interrupted"]:
        print("\nSpouštím navazující shlukování obličejů a read-only detekci duplicit...")
        c_res = cluster_faces(indexer.db, indexer.face_store, cfg)
        d_res = find_duplicates(indexer.db, cfg)
        print(f"Osoby:            +{c_res['new_persons']} nových, celkem {c_res['total_persons']}")
        print(f"Duplicity:        {d_res['group_count']} skupin (místo navíc: {d_res['wasted_human']})")
    return 0


def cmd_cluster_faces(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    face_store = VectorStore(cfg.face_vectors_path, expected_dim=512, model_name=cfg.face_model)
    try:
        res = cluster_faces(
            db=db,
            face_store=face_store,
            config=cfg,
            eps=args.eps,
            min_samples=args.min_samples,
            reset_unnamed=bool(args.reset),
            reset_all=bool(args.reset_all),
        )
        print("=== Findex — Shlukování obličejů ===")
        print(f"Přiřazeno k existujícím osobám: {res['assigned_to_existing']}")
        print(f"Nově vytvořených osob:          {res['new_persons']}")
        print(f"Nově seskupených obličejů:      {res['clustered_faces']}")
        print(f"Šum (neseskupeno):              {res['noise_faces']}")
        print(f"Celkem viditelných osob:        {res['total_persons']}")
        return 0
    finally:
        face_store.close()
        db.close()


def cmd_find_duplicates(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    try:
        res = find_duplicates(db, cfg, verify_hash=not bool(args.no_hash))
        print("=== Findex — Detekce duplicit (přísně READ-ONLY) ===")
        print(f"Nalezeno skupin duplicit:       {res['group_count']}")
        print(f"  - 100% binární kopie (hash):  {res['exact_binary_groups']}")
        print(f"  - Shoda velikosti a metadat:  {res['metadata_size_groups']}")
        print(f"Duplicitních souborů celkem:    {res['total_duplicate_files']}")
        print(f"Zabrané místo navíc:            {res['wasted_human']}")
        return 0
    finally:
        db.close()


def cmd_hardlink_check(args: argparse.Namespace) -> int:
    from findex.hardlink_check import analyze_hardlink_savings

    cfg = _load_config(args)
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    try:
        res = analyze_hardlink_savings(db, cfg)
        print("=== Findex — Úspora pevnými odkazy (jen kontrola, nic se nemění) ===")
        print(f"Skupin duplicit:                {res['group_count']}")
        print(f"Lze ušetřit propojením:         {res['savings_human']} ({res['linkable_groups']} skupin)")
        print(f"Už propojeno (nezabírá navíc):  {res['already_linked_human']}")
        print(f"Kopie na různých discích:       {res['cross_volume_groups']} skupin")
        print(f"Disk bez podpory odkazů:        {res['unsupported_groups']} skupin")
        print(f"Nejisté (jen metadata):         {res['uncertain_groups']} skupin")
        if res["offline_files"]:
            print(f"Nedostupné soubory (odpojený disk): {res['offline_files']}")
        for v in res["volumes"]:
            ok = {True: "umí", False: "NEUMÍ", None: "nezjištěno"}[v["supports_hardlinks"]]
            print(f"  Disk {v['root'] or '?'} [{v['fs']}] pevné odkazy {ok} · úspora {v['savings_human']}")
        print(res["note"])
        return 0
    finally:
        db.close()


def cmd_export_txt(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    cfg.ensure_ssd_dirs()
    db = FindexDB(cfg.db_path)
    try:
        fmt = args.format.lower().strip()
        default_name = f"findex_archiv.{fmt}"
        out_path = Path(args.output) if args.output else (cfg.data_path / default_name)
        written_path, count = db.export_catalog(out_path, fmt=fmt)
        print(f"[OK] Exportováno {count} záznamů do: {written_path.resolve()}")
        return 0
    finally:
        db.close()


def _port_busy(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host if host not in ("0.0.0.0", "") else "127.0.0.1", port)) == 0


def _http_json(url: str, method: str = "GET", timeout: float = 3.0) -> Optional[dict]:
    import json
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except (urllib.error.URLError, ValueError, OSError):
        return None


def _windows_pids_on_port(port: int) -> List[int]:
    import subprocess

    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=10,
            creationflags=0x08000000,
        ).stdout
    except Exception:
        return []
    pids = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
            try:
                pids.add(int(parts[4]))
            except ValueError:
                pass
    return sorted(pids)


def _replace_running_instance(host: str, port: int, url: str, force_restart: bool = False) -> str:
    """
    Když na portu už běží Findex (např. starší verze, jejíž okno zůstalo otevřené na pozadí),
    ukončí ho, aby se spustila aktuální verze. Vrací "free", "same" (běží stejná verze) nebo "foreign".
    """
    if not _port_busy(host, port):
        return "free"
    from findex.server import build_id

    status = _http_json(f"{url}/api/status")
    if not status or "stats" not in status:
        return "foreign"
    current = build_id()
    # Starší verze před build_frozen četly .git/HEAD za běhu a po git pull hlásily nový hash, i když běžely na starém kódu
    if not force_restart and status.get("build") == current and status.get("build_frozen"):
        return "same"
    reason = "vyžádán restart po aktualizaci" if force_restart else f"starší verze ({status.get('build') or status.get('version')})"
    print(f"[Findex] Na pozadí běží předchozí server ({reason}) — ukončuji ho…")
    shutdown_resp = _http_json(f"{url}/api/shutdown", method="POST")
    if shutdown_resp is not None:
        for _ in range(40):
            if not _port_busy(host, port):
                return "free"
            time.sleep(0.25)
    # Pokud /api/shutdown neexistuje nebo se server zasekl na dlouhé úloze, ukončit proces držíci port
    if sys.platform == "win32":
        import subprocess

        for pid in _windows_pids_on_port(port):
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=0x08000000)
        for _ in range(20):
            if not _port_busy(host, port):
                return "free"
            time.sleep(0.25)
    return "free" if not _port_busy(host, port) else "foreign"


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from findex.server import create_app

    cfg = _load_config(args)
    host = args.host or cfg.host
    port = int(args.port or cfg.port)
    url = f"http://{host}:{port}"

    state = _replace_running_instance(host, port, url, force_restart=bool(getattr(args, "restart", False)))
    if state == "same":
        print(f"[Findex] Findex už běží na {url} — jen otevírám prohlížeč.")
        if args.open_browser:
            webbrowser.open(url)
        return 0
    if state == "foreign":
        print(
            f"[CHYBA] Port {port} je obsazený a nepodařilo se ho uvolnit. "
            "Zavřete staré okno Findexu (nebo restartujte počítač) a spusťte Findex znovu."
        )
        return 1

    app = create_app(cfg, mock_ai=bool(args.mock_ai))

    if args.open_browser:
        def _delayed_open() -> None:
            time.sleep(1.0)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_delayed_open, daemon=True).start()

    print(f"=== Findex Web UI běží na {url} (100% lokálně & offline) ===")
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from findex.mcp_server import main as mcp_main

    return mcp_main(["--no-autostart"] if args.no_autostart else [])


def cmd_mcp_setup(args: argparse.Namespace) -> int:
    from findex.mcp_setup import main as setup_main

    return setup_main(["--print-only"] if args.print_only else [])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="findex",
        description="Findex — Lokální offline AI vyhledávač fotek a videí pro velké archivy na externím HDD.",
    )
    parser.add_argument("--config", default=None, help="Cesta ke konfiguračnímu souboru config.json")
    parser.add_argument("--data-dir", default=None, help="Přepsat složku lokálních dat na SSD (výchozí ./data)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="Ověří Python, PyTorch/CUDA (RTX 5060 Ti), onnxruntime-gpu, FFmpeg a FTS5")
    p_env.set_defaults(func=cmd_check_env)

    p_stat = sub.add_parser("status", help="Zobrazí stav připojeného HDD a statistiky indexu")
    p_stat.set_defaults(func=cmd_status)

    p_idx = sub.add_parser("index", help="Spustí inkrementální indexaci fotek a videí na 1 FPS")
    p_idx.add_argument("--archive", default=None, help="Cesta ke kořenové složce archivu (přísně READ-ONLY)")
    p_idx.add_argument("--limit", type=int, default=None, help="Omezit počet nových souborů v jednom běhu")
    p_idx.add_argument("--batch-size", type=int, default=None, help="Velikost GPU dávky pro SigLIP 2")
    p_idx.add_argument("--cpu-workers", type=int, default=None, help="Počet CPU pracovních vláken (výchozí 6)")
    p_idx.add_argument("--phased", action="store_true", help="Fázový režim GPU s průběžným uvolňováním VRAM cache")
    p_idx.add_argument("--no-ocr", action="store_true", help="Přeskočit RapidOCR")
    p_idx.add_argument("--no-faces", action="store_true", help="Přeskočit detekci obličejů (InsightFace)")
    p_idx.add_argument("--no-objects", action="store_true", help="Přeskočit detekci objektů (YOLO11m)")
    p_idx.add_argument("--reindex-errors", action="store_true", help="Zkusit znovu soubory s předchozí chybou")
    p_idx.add_argument("--with-post", action="store_true", help="Po indexaci rovnou spustit cluster-faces i find-duplicates")
    p_idx.add_argument("--mock-ai", action="store_true", help="Deterministický mock AI režim pro testy bez GPU vah")
    p_idx.add_argument("--quiet", action="store_true", help="Skrýt tqdm progress bar")
    p_idx.set_defaults(func=cmd_index)

    p_cls = sub.add_parser("cluster-faces", help="Shlukne detekované obličeje do osob (zachovává pojmenované)")
    p_cls.add_argument("--eps", type=float, default=None, help="Kosinový práh vzdálenosti DBSCAN (výchozí 0.42)")
    p_cls.add_argument("--min-samples", type=int, default=None, help="Min. počet obličejů pro novou osobu (výchozí 2)")
    p_cls.add_argument("--reset", action="store_true", help="Znovu seskupit nepojmenované osoby")
    p_cls.add_argument("--reset-all", action="store_true", help="Smazat všechny shluky včetně pojmenovaných a seskupit znovu")
    p_cls.set_defaults(func=cmd_cluster_faces)

    p_dup = sub.add_parser("find-duplicates", help="Detekuje duplicitní fotky (přísně READ-ONLY, bez mazání)")
    p_dup.add_argument("--no-hash", action="store_true", help="Porovnávat jen velikost a metadata bez částečného BLAKE2b hashe")
    p_dup.set_defaults(func=cmd_find_duplicates)

    p_hl = sub.add_parser("hardlink-check", help="Spočítá úsporu propojením duplicit pevnými odkazy (jen kontrola, nic nemění)")
    p_hl.set_defaults(func=cmd_hardlink_check)

    p_exp = sub.add_parser("export-txt", help="Vyexportuje čitelný textový nebo CSV rejstřík celého archivu")
    p_exp.add_argument("--output", "-o", default=None, help="Cesta výstupního souboru")
    p_exp.add_argument("--format", "-f", choices=["txt", "csv"], default="txt", help="Formát výstupu (txt nebo csv)")
    p_exp.set_defaults(func=cmd_export_txt)

    p_srv = sub.add_parser("serve", help="Spustí lokální FastAPI webové rozhraní Findex")
    p_srv.add_argument("--host", default=None, help="Host adresa (výchozí 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=None, help="Port (výchozí 8765)")
    p_srv.add_argument("--open-browser", action="store_true", help="Automaticky otevřít prohlížeč po startu")
    p_srv.add_argument("--restart", action="store_true", help="Vynutit restart už běžící instance Findexu")
    p_srv.add_argument("--mock-ai", action="store_true", help="Použít testovací mock AI enkodér")
    p_srv.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser("mcp", help="MCP server (stdio) pro AI agenty — Claude Code, Antigravity…")
    p_mcp.add_argument("--no-autostart", action="store_true", help="Nespouštět Findex, když neběží")
    p_mcp.set_defaults(func=cmd_mcp)

    p_mset = sub.add_parser("mcp-setup", help="Zaregistruje Findex MCP v Claude Code a Antigravity")
    p_mset.add_argument("--print-only", action="store_true", help="Jen vypsat nastavení")
    p_mset.set_defaults(func=cmd_mcp_setup)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
