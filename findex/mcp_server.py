"""
Findex MCP server — připojí Findex k AI agentům (Claude Code, Antigravity, Claude Desktop, Cursor…).

Agent si přes něj prochází archiv, hledá záběry, prohlíží si snímky, skládá je do projektu střihu,
kouká na storyboard a nechá vyrenderovat náhledové video. Všechno jde přes běžící Findex
(http://127.0.0.1:8765) — stejná data, stejné projekty jako v záložce Střih. Originály se jen čtou.

Spuštění (stdio, MCP 2024-11-05 a novější, bez dalších závislostí):

    .venv\\Scripts\\python.exe -m findex.mcp_server

Proměnné prostředí:
    FINDEX_URL              adresa Findexu (výchozí z config.json, jinak http://127.0.0.1:8765)
    FINDEX_MCP_AUTOSTART=0  nespouštět Findex automaticky, když neběží
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from findex import __version__

logger = logging.getLogger("findex.mcp")

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INSTRUCTIONS = """\
Findex je lokální AI katalog fotek a videí uživatele (často obrovský externí disk). Uživatel mluví česky.
Typický postup při střihu:
1. search_media (view="shots") — najdi relevantní záběry; vrací media_id a navržené in/out v sekundách
   a mřížku náhledů s čísly [n].
2. view_media — prohlédni si průběh konkrétního záběru (přesné snímky z originálu), ověř, že sedí.
   get_media — popis, přepis řeči, scény, osoby a objekty ve videu (pro výběr přesného místa).
3. create_project / add_clips — slož záběry do projektu (stejné projekty vidí uživatel v záložce Střih).
4. view_project — storyboard celého střihu (snímky ze začátku/středu/konce každého záběru); dolaď
   update_clip / reorder_clips / remove_clip.
5. render_preview — náhledové MP4 pro uživatele; export_project — XML pro Premiere Pro / DaVinci Resolve.
Užitečné navíc:
- describe_shots — v jednom volání popis mnoha záběrů (typ záběru detail/celek/dron, kvalita a vady,
  míra děje, kdo a co je vidět, řeč, zvuky, nejlepší moment). Ideální na výběr mezi kandidáty.
- highlights — nejlepší momenty videa; search_media s usable_only=true skryje rozmazané/roztřesené
  záběry, sound="potlesk" najde místa podle zvuku, event_id / collection_id hledá v akci / kolekci.
- set_music + fit_to_beats — hudba pod střih a střihy přesně na beaty; undo / redo vrací změny.
- list_events, list_collections, get_collection — akce (výlety, oslavy) a uživatelovy kolekce
  (oblíbené, B-roll); add_to_collection ukládá dobré záběry na později.
Časy jsou vždy v sekundách od začátku souboru. Nic se nemaže ani nepřepisuje na disku s archivem.
"""


class FindexError(Exception):
    """Chyba z Findex API, kterou má agent vidět jako text."""


# --- HTTP klient na běžící Findex ---


Requester = Callable[[str, str, Optional[Dict[str, Any]], Optional[Any], float], Tuple[int, str, bytes]]


def _urllib_request(method: str, url: str, params: Optional[Dict[str, Any]], body: Optional[Any],
                    timeout: float) -> Tuple[int, str, bytes]:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = None
    headers = {"Accept": "application/json, image/jpeg"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — jen localhost
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", "") if exc.headers else "", exc.read() or b""


def default_base_url() -> str:
    env = os.environ.get("FINDEX_URL", "").strip()
    if env:
        return env.rstrip("/")
    host, port = "127.0.0.1", 8765
    try:
        from findex.config import FindexConfig

        cfg = FindexConfig.load()
        host = cfg.host if cfg.host not in ("0.0.0.0", "", "::") else "127.0.0.1"
        port = int(cfg.port)
    except Exception:  # noqa: BLE001 — MCP musí naběhnout i s rozbitým configem
        pass
    return f"http://{host}:{port}"


class FindexClient:
    def __init__(self, base_url: Optional[str] = None, requester: Optional[Requester] = None,
                 autostart: Optional[bool] = None) -> None:
        self.base_url = (base_url or default_base_url()).rstrip("/")
        self._requester = requester
        if autostart is None:
            autostart = os.environ.get("FINDEX_MCP_AUTOSTART", "1").strip() not in ("0", "false", "no")
        self.autostart = bool(autostart) and requester is None
        self._started = False

    def _raw(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, body: Optional[Any] = None,
             timeout: float = 120.0) -> Tuple[str, bytes]:
        clean = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        for k, v in list(clean.items()):
            if isinstance(v, bool):
                clean[k] = "true" if v else "false"
        if self._requester is not None:
            status, ctype, data = self._requester(method, path, clean, body, timeout)
        else:
            try:
                status, ctype, data = _urllib_request(method, self.base_url + path, clean, body, timeout)
            except (urllib.error.URLError, ConnectionError, OSError) as exc:
                if not self._ensure_running():
                    raise FindexError(
                        f"Findex neběží na {self.base_url} ({exc}). Spusťte Findex ikonou na ploše "
                        "(nebo run.bat) a zkuste to znovu."
                    ) from exc
                status, ctype, data = _urllib_request(method, self.base_url + path, clean, body, timeout)
        if status >= 400:
            detail = ""
            try:
                detail = json.loads(data.decode("utf-8")).get("detail", "")
            except Exception:  # noqa: BLE001
                detail = data[:300].decode("utf-8", "replace")
            raise FindexError(f"Findex vrátil chybu {status}: {detail or 'neznámá chyba'}")
        return ctype, data

    def json(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, body: Optional[Any] = None,
             timeout: float = 120.0) -> Any:
        _ctype, data = self._raw(method, path, params, body, timeout)
        return json.loads(data.decode("utf-8")) if data else {}

    def image(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, body: Optional[Any] = None,
              timeout: float = 180.0) -> bytes:
        _ctype, data = self._raw(method, path, params, body, timeout)
        return data

    def _ensure_running(self) -> bool:
        """Když Findex neběží, spustí ho na pozadí (jednou) a počká, až odpoví."""
        if not self.autostart or self._started:
            return self._started and self._ping()
        self._started = True
        logger.info("Findex neběží — spouštím ho (%s)", self.base_url)
        port = urllib.parse.urlparse(self.base_url).port or 8765
        cmd = [sys.executable, "-m", "findex.cli", "serve", "--port", str(port)]
        # Server nesmí zdědit stdout MCP spojení (rozbil by protokol) → výstup do logu, běží na pozadí
        log: Any = subprocess.DEVNULL
        try:
            (PROJECT_ROOT / "data").mkdir(exist_ok=True)
            log = open(PROJECT_ROOT / "data" / "mcp_findex_server.log", "ab")  # noqa: SIM115
        except OSError:
            pass
        kwargs: Dict[str, Any] = {"cwd": str(PROJECT_ROOT), "stdin": subprocess.DEVNULL, "stdout": log, "stderr": log}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            subprocess.Popen(cmd, **kwargs)  # noqa: S603
        except Exception as exc:  # noqa: BLE001
            logger.warning("Findex se nepodařilo spustit: %s", exc)
            return False
        finally:
            if log is not subprocess.DEVNULL:
                log.close()
        deadline = time.time() + 150
        while time.time() < deadline:
            if self._ping():
                return True
            time.sleep(1.0)
        return False

    def _ping(self) -> bool:
        try:
            status, _c, _d = _urllib_request("GET", self.base_url + "/api/status", None, None, 3.0)
            return status < 500
        except Exception:  # noqa: BLE001
            return False


# --- Formátování výstupů pro agenta ---


def tc(sec: Any) -> str:
    try:
        s = max(0.0, float(sec))
    except (TypeError, ValueError):
        return "?"
    m, s = divmod(s, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m:02d}:{s:04.1f}"


def plural(n: int, one: str, few: str, many: str) -> str:
    word = one if n == 1 else few if 2 <= n <= 4 else many
    return f"{n} {word}"


def clips_cz(n: int) -> str:
    return plural(n, "záběr", "záběry", "záběrů")


def _secs(v: Any) -> str:
    try:
        return f"{float(v):.2f} s"
    except (TypeError, ValueError):
        return "?"


def _media_path(item: Dict[str, Any]) -> str:
    alias = item.get("source_alias") or ""
    return f"{alias}: {item.get('rel_path')}" if alias else str(item.get("rel_path"))


def _tech(item: Dict[str, Any]) -> str:
    parts = [str(item.get("media_type") or "")]
    if item.get("media_type") == "video" and item.get("duration_sec") is not None:
        parts.append(f"délka {tc(item['duration_sec'])} ({float(item['duration_sec']):.1f} s)")
    if item.get("width") and item.get("height"):
        w, h = int(item["width"]), int(item["height"])
        parts.append(f"{w}×{h} " + ("na výšku" if h > w else "na šířku" if w > h else "čtverec"))
    if item.get("fps"):
        parts.append(f"{float(item['fps']):.2f} fps".replace(".00 ", " "))
    if item.get("taken_at"):
        parts.append(str(item["taken_at"])[:16].replace("T", " "))
    if item.get("location"):
        parts.append(str(item["location"]))
    return " · ".join(p for p in parts if p)


def format_search_item(n: int, it: Dict[str, Any]) -> str:
    lines = [f"[{n}] media_id={it['id']} · {_tech(it)}", f"    soubor: {_media_path(it)}"]
    shot = it.get("shot") or it.get("matched_segment")
    if shot and it.get("media_type") == "video":
        whole = " (celé video, nic konkrétního nenalezeno)" if shot.get("whole") else ""
        if shot.get("highlight"):
            whole = f" (nejlepší moment videa: {shot['highlight']})"
        lines.append(
            f"    záběr: in_sec={shot.get('in_sec', shot.get('start_sec'))} out_sec={shot.get('out_sec', shot.get('end_sec'))}"
            f" · nejlepší místo {_secs(shot.get('best_timestamp_sec'))}{whole}"
        )
        others = [s for s in (it.get("matched_segments") or []) if s is not shot][1:4]
        if others and not it.get("shot"):
            lines.append("    další úseky: " + ", ".join(s.get("time_range", "") for s in others))
    extras = []
    if it.get("score") is not None:
        extras.append(f"skóre {it['score']}")
    if it.get("match_reasons"):
        extras.append("shoda: " + ", ".join(it["match_reasons"][:4]))
    q = (shot or {}).get("quality") or it.get("quality")
    if q and q.get("score") is not None:
        extras.append(f"kvalita {float(q['score']):.2f}" + (f" ({', '.join(q.get('flag_labels') or [])})" if q.get("flag_labels") else ""))
    if (it.get("quality") or {}).get("shot_type"):
        extras.append(f"typ: {it['quality']['shot_type']}")
    if extras:
        lines.append("    " + " · ".join(extras))
    who = [p.get("name") for p in (it.get("persons") or []) if p.get("name")]
    objs = [o if isinstance(o, str) else (o.get("label_cs") or o.get("label_en") or "") for o in (it.get("objects") or [])]
    if who or objs:
        lines.append("    " + " · ".join(x for x in (
            ("osoby: " + ", ".join(who[:5])) if who else "",
            ("objekty: " + ", ".join(o for o in objs[:8] if o)) if objs else "",
        ) if x))
    if it.get("ocr_snippet"):
        lines.append(f"    text v obraze: {it['ocr_snippet'][:100]}")
    return "\n".join(lines)


def format_project(p: Dict[str, Any]) -> str:
    lines = [f"Projekt id={p['id']} „{p['name']}“ — {clips_cz(len(p['items']))}, celkem {tc(p.get('total_sec') or 0)}"]
    pos = 0.0
    for n, it in enumerate(p["items"], start=1):
        note = f" · pozn.: {it['note']}" if it.get("note") else ""
        lines.append(
            f"{n:>2}. item_id={it['id']} · na ose {tc(pos)}–{tc(pos + it['length_sec'])} · media_id={it['media_id']}"
            f" {it['filename']} · in {_secs(it['in_sec'])} → out {_secs(it['out_sec'])} ({it['length_sec']:.2f} s){note}"
        )
        pos += float(it["length_sec"])
    if not p["items"]:
        lines.append("(zatím prázdný — přidej záběry přes add_clips)")
    mus = p.get("music")
    if mus:
        an = mus.get("analysis") or {}
        mode = {"music": "jen hudba", "mix": "hudba + zvuk záběrů", "original": "jen zvuk záběrů"}.get(mus.get("audio_mode"), "")
        lines.append(f"Hudba: {mus.get('name')} · {an.get('tempo', '?')} BPM · délka {tc(an.get('duration') or 0)} · "
                     f"začíná od {_secs(mus.get('offset_sec'))} · {mode}")
    hist = p.get("history") or {}
    if (hist.get("undo") or {}).get("count"):
        lines.append(f"Zpět (undo) jde: „{hist['undo']['label']}“ (+{hist['undo']['count'] - 1} starších)")
    return "\n".join(lines)


def format_media_detail(d: Dict[str, Any], max_lines: int = 60) -> str:
    lines = [f"media_id={d['id']} · {_tech(d)}", f"soubor: {_media_path(d)} ({d.get('file_size_human', '')})"]
    lines.append("disk připojen: " + ("ano" if d.get("hdd_connected") else "ne (snímky jen z náhledů 1×/s)"))
    if d.get("camera_model"):
        lines.append(f"kamera: {' '.join(x for x in (d.get('camera_make'), d.get('camera_model')) if x)}")
    ai = d.get("ai") or {}
    if ai.get("caption"):
        lines.append(f"AI popis: {ai['caption']}")
    if d.get("persons"):
        lines.append("osoby: " + ", ".join(
            f"{p['name']} ({tc(p['first_sec'])}–{tc(p['last_sec'])})" if p.get("first_sec") is not None else p["name"]
            for p in d["persons"][:10]))
    if d.get("objects"):
        lines.append("objekty: " + ", ".join(f"{o['label_cs']}×{o['occurrences']}" for o in d["objects"][:15]))
    if d.get("ocr_text"):
        lines.append(f"text v obraze: {d['ocr_text'][:200]}")
    an = d.get("analysis")
    if an:
        lines.append(
            f"kvalita {float(an['quality'] or 0):.2f} ({'použitelné' if an.get('usable') else 'slabší'})"
            + (f" · vady: {', '.join(an['flag_labels'])}" if an.get("flag_labels") else "")
            + (f" · typ záběru: {an['shot_type']}" if an.get("shot_type") else "")
            + (f" · děj {float(an['activity']):.2f}" if an.get("activity") is not None else ""))
        if an.get("highlights"):
            lines.append("nejlepší momenty: " + "; ".join(
                f"{tc(h['in_sec'])}–{tc(h['out_sec'])} ({h.get('reason', '')})" for h in an["highlights"][:5]))
        if an.get("sounds"):
            lines.append("zvuky: " + "; ".join(
                f"{tc(sd['start_sec'])}–{tc(sd['end_sec'])} {', '.join(sd['labels'])}" for sd in an["sounds"][:12]))
    if d.get("event"):
        lines.append(f"akce: event_id={d['event']['id']} „{d['event']['name']}“")
    if d.get("collections"):
        lines.append("v kolekcích: " + ", ".join(f"„{c_['name']}“ (id={c_['collection_id']})" for c_ in d["collections"]))
    budget = max_lines
    scenes = ai.get("scenes") or []
    if scenes:
        lines.append("Popisy scén (AI):")
        for sc in scenes[: budget // 3]:
            lines.append(f"  {tc(sc['timestamp_sec'])}: {sc.get('caption') or ''}")
    timeline = d.get("timeline") or []
    if timeline:
        lines.append("Scény (změny obrazu) s objekty/osobami:")
        for sc in timeline[: budget // 3]:
            bits = [b for b in (", ".join(sc.get("persons") or []), ", ".join(sc.get("objects") or [])[:120],
                                (sc.get("ocr_text") or "")[:60]) if b]
            lines.append(f"  {tc(sc['start_sec'])}–{tc(sc['end_sec'])}" + (f": {' · '.join(bits)}" if bits else ""))
        if len(timeline) > budget // 3:
            lines.append(f"  … a dalších {len(timeline) - budget // 3} scén")
    transcript = ai.get("transcript") or []
    if transcript:
        lines.append("Přepis řeči:")
        for seg in transcript[: budget // 3]:
            lines.append(f"  {tc(seg.get('start', 0))}–{tc(seg.get('end', 0))}: {str(seg.get('text', '')).strip()}")
        if len(transcript) > budget // 3:
            lines.append(f"  … a dalších {len(transcript) - budget // 3} úseků")
    return "\n".join(lines)


# --- Nástroje ---


def _text(s: str) -> Dict[str, Any]:
    return {"type": "text", "text": s}


def _image(data: bytes) -> Dict[str, Any]:
    return {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": "image/jpeg"}


NUM = {"type": "number"}
INT = {"type": "integer"}
STR = {"type": "string"}
BOOL = {"type": "boolean"}

SEARCH_FILTERS: Dict[str, Any] = {
    "media_type": {"type": "string", "enum": ["video", "photo", "all"],
                   "description": "Typ médií. Pro view='shots' se vždy hledá jen ve videích."},
    "date_from": {"type": "string", "description": "Od data YYYY-MM-DD"},
    "date_to": {"type": "string", "description": "Do data YYYY-MM-DD"},
    "location": {"type": "string", "description": "Město / země (např. 'Praha')"},
    "persons": {"type": "array", "items": STR, "description": "Jména pojmenovaných osob (musí být všechny v záběru)"},
    "objects": {"type": "array", "items": STR, "description": "Detekované objekty, např. ['pes', 'auto'] (CZ nebo EN)"},
    "folder": {"type": "string", "description": "Část cesty ke složce"},
    "orientation": {"type": "string", "enum": ["landscape", "portrait", "square"]},
    "min_resolution": {"type": "integer", "description": "Min. delší strana v px (1920 = Full HD, 3840 = 4K)"},
    "min_fps": {"type": "number", "description": "Min. snímková frekvence (50+ = zpomalovačky)"},
    "min_duration": {"type": "number", "description": "Min. délka videa v sekundách"},
    "max_duration": {"type": "number", "description": "Max. délka videa v sekundách"},
    "usable_only": {"type": "boolean", "description": "Skrýt rozmazané / roztřesené / nekvalitní záběry"},
    "sound": {"type": "string", "description": "Jen místa s tímto zvukem: potlesk, smích, motor, řeč, hudba, dav, "
                                                "výbuch, ptáci, pes… nebo volný popis"},
    "shot_type": {"type": "string", "enum": ["detail", "blízký záběr", "polocelek", "celek", "letecký (dron)"]},
    "event_id": {"type": "integer", "description": "Jen z jedné akce (viz list_events)"},
    "collection_id": {"type": "integer", "description": "Jen z jedné kolekce (viz list_collections)"},
}


class FindexMCP:
    def __init__(self, client: FindexClient) -> None:
        self.client = client
        self.tools: Dict[str, Tuple[str, Dict[str, Any], Callable[[Dict[str, Any]], List[Dict[str, Any]]]]] = {}
        self._register()

    # --- registrace ---

    def tool(self, name: str, description: str, properties: Dict[str, Any], required: Optional[List[str]] = None):
        schema = {"type": "object", "properties": properties, "additionalProperties": False}
        if required:
            schema["required"] = required

        def deco(fn: Callable[[Dict[str, Any]], List[Dict[str, Any]]]):
            self.tools[name] = (description, schema, fn)
            return fn

        return deco

    def _register(self) -> None:  # noqa: C901 — přehledný seznam nástrojů
        c = self.client

        @self.tool("findex_status", "Stav Findexu: připojené disky/složky, počty fotek a videí, projekty střihu, pojmenované osoby.", {})
        def status(_a: Dict[str, Any]) -> List[Dict[str, Any]]:
            st = c.json("GET", "/api/status")
            lines = [f"Findex {st.get('version', '')} na {c.base_url}"]
            stats = st.get("stats") or {}
            if stats:
                hours = float(stats.get("total_video_sec") or 0) / 3600
                lines.append(
                    f"Index: videa {stats.get('videos', 0)} ({hours:.1f} h) · fotky {stats.get('photos', 0)} · "
                    f"pojmenované osoby {stats.get('named_persons', 0)} · naposledy indexováno {stats.get('last_indexed_at') or '—'}"
                )
            for s in st.get("sources") or []:
                lines.append(
                    f"Zdroj #{s.get('id')} {s.get('alias') or ''}: {s.get('resolved_path') or s.get('root') or ''} — "
                    + ("připojen" if s.get("connected") else "ODPOJEN")
                    + f" · videa {s.get('videos', 0)}, fotky {s.get('photos', 0)}, {s.get('size_human', '')}"
                )
            projects = c.json("GET", "/api/projects").get("projects") or []
            lines.append(f"Projekty střihu ({len(projects)}): " + ("; ".join(
                f"id={p['id']} „{p['name']}“ {clips_cz(p['item_count'])} {tc(p['total_sec'])}" for p in projects[:15]) or "žádné"))
            persons = [p for p in (c.json("GET", "/api/persons").get("persons") or []) if p.get("is_named")]
            if persons:
                lines.append("Pojmenované osoby: " + ", ".join(p["name"] for p in persons[:40]))
            return [_text("\n".join(lines))]

        @self.tool(
            "search_media",
            "Hledá v archivu podle popisu přirozeným jazykem (česky i anglicky; vizuální AI + popisy + přepisy řeči + "
            "objekty + osoby + text v obraze). view='shots' (výchozí) vrací jednotlivé záběry z videí s navrženými "
            "in_sec/out_sec pro střih; view='files' vrací celé soubory (i fotky). Výsledek obsahuje očíslovanou "
            "mřížku náhledů [n].",
            {
                "query": {"type": "string", "description": "Co hledat, např. 'západ slunce nad mořem', 'pes skáče do vody'"},
                "view": {"type": "string", "enum": ["shots", "files"]},
                **SEARCH_FILTERS,
                "sort": {"type": "string", "enum": ["relevance", "newest", "oldest", "largest"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Počet výsledků (výchozí 12)"},
                "offset": {"type": "integer", "minimum": 0},
                "thumbnails": {"type": "boolean", "description": "Přidat mřížku náhledů (výchozí true)"},
            },
        )
        def search(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            view = a.get("view") or "shots"
            params = self._filter_params(a)
            params.update({
                "q": a.get("query") or "",
                "view": view,
                "media_type": "video" if view == "shots" else (a.get("media_type") or "all"),
                "sort": a.get("sort") or "relevance",
                "limit": min(int(a.get("limit") or 12), 50),
                "offset": int(a.get("offset") or 0),
            })
            res = c.json("GET", "/api/search", params, timeout=300)
            return self._results_output(res, f"Hledání „{params['q']}“", a.get("thumbnails", True))

        @self.tool(
            "similar_shots",
            "Najde vizuálně podobné záběry/fotky k danému médiu (u videa k místu v čase t). Hodí se na "
            "'další záběry jako tenhle' nebo na navazující záběry stejné scény z jiných souborů.",
            {
                "media_id": INT,
                "t": {"type": "number", "description": "Čas ve videu v sekundách (u fotky vynech)"},
                "view": {"type": "string", "enum": ["shots", "files"]},
                "media_type": SEARCH_FILTERS["media_type"],
                "orientation": SEARCH_FILTERS["orientation"],
                "min_resolution": SEARCH_FILTERS["min_resolution"],
                "min_fps": SEARCH_FILTERS["min_fps"],
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "thumbnails": BOOL,
            },
            ["media_id"],
        )
        def similar(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            view = a.get("view") or "shots"
            params = {
                "media_id": int(a["media_id"]),
                "t": a.get("t"),
                "view": view,
                "media_type": "video" if view == "shots" else (a.get("media_type") or "all"),
                "orientation": a.get("orientation"),
                "min_resolution": a.get("min_resolution"),
                "min_fps": a.get("min_fps"),
                "limit": min(int(a.get("limit") or 12), 50),
            }
            res = c.json("GET", "/api/similar", params, timeout=300)
            ref = f"Podobné k media_id={a['media_id']}" + (f" v {tc(a['t'])}" if a.get("t") is not None else "")
            return self._results_output(res, ref, a.get("thumbnails", True))

        @self.tool(
            "get_media",
            "Detail jedné fotky/videa: cesta, technické údaje, AI popis, popisy scén, přepis řeči s časy, "
            "osoby a objekty po scénách. Použij k výběru přesného in/out.",
            {"media_id": INT},
            ["media_id"],
        )
        def media(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            d = c.json("GET", f"/api/media/{int(a['media_id'])}")
            return [_text(format_media_detail(d))]

        @self.tool(
            "view_media",
            "Ukáže, jak záběr vypadá: přesné snímky z originálu. S 'end' a 'count' > 1 vrátí mřížku snímků "
            "rovnoměrně mezi start a end (průběh záběru); jinak jeden větší snímek v čase 'start'.",
            {
                "media_id": INT,
                "start": {"type": "number", "description": "Čas v sekundách (výchozí 0)"},
                "end": {"type": "number", "description": "Konec úseku v sekundách (pro mřížku)"},
                "count": {"type": "integer", "minimum": 1, "maximum": 24, "description": "Počet snímků (výchozí 6 s 'end', jinak 1)"},
                "width": {"type": "integer", "minimum": 96, "maximum": 1280, "description": "Šířka snímku v px"},
            },
            ["media_id"],
        )
        def view(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            mid = int(a["media_id"])
            start = float(a.get("start") or 0.0)
            end = a.get("end")
            count = int(a.get("count") or (6 if end is not None else 1))
            if count <= 1:
                img = c.image("GET", f"/api/media/{mid}/frame.jpg", {"t": start, "w": int(a.get("width") or 768)})
                return [_text(f"media_id={mid} snímek v {tc(start)} ({start:.2f} s)"), _image(img)]
            w = int(a.get("width") or 320)
            img = c.image("GET", f"/api/media/{mid}/sheet.jpg", {
                "start": start, "end": end, "count": count, "cols": 3 if count <= 9 else 4, "w": min(w, 640)})
            return [_text(f"media_id={mid}: {count} snímků mezi {tc(start)} a {tc(end) if end is not None else 'koncem'}"),
                    _image(img)]

        @self.tool("list_projects", "Seznam projektů střihu (id, název, počet záběrů, délka).", {})
        def projects(_a: Dict[str, Any]) -> List[Dict[str, Any]]:
            ps = c.json("GET", "/api/projects").get("projects") or []
            if not ps:
                return [_text("Žádné projekty — založ nový přes create_project.")]
            return [_text("\n".join(
                f"id={p['id']} „{p['name']}“ · {clips_cz(p['item_count'])} · {tc(p['total_sec'])} · upraveno {p['updated_at'][:16]}"
                for p in ps))]

        @self.tool("get_project", "Časová osa projektu: pořadí záběrů, item_id, media_id, in/out, délky a pozice na ose.",
                   {"project_id": INT}, ["project_id"])
        def project(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            return [_text(format_project(c.json("GET", f"/api/projects/{int(a['project_id'])}")["project"]))]

        @self.tool("create_project", "Založí nový projekt střihu. Uživatel ho hned uvidí v záložce Střih.",
                   {"name": STR}, ["name"])
        def create(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            p = c.json("POST", "/api/projects", body={"name": str(a["name"])})["project"]
            return [_text(f"Založen projekt id={p['id']} „{p['name']}“.")]

        @self.tool("rename_project", "Přejmenuje projekt střihu.", {"project_id": INT, "name": STR}, ["project_id", "name"])
        def rename(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            p = c.json("PATCH", f"/api/projects/{int(a['project_id'])}", body={"name": str(a["name"])})["project"]
            return [_text(f"Projekt id={p['id']} se teď jmenuje „{p['name']}“.")]

        @self.tool(
            "add_clips",
            "Přidá záběry do projektu (na konec, nebo na pozici insert_at). Každý záběr: media_id, in_sec, out_sec "
            "(sekundy v souboru; vynech = celé video, fotka = 3 s), volitelně note. Vrací novou časovou osu.",
            {
                "project_id": INT,
                "clips": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {"media_id": INT, "in_sec": NUM, "out_sec": NUM, "note": STR},
                        "required": ["media_id"],
                        "additionalProperties": False,
                    },
                },
                "insert_at": {"type": "integer", "minimum": 0, "description": "Pozice od 0 (0 = na začátek)"},
            },
            ["project_id", "clips"],
        )
        def add(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            pid = int(a["project_id"])
            res = c.json("POST", f"/api/projects/{pid}/items", body={"items": a["clips"]})
            proj = res["project"]
            if a.get("insert_at") is not None and res.get("added"):
                added = [int(i) for i in res["added"]]
                rest = [it["id"] for it in proj["items"] if it["id"] not in added]
                at = max(0, min(int(a["insert_at"]), len(rest)))
                proj = c.json("POST", f"/api/projects/{pid}/reorder", body={"item_ids": rest[:at] + added + rest[at:]})["project"]
            skipped = len(a["clips"]) - len(res.get("added") or [])
            note = f"\n(Vynecháno: {clips_cz(skipped)} — neznámé media_id.)" if skipped else ""
            return [_text(f"Přidáno: {clips_cz(len(res.get('added') or []))}.{note}\n\n" + format_project(proj))]

        @self.tool("update_clip", "Změní in/out (sekundy v souboru) nebo poznámku záběru v projektu.",
                   {"item_id": INT, "in_sec": NUM, "out_sec": NUM, "note": STR}, ["item_id"])
        def update(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            body = {k: a[k] for k in ("in_sec", "out_sec", "note") if k in a}
            c.json("PATCH", f"/api/clip-items/{int(a['item_id'])}", body=body)
            return [_text(f"Záběr item_id={a['item_id']} upraven.")]

        @self.tool("remove_clip", "Odebere záběr z projektu (originál na disku zůstává).", {"item_id": INT}, ["item_id"])
        def remove(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            c.json("DELETE", f"/api/clip-items/{int(a['item_id'])}")
            return [_text(f"Záběr item_id={a['item_id']} odebrán z projektu.")]

        @self.tool("reorder_clips", "Nastaví pořadí záběrů v projektu podle seznamu item_id (chybějící zůstanou na konci).",
                   {"project_id": INT, "item_ids": {"type": "array", "items": INT}}, ["project_id", "item_ids"])
        def reorder(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            proj = c.json("POST", f"/api/projects/{int(a['project_id'])}/reorder", body={"item_ids": a["item_ids"]})["project"]
            return [_text(format_project(proj))]

        @self.tool(
            "view_project",
            "Storyboard celého střihu: každý řádek = jeden záběr, snímky ze začátku/středu/konce (přesně podle in/out) "
            "+ časová osa. Použij po každé větší úpravě, ať vidíš, jak střih vypadá a jestli na sebe záběry navazují.",
            {
                "project_id": INT,
                "frames_per_clip": {"type": "integer", "minimum": 1, "maximum": 6, "description": "Výchozí 3"},
                "tile_width": {"type": "integer", "minimum": 96, "maximum": 480, "description": "Výchozí 240 px"},
            },
            ["project_id"],
        )
        def view_project(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            pid = int(a["project_id"])
            proj = c.json("GET", f"/api/projects/{pid}")["project"]
            out = [_text(format_project(proj))]
            if proj["items"]:
                out.append(_image(c.image("GET", f"/api/projects/{pid}/storyboard.jpg", {
                    "per_clip": int(a.get("frames_per_clip") or 3), "w": int(a.get("tile_width") or 240)}, timeout=600)))
            return out

        @self.tool(
            "render_preview",
            "Vyrenderuje náhledové MP4 celého střihu v nízkém rozlišení (záběry za sebou se zvukem) pro uživatele. "
            "Vrátí cestu k souboru a odkaz do prohlížeče. Může trvat desítky sekund.",
            {"project_id": INT, "height": {"type": "integer", "minimum": 144, "maximum": 1080, "description": "Výška v px (výchozí 360)"},
             "subtitles": {"type": "boolean", "description": "Titulky z přepisu řeči (výchozí false)"},
             "music": {"type": "boolean", "description": "Přimíchat hudbu projektu (výchozí true)"}},
            ["project_id"],
        )
        def preview(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            pid = int(a["project_id"])
            res = c.json("POST", f"/api/projects/{pid}/preview", {
                "height": int(a.get("height") or 360), "subtitles": bool(a.get("subtitles", False)),
                "music": bool(a.get("music", True)), "wait": True}, timeout=3600)
            lines = [f"Náhled hotový: {res['path']}",
                     f"Přehrát v prohlížeči: {c.base_url}{res['url']}",
                     f"{clips_cz(res['clips'])} · {tc(res['duration_sec'])} · {res['width']}×{res['height']}"
                     + (f" · hudba {res['music']}" if res.get("music") else "")
                     + (f" · titulky ({res['subtitles']})" if res.get("subtitles") else "")]
            if res.get("skipped"):
                lines.append("Vynecháno: " + "; ".join(res["skipped"]))
            return [_text("\n".join(lines))]

        @self.tool(
            "export_project",
            "Uloží projekt jako XML pro Adobe Premiere Pro / DaVinci Resolve (format='xml', odkazuje na originály "
            "i na hudbu; když je v záběrech řeč, uloží vedle i titulky .srt), CSV seznam záběrů nebo samotné titulky "
            "(srt / vtt). Vrátí cestu k souboru.",
            {"project_id": INT, "format": {"type": "string", "enum": ["xml", "csv", "srt", "vtt"]}},
            ["project_id"],
        )
        def export(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            res = c.json("POST", f"/api/projects/{int(a['project_id'])}/export", {"fmt": a.get("format") or "xml"})
            how = {"xml": "Premiere Pro: Soubor → Importovat; DaVinci Resolve: File → Import → Timeline.",
                   "csv": "Otevře Excel i Tabulky.",
                   "srt": "Titulky: v Premiere / DaVinci importovat na stopu titulků.",
                   "vtt": "Titulky pro web."}[res["format"]]
            extra = f"\nTitulky: {res['srt_path']} ({res['subtitles']})." if res.get("srt_path") else ""
            return [_text(f"Uloženo: {res['path']} ({clips_cz(res['items'])}). {how}{extra}")]

        @self.tool(
            "describe_shots",
            "Popis záběrů v jednom volání: typ záběru (detail / blízký / polocelek / celek / letecký-dron), kvalita "
            "a vady (rozmazané, roztřesené, tmavé…), míra děje, osoby a předměty v úseku, popis scény, řeč, "
            "rozpoznané zvuky a nejlepší moment uvnitř úseku. Buď 'shots' (media_id + in/out), nebo 'project_id' "
            "(popíše všechny záběry projektu).",
            {
                "shots": {"type": "array", "items": {"type": "object", "properties": {"media_id": INT, "in_sec": NUM, "out_sec": NUM},
                                                     "required": ["media_id"], "additionalProperties": False}},
                "project_id": INT,
            },
        )
        def describe(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            body: Dict[str, Any] = {"shots": a.get("shots") or []}
            if a.get("project_id") is not None:
                body["project_id"] = int(a["project_id"])
            res = c.json("POST", "/api/shots/describe", body=body, timeout=300)
            lines = []
            for n, d in enumerate(res["shots"], start=1):
                if d.get("error"):
                    lines.append(f"[{n}] media_id={d['media_id']}: {d['error']}")
                    continue
                where = f" {d['time_range']}" if d.get("time_range") else ""
                pos = f"#{d['position']} item_id={d['item_id']} · " if d.get("item_id") else ""
                lines.append(f"[{n}] {pos}media_id={d['media_id']} {d['filename']}{where}: {d['summary']}")
            if res.get("truncated"):
                lines.append("(popsáno prvních 60 záběrů)")
            return [_text("\n".join(lines))]

        @self.tool(
            "highlights",
            "Nejlepší momenty videa (ostré, stabilní, kde se něco děje, je slyšet nebo jsou vidět lidé) jako in/out "
            "připravené pro add_clips.",
            {"media_id": INT, "length": {"type": "number", "description": "Délka momentu v s (výchozí 4)"},
             "count": {"type": "integer", "minimum": 1, "maximum": 20}},
            ["media_id"],
        )
        def highlights(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            mid = int(a["media_id"])
            res = c.json("GET", f"/api/media/{mid}/highlights", {"length": float(a.get("length") or 4.0),
                                                                 "count": int(a.get("count") or 5)})
            if not res["highlights"]:
                return [_text(f"media_id={mid}: zatím neanalyzováno (analýza záběrů běží na pozadí po indexaci).")]
            return [_text(f"Nejlepší momenty media_id={mid}:\n" + "\n".join(
                f"  {n}. in_sec={h['in_sec']} out_sec={h['out_sec']} · skóre {h['score']} · {h['reason']}"
                for n, h in enumerate(res["highlights"], start=1)))]

        @self.tool(
            "set_music",
            "Nastaví hudbu pod střih (cesta k souboru mp3/wav/m4a… na počítači uživatele) a najde v ní tempo a beaty. "
            "audio_mode: 'music' = jen hudba, 'mix' = hudba + zvuk záběrů, 'original' = jen zvuk záběrů. "
            "offset_sec = od kterého místa skladby střih začíná. Bez 'path' jen změní offset/hlasitost/režim.",
            {"project_id": INT, "path": STR, "offset_sec": NUM, "volume": NUM,
             "audio_mode": {"type": "string", "enum": ["music", "mix", "original"]}},
            ["project_id"],
        )
        def set_music(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            pid = int(a["project_id"])
            body = {k: a[k] for k in ("path", "offset_sec", "volume", "audio_mode") if k in a}
            res = c.json("POST", f"/api/projects/{pid}/music", body=body, timeout=600)
            return [_text(format_project(res["project"]))]

        @self.tool(
            "fit_to_beats",
            "Upraví délky záběrů projektu tak, aby každý střih padl přesně na beat hudby (unit='bars' = jen na začátky "
            "taktů). beats_per_clip = pevný počet dob na záběr; bez něj se vybere nejbližší k původní délce. "
            "Jde vrátit přes undo.",
            {"project_id": INT, "beats_per_clip": {"type": "integer", "minimum": 1, "maximum": 64},
             "unit": {"type": "string", "enum": ["beats", "bars"]}},
            ["project_id"],
        )
        def fit(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            pid = int(a["project_id"])
            body: Dict[str, Any] = {"unit": a.get("unit") or "beats"}
            if a.get("beats_per_clip"):
                body["beats_per_clip"] = int(a["beats_per_clip"])
            res = c.json("POST", f"/api/projects/{pid}/fit-to-beats", body=body)
            f = res["fit"]
            note = (f"\nPozor: {clips_cz(f['clips_after_music_end'])} až za koncem hudby."
                    if f.get("clips_after_music_end") else "")
            return [_text(f"Střih do rytmu: {f['tempo']} BPM, doba {f['beat_sec']} s, celkem {tc(f['total_sec'])} "
                          f"(hudba {tc(max(0, f['music_sec']))}).{note}\n\n" + format_project(res["project"]))]

        @self.tool("undo", "Vrátí poslední změnu projektu (jako Ctrl+Z v aplikaci).", {"project_id": INT}, ["project_id"])
        def undo(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            res = c.json("POST", f"/api/projects/{int(a['project_id'])}/undo")
            return [_text(f"Vráceno: {res['undone']}\n\n" + format_project(res["project"]))]

        @self.tool("redo", "Zopakuje vrácenou změnu projektu (Ctrl+Y).", {"project_id": INT}, ["project_id"])
        def redo(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            res = c.json("POST", f"/api/projects/{int(a['project_id'])}/redo")
            return [_text(f"Zopakováno: {res['redone']}\n\n" + format_project(res["project"]))]

        @self.tool("list_events", "Akce (výlety, oslavy, starty…) — automaticky podle data a místa. event_id použij v search_media.",
                   {"query": {"type": "string", "description": "Filtrovat podle názvu / místa"}})
        def events(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            evs = c.json("GET", "/api/events", {"q": a.get("query") or "", "limit": 200})["events"]
            if not evs:
                return [_text("Žádné akce (potřebují fotky/videa s datem; počítají se po indexaci).")]
            return [_text("\n".join(
                f"event_id={e['id']} „{e['name']}“ · {e.get('date_range', '')} · videa {e['video_count']} "
                f"({tc(e.get('video_sec') or 0)}), fotky {e['photo_count']}" for e in evs))]

        @self.tool("list_collections", "Kolekce uživatele (oblíbené, B-roll, …) s počty položek.", {})
        def collections(_a: Dict[str, Any]) -> List[Dict[str, Any]]:
            cols = c.json("GET", "/api/collections")["collections"]
            saved = c.json("GET", "/api/saved-searches")["searches"]
            lines = [f"collection_id={x['id']} „{x['name']}“ · {x['item_count']} položek" + (f" · {x['note']}" if x.get("note") else "")
                     for x in cols] or ["Žádné kolekce."]
            if saved:
                lines.append("Uložená hledání: " + "; ".join(f"„{x['name']}“ {json.dumps(x['params'], ensure_ascii=False)}" for x in saved))
            return [_text("\n".join(lines))]

        @self.tool("get_collection", "Obsah kolekce: media_id, in/out a poznámky.", {"collection_id": INT}, ["collection_id"])
        def collection(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            col = c.json("GET", f"/api/collections/{int(a['collection_id'])}")["collection"]
            lines = [f"Kolekce „{col['name']}“ ({len(col['items'])} položek)"]
            for it in col["items"]:
                rng = f" in_sec={it['in_sec']} out_sec={it['out_sec']}" if it.get("in_sec") is not None else ""
                lines.append(f"  item_id={it['id']} media_id={it['media_id']} {it.get('filename', '')}{rng}"
                             + (f" · {it['note']}" if it.get("note") else ""))
            return [_text("\n".join(lines))]

        @self.tool(
            "add_to_collection",
            "Uloží záběry do kolekce (podle collection_id, nebo podle názvu — neexistující se založí).",
            {"collection_id": INT, "collection_name": STR,
             "items": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
                 "media_id": INT, "in_sec": NUM, "out_sec": NUM, "note": STR}, "required": ["media_id"], "additionalProperties": False}}},
            ["items"],
        )
        def add_to_collection(a: Dict[str, Any]) -> List[Dict[str, Any]]:
            cid = a.get("collection_id")
            if cid is None:
                name = str(a.get("collection_name") or "").strip()
                if not name:
                    raise FindexError("Zadej collection_id nebo collection_name.")
                cols = c.json("GET", "/api/collections")["collections"]
                hit = next((x for x in cols if x["name"].lower() == name.lower()), None)
                cid = hit["id"] if hit else c.json("POST", "/api/collections", body={"name": name})["collection"]["id"]
            res = c.json("POST", f"/api/collections/{int(cid)}/items", body={"items": a["items"]})
            col = res["collection"]
            return [_text(f"Přidáno do „{col['name']}“ (collection_id={col['id']}): {len(res['added'])}; "
                          f"celkem {len(col['items'])} položek.")]

    # --- pomocné ---

    def _filter_params(self, a: Dict[str, Any]) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for key in ("date_from", "date_to", "location", "folder", "orientation", "min_resolution", "min_fps",
                    "min_duration", "max_duration", "usable_only", "sound", "shot_type", "event_id", "collection_id"):
            if a.get(key) not in (None, ""):
                params[key] = a[key]
        if a.get("objects"):
            params["objects"] = ",".join(str(o) for o in a["objects"])
        if a.get("persons"):
            people = self.client.json("GET", "/api/persons").get("persons") or []
            ids, missing = [], []
            for name in a["persons"]:
                want = str(name).strip().lower()
                hit = next((p for p in people if str(p.get("name", "")).lower() == want), None) or \
                    next((p for p in people if want and want in str(p.get("name", "")).lower()), None)
                (ids.append(str(hit["id"])) if hit else missing.append(str(name)))
            if missing:
                raise FindexError("Neznámé osoby: " + ", ".join(missing) + ". Jména osob ukáže findex_status.")
            params["person_ids"] = ",".join(ids)
        return params

    def _results_output(self, res: Dict[str, Any], heading: str, thumbnails: Any) -> List[Dict[str, Any]]:
        items = res.get("items") or []
        offset = int(res.get("offset") or 0)
        head = f"{heading}: {plural(int(res.get('total', len(items)) or 0), 'výsledek', 'výsledky', 'výsledků')} (zobrazeno {offset + 1 if items else 0}–{offset + len(items)})."
        if not items:
            return [_text(head + "\nNic nenalezeno — zkus jiný popis nebo uvolni filtry.")]
        body = "\n".join(format_search_item(offset + n, it) for n, it in enumerate(items, start=1))
        out = [_text(head + "\n" + body)]
        if thumbnails is not False:
            tiles = []
            for n, it in enumerate(items, start=1):
                shot = it.get("shot") or it.get("matched_segment") or {}
                t = float(shot.get("best_timestamp_sec") or 0.0) if it.get("media_type") == "video" else 0.0
                tiles.append({"media_id": it["id"], "t": t,
                              "label": f"[{offset + n}] id={it['id']}" + (f" {tc(t)}" if it.get("media_type") == "video" else "")})
            try:
                out.append(_image(self.client.image("POST", "/api/sheet.jpg", body={
                    "tiles": tiles, "cols": 4, "tile_w": 256, "precise": False})))
            except FindexError as exc:
                out.append(_text(f"(Náhledy se nepodařilo vytvořit: {exc})"))
        return out

    # --- JSON-RPC ---

    def handle(self, msg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(None, -32600, "Invalid Request")
        method = msg.get("method")
        mid = msg.get("id")
        is_notification = "id" not in msg
        if method is None:  # odpověď klienta na náš požadavek — neposíláme žádné
            return None
        try:
            result = self._dispatch(str(method), msg.get("params") or {})
        except _RpcError as exc:
            return None if is_notification else _error(mid, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001
            logger.exception("MCP %s selhal", method)
            return None if is_notification else _error(mid, -32603, f"Internal error: {exc}")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            wanted = str(params.get("protocolVersion") or "")
            version = wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            return {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "findex", "title": "Findex — archiv fotek a videí", "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        if method.startswith("notifications/"):
            return {}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [
                {"name": name, "description": desc, "inputSchema": schema}
                for name, (desc, schema, _fn) in self.tools.items()
            ]}
        if method == "tools/call":
            name = str(params.get("name") or "")
            if name not in self.tools:
                raise _RpcError(-32602, f"Neznámý nástroj: {name}")
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                raise _RpcError(-32602, "arguments musí být objekt")
            missing = [k for k in self.tools[name][1].get("required", []) if k not in args]
            if missing:
                return {"content": [_text("Chybí parametry: " + ", ".join(missing))], "isError": True}
            try:
                content = self.tools[name][2](args)
            except FindexError as exc:
                return {"content": [_text(str(exc))], "isError": True}
            except (KeyError, TypeError, ValueError) as exc:
                return {"content": [_text(f"Neplatné parametry: {exc}")], "isError": True}
            return {"content": content, "isError": False}
        if method in ("resources/list", "prompts/list", "resources/templates/list"):
            key = {"resources/list": "resources", "prompts/list": "prompts"}.get(method, "resourceTemplates")
            return {key: []}
        raise _RpcError(-32601, f"Method not found: {method}")


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error(mid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def serve_stdio(server: FindexMCP, stdin: Any = None, stdout: Any = None) -> None:
    """Řádkový JSON-RPC přes stdin/stdout (MCP stdio transport)."""
    inp = stdin or sys.stdin.buffer
    out = stdout or sys.stdout.buffer

    def send(obj: Any) -> None:
        out.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        out.flush()

    for raw in iter(inp.readline, b""):
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8-sig"))
        except Exception:  # noqa: BLE001
            send(_error(None, -32700, "Parse error"))
            continue
        if isinstance(msg, list):
            replies = [r for r in (server.handle(m) for m in msg) if r is not None]
            if replies:
                send(replies)
            continue
        reply = server.handle(msg)
        if reply is not None:
            send(reply)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="findex-mcp", description="Findex MCP server (stdio) pro AI agenty")
    parser.add_argument("--url", default=None, help="Adresa běžícího Findexu (výchozí z config.json)")
    parser.add_argument("--no-autostart", action="store_true", help="Nespouštět Findex, když neběží")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="[findex-mcp] %(message)s")
    # stdout patří výhradně protokolu — cokoli jiného (print z knihoven) jde do stderr
    real_stdout = sys.stdout.buffer
    sys.stdout = sys.stderr
    client = FindexClient(args.url, autostart=False if args.no_autostart else None)
    logger.info("Findex MCP %s → %s", __version__, client.base_url)
    serve_stdio(FindexMCP(client), sys.stdin.buffer, real_stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
