"""
Diagnostika pro hlášení chyb: co se na serveru pokazilo, co bylo pomalé a v jakém stavu je Findex.

* ``install_logging(data_dir)`` — varování a chyby se ukládají do kruhového bufferu v paměti a do
  ``<data_dir>/logs/findex.log`` (2 × 2 MB), takže přežijí i pád serveru.
* ``DiagnosticsMiddleware`` — u každého požadavku na ``/api`` měří čas; zachytí nečekanou výjimku,
  zapíše ji i s tracebackem a vrátí JSON s čitelnou zprávou a ID chyby (místo holého „HTTP 500“).
* ``build_report(...)`` — jeden JSON soubor ke stažení: verze, systém, GPU, počty v databázi,
  stavy úloh, poslední chyby serveru i prohlížeče a konec logu.

Soubor zůstává na počítači uživatele; nic se nikam neodesílá.
"""

from __future__ import annotations

import collections
import json
import logging
import logging.handlers
import platform
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

logger = logging.getLogger("findex.diagnostics")

_MAX_EVENTS = 400
_SLOW_SEC = 4.0

_events: Deque[Dict[str, Any]] = collections.deque(maxlen=_MAX_EVENTS)
_slow: Deque[Dict[str, Any]] = collections.deque(maxlen=150)
_lock = threading.Lock()
_counters: Dict[str, int] = collections.Counter()
_in_flight: Dict[int, Dict[str, Any]] = {}
_log_file: Optional[Path] = None
_started_at = time.time()


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


class _RingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            item = {
                "time": _now(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage()[:2000],
            }
            if record.exc_info:
                item["traceback"] = "".join(traceback.format_exception(*record.exc_info))[-6000:]
            with _lock:
                _events.append(item)
        except Exception:  # noqa: BLE001 — logování nesmí nic shodit
            pass


def install_logging(data_dir: Path | str) -> Optional[Path]:
    """Napojí kruhový buffer a soubor s logem na kořenový logger (jen jednou za proces)."""
    global _log_file
    root = logging.getLogger()
    if not any(isinstance(h, _RingHandler) for h in root.handlers):
        h = _RingHandler(level=logging.WARNING)
        root.addHandler(h)
    if root.level == logging.NOTSET or root.level > logging.WARNING:
        root.setLevel(logging.WARNING)
    if _log_file is None:
        try:
            log_dir = Path(data_dir) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / "findex.log"
            fh = logging.handlers.RotatingFileHandler(path, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8", delay=True)
            fh.setLevel(logging.WARNING)
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            root.addHandler(fh)
            _log_file = path
        except OSError:
            _log_file = None
    return _log_file


def record_error(where: str, exc: BaseException, extra: Optional[Dict[str, Any]] = None) -> str:
    """Zapíše chybu (s tracebackem) a vrátí krátké ID, které uvidí uživatel."""
    err_id = uuid.uuid4().hex[:8]
    logger.error("[%s] %s: %s: %s %s", err_id, where, type(exc).__name__, exc, json.dumps(extra or {}, ensure_ascii=False),
                 exc_info=(type(exc), exc, exc.__traceback__))
    return err_id


class DiagnosticsMiddleware:
    """Čistý ASGI middleware: měří dobu požadavků na API a mění nečekané výjimky na čitelný JSON."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http" or not str(scope.get("path", "")).startswith("/api/"):
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path"))
        method = str(scope.get("method"))
        t0 = time.perf_counter()
        key = id(scope)
        with _lock:
            _in_flight[key] = {"method": method, "path": path, "since": _now(), "t0": t0}
        status_holder = {"status": 0, "started": False}

        async def send_wrapper(message: Dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status_holder["status"] = int(message.get("status", 0))
                status_holder["started"] = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:  # noqa: BLE001
            err_id = record_error(f"{method} {path}", exc)
            if status_holder["started"]:
                raise
            body = json.dumps(
                {"detail": f"Interní chyba serveru ({type(exc).__name__}: {str(exc)[:300]}) — ID chyby {err_id}. "
                           "Podrobnosti jsou v exportu diagnostiky.",
                 "error_id": err_id},
                ensure_ascii=False,
            ).encode("utf-8")
            await send({"type": "http.response.start", "status": 500,
                        "headers": [(b"content-type", b"application/json; charset=utf-8")]})
            await send({"type": "http.response.body", "body": body})
            status_holder["status"] = 500
        finally:
            dur = time.perf_counter() - t0
            with _lock:
                _in_flight.pop(key, None)
                _counters["requests"] += 1
                st = status_holder["status"]
                if st >= 500:
                    _counters["errors_5xx"] += 1
                elif st >= 400:
                    _counters["errors_4xx"] += 1
                if dur >= _SLOW_SEC or st >= 400:
                    _slow.append({"time": _now(), "method": method, "path": path, "status": st, "sec": round(dur, 2)})


def _package_versions() -> Dict[str, str]:
    from importlib import metadata

    out: Dict[str, str] = {}
    for name in ("fastapi", "uvicorn", "numpy", "torch", "transformers", "onnxruntime-gpu", "onnxruntime",
                 "insightface", "ultralytics", "scikit-learn", "pillow", "av", "opencv-python-headless"):
        try:
            out[name] = metadata.version(name)
        except Exception:  # noqa: BLE001
            continue
    return out


def _gpu_info() -> Dict[str, Any]:
    torch = sys.modules.get("torch")  # neimportovat torch jen kvůli diagnostice
    if torch is None:
        return {"torch_loaded": False}
    try:
        info: Dict[str, Any] = {"torch_loaded": True, "cuda": bool(torch.cuda.is_available())}
        if info["cuda"]:
            info["device"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            info["vram_free_gb"] = round(free / 1e9, 2)
            info["vram_total_gb"] = round(total / 1e9, 2)
            info["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        return info
    except Exception as exc:  # noqa: BLE001
        return {"torch_loaded": True, "error": str(exc)[:300]}


def _db_counts(db: Any) -> Dict[str, Any]:
    conn = db._get_conn()
    queries = {
        "media_photos": "SELECT COUNT(*) FROM media_files WHERE media_type='photo'",
        "media_videos": "SELECT COUNT(*) FROM media_files WHERE media_type='video'",
        "persons": "SELECT COUNT(*) FROM persons",
        "persons_named": "SELECT COUNT(*) FROM persons WHERE is_named=1",
        "faces": "SELECT COUNT(*) FROM faces",
        "faces_unassigned": "SELECT COUNT(*) FROM faces WHERE person_id IS NULL",
        "faces_not_face_user": "SELECT COUNT(*) FROM faces WHERE not_face=1",
        "faces_not_face_auto": "SELECT COUNT(*) FROM faces WHERE not_face=2",
        "face_rejections": "SELECT COUNT(*) FROM face_rejections",
        "custom_objects": "SELECT COUNT(*) FROM custom_objects",
        "custom_examples": "SELECT COUNT(*) FROM custom_object_examples",
        "custom_matches_review": "SELECT COUNT(*) FROM custom_object_matches WHERE decision IS NULL",
        "custom_matches_confirmed": "SELECT COUNT(*) FROM custom_object_matches WHERE decision='confirmed'",
        "custom_matches_rejected": "SELECT COUNT(*) FROM custom_object_matches WHERE decision='rejected'",
    }
    out: Dict[str, Any] = {}
    for k, sql in queries.items():
        try:
            out[k] = int(conn.execute(sql).fetchone()[0])
        except Exception as exc:  # noqa: BLE001 — tabulka nemusí existovat
            out[k] = f"? ({type(exc).__name__})"
    try:
        out["custom_example_models"] = [
            {"model": str(r[0]), "dim": r[1], "count": int(r[2])}
            for r in conn.execute(
                "SELECT model_name, vec_dim, COUNT(*) FROM custom_object_examples GROUP BY model_name, vec_dim"
            ).fetchall()
        ]
    except Exception:  # noqa: BLE001
        pass
    try:
        out["sqlite_journal"] = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
        out["db_size_mb"] = round(Path(db.db_path).stat().st_size / 1e6, 1)
    except Exception:  # noqa: BLE001
        pass
    return out


def _log_tail(lines: int = 400) -> List[str]:
    if _log_file is None or not _log_file.exists():
        return []
    try:
        with open(_log_file, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 256 * 1024))
            data = fh.read().decode("utf-8", errors="replace")
        return data.splitlines()[-lines:]
    except OSError:
        return []


def build_report(
    *,
    version: str,
    build: str,
    db: Any,
    config: Any,
    jobs: Dict[str, Callable[[], Any]],
    extra: Optional[Dict[str, Callable[[], Any]]] = None,
    client: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Složí diagnostiku do jednoho slovníku (každá část zvlášť — chyba jedné nezkazí zbytek)."""

    def safe(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    now = time.perf_counter()
    with _lock:
        events = list(_events)
        slow = list(_slow)
        counters = dict(_counters)
        in_flight = [
            {k: v for k, v in item.items() if k != "t0"} | {"running_sec": round(now - item["t0"], 1)}
            for item in _in_flight.values()
        ]
    def _cfg() -> Dict[str, Any]:
        secret = ("token", "secret", "password", "api_key", "apikey")
        return {
            k: ("***" if any(w in k.lower() for w in secret) else v)
            for k, v in vars(config).items()
            if not k.startswith("_")
        }

    cfg_dict: Any = safe(_cfg)
    report: Dict[str, Any] = {
        "generated_at": _now(),
        "findex": {"version": version, "build": build, "uptime_min": round((time.time() - _started_at) / 60, 1)},
        "system": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "cpu_count": safe(lambda: __import__("os").cpu_count()),
            "packages": safe(_package_versions),
            "gpu": safe(_gpu_info),
        },
        "config": cfg_dict,
        "database": safe(lambda: _db_counts(db)),
        "jobs": {name: safe(fn) for name, fn in jobs.items()},
        "requests": {"counters": counters, "in_flight": in_flight, "slow_or_failed": slow[-150:]},
        "server_errors": events[-_MAX_EVENTS:],
        "log_file": str(_log_file) if _log_file else None,
        "log_tail": _log_tail(),
        "client": client or {},
    }
    for name, fn in (extra or {}).items():
        report[name] = safe(fn)
    return report
