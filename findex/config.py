"""
Konfigurace aplikace Findex a odolná (přísně read-only) detekce připojeného externího HDD.

Všechny cesty médií jsou v databázi ukládány výhradně jako relativní POSIX cesty
(např. ``2024/Dovolena/IMG_001.jpg``). Při změně písmene disku ve Windows dokáže Findex
najít kořen archivu podle názvu svazku (``archive_volume_label``) nebo značkovacího
souboru (``archive_marker_file``), aniž by na externí disk cokoliv zapisoval.
"""

from __future__ import annotations

import ctypes
import json
import os
import string
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Omezit fragmentaci CUDA alokátoru na Windows WDDM ještě před případným importem torch
if os.name == "nt":
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:256,garbage_collection_threshold:0.8",
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

PHOTO_EXTENSIONS: Set[str] = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
    ".heic", ".heif", ".avif", ".jfif",
}

VIDEO_EXTENSIONS: Set[str] = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts",
    ".m2ts", ".ts", ".3gp", ".wmv", ".flv", ".mpg", ".mpeg",
}

SUPPORTED_EXTENSIONS: Set[str] = PHOTO_EXTENSIONS | VIDEO_EXTENSIONS

# RAW z fotoaparátů: Findex je neindexuje, ale kopíruje je z karty a slučuje jejich duplicity
RAW_EXTENSIONS: Set[str] = {
    ".arw", ".srf", ".sr2", ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".orf", ".rw2", ".pef", ".srw",
}


@dataclass
class FindexConfig:
    """Hlavní konfigurace Findexu ukládaná na interním SSD do ``config.json``."""

    # Kořen externího archivu (přísně READ-ONLY)
    archive_root: str = ""
    archive_volume_label: str = ""
    archive_marker_file: str = ""
    archive_subpath: str = ""
    # Víc složek / disků najednou: [{"id", "alias", "root", "volume_label", "subpath", "marker_file"}].
    # Prázdné = starý jednozdrojový config (archive_root výše se bere jako zdroj č. 1).
    sources: List[Dict[str, Any]] = field(default_factory=list)

    # Lokální úložiště na interním SSD (SQLite, float16 embeddingy, WebP náhledy, modely)
    data_dir: str = "./data"
    models_cache_dir: str = "./data/models_cache"

    # AI modely
    siglip_model: str = "google/siglip2-base-patch16-256"
    yolo_model: str = "yolo11m.pt"
    yolo_conf_threshold: float = 0.40
    face_model: str = "buffalo_l"
    face_det_threshold: float = 0.55
    face_min_size_px: int = 28

    # Vlastní předměty: DINOv2 rozpozná konkrétní kus („moje raketa“), SigLIP 2 význam („raketa“)
    custom_instance_model: str = "facebook/dinov2-base"
    # AI popisy fotek a scén videa (vision-language model) + přepis řeči ve videích (Whisper)
    caption_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    caption_language: str = "cs"
    caption_max_video_scenes: int = 12
    caption_batch_size: int = 0  # 0 = automaticky podle VRAM (6 na 16 GB, 4 na 12 GB, 2 na 8 GB, 1 na CPU)
    whisper_model: str = "openai/whisper-large-v3-turbo"
    whisper_language: Optional[str] = None  # None = automatická detekce jazyka (nebo např. "cs")
    enable_captions: bool = True
    enable_transcripts: bool = True
    # Analýza záběrů pro střih: kvalita (ostrost, expozice, roztřesení), pohyb, nejlepší momenty
    enable_shot_analysis: bool = True
    analysis_fps: float = 5.0
    analysis_cpu_workers: int = 0  # 0 = šetrně automaticky (max 4 vlákna, nízká priorita pro plynulý PC)
    # Rozpoznávání zvuků ve videích (CLAP) — hledání „potlesk“, „motor“, „smích“
    enable_audio_tags: bool = True
    audio_model: str = "laion/clap-htsat-unfused"
    # Akce: nová akce, když mezi záběry uplyne víc hodin / jsou dál než km;
    # vícedenní akce na stejném místě (>= 5 fotek/den v okruhu 30 km) a zahraniční tripy (dokud se nevrátíte do CZ)
    event_gap_hours: float = 6.0
    event_max_km: float = 40.0
    event_same_place_km: float = 30.0
    event_multiday_min_per_day: int = 5
    event_home_country: str = "CZ"
    event_trip_max_gap_days: float = 10.0

    enable_siglip: bool = True
    enable_objects: bool = True
    enable_faces: bool = True
    enable_ocr: bool = True
    enable_video_keyframe_ocr: bool = True

    # Video indexace (přesně 1 FPS + úspora SSD přes sdílené náhledy scény)
    video_fps: float = 1.0
    video_max_frame_side: int = 1024
    video_scene_sim_threshold: float = 0.96
    video_hwaccel: str = "auto"  # "auto" | "cuda" | "none"

    # Hardware & VRAM rozpočet (RTX 5060 Ti 12 GB VRAM + AMD Ryzen 7 9700X)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    vram_budget_gb: float = 9.5
    ort_gpu_mem_limit_gb: float = 2.5
    phased_gpu_mode: bool = False
    siglip_batch_size: int = 64
    yolo_batch_size: int = 32
    cpu_workers: int = 8
    hdd_read_queue_size: int = 128
    commit_batch_size: int = 64

    # Offline WebP náhledy na SSD
    thumb_max_size: int = 360
    thumb_quality: int = 75
    face_crop_size: int = 160

    # Detekce duplicit (přísně read-only)
    duplicate_verify_partial_hash: bool = True
    duplicate_partial_hash_kb: int = 64

    # Shlukování obličejů
    face_cluster_eps: float = 0.42
    face_cluster_min_samples: int = 2
    face_assign_named_threshold: float = 0.58

    # Web server
    host: str = "127.0.0.1"
    port: int = 8765

    # Import z telefonu: naposledy zvolený cíl a nastavení
    import_dest_root: str = ""
    import_layout: str = "date"  # "date" (rok / rok-měsíc) | "phone" (složky jako v telefonu)
    import_skip_duplicates: bool = True
    import_index_after: bool = True

    # Zvuk z videa a YouTube: naposledy zvolená složka (prázdné = Stažené soubory/Findex)
    media_tools_dir: str = ""

    # MCP server: při startu Findex sám připojit k nalezeným AI aplikacím (Claude Code, Antigravity, Claude Desktop)
    mcp_auto_connect: bool = True

    # Nejvyšší id odebraného zdroje (aby se id nepoužilo znovu)
    retired_source_max: int = 0

    # Pomocná interní cesta, odkud byl config načten (neukládá se do JSON)
    _config_path: Optional[str] = field(default=None, repr=False, compare=False)

    # --- Odvozené cesty na SSD ---

    def _resolve_local_path(self, raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        base = Path(self._config_path).resolve().parent if self._config_path else PROJECT_ROOT
        return (base / p).resolve()

    @property
    def data_path(self) -> Path:
        return self._resolve_local_path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "findex.db"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_path / "thumbs"

    @property
    def faces_dir(self) -> Path:
        return self.data_path / "faces"

    @property
    def visual_vectors_path(self) -> Path:
        return self.data_path / "visual_embeddings.f16"

    @property
    def face_vectors_path(self) -> Path:
        return self.data_path / "face_embeddings.f16"

    @property
    def region_vectors_path(self) -> Path:
        return self.data_path / "region_embeddings.f16"

    @property
    def custom_objects_dir(self) -> Path:
        return self.data_path / "custom_objects"

    @property
    def models_cache_path(self) -> Path:
        return self._resolve_local_path(self.models_cache_dir)

    @property
    def error_log_path(self) -> Path:
        return self.data_path / "indexer_errors.log"

    def ensure_ssd_dirs(self) -> None:
        """Vytvoří potřebné pracovní složky výhradně na lokálním SSD."""
        for directory in (
            self.data_path,
            self.thumbs_dir,
            self.faces_dir,
            self.custom_objects_dir,
            self.models_cache_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    # --- Zdroje (složky / disky) ---

    def get_sources(self) -> List[Dict[str, Any]]:
        """Seznam zdrojů. Starý config s jediným ``archive_root`` se tváří jako zdroj č. 1."""
        if self.sources:
            return [_normalize_source(s) for s in self.sources if isinstance(s, dict)]
        if (self.archive_root or self.archive_volume_label or self.archive_marker_file).strip():
            return [
                _normalize_source(
                    {
                        "id": 1,
                        "alias": "",
                        "root": self.archive_root,
                        "volume_label": self.archive_volume_label,
                        "subpath": self.archive_subpath,
                        "marker_file": self.archive_marker_file,
                    }
                )
            ]
        return []

    def get_source(self, source_id: Optional[int]) -> Optional[Dict[str, Any]]:
        srcs = self.get_sources()
        if source_id is None:
            return srcs[0] if srcs else None
        return next((s for s in srcs if s["id"] == int(source_id)), None)

    def _materialize_sources(self) -> List[Dict[str, Any]]:
        if not self.sources:
            self.sources = self.get_sources()
            # Starý jednozdrojový záznam se od teď vede v seznamu zdrojů
            self.archive_root = self.archive_volume_label = self.archive_marker_file = self.archive_subpath = ""
        return self.sources

    def add_source(
        self, root: str, alias: str = "", volume_label: str = "", subpath: str = "", marker_file: str = ""
    ) -> Dict[str, Any]:
        srcs = self._materialize_sources()
        new_id = max([int(s.get("id") or 0) for s in srcs] + [int(self.retired_source_max or 0)]) + 1
        src = _normalize_source(
            {"id": new_id, "alias": alias, "root": root, "volume_label": volume_label, "subpath": subpath, "marker_file": marker_file}
        )
        srcs.append(src)
        return src

    def update_source(self, source_id: int, **changes: Any) -> Dict[str, Any]:
        srcs = self._materialize_sources()
        for i, s in enumerate(srcs):
            if int(s.get("id") or 0) == int(source_id):
                merged = {**s, **{k: v for k, v in changes.items() if v is not None}}
                srcs[i] = _normalize_source(merged)
                return srcs[i]
        raise KeyError(source_id)

    def remove_source(self, source_id: int) -> None:
        srcs = self._materialize_sources()
        self.sources = [s for s in srcs if int(s.get("id") or 0) != int(source_id)]
        # Id se nikdy nepoužije znovu (v DB mohou zůstat staré soubory, dokud se nesmažou)
        self.retired_source_max = max(int(self.retired_source_max or 0), int(source_id))

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("_config_path", None)
        return data

    def save(self, path: Optional[Path | str] = None) -> Path:
        target = Path(path) if path else (Path(self._config_path) if self._config_path else DEFAULT_CONFIG_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        self._config_path = str(target.resolve())
        return target

    @classmethod
    def load(cls, path: Optional[Path | str] = None) -> "FindexConfig":
        env_path = os.environ.get("FINDEX_CONFIG")
        target = Path(path) if path else (Path(env_path) if env_path else DEFAULT_CONFIG_PATH)
        cfg = cls(_config_path=str(target.resolve()))
        if target.is_file():
            try:
                with open(target, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    valid_fields = {
                        k for k in cls.__dataclass_fields__.keys() if not k.startswith("_")
                    }
                    for key, value in raw.items():
                        if key in valid_fields:
                            setattr(cfg, key, value)
                    # Plynulý upgrade výchozího ladění pro uživatele s dříve uloženým config.json
                    # (pouze pokud všech 5 hodnot odpovídá přesně starým výchozím hodnotám v1).
                    legacy_v1 = {
                        "siglip_batch_size": 32,
                        "yolo_batch_size": 16,
                        "cpu_workers": 6,
                        "hdd_read_queue_size": 96,
                        "commit_batch_size": 50,
                    }
                    if all(raw.get(k) == v for k, v in legacy_v1.items()):
                        defaults = cls()
                        for k in legacy_v1:
                            setattr(cfg, k, getattr(defaults, k))
            except Exception:
                # Při poškozeném JSON zachováme bezpečné výchozí hodnoty
                pass
        return cfg


@dataclass
class ArchiveStatus:
    """Aktuální stav připojení externího archivu (přísně read-only)."""

    connected: bool
    resolved_path: Optional[str]
    method: str
    volume_label: Optional[str] = None
    configured_root: str = ""
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_rel_path(path: Path | str, root: Optional[Path | str] = None) -> str:
    """Převede cestu na normalizovanou relativní POSIX cestu s dopřednými lomítky."""
    if root is not None:
        rel = Path(path).resolve().relative_to(Path(root).resolve())
        return rel.as_posix()
    return str(path).replace("\\", "/").lstrip("/")


def _windows_get_volumes() -> List[Tuple[str, str]]:
    """Vrátí seznam `(drive_root, volume_label)` pro připojené jednotky Windows (read-only)."""
    if os.name != "nt":
        return []
    volumes: List[Tuple[str, str]] = []
    try:
        kernel32 = ctypes.windll.kernel32
        # Potlačit systémový dialog „Do jednotky není vložen disk“ u prázdných čteček karet / DVD.
        kernel32.SetErrorMode(0x0001 | 0x8000)  # SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX
        bitmask = kernel32.GetLogicalDrives()
        for idx, letter in enumerate(string.ascii_uppercase):
            if not (bitmask & (1 << idx)):
                continue
            drive = f"{letter}:\\"
            vol_buf = ctypes.create_unicode_buffer(261)
            fs_buf = ctypes.create_unicode_buffer(261)
            ok = kernel32.GetVolumeInformationW(
                ctypes.c_wchar_p(drive),
                vol_buf,
                ctypes.sizeof(vol_buf) // ctypes.sizeof(ctypes.c_wchar),
                None,
                None,
                None,
                fs_buf,
                ctypes.sizeof(fs_buf) // ctypes.sizeof(ctypes.c_wchar),
            )
            label = vol_buf.value.strip() if ok else ""
            volumes.append((drive, label))
    except Exception:
        pass
    return volumes


def _windows_volume_label_for_path(path: Path) -> Optional[str]:
    if os.name != "nt":
        return None
    drive = path.drive
    if not drive:
        return None
    root = drive + "\\"
    try:
        kernel32 = ctypes.windll.kernel32
        vol_buf = ctypes.create_unicode_buffer(261)
        fs_buf = ctypes.create_unicode_buffer(261)
        ok = kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(root),
            vol_buf,
            ctypes.sizeof(vol_buf) // ctypes.sizeof(ctypes.c_wchar),
            None,
            None,
            None,
            fs_buf,
            ctypes.sizeof(fs_buf) // ctypes.sizeof(ctypes.c_wchar),
        )
        if ok:
            return vol_buf.value.strip() or None
    except Exception:
        pass
    return None


def _posix_mount_roots() -> List[Tuple[Path, str]]:
    """Najde připojené externí svazky na Linuxu/macOS (read-only kontrola běžných mount bodů)."""
    candidates: List[Tuple[Path, str]] = []
    for base in (Path("/Volumes"), Path("/mnt"), Path("/media"), Path("/run/media")):
        if not base.is_dir():
            continue
        try:
            for entry in sorted(base.iterdir()):
                if not entry.is_dir():
                    continue
                candidates.append((entry, entry.name))
                # /media/<user>/<label> nebo /run/media/<user>/<label>
                if base.name in {"media"}:
                    try:
                        for sub in sorted(entry.iterdir()):
                            if sub.is_dir():
                                candidates.append((sub, sub.name))
                    except PermissionError:
                        pass
        except PermissionError:
            pass
    return candidates


def _candidate_matches_marker(root: Path, marker_file: str) -> bool:
    if not marker_file:
        return True
    try:
        return (root / marker_file).is_file()
    except OSError:
        return False


def _resolve_root_uncached(configured_root: str, target_label: str, marker_file: str, subpath: str) -> ArchiveStatus:
    """
    Určí, zda je externí disk s archivem připojen, a vrátí jeho aktuální kořenovou cestu.
    Odolné vůči změně písmene disku ve Windows (podle názvu svazku nebo značkovacího souboru).
    Nikdy nic nevytváří ani nezapisuje na externí disk.
    """
    configured_root = (configured_root or "").strip()
    target_label = (target_label or "").strip()
    marker_file = (marker_file or "").strip()
    subpath = (subpath or "").strip().lstrip("/\\")

    # 1. Zkontrolovat přímo nakonfigurovanou cestu
    if configured_root:
        direct = Path(configured_root)
        if direct.is_dir():
            vol_label = _windows_volume_label_for_path(direct)
            label_ok = (not target_label) or (
                vol_label is not None and vol_label.lower() == target_label.lower()
            )
            marker_ok = _candidate_matches_marker(direct, marker_file)
            if label_ok and marker_ok:
                return ArchiveStatus(
                    connected=True,
                    resolved_path=str(direct.resolve()),
                    method="configured_path",
                    volume_label=vol_label,
                    configured_root=configured_root,
                    message=f"HDD připojen ({direct.resolve()})",
                )

    # 2. Automatická detekce podle názvu svazku nebo značkovacího souboru
    if target_label or marker_file:
        if os.name == "nt":
            for drive, label in _windows_get_volumes():
                if target_label and label.lower() != target_label.lower():
                    continue
                base_dir = Path(drive) / subpath if subpath else Path(drive)
                if base_dir.is_dir() and _candidate_matches_marker(base_dir, marker_file):
                    method = "volume_label" if target_label else "marker_file"
                    return ArchiveStatus(
                        connected=True,
                        resolved_path=str(base_dir.resolve()),
                        method=method,
                        volume_label=label or None,
                        configured_root=configured_root,
                        message=f"HDD rozpoznán podle svazku '{label or drive}' ({base_dir.resolve()})",
                    )
        else:
            for mount_path, label in _posix_mount_roots():
                if target_label and label.lower() != target_label.lower():
                    continue
                base_dir = mount_path / subpath if subpath else mount_path
                if base_dir.is_dir() and _candidate_matches_marker(base_dir, marker_file):
                    method = "volume_label" if target_label else "marker_file"
                    return ArchiveStatus(
                        connected=True,
                        resolved_path=str(base_dir.resolve()),
                        method=method,
                        volume_label=label,
                        configured_root=configured_root,
                        message=f"HDD rozpoznán ({base_dir.resolve()})",
                    )

    # 3. Fallback: pokud cesta existuje i bez shody labelu (např. dočasně zkopírovaná složka)
    if configured_root and Path(configured_root).is_dir() and not marker_file:
        direct = Path(configured_root)
        return ArchiveStatus(
            connected=True,
            resolved_path=str(direct.resolve()),
            method="configured_path_fallback",
            volume_label=_windows_volume_label_for_path(direct),
            configured_root=configured_root,
            message=f"Archiv dostupný ({direct.resolve()})",
        )

    hint = configured_root or target_label or marker_file or "není nastavena cesta k archivu"
    return ArchiveStatus(
        connected=False,
        resolved_path=None,
        method="disconnected",
        volume_label=None,
        configured_root=configured_root,
        message=f"Externí HDD odpojen ({hint}) — plné offline vyhledávání z SSD je aktivní.",
    )

_RESOLVE_CACHE: Dict[Tuple[str, str, str, str], Tuple[float, ArchiveStatus]] = {}
_RESOLVE_TTL_SEC = 10.0


def _normalize_source(raw: Dict[str, Any]) -> Dict[str, Any]:
    root = str(raw.get("root") or "").strip()
    alias = str(raw.get("alias") or "").strip()
    if not alias:
        alias = Path(root.rstrip("/\\")).name if root else ""
        alias = alias or str(raw.get("volume_label") or "").strip() or f"Zdroj {int(raw.get('id') or 1)}"
    return {
        "id": int(raw.get("id") or 1),
        "alias": alias[:60],
        "root": root,
        "volume_label": str(raw.get("volume_label") or "").strip(),
        "subpath": str(raw.get("subpath") or "").strip(),
        "marker_file": str(raw.get("marker_file") or "").strip(),
    }


def resolve_source_root(source: Dict[str, Any]) -> ArchiveStatus:
    """Je zdroj (složka / disk) připojený a kde právě je? Krátce kešováno — volá se pro každý soubor."""
    key = (
        str(source.get("root") or ""),
        str(source.get("volume_label") or ""),
        str(source.get("marker_file") or ""),
        str(source.get("subpath") or ""),
    )
    now = time.monotonic()
    hit = _RESOLVE_CACHE.get(key)
    if hit is not None and now - hit[0] < _RESOLVE_TTL_SEC:
        return hit[1]
    status = _resolve_root_uncached(*key)
    if len(_RESOLVE_CACHE) > 64:
        _RESOLVE_CACHE.clear()
    _RESOLVE_CACHE[key] = (now, status)
    return status


def clear_resolve_cache() -> None:
    _RESOLVE_CACHE.clear()
    _REAL_ROOTS.clear()


_REAL_ROOTS: Dict[str, Tuple[float, Path]] = {}


def _real_root(path: str) -> Path:
    """Skutečná cesta kořene zdroje. Krátce kešováno: hromadné úlohy se ptají pro každý ze stovek tisíc souborů."""
    now = time.monotonic()
    hit = _REAL_ROOTS.get(path)
    if hit is not None and now - hit[0] < _RESOLVE_TTL_SEC:
        return hit[1]
    real = Path(path).resolve()
    if len(_REAL_ROOTS) > 64:
        _REAL_ROOTS.clear()
    _REAL_ROOTS[path] = (now, real)
    return real


def source_statuses(config: FindexConfig) -> List[Tuple[Dict[str, Any], ArchiveStatus]]:
    return [(src, resolve_source_root(src)) for src in config.get_sources()]


def resolve_archive_root(config: FindexConfig) -> ArchiveStatus:
    """
    Souhrnný stav všech zdrojů (zpětná kompatibilita): připojeno, je-li připojen aspoň jeden.
    ``resolved_path`` je cesta prvního připojeného zdroje.
    """
    pairs = source_statuses(config)
    if not pairs:
        return ArchiveStatus(
            connected=False,
            resolved_path=None,
            method="disconnected",
            message="Zatím není vybraná žádná složka ani disk s fotkami.",
        )
    if len(pairs) == 1:
        return pairs[0][1]
    online = [(src, st) for src, st in pairs if st.connected]
    if online:
        src, st = online[0]
        names = ", ".join(s["alias"] for s, _ in online)
        return ArchiveStatus(
            connected=True,
            resolved_path=st.resolved_path,
            method="sources",
            volume_label=st.volume_label,
            configured_root=src["root"],
            message=f"Připojeno {len(online)} z {len(pairs)} zdrojů ({names})",
        )
    return ArchiveStatus(
        connected=False,
        resolved_path=None,
        method="disconnected",
        message=f"Žádný z {len(pairs)} zdrojů není připojený — offline vyhledávání z SSD funguje dál.",
    )


def resolve_media_abs_path(config: FindexConfig, rel_path: str, source_id: Optional[int] = None) -> Optional[Path]:
    """Bezpečně sestaví absolutní cestu na připojeném zdroji (s ochranou proti path traversal)."""
    src = config.get_source(source_id)
    if src is None:
        return None
    status = resolve_source_root(src)
    if not status.connected or not status.resolved_path:
        return None
    root = _real_root(status.resolved_path)
    clean_rel = rel_path.replace("\\", "/").lstrip("/")
    candidate = (root / clean_rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _split_norm_path(raw: str) -> Tuple[str, List[str], bool]:
    """Rozloží cestu na ``(anchor, části, case_insensitive)`` pro spolehlivé porovnání Windows i POSIX cest."""
    s = str(raw or "").strip()
    if not s:
        return "", [], False
    # Windows disk (např. D:\Fotky\2024 nebo d:/fotky) nebo UNC (\\server\share\...)
    is_win_drive = len(s) >= 2 and s[0].isalpha() and s[1] == ":"
    is_unc = s.startswith("\\\\") or s.startswith("//")
    if is_win_drive:
        if os.name == "nt":
            try:
                p = Path(s)
                if p.exists():
                    s = str(p.resolve())
            except OSError:
                pass
        norm = s.replace("\\", "/")
        anchor = norm[:2].lower()
        rest = [part for part in norm[2:].split("/") if part and part != "."]
        return anchor, rest, True
    if is_unc:
        norm = s.replace("\\", "/").lstrip("/")
        parts = [part for part in norm.split("/") if part and part != "."]
        if len(parts) >= 2:
            anchor = "//" + "/".join(parts[:2]).lower()
            return anchor, parts[2:], True
        return "//", parts, True
    try:
        p = Path(s)
        if p.exists():
            p = p.resolve()
        s = p.as_posix()
    except OSError:
        s = s.replace("\\", "/")
    anchor = "/" if s.startswith("/") else ""
    rest = [part for part in s.split("/") if part and part != "."]
    return anchor, rest, os.name == "nt"


def relative_subpath(child_path: Path | str, parent_path: Path | str) -> Optional[str]:
    """
    Zjistí, zda ``child_path`` leží uvnitř ``parent_path`` (nebo jsou shodné).
    - Stejná cesta → ``""``
    - ``child_path`` je podsložka ``parent_path`` → relativní POSIX cesta (např. ``"Fotky/2024"``)
    - Jinak → ``None``
    """
    c_anchor, c_parts, c_ci = _split_norm_path(str(child_path))
    p_anchor, p_parts, p_ci = _split_norm_path(str(parent_path))
    if not c_anchor and not c_parts:
        return None
    if not p_anchor and not p_parts:
        return None
    if c_anchor != p_anchor:
        return None
    if len(c_parts) < len(p_parts):
        return None
    ci = c_ci or p_ci
    for a, b in zip(c_parts[: len(p_parts)], p_parts):
        if (a.lower() != b.lower()) if ci else (a != b):
            return None
    tail = c_parts[len(p_parts) :]
    return "/".join(tail)


def find_overlapping_sources(
    config: FindexConfig,
    candidate_root: str,
    exclude_source_id: Optional[int] = None,
    candidate_volume_label: str = "",
    candidate_subpath: str = "",
) -> Dict[str, Any]:
    """
    Zjistí vztah nové/upravené cesty k existujícím zdrojům:
    - ``same``: zdroj se stejnou cestou
    - ``parent``: existující nadřazený zdroj, který už ``candidate_root`` obsahuje
    - ``children``: seznam ``(source_dict, prefix_posix)`` existujících podsložek uvnitř ``candidate_root``
    """
    same: Optional[Dict[str, Any]] = None
    parent: Optional[Dict[str, Any]] = None
    children: List[Tuple[Dict[str, Any], str]] = []
    cand_vol = (candidate_volume_label or "").strip().lower()
    cand_sub = (candidate_subpath or "").replace("\\", "/").strip("/")

    for src, st in source_statuses(config):
        sid = int(src["id"])
        if exclude_source_id is not None and sid == int(exclude_source_id):
            continue
        existing_path = str(st.resolved_path or src.get("root") or "").strip()
        rel_c_in_e: Optional[str] = None
        rel_e_in_c: Optional[str] = None
        if existing_path and candidate_root:
            rel_c_in_e = relative_subpath(candidate_root, existing_path)
            rel_e_in_c = relative_subpath(existing_path, candidate_root)
        # Fallback při odpojeném disku se stejným názvem svazku (jiné písmeno disku)
        if rel_c_in_e is None and rel_e_in_c is None and cand_vol:
            src_vol = str(src.get("volume_label") or "").strip().lower()
            if src_vol and src_vol == cand_vol:
                src_sub = str(src.get("subpath") or "").replace("\\", "/").strip("/")
                rel_c_in_e = relative_subpath("/" + cand_sub, "/" + src_sub)
                rel_e_in_c = relative_subpath("/" + src_sub, "/" + cand_sub)

        if rel_c_in_e == "" or rel_e_in_c == "":
            same = src
        elif rel_c_in_e is not None:
            parent = src
        elif rel_e_in_c is not None:
            children.append((src, rel_e_in_c))

    return {"same": same, "parent": parent, "children": children}

