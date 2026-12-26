"""
USB HDD-optimalizovaný inkrementální indexer pro Findex.

Architektura producer-consumer:
1. Sekvenční čtenář (1 vlákno) prochází externí USB HDD lineárně v setříděném pořadí
   (žádné paralelní náhodné seeky!) a čte bajty nových/změněných fotek do omezené fronty v RAM.
2. CPU pracovní vlákna (AMD Ryzen 7 9700X) paralelně dekódují fotky (Pillow + pillow-heif),
   extrahují EXIF, GPS -> město/stát, WebP náhledy (360 px) a RapidOCR.
3. GPU vlákno (NVIDIA RTX 5060 Ti 12 GB) dávkově spouští SigLIP 2 (BF16/FP16), YOLO11m a
   InsightFace (buffalo_l) s hlídáním rozpočtu VRAM a ukládá průběh každých N fotek / po každém videu.
4. Videa se čtou sekvenčně po jednom přes 1 FPS FFmpeg/PyAV pipe, každý 1FPS snímek projde
   SigLIP 2 + YOLO + InsightFace a po sobě jdoucí téměř totožné snímky (cos_sim > 0.96) sdílejí
   jeden WebP náhled scény pro úsporu SSD.
5. Přerušitelný (Ctrl+C), inkrementální a odolný proti poškozeným souborům.
"""

from __future__ import annotations

import datetime
import gc
import logging
import os
import queue
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from findex.config import (
    FindexConfig,
    PHOTO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    clear_resolve_cache,
    relative_subpath,
    resolve_archive_root,
    source_statuses,
)
from findex.db import FindexDB, utc_now_iso
from findex.env_check import get_gpu_vram_info
from findex.faces import FaceEngine
from findex.metadata import (
    OcrEngine,
    OfflineGeocoder,
    compute_partial_hash_from_bytes,
    compute_partial_hash_from_file,
    extract_photo_metadata,
    extract_video_metadata,
    open_image_for_indexing,
    save_webp_thumbnail,
)
from findex.priority import InteractiveGate, lower_current_thread_priority
from findex.vectors import VectorStore, cosine_similarity
from findex.vision import (
    VisionPipeline,
    compute_frame_sharpness_score,
    iter_video_frames_1fps,
)

logger = logging.getLogger(__name__)

PHOTO_AI_SIDE = 1024      # rozlišení pro SigLIP, detekci předmětů a náhled
PHOTO_DETAIL_SIDE = 1600  # rozlišení pro čtení textu

_SENTINEL = object()
# Systémové, odpadkové a vývojářské složky, které při indexaci celého disku nikdy nechceme procházet
_IGNORED_DIRS_LOWER = frozenset(
    {
        "$recycle.bin",
        "system volume information",
        "recovery",
        "config.msi",
        "msocache",
        "perflogs",
        "found.000",
        "$windows.~bt",
        "$windows.~ws",
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "windowsapps",
        "@eadir",
        "#recycle",
        "lost+found",
        "__macosx",
        "__pycache__",
        "node_modules",
    }
)
_MAX_PHOTO_BYTES = 300 * 1024 * 1024  # 300 MB ochrana proti poškozeným obřím souborům v RAM


def _cuda_empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _put_cancellable(q: "queue.Queue[Any]", item: Any, stop_event: threading.Event) -> bool:
    """Vloží položku do omezené fronty s podporou okamžitého ukončení při stop_event."""
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def _put_sentinel(q: "queue.Queue[Any]", stop_event: threading.Event) -> None:
    """Spolehlivě doručí ukončovací _SENTINEL i při plné frontě po stop_event."""
    while True:
        try:
            q.put(_SENTINEL, timeout=0.2)
            return
        except queue.Full:
            if stop_event.is_set():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass


@dataclass
class ScanCandidate:
    abs_path: Path
    rel_path: str
    folder: str
    filename: str
    media_type: str  # "photo" | "video"
    file_size: int
    mtime: float
    source_id: int = 1

    @property
    def key(self) -> str:
        """Jednoznačný klíč napříč zdroji (pro názvy náhledů a výřezů na SSD)."""
        return self.rel_path if self.source_id == 1 else f"s{self.source_id}/{self.rel_path}"


def same_file_signature(prev_size: int, prev_mtime: float, size: int, mtime: float) -> bool:
    """
    Nezměněný soubor? Velikost musí sedět přesně, čas změny s tolerancí: FAT/exFAT disky mají
    2s rozlišení a ukládají místní čas, takže po změně letního času se posune o celou hodinu.
    Bez tolerance by se po přepnutí času celý disk indexoval znovu.
    """
    if int(prev_size) != int(size):
        return False
    diff = abs(float(prev_mtime) - float(mtime))
    return diff < 2.01 or abs(diff - 3600.0) < 2.01 or abs(diff - 7200.0) < 2.01


@dataclass
class PreparedPhoto:
    candidate: ScanCandidate
    rgb_image: Optional[Image.Image] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    thumb_rel_path: Optional[str] = None
    ocr_text: str = ""
    content_hash: str = ""
    error: Optional[str] = None


def _thumb_and_sharpness(
    im: Image.Image, thumbs_dir: Path, key_seed: str, max_size: int, quality: int
) -> Tuple[str, float]:
    rel = save_webp_thumbnail(im, thumbs_dir=thumbs_dir, key_seed=key_seed, max_size=max_size, quality=quality)
    return rel, compute_frame_sharpness_score(im)


class _VideoDecode:
    """
    Metadata + dekódování 1 FPS snímků jednoho videa ve vlastním vlákně.

    Indexer spouští dekódování dalšího videa ve chvíli, kdy je aktuální video celé přečtené
    (zbývá jen GPU práce nad frontou a zápis) — disk tak nečte dva soubory naráz, ale grafika
    mezi videi nečeká na otevření souboru a první snímky.
    """

    def __init__(
        self,
        indexer: "ArchiveIndexer",
        cand: ScanCandidate,
        qsize: int,
        on_decoded: Optional[Callable[[], None]] = None,
    ) -> None:
        self.indexer = indexer
        self.cand = cand
        self.queue: "queue.Queue[Any]" = queue.Queue(maxsize=qsize)
        self.stop = threading.Event()
        self.meta_ready = threading.Event()
        self.meta: Optional[Dict[str, Any]] = None
        self.error: List[BaseException] = []
        self._on_decoded = on_decoded
        self.thread = threading.Thread(target=self._run, name=f"findex-vdec-{cand.filename[:18]}", daemon=True)
        self.thread.start()

    def _stopped(self) -> bool:
        return self.stop.is_set() or self.indexer.stop_event.is_set()

    def _run(self) -> None:
        lower_current_thread_priority()
        ix = self.indexer
        try:
            self.meta = extract_video_metadata(
                self.cand.abs_path, filename=self.cand.filename, mtime=self.cand.mtime, geocoder=ix.geocoder
            )
        except BaseException as exc:  # noqa: BLE001
            self.error.append(exc)
            self.meta_ready.set()
            self._finish()
            return
        self.meta_ready.set()
        gen = iter_video_frames_1fps(
            self.cand.abs_path,
            src_width=self.meta.get("width"),
            src_height=self.meta.get("height"),
            config=ix.config,
        )
        try:
            for ts, frame_img in gen:
                if self._stopped():
                    break
                ix._yield_if_interactive(max_wait=0.35)
                while not self._stopped():
                    try:
                        self.queue.put((ts, frame_img), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001
            self.error.append(exc)
        finally:
            try:
                gen.close()
            except Exception:
                pass
            self._finish()

    def _finish(self) -> None:
        cb, self._on_decoded = self._on_decoded, None
        if cb is not None and not self._stopped():
            try:
                cb()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Předčítání dalšího videa selhalo: %s", exc)
        _put_sentinel(self.queue, self.stop)

    def wait_meta(self) -> Optional[Dict[str, Any]]:
        while not self.meta_ready.wait(0.2):
            if self.indexer.stop_event.is_set():
                return None
        if self.meta is None and self.error:
            raise self.error[0]
        return self.meta

    def close(self) -> None:
        self.stop.set()
        # uvolnit frontu, ať se dekodér neblokuje na put()
        try:
            while True:
                self.queue.get_nowait()
        except queue.Empty:
            pass
        self.thread.join(timeout=10)


class ArchiveIndexer:
    """Inkrementální, přerušitelný indexer fotek a videí optimalizovaný pro externí USB HDD."""

    def __init__(
        self,
        config: FindexConfig,
        db: Optional[FindexDB] = None,
        visual_store: Optional[VectorStore] = None,
        face_store: Optional[VectorStore] = None,
        mock_ai: bool = False,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        interactive_gate: Optional[InteractiveGate] = None,
    ) -> None:
        self.config = config
        self.config.ensure_ssd_dirs()
        self.db = db or FindexDB(config.db_path)
        self.visual_store = visual_store or VectorStore(config.visual_vectors_path)
        self.face_store = face_store or VectorStore(config.face_vectors_path, expected_dim=512, model_name=config.face_model)
        self.mock_ai = mock_ai
        self.progress_callback = progress_callback
        self.interactive_gate = interactive_gate

        self.geocoder = OfflineGeocoder()
        ocr_pool = max(1, min(4, max(1, int(config.cpu_workers or 8) // 2)))
        self.ocr = OcrEngine(gpu_pool_size=ocr_pool, models_cache=config.models_cache_path) if config.enable_ocr else None
        self.vision = VisionPipeline(config, mock_ai=mock_ai)
        self.faces = FaceEngine(config, mock_ai=mock_ai)
        self.stop_event = threading.Event()
        self._error_log_lock = threading.Lock()
        # Náhledy (WebP), ostrost a OCR klíčových snímků běží na CPU jádrech mimo GPU vlákno,
        # takže grafika nečeká, než se uloží obrázek nebo přečte text.
        self._cpu_workers = max(2, min(int(config.cpu_workers or 8), os.cpu_count() or 4))
        self._cpu_pool: Optional[ThreadPoolExecutor] = None
        self._cpu_slots = threading.BoundedSemaphore(self._cpu_workers * 4)
        self.relinked = 0
        self.db.set_source_aliases(config.get_sources())

    def _yield_if_interactive(self, max_wait: Optional[float] = None) -> bool:
        if self.interactive_gate is None:
            return False
        return self.interactive_gate.yield_if_interactive(stop_event=self.stop_event, max_wait=max_wait)

    def accel_report(self) -> Dict[str, str]:
        """Na čem jednotlivé modely skutečně běží ("cuda" / "cpu" / "off" / "mock")."""
        if self.mock_ai:
            return {"siglip": "mock", "yolo": "mock", "faces": "mock", "ocr": "mock"}
        v = self.vision
        return {
            "siglip": (v.siglip.device if v.siglip is not None and self.config.enable_siglip else "off"),
            "yolo": (v.yolo.device if v.yolo is not None and self.config.enable_objects else "off"),
            "faces": (getattr(self.faces, "active_device", "cpu") if self.config.enable_faces else "off"),
            "ocr": (self.ocr.active_device if self.ocr is not None else "off"),
        }

    def _emit(self, payload: Dict[str, Any]) -> None:
        """Bezpečně předá průběh (např. webovému UI) — chyba v callbacku nesmí shodit indexaci."""
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(payload)
        except Exception:
            logger.debug("progress_callback selhal", exc_info=True)

    def _log_file_error(self, rel_path: str, exc: Exception | str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        msg = f"[{ts}] {rel_path}: {exc}\n"
        with self._error_log_lock:
            try:
                with open(self.config.error_log_path, "a", encoding="utf-8") as f:
                    f.write(msg)
            except Exception:
                pass

    def _vram_postfix(self) -> str:
        info = get_gpu_vram_info()
        if info["total_gb"]:
            return f"VRAM {info['used_gb']:.1f}/{info['total_gb']:.1f}GB"
        return "CPU"

    def discover_pending_files(
        self,
        archive_root: Path,
        limit: Optional[int] = None,
        reindex_errors: bool = False,
        source_id: int = 1,
    ) -> Tuple[List[ScanCandidate], List[ScanCandidate], int]:
        """
        Prochází kořen externího archivu striktně read-only v seřazeném pořadí přes ``os.scandir``
        (na Windows využívá cachovaná metadata ``WIN32_FIND_DATA`` bez dodatečných ``stat()``/``resolve()``
        volání na USB HDD) a porovnává ``(rel_path, file_size, mtime)`` proti SQLite.
        """
        existing = self.db.get_indexed_signature_map(source_id)
        seen: set = set()
        self.relinked = getattr(self, "relinked", 0)
        photos: List[ScanCandidate] = []
        videos: List[ScanCandidate] = []
        skipped = 0

        root_resolved = archive_root.resolve()
        # Nikdy neindexovat vlastní interní data Findexu (náhledy WebP, výřezy obličejů…),
        # pokud leží na stejném disku, který uživatel indexuje celý.
        excluded_roots: List[str] = []
        for p in (
            self.config.data_path,
            self.config.thumbs_dir,
            self.config.faces_dir,
            self.config.custom_objects_dir,
            self.config.models_cache_path,
        ):
            try:
                excluded_roots.append(str(Path(p).resolve()))
            except OSError:
                pass

        def _is_excluded_dir(abs_dir_path: str) -> bool:
            for ex in excluded_roots:
                if relative_subpath(abs_dir_path, ex) == "":
                    return True
            return False

        scanned = 0
        # Iterativní zásobník (abs_dir, rel_dir_posix) zachovávající deterministické setříděné pořadí
        stack: List[Tuple[str, str]] = [(str(root_resolved), "")]

        while stack:
            if self.stop_event.is_set():
                break
            cur_dir, rel_dir = stack.pop()
            subdirs: List[Tuple[str, str]] = []
            file_entries: List[os.DirEntry[str]] = []

            try:
                with os.scandir(cur_dir) as it:
                    for entry in it:
                        name = entry.name
                        if name.startswith("."):
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if name.lower() not in _IGNORED_DIRS_LOWER and not _is_excluded_dir(entry.path):
                                    sub_rel = f"{rel_dir}/{name}" if rel_dir else name
                                    subdirs.append((entry.path, sub_rel))
                                continue
                            if not entry.is_file(follow_symlinks=True):
                                continue
                        except OSError as exc:
                            self._log_file_error(entry.path, exc)
                            continue
                        file_entries.append(entry)
            except OSError as exc:
                self._log_file_error(cur_dir, exc)
                continue

            file_entries.sort(key=lambda e: e.name)
            for entry in file_entries:
                if self.stop_event.is_set():
                    break
                fname = entry.name
                _, ext = os.path.splitext(fname)
                ext = ext.lower()
                if ext in PHOTO_EXTENSIONS:
                    mtype = "photo"
                elif ext in VIDEO_EXTENSIONS:
                    mtype = "video"
                else:
                    continue

                scanned += 1
                if scanned % 250 == 0:
                    self._emit({"stage": "scanning", "scanned": scanned, "current": fname})
                    self._yield_if_interactive(max_wait=0.3)
                try:
                    st = entry.stat(follow_symlinks=entry.is_symlink())
                except OSError as exc:
                    self._log_file_error(entry.path, exc)
                    continue

                rel_p = f"{rel_dir}/{fname}" if rel_dir else fname
                file_size = int(st.st_size)
                mtime = round(float(st.st_mtime), 3)

                seen.add(rel_p)
                prev = existing.get(rel_p)
                if prev is not None:
                    _, prev_size, prev_mtime, prev_status = prev
                    same_sig = same_file_signature(prev_size, prev_mtime, file_size, mtime)
                    if same_sig and (prev_status == "ok" or not reindex_errors):
                        skipped += 1
                        continue

                cand = ScanCandidate(
                    abs_path=Path(entry.path),
                    rel_path=rel_p,
                    folder=rel_dir,
                    filename=fname,
                    media_type=mtype,
                    file_size=file_size,
                    mtime=mtime,
                    source_id=int(source_id),
                )
                if mtype == "photo":
                    photos.append(cand)
                else:
                    videos.append(cand)

                if limit is not None and (len(photos) + len(videos)) >= limit:
                    return photos, videos, skipped

            # Vložit podsložky v obráceném pořadí, aby se ze zásobníku zpracovávaly abecedně
            subdirs.sort(key=lambda item: item[1], reverse=True)
            stack.extend(subdirs)

        if not self.stop_event.is_set():
            photos, videos, n = self._relink_moved(existing, seen, photos, videos)
            skipped += n
        return photos, videos, skipped

    def _relink_moved(
        self,
        existing: Dict[str, Tuple[int, int, float, str]],
        seen: set,
        photos: List[ScanCandidate],
        videos: List[ScanCandidate],
    ) -> Tuple[List[ScanCandidate], List[ScanCandidate], int]:
        """
        Přesunuté / přejmenované soubory (i celé složky) nepotřebují znovu AI: soubor, který zmizel
        ze staré cesty, a „nový“ soubor se stejným jménem, velikostí a časem je tentýž soubor.
        Jen se mu přepíše cesta — popisy, obličeje, předměty i vektory zůstanou.
        """
        gone: Dict[Tuple[str, int], List[Tuple[int, float, str]]] = {}
        for rel, (mid, size, mtime, status) in existing.items():
            if rel not in seen and status == "ok":
                name = rel.rsplit("/", 1)[-1].lower()
                gone.setdefault((name, int(size)), []).append((mid, float(mtime), rel))
        if not gone:
            return photos, videos, 0
        pending_updates: List[Tuple[int, str, str, str, float]] = []

        def keep(c: ScanCandidate) -> bool:
            if c.rel_path in existing:
                return True  # změněný soubor na stejném místě → indexovat
            pool = gone.get((c.filename.lower(), int(c.file_size)))
            if not pool:
                return True
            for i, (mid, mtime, _old) in enumerate(pool):
                if same_file_signature(c.file_size, mtime, c.file_size, c.mtime):
                    pool.pop(i)
                    pending_updates.append((int(mid), c.rel_path, c.folder, c.filename, float(c.mtime)))
                    return False
            return True

        photos = [c for c in photos if keep(c)]
        videos = [c for c in videos if keep(c)]
        relinked = self.db.relink_media_batch(pending_updates) if pending_updates else 0
        self.relinked += relinked
        if relinked:
            logger.info("Přesunuté soubory: %d přepojeno bez nové indexace", relinked)
        return photos, videos, relinked

    def _prepare_photo_cpu(self, cand: ScanCandidate, raw_bytes: bytes) -> PreparedPhoto:
        """CPU fáze (Ryzen 7 9700X): hash, rychlé DCT/HEIF dekódování, EXIF, geocoding, WebP náhled, RapidOCR."""
        self._yield_if_interactive(max_wait=0.5)
        try:
            content_hash = compute_partial_hash_from_bytes(
                raw_bytes, chunk_kb=self.config.duplicate_partial_hash_kb
            )
            # Jedno dekódování ve vyšším rozlišení: z něj čte OCR (drobné písmo), ostatní AI dostane 1024 px
            orig_img, detail_img, (full_w, full_h) = open_image_for_indexing(raw_bytes, max_side=PHOTO_DETAIL_SIDE)
            rgb_img = detail_img
            if max(detail_img.size) > PHOTO_AI_SIDE:
                rgb_img = detail_img.copy()
                rgb_img.thumbnail((PHOTO_AI_SIDE, PHOTO_AI_SIDE), Image.Resampling.BILINEAR)
            meta = extract_photo_metadata(
                orig_img, filename=cand.filename, mtime=cand.mtime, geocoder=self.geocoder
            )
            # Skutečné zobrazovací rozměry originálu po EXIF rotaci (důležité pro detekci duplicit)
            meta["width"], meta["height"] = full_w, full_h

            thumb_rel = save_webp_thumbnail(
                rgb_img,
                thumbs_dir=self.config.thumbs_dir,
                key_seed=f"photo:{cand.key}:{cand.file_size}:{cand.mtime}",
                max_size=self.config.thumb_max_size,
                quality=self.config.thumb_quality,
            )

            ocr_text = ""
            if self.ocr is not None and self.config.enable_ocr:
                self._yield_if_interactive(max_wait=0.4)
                ocr_text = self.ocr.extract_text(detail_img)

            try:
                orig_img.close()
            except Exception:
                pass

            return PreparedPhoto(
                candidate=cand,
                rgb_image=rgb_img,
                metadata=meta,
                thumb_rel_path=thumb_rel,
                ocr_text=ocr_text,
                content_hash=content_hash,
            )
        except Exception as exc:
            self._log_file_error(cand.rel_path, exc)
            return PreparedPhoto(candidate=cand, error=str(exc))

    def _commit_photo_batch(self, batch: List[PreparedPhoto]) -> Tuple[int, int]:
        """GPU fáze (RTX 5060 Ti) + atomický zápis dávky fotek do SQLite a float16 vektorů."""
        if not batch:
            return 0, 0

        ok_items = [p for p in batch if p.error is None and p.rgb_image is not None]
        err_items = [p for p in batch if p.error is not None or p.rgb_image is None]

        # 1. SigLIP 2 embeddingy (dávkově na GPU, s půlením při OOM nebo chybě jednoho obrázku)
        visual_vecs: Optional[np.ndarray] = None
        if ok_items and self.config.enable_siglip:
            self._yield_if_interactive(max_wait=0.8)
            try:
                visual_vecs = self.vision.encode_images(
                    [p.rgb_image for p in ok_items],  # type: ignore[arg-type]
                    interactive_gate=self.interactive_gate,
                    stop_event=self.stop_event,
                )
            except Exception as exc:
                _cuda_empty_cache()
                gc.collect()
                if len(batch) > 1:
                    logger.warning("GPU dávka SigLIP (%d fotek) selhala (%s) — dělím na poloviny", len(batch), exc)
                    mid_i = len(batch) // 2
                    ok1, err1 = self._commit_photo_batch(batch[:mid_i])
                    ok2, err2 = self._commit_photo_batch(batch[mid_i:])
                    return ok1 + ok2, err1 + err2
                logger.warning("SigLIP selhal pro %s: %s", ok_items[0].candidate.rel_path, exc)
                self._log_file_error(ok_items[0].candidate.rel_path, exc)
                ok_items[0].error = f"GPU chyba (SigLIP): {exc}"
                err_items.extend(ok_items)
                ok_items = []

        # 2. YOLO11m detekce objektů (dávkově na GPU, s půlením při OOM)
        batch_dets: List[List[Dict[str, Any]]] = [[] for _ in ok_items]
        if ok_items and self.config.enable_objects:
            self._yield_if_interactive(max_wait=0.8)
            try:
                batch_dets = self.vision.detect_objects(
                    [p.rgb_image for p in ok_items],  # type: ignore[arg-type]
                    interactive_gate=self.interactive_gate,
                    stop_event=self.stop_event,
                )
            except Exception as exc:
                _cuda_empty_cache()
                gc.collect()
                if len(batch) > 1:
                    logger.warning("GPU dávka YOLO (%d fotek) selhala (%s) — dělím na poloviny", len(batch), exc)
                    mid_i = len(batch) // 2
                    ok1, err1 = self._commit_photo_batch(batch[:mid_i])
                    ok2, err2 = self._commit_photo_batch(batch[mid_i:])
                    return ok1 + ok2, err1 + err2
                logger.warning("YOLO selhal pro %s: %s — ukládám bez detekcí objektů", ok_items[0].candidate.rel_path, exc)
                batch_dets = [[] for _ in ok_items]

        # 3. InsightFace detekce obličejů + 512D embeddingy + WebP výřezy
        batch_faces: List[List[Dict[str, Any]]] = [[] for _ in ok_items]
        if ok_items and self.config.enable_faces:
            for idx, p in enumerate(ok_items):
                if idx % 6 == 0:
                    self._yield_if_interactive(max_wait=0.6)
                assert p.rgb_image is not None
                # Druhý, podrobný průchod jen tam, kde detekce předmětů vidí člověka (nebo je vypnutá)
                people = not self.config.enable_objects or any(d.get("label_en") == "person" for d in batch_dets[idx])
                try:
                    batch_faces[idx] = self.faces.detect_faces(
                        p.rgb_image,
                        crop_key_prefix=f"photo:{p.candidate.key}",
                        save_crops=True,
                        thorough=people,
                    )
                except Exception as exc:
                    logger.warning("InsightFace selhal pro %s: %s", p.candidate.rel_path, exc)

        # 4. Připojit float16 vektory na SSD (před commitem do SQLite -> crash-safe!)
        emb_indices: List[Optional[int]] = [None] * len(ok_items)
        if visual_vecs is not None and visual_vecs.shape[0] == len(ok_items):
            assigned = self.visual_store.append(visual_vecs, model_name=self.vision.embedding_model_name)
            emb_indices = [int(x) for x in assigned]

        all_face_vecs: List[np.ndarray] = []
        face_flat_refs: List[Dict[str, Any]] = []
        for f_list in batch_faces:
            for f_item in f_list:
                all_face_vecs.append(f_item["embedding"])
                face_flat_refs.append(f_item)
        if all_face_vecs:
            face_indices = self.face_store.append(
                np.vstack(all_face_vecs),
                model_name="mock-face-512d" if self.mock_ai else self.config.face_model,
            )
            for f_ref, f_idx in zip(face_flat_refs, face_indices):
                f_ref["embedding_idx"] = int(f_idx)

        # 5. Atomický commit do SQLite + FTS5
        self._yield_if_interactive(max_wait=0.5)
        synced_ids: List[int] = []
        with self.db.transaction() as conn:
            for p, e_idx, dets, faces in zip(ok_items, emb_indices, batch_dets, batch_faces):
                rec = {
                    "source_id": p.candidate.source_id,
                    "rel_path": p.candidate.rel_path,
                    "folder": p.candidate.folder,
                    "filename": p.candidate.filename,
                    "media_type": "photo",
                    "file_size": p.candidate.file_size,
                    "mtime": p.candidate.mtime,
                    "ocr_text": p.ocr_text,
                    "thumb_rel_path": p.thumb_rel_path,
                    "content_hash": p.content_hash,
                    "embedding_idx": e_idx,
                    "status": "ok",
                    **p.metadata,
                }
                mid = self.db.upsert_media(rec, conn=conn)
                self.db.insert_detections(mid, dets, conn=conn)
                self.db.insert_faces(mid, faces, conn=conn)
                synced_ids.append(mid)

            for p in err_items:
                rec = {
                    "source_id": p.candidate.source_id,
                    "rel_path": p.candidate.rel_path,
                    "folder": p.candidate.folder,
                    "filename": p.candidate.filename,
                    "media_type": "photo",
                    "file_size": p.candidate.file_size,
                    "mtime": p.candidate.mtime,
                    "status": "error",
                    "error_msg": (p.error or "Neznámá chyba")[:500],
                }
                self.db.upsert_media(rec, conn=conn)

            self.db.sync_fts_for_media_ids(synced_ids, conn=conn)

        # Uvolnit obrázky v RAM ihned po commitu
        for p in batch:
            p.rgb_image = None

        return len(ok_items), len(err_items)

    def _warmup_models(self) -> None:
        """Předehřeje GPU modely souběžně s počátečním čtením souborů z externího disku."""
        if self.mock_ai or self.stop_event.is_set():
            return
        try:
            from findex.gpu_runtime import prepare_onnxruntime_gpu

            prepare_onnxruntime_gpu()
        except Exception:
            pass
        if not self.config.phased_gpu_mode:
            self.vision.warmup(stop_event=self.stop_event)
            if self.config.enable_faces and not self.stop_event.is_set():
                try:
                    self.faces.load()
                except Exception:
                    logger.warning("Předběžné načtení InsightFace selhalo, zkusím později při dávce", exc_info=True)

    def _index_photos(
        self,
        photos: List[ScanCandidate],
        show_progress: bool = True,
    ) -> Dict[str, int]:
        """Producer-consumer průchod všemi fotkami: 1 HDD reader -> N CPU workers -> 1 GPU batch consumer."""
        if not photos:
            return {"indexed": 0, "errors": 0}

        if not self.mock_ai:
            try:
                from findex.gpu_runtime import prepare_onnxruntime_gpu

                prepare_onnxruntime_gpu()
            except Exception:
                pass

        raw_q: queue.Queue[Any] = queue.Queue(maxsize=max(16, int(self.config.hdd_read_queue_size or 128)))
        prepared_q: queue.Queue[Any] = queue.Queue(maxsize=max(16, int(self.config.commit_batch_size or 64) * 2))

        def hdd_reader_worker() -> None:
            lower_current_thread_priority()
            try:
                for cand in photos:
                    if self.stop_event.is_set():
                        break
                    self._yield_if_interactive(max_wait=0.5)
                    try:
                        if cand.file_size > _MAX_PHOTO_BYTES:
                            raise ValueError(
                                f"Soubor fotky je příliš velký ({cand.file_size // (1024 * 1024)} MB > 300 MB)"
                            )
                        raw_bytes = cand.abs_path.read_bytes()
                        if not _put_cancellable(raw_q, (cand, raw_bytes, None), self.stop_event):
                            break
                    except Exception as exc:
                        self._log_file_error(cand.rel_path, exc)
                        if not _put_cancellable(raw_q, (cand, None, str(exc)), self.stop_event):
                            break
            finally:
                _put_sentinel(raw_q, self.stop_event)

        def cpu_prep_coordinator() -> None:
            lower_current_thread_priority()
            workers = max(1, min(int(self.config.cpu_workers or 8), os.cpu_count() or 4))
            max_in_flight = max(workers * 2, 8)
            in_flight = threading.Semaphore(max_in_flight)

            def _worker_task(cand: ScanCandidate, raw_bytes: bytes) -> None:
                try:
                    if self.stop_event.is_set():
                        return
                    res = self._prepare_photo_cpu(cand, raw_bytes)
                    _put_cancellable(prepared_q, res, self.stop_event)
                finally:
                    in_flight.release()

            try:
                with ThreadPoolExecutor(max_workers=workers, initializer=lower_current_thread_priority) as pool:
                    while not self.stop_event.is_set():
                        try:
                            item = raw_q.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if item is _SENTINEL:
                            break
                        cand, raw_bytes, read_err = item
                        if read_err is not None or raw_bytes is None:
                            if not _put_cancellable(
                                prepared_q,
                                PreparedPhoto(candidate=cand, error=read_err or "Chyba čtení"),
                                self.stop_event,
                            ):
                                break
                            continue
                        while not in_flight.acquire(timeout=0.2):
                            if self.stop_event.is_set():
                                break
                        if self.stop_event.is_set():
                            break
                        try:
                            pool.submit(_worker_task, cand, raw_bytes)
                        except Exception:
                            in_flight.release()
                            raise
            finally:
                _put_sentinel(prepared_q, self.stop_event)

        t_reader = threading.Thread(target=hdd_reader_worker, name="findex-hdd-reader", daemon=True)
        t_cpu = threading.Thread(target=cpu_prep_coordinator, name="findex-cpu-prep", daemon=True)
        t_reader.start()
        t_cpu.start()

        commit_n = max(1, int(self.config.commit_batch_size or 64))
        # První menší dávka (max 16 fotek) zajistí okamžitý náběh GPU a průběhu v UI; další běží naplno po commit_n
        target_n = min(commit_n, 16)
        batch: List[PreparedPhoto] = []
        indexed_ok = 0
        indexed_err = 0
        batches_done = 0
        last_rel = ""

        pbar = tqdm(
            total=len(photos),
            desc="Fotky",
            unit="foto",
            disable=not show_progress,
            dynamic_ncols=True,
        )
        try:
            # Načíst GPU modely ihned paralelně, zatímco HDD reader + CPU workers chystají první dávku
            self._warmup_models()

            while True:
                item = prepared_q.get()
                if item is _SENTINEL:
                    break
                batch.append(item)
                last_rel = item.candidate.rel_path
                if len(batch) >= target_n or self.stop_event.is_set():
                    ok_c, err_c = self._commit_photo_batch(batch)
                    indexed_ok += ok_c
                    indexed_err += err_c
                    batches_done += 1
                    pbar.update(len(batch))
                    pbar.set_postfix_str(self._vram_postfix())
                    batch.clear()
                    target_n = commit_n
                    if batches_done % 10 == 0:
                        gc.collect()
                        _cuda_empty_cache()
                    self._emit({
                        "stage": "photos",
                        "done": indexed_ok + indexed_err,
                        "total": len(photos),
                        "errors": indexed_err,
                        "current": last_rel,
                    })
                    if self.stop_event.is_set():
                        break

            if batch:
                ok_c, err_c = self._commit_photo_batch(batch)
                indexed_ok += ok_c
                indexed_err += err_c
                pbar.update(len(batch))
                pbar.set_postfix_str(self._vram_postfix())
                batch.clear()
                self._emit({
                    "stage": "photos",
                    "done": indexed_ok + indexed_err,
                    "total": len(photos),
                    "errors": indexed_err,
                    "current": last_rel,
                })
        except Exception:
            self.stop_event.set()
            raise
        finally:
            pbar.close()
            t_reader.join(timeout=5)
            t_cpu.join(timeout=5)
            gc.collect()

        return {"indexed": indexed_ok, "errors": indexed_err}

    def _cpu_submit(self, fn: Callable[..., Any], *args: Any) -> "Future[Any]":
        """Pošle CPU práci do sdíleného poolu (omezený počet rozpracovaných úloh = omezená RAM)."""
        if self._cpu_pool is None:
            self._cpu_pool = ThreadPoolExecutor(
                max_workers=self._cpu_workers,
                thread_name_prefix="findex-cpu",
                initializer=lower_current_thread_priority,
            )
        self._cpu_slots.acquire()
        try:
            fut = self._cpu_pool.submit(fn, *args)
        except BaseException:
            self._cpu_slots.release()
            raise
        fut.add_done_callback(lambda _f: self._cpu_slots.release())
        return fut

    def _shutdown_cpu_pool(self) -> None:
        pool, self._cpu_pool = self._cpu_pool, None
        if pool is not None:
            pool.shutdown(wait=True)

    def _start_video_decode(
        self, cand: ScanCandidate, on_decoded: Optional[Callable[[], None]] = None
    ) -> "_VideoDecode":
        qsize = max(64, max(4, int(self.config.siglip_batch_size or 64)) * 2)
        return _VideoDecode(self, cand, qsize, on_decoded)

    def _index_single_video(
        self,
        cand: ScanCandidate,
        frame_pbar: Optional[tqdm] = None,
        decode: Optional["_VideoDecode"] = None,
    ) -> Tuple[bool, int, Optional[str]]:
        """
        Zaindexuje jedno video sekvenčně přesně na 1 FPS:
        - SigLIP 2 + YOLO11m + InsightFace na každý 1FPS snímek.
        - Chytré sdílení WebP náhledů pro téměř totožné po sobě jdoucí snímky (cos_sim > 0.96).
        - Volitelné RapidOCR na klíčových snímcích při změně scény.
        - Atomický zápis celého videa do SQLite a float16 vektorů.
        """
        if decode is None:
            decode = self._start_video_decode(cand)
        try:
            meta = decode.wait_meta()
            if meta is None:  # zastaveno
                return False, 0, None

            cand_duration = float(meta.get("duration_sec") or 0.0)
            frame_records: List[Dict[str, Any]] = []
            buf_ts: List[float] = []
            buf_imgs: List[Image.Image] = []
            gpu_batch_n = max(4, int(self.config.siglip_batch_size or 64))
            scene_thresh = float(self.config.video_scene_sim_threshold or 0.96)

            last_rep_vec: Optional[np.ndarray] = None
            last_rep_thumb: Optional[str] = None
            last_rep_local_idx: Optional[int] = None

            best_cover_thumb: Optional[str] = None
            best_cover_score: float = -1.0
            video_ocr_lines: List[Any] = []  # Future[str] v pořadí klíčových snímků
            keyframe_jobs: List[Any] = []  # Future[(thumb_rel, sharpness)]

            def flush_frame_chunk() -> None:
                nonlocal last_rep_vec, last_rep_thumb, last_rep_local_idx
                if not buf_imgs:
                    return

                self._yield_if_interactive(max_wait=0.8)
                vecs = (
                    self.vision.encode_images(buf_imgs, interactive_gate=self.interactive_gate, stop_event=self.stop_event)
                    if self.config.enable_siglip
                    else None
                )
                self._yield_if_interactive(max_wait=0.8)
                dets_list = (
                    self.vision.detect_objects(buf_imgs, interactive_gate=self.interactive_gate, stop_event=self.stop_event)
                    if self.config.enable_objects
                    else [[] for _ in buf_imgs]
                )

                emb_indices: List[Optional[int]] = [None] * len(buf_imgs)
                if vecs is not None and vecs.shape[0] == len(buf_imgs):
                    emb_indices = [
                        int(x) for x in self.visual_store.append(vecs, model_name=self.vision.embedding_model_name)
                    ]

                chunk_face_vecs: List[np.ndarray] = []
                chunk_face_refs: List[Dict[str, Any]] = []
                for i, (ts, im) in enumerate(zip(buf_ts, buf_imgs)):
                    if i % 6 == 0:
                        self._yield_if_interactive(max_wait=0.6)
                    cur_vec = vecs[i] if (vecs is not None and i < vecs.shape[0]) else None
                    # Zjistit, zda jde o vizuálně téměř totožnou scénu jako předchozí reprezentant
                    is_same_scene = False
                    if (
                        cur_vec is not None
                        and last_rep_vec is not None
                        and last_rep_thumb is not None
                        and last_rep_local_idx is not None
                    ):
                        sim = cosine_similarity(cur_vec, last_rep_vec)
                        if sim > scene_thresh:
                            is_same_scene = True

                    frame_ocr = ""
                    if is_same_scene:
                        thumb_rel = last_rep_thumb
                        rep_local_idx = last_rep_local_idx
                        frame_records[last_rep_local_idx]["end_timestamp_sec"] = ts
                    else:
                        # Náhled + ostrost (pro titulní snímek) na CPU jádrech; cesta k náhledu
                        # je daná klíčem, výsledek se vyzvedne před zápisem do databáze.
                        thumb_rel = self._cpu_submit(
                            _thumb_and_sharpness,
                            im,
                            self.config.thumbs_dir,
                            f"vframe:{cand.key}:{ts:.3f}:{cand.mtime}",
                            self.config.thumb_max_size,
                            self.config.thumb_quality,
                        )
                        rep_local_idx = len(frame_records)
                        last_rep_vec = cur_vec
                        last_rep_thumb = thumb_rel
                        last_rep_local_idx = rep_local_idx
                        keyframe_jobs.append(thumb_rel)

                        # OCR na klíčových snímcích při změně scény (pool instancí, souběžně)
                        if (
                            self.ocr is not None
                            and self.config.enable_ocr
                            and self.config.enable_video_keyframe_ocr
                        ):
                            frame_ocr = self._cpu_submit(self.ocr.extract_text, im)
                            video_ocr_lines.append(frame_ocr)

                    # Detekce obličejů na každém 1FPS snímku — zápis embeddingů proběhne hromadně za celý chunk (šetří SSD fsync)
                    frame_faces: List[Dict[str, Any]] = []
                    if self.config.enable_faces:
                        try:
                            detected_f = self.faces.detect_faces(
                                im,
                                crop_key_prefix=f"vface:{cand.key}:{ts:.3f}",
                                save_crops=True,
                            )
                            if detected_f:
                                for f_obj in detected_f:
                                    chunk_face_vecs.append(f_obj["embedding"])
                                    chunk_face_refs.append(f_obj)
                                frame_faces = detected_f
                        except Exception as exc:
                            logger.warning("InsightFace selhal na videu %s @ %.1fs: %s", cand.rel_path, ts, exc)

                    frame_records.append(
                        {
                            "timestamp_sec": ts,
                            "end_timestamp_sec": ts,
                            "thumb_rel_path": thumb_rel,
                            "rep_local_idx": rep_local_idx,
                            "embedding_idx": emb_indices[i],
                            "ocr_text": frame_ocr,
                            "detections": dets_list[i],
                            "faces": frame_faces,
                        }
                    )

                if chunk_face_vecs:
                    f_idxs = self.face_store.append(
                        np.vstack(chunk_face_vecs),
                        model_name="mock-face-512d" if self.mock_ai else self.config.face_model,
                    )
                    for f_obj, fi in zip(chunk_face_refs, f_idxs):
                        f_obj["embedding_idx"] = int(fi)
                        # Uvolnit 512D float32 pole z frame_records ihned po uložení do VectorStore
                        f_obj.pop("embedding", None)

                if frame_pbar is not None:
                    frame_pbar.update(len(buf_imgs))
                    frame_pbar.set_postfix_str(self._vram_postfix())
                self._emit({
                    "stage": "video_frames",
                    "current": cand.rel_path,
                    "video_sec": float(buf_ts[-1]) if buf_ts else 0.0,
                    "video_duration": cand_duration,
                })

                buf_ts.clear()
                buf_imgs.clear()

            # 1 FPS snímky dekóduje vlákno _VideoDecode souběžně s GPU inferencí
            frame_q = decode.queue
            target_chunk_n = min(gpu_batch_n, 16)
            try:
                while not self.stop_event.is_set():
                    try:
                        item = frame_q.get(timeout=0.2)
                    except queue.Empty:
                        if not decode.thread.is_alive() and frame_q.empty():
                            break
                        continue
                    if item is _SENTINEL:
                        break
                    ts, frame_img = item
                    buf_ts.append(ts)
                    buf_imgs.append(frame_img)
                    if len(buf_imgs) >= target_chunk_n:
                        flush_frame_chunk()
                        target_chunk_n = gpu_batch_n

                if buf_imgs and not self.stop_event.is_set():
                    flush_frame_chunk()
            finally:
                decode.close()

            if decode.error and not self.stop_event.is_set():
                raise decode.error[0]

            # Vyzvednout CPU výsledky (náhledy, ostrost, OCR) — pořadí jako dřív
            for job in keyframe_jobs:
                thumb_rel_done, sharp = job.result()
                if sharp > best_cover_score:
                    best_cover_score = sharp
                    best_cover_thumb = thumb_rel_done
            for fr in frame_records:
                if isinstance(fr["thumb_rel_path"], Future):
                    fr["thumb_rel_path"] = fr["thumb_rel_path"].result()[0]
                if isinstance(fr["ocr_text"], Future):
                    fr["ocr_text"] = fr["ocr_text"].result() or ""
            video_ocr_lines = [x for x in (f.result() for f in video_ocr_lines) if x]

            if self.stop_event.is_set() and not frame_records:
                return False, 0, None

            # Pokud bylo video přerušeno uprostřed, neukládejme neúplné video — při příštím spuštění se dodělá celé
            if self.stop_event.is_set():
                return False, 0, None

            combined_ocr = "\n".join(dict.fromkeys(line.strip() for line in video_ocr_lines if line.strip()))
            cover_thumb = best_cover_thumb or (frame_records[0]["thumb_rel_path"] if frame_records else None)

            video_hash: Optional[str] = None
            try:
                video_hash = compute_partial_hash_from_file(
                    cand.abs_path,
                    chunk_kb=int(self.config.duplicate_partial_hash_kb or 64),
                )
            except OSError:
                video_hash = None

            self._yield_if_interactive(max_wait=0.5)
            with self.db.transaction() as conn:
                rec = {
                    "source_id": cand.source_id,
                    "rel_path": cand.rel_path,
                    "folder": cand.folder,
                    "filename": cand.filename,
                    "media_type": "video",
                    "file_size": cand.file_size,
                    "mtime": cand.mtime,
                    "ocr_text": combined_ocr,
                    "thumb_rel_path": cover_thumb,
                    "content_hash": video_hash,
                    "embedding_idx": None,
                    "status": "ok",
                    **meta,
                }
                media_id = self.db.upsert_media(rec, conn=conn)

                local_to_db_frame_id: Dict[int, int] = {}
                for l_idx, fr in enumerate(frame_records):
                    rep_local = fr["rep_local_idx"]
                    rep_db_id = local_to_db_frame_id.get(rep_local) if rep_local != l_idx else None
                    fid = self.db.insert_video_frame(
                        media_id=media_id,
                        timestamp_sec=fr["timestamp_sec"],
                        end_timestamp_sec=fr["end_timestamp_sec"],
                        thumb_rel_path=fr["thumb_rel_path"],
                        embedding_idx=fr["embedding_idx"],
                        scene_rep_frame_id=rep_db_id,
                        ocr_text=fr["ocr_text"],
                        conn=conn,
                    )
                    local_to_db_frame_id[l_idx] = fid
                    self.db.insert_detections(
                        media_id,
                        fr["detections"],
                        frame_id=fid,
                        timestamp_sec=fr["timestamp_sec"],
                        conn=conn,
                    )
                    self.db.insert_faces(
                        media_id,
                        fr["faces"],
                        frame_id=fid,
                        timestamp_sec=fr["timestamp_sec"],
                        conn=conn,
                    )

                self.db.sync_fts_for_media_ids([media_id], conn=conn)

            return True, len(frame_records), None
        except Exception as exc:
            decode.close()
            self._log_file_error(cand.rel_path, exc)
            with self.db.transaction() as conn:
                self.db.upsert_media(
                    {
                        "source_id": cand.source_id,
                        "rel_path": cand.rel_path,
                        "folder": cand.folder,
                        "filename": cand.filename,
                        "media_type": "video",
                        "file_size": cand.file_size,
                        "mtime": cand.mtime,
                        "status": "error",
                        "error_msg": str(exc)[:500],
                    },
                    conn=conn,
                )
            return False, 0, str(exc)

    def _consolidate_overlapping_sources(self) -> Dict[int, int]:
        """
        Pojistka před spuštěním skenu: pokud má uživatel v konfiguraci současně nadřazený disk
        i starší podsložky uvnitř něj, sloučí podsložky pod nadřazený zdroj bez nové indexace.
        Vrátí mapu ``{pohlcené_source_id: cílové_source_id}``.
        """
        pairs = source_statuses(self.config)
        if len(pairs) < 2:
            return {}
        resolved_map: List[Tuple[int, str, str]] = []
        for src, st in pairs:
            p = str(st.resolved_path or src.get("root") or "").strip()
            if p:
                resolved_map.append((int(src["id"]), p, str(src.get("alias") or "")))
        # Mělčí (nadřazené) cesty jako první
        resolved_map.sort(key=lambda item: (len(item[1].replace("\\", "/").strip("/")), item[0]))

        absorbed: Dict[int, int] = {}
        changed = False
        for i, (pid, proot, palias) in enumerate(resolved_map):
            if pid in absorbed:
                continue
            for cid, croot, calias in resolved_map[i + 1 :]:
                if cid in absorbed:
                    continue
                prefix = relative_subpath(croot, proot)
                if prefix is not None:
                    res = self.db.adopt_source_media(cid, pid, prefix)
                    self.config.remove_source(cid)
                    absorbed[cid] = pid
                    changed = True
                    logger.info(
                        "Sloučena podsložka „%s“ (#%d) pod nadřazený zdroj „%s“ (#%d): %d položek zachováno",
                        calias,
                        cid,
                        palias,
                        pid,
                        res["moved"],
                    )
        if changed:
            self.config.save()
            clear_resolve_cache()
            self.db.set_source_aliases(self.config.get_sources())
        return absorbed

    def run(
        self,
        archive_override: Optional[Path | str] = None,
        limit: Optional[int] = None,
        reindex_errors: bool = False,
        show_progress: bool = True,
        install_signal_handlers: bool = True,
        source_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        Spustí inkrementální indexaci (fotky + videa na 1 FPS) všech připojených zdrojů,
        nebo jen ``source_ids``. Nezměněné soubory se přeskočí, přesunuté přepojí.
        """
        t0 = time.perf_counter()

        targets: List[Tuple[int, Path, str]] = []
        offline: List[str] = []
        if archive_override:
            root = Path(archive_override).resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Složka archivu neexistuje: {root}")
            # Patří složka k některému zdroji? Jinak se bere jako zdroj č. 1 (staré chování CLI)
            sid = 1
            for src, st in source_statuses(self.config):
                if st.connected and st.resolved_path and Path(st.resolved_path).resolve() == root:
                    sid = int(src["id"])
            targets.append((sid, root, ""))
        else:
            absorbed = self._consolidate_overlapping_sources()
            wanted = (
                {absorbed.get(int(i), int(i)) for i in source_ids}
                if source_ids
                else None
            )
            for src, st in source_statuses(self.config):
                if wanted is not None and int(src["id"]) not in wanted:
                    continue
                if st.connected and st.resolved_path:
                    targets.append((int(src["id"]), Path(st.resolved_path), src["alias"]))
                else:
                    offline.append(src["alias"])
            if not targets:
                raise RuntimeError(resolve_archive_root(self.config).message)
        root = targets[0][1]
        self.relinked = 0

        prev_sigint = None
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _handle_sigint(signum: int, frame: Any) -> None:
                if not self.stop_event.is_set():
                    print("\n[Findex] Přijato přerušení (Ctrl+C) — bezpečně dokončuji aktuální dávku a ukládám DB...")
                    self.stop_event.set()
            prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)

        try:
            photos: List[ScanCandidate] = []
            videos: List[ScanCandidate] = []
            skipped = 0
            for sid, src_root, alias in targets:
                if self.stop_event.is_set():
                    break
                left = None if limit is None else max(0, limit - len(photos) - len(videos))
                if left == 0:
                    break
                if alias:
                    self._emit({"stage": "scanning", "scanned": 0, "current": alias})
                p_, v_, sk = self.discover_pending_files(
                    src_root, limit=left, reindex_errors=reindex_errors, source_id=sid
                )
                photos += p_
                videos += v_
                skipped += sk

            self._emit({
                "stage": "discovered",
                "photos": len(photos),
                "videos": len(videos),
                "videos_bytes": sum(int(v.file_size or 0) for v in videos),
                "skipped": skipped,
            })
            self.db.set_meta("embedding_model", self.vision.embedding_model_name)

            photo_res = self._index_photos(photos, show_progress=show_progress)

            videos_ok = 0
            videos_err = 0
            total_video_frames = 0
            videos_bytes_done = 0

            if videos and not self.stop_event.is_set():
                if not photos:
                    self._warmup_models()
                vid_pbar = tqdm(
                    total=len(videos),
                    desc="Videa",
                    unit="video",
                    disable=not show_progress,
                    dynamic_ncols=True,
                )
                frame_pbar = tqdm(
                    desc="Video snímky (1 FPS)",
                    unit="snímek",
                    disable=not show_progress,
                    dynamic_ncols=True,
                )
                # Další video se začne číst, jakmile je to aktuální celé dekódované
                prefetched: Dict[int, _VideoDecode] = {}
                prefetch_lock = threading.Lock()

                def _prefetch(i: int) -> Callable[[], None]:
                    def start_next() -> None:
                        if i >= len(videos) or self.stop_event.is_set():
                            return
                        with prefetch_lock:
                            if i not in prefetched:
                                prefetched[i] = self._start_video_decode(videos[i], on_decoded=_prefetch(i + 1))
                    return start_next

                try:
                    for v_i, v_cand in enumerate(videos):
                        if self.stop_event.is_set():
                            break
                        v_size = int(v_cand.file_size or 0)
                        vid_pbar.set_description(f"Video: {v_cand.filename[:28]}")
                        self._emit({
                            "stage": "videos",
                            "done": videos_ok + videos_err,
                            "total": len(videos),
                            "frames": total_video_frames,
                            "videos_bytes_done": videos_bytes_done,
                            "video_bytes": v_size,
                            "errors": photo_res["errors"] + videos_err,
                            "current": v_cand.rel_path,
                        })
                        with prefetch_lock:
                            dec = prefetched.pop(v_i, None)
                            if dec is None:
                                dec = self._start_video_decode(v_cand, on_decoded=_prefetch(v_i + 1))
                        ok, n_frames, err = self._index_single_video(v_cand, frame_pbar=frame_pbar, decode=dec)
                        if ok:
                            videos_ok += 1
                            total_video_frames += n_frames
                        elif err is not None:
                            videos_err += 1
                        videos_bytes_done += v_size
                        vid_pbar.update(1)
                        vid_pbar.set_postfix_str(self._vram_postfix())
                        if (videos_ok + videos_err) % 5 == 0:
                            gc.collect()
                            _cuda_empty_cache()
                        self._emit({
                            "stage": "videos",
                            "done": videos_ok + videos_err,
                            "total": len(videos),
                            "frames": total_video_frames,
                            "videos_bytes_done": videos_bytes_done,
                            "video_bytes": 0,
                            "errors": photo_res["errors"] + videos_err,
                            "current": v_cand.rel_path,
                        })
                finally:
                    with prefetch_lock:
                        leftovers = list(prefetched.values())
                        prefetched.clear()
                    for dec in leftovers:
                        dec.close()
                    frame_pbar.close()
                    vid_pbar.close()

            self.db.set_meta("last_indexed_at", utc_now_iso())
            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "archive_root": str(root),
                "sources_indexed": [alias for _, _, alias in targets],
                "sources_offline": offline,
                "relinked": int(self.relinked),
                "skipped_unchanged": skipped,
                "photos_indexed": photo_res["indexed"],
                "photos_errors": photo_res["errors"],
                "videos_indexed": videos_ok,
                "videos_errors": videos_err,
                "video_frames_indexed": total_video_frames,
                "interrupted": self.stop_event.is_set(),
                "elapsed_sec": elapsed,
            }
        finally:
            self._shutdown_cpu_pool()
            if self.ocr is not None:
                self.ocr.unload()
            self.faces.unload()
            self.vision.release_vram()
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
