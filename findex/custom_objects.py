"""
Vlastní předměty: uživatel na fotce (nebo ve videu) označí výřez — „tohle není ovladač,
ale můj senzor Voltino TriSense“ — a Findex ten konkrétní předmět najde v celém archivu.

Jak to funguje (offline, nad už existujícími modely):

1. **Naučení z příkladu** — z originálu (nebo náhledu, když je HDD odpojen) se vyřízne
   čtvercový výřez kolem označeného obdélníku v několika variantách (těsný, s okolím,
   zrcadlený) a SigLIP 2 z nich spočítá vektory. Každý další potvrzený výskyt přidá
   předmětu nový „pohled“, každý odmítnutý výskyt přidá negativní příklad.
2. **Hledání ve dvou krocích** —
   (A) rychlý předvýběr kandidátů: podobnost celých fotek / scén videí (vektory už jsou
   v indexu) + fotky, kde YOLO vidělo stejnou (chybnou) třídu jako na příkladech;
   (B) ověření po oblastech: kandidát se rozřeže na víceúrovňovou mřížku výřezů + výřezy
   kolem YOLO detekcí a každý výřez se porovná s příklady. Vektory výřezů se ukládají do
   mezipaměti, takže každé další hledání (i jiného předmětu) je výrazně rychlejší
   a přepočet po potvrzení/odmítnutí trvá jen pár sekund.
3. **Dva druhy příznaků** — SigLIP 2 pozná, *co* to je („raketa“), DINOv2 pozná *ten konkrétní kus*
   (tvar, barvy, potisk). Vektor výřezu je jejich vážené spojení.
4. **Učení z odpovědí** — každý předmět má vlastní naučený klasifikátor (logistická regrese):
   pozitiva = označení + potvrzené nálezy (i s augmentacemi), negativa = odmítnuté nálezy
   a náhodné výřezy archivu. Skóre = podobnost k nejbližšímu příkladu + klasifikátor; čím víc
   odpovědí, tím víc se klasifikátoru věří (viz ``object_learning``).
5. **Samokalibrující se prahy** — z rozložení skóre pozadí (medián + MAD) a, jakmile jsou
   odpovědi, z křížově validovaných skóre potvrzených a odmítnutých míst. Citlivost jde
   doladit posuvníkem.
6. **Oprava YOLO štítků** — detekce, které model chybně pojmenoval (např. „ovladač“) a
   překrývají se s nalezeným předmětem, se skryjí z vyhledávání podle štítku.
"""

from __future__ import annotations

import io
import json
import logging
import math
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import ACTIVE_MATCH_SQL, FindexDB, utc_now_iso
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable
from findex.metadata import open_image_from_bytes
from findex.object_learning import (
    Group,
    Probe,
    auc,
    augment_positive_crops,
    calibrate_thresholds,
    classifier_weight,
    cross_validated_scores,
    fuse_scores,
    knn_scores,
    train_probe,
)
from findex.vectors import VectorStore, l2_normalize

logger = logging.getLogger(__name__)

# Výřezy se vždy dělají čtvercové v pixelech — stejně jako mřížka hledání, aby se porovnávalo
# „jablka s jablky“ (SigLIP obrázek deformuje na čtverec).
ENCODE_SIZE = 256
MAX_WORK_SIDE = 1600
POSITIVE_PADS = (0.0, 0.08, 0.18)
NEGATIVE_PADS = (0.0, 0.12)
GRID_LEVELS = ((0.62, 0.75), (0.4, 0.75), (0.27, 0.75))  # (strana / kratší strana, krok / strana)
DET_PAD = 0.12
MAX_POSITIVE_EXAMPLES = 60
MAX_NEGATIVE_EXAMPLES = 200
SENSITIVITY_MIN, SENSITIVITY_MAX = -2, 2


class CustomObjectError(Exception):
    """Chyba srozumitelná pro uživatele (zobrazí se v UI)."""


# ==============================================================================
# Geometrie výřezů
# ==============================================================================


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def normalize_bbox(bbox: Sequence[float]) -> List[float]:
    if bbox is None or len(bbox) != 4:
        raise CustomObjectError("Neplatný výběr oblasti.")
    x1, y1, x2, y2 = (_clamp01(v) for v in bbox)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if (x2 - x1) < 0.01 or (y2 - y1) < 0.01:
        raise CustomObjectError("Označená oblast je příliš malá — táhněte myší přes celý předmět.")
    return [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)]


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def bbox_overlap_of(a: Sequence[float], b: Sequence[float]) -> float:
    """Jaká část plochy ``a`` leží uvnitř ``b``."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def square_box_px(bbox: Sequence[float], width: int, height: int, pad: float) -> Tuple[int, int, int, int]:
    """Čtvercový (v pixelech) výřez kolem normalizovaného obdélníku s okrajem ``pad`` na každé straně."""
    x1, y1, x2, y2 = bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    side = max(side, 24.0)
    side_w = min(side, float(width))
    side_h = min(side, float(height))
    left = min(max(0.0, cx - side_w / 2.0), width - side_w)
    top = min(max(0.0, cy - side_h / 2.0), height - side_h)
    return int(round(left)), int(round(top)), int(round(left + side_w)), int(round(top + side_h))


def px_to_norm(box: Tuple[int, int, int, int], width: int, height: int) -> List[float]:
    return [
        round(box[0] / width, 4),
        round(box[1] / height, 4),
        round(box[2] / width, 4),
        round(box[3] / height, 4),
    ]


def _positions(length: float, side: float, stride: float) -> List[float]:
    if side >= length:
        return [0.0]
    n = int(math.ceil((length - side) / stride)) + 1
    return [float(v) for v in np.linspace(0.0, length - side, n)]


def grid_regions_px(width: int, height: int) -> List[Tuple[int, int, int, int]]:
    """Celý snímek + víceúrovňová mřížka čtvercových oken (překryv 25 %)."""
    boxes: List[Tuple[int, int, int, int]] = [(0, 0, width, height)]
    short = float(min(width, height))
    for frac, stride_frac in GRID_LEVELS:
        side = frac * short
        stride = side * stride_frac
        for y in _positions(height, side, stride):
            for x in _positions(width, side, stride):
                boxes.append((int(round(x)), int(round(y)), int(round(x + side)), int(round(y + side))))
    return boxes


def exact_box_px(bbox: Sequence[float], width: int, height: int, pad: float = 0.04) -> Tuple[int, int, int, int]:
    """Obdélník přesně podle předmětu (pro protáhlé věci — raketa, tyč — kde by čtverec byl hlavně pozadí)."""
    x1, y1, x2, y2 = bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    l, t = max(0.0, x1 - px), max(0.0, y1 - py)
    r, b = min(float(width), x2 + px), min(float(height), y2 + py)
    return int(round(l)), int(round(t)), int(round(max(r, l + 8))), int(round(max(b, t + 8)))


def bbox_aspect(bbox: Sequence[float], width: int, height: int) -> float:
    return max(1e-3, (bbox[2] - bbox[0]) * width) / max(1e-3, (bbox[3] - bbox[1]) * height)


def crop_for_encoding(img: Image.Image, box: Tuple[int, int, int, int]) -> Image.Image:
    crop = img.crop(box)
    if crop.size != (ENCODE_SIZE, ENCODE_SIZE):
        crop = crop.resize((ENCODE_SIZE, ENCODE_SIZE), Image.Resampling.BILINEAR)
    return crop


# ==============================================================================
# Prahy
# ==============================================================================


# Absolutní spodní hranice pro SigLIP 2 (podobnost obraz–obraz): nesouvisející výřezy
# mívají ~0.2–0.5, tentýž předmět na jiné fotce ~0.7–0.9. Chrání před zhroucením
# statistického prahu, když je rozložení pozadí neobvyklé (např. archiv samých podobných fotek).
SIGLIP_FLOOR_AUTO = 0.62
SIGLIP_FLOOR_REVIEW = 0.5
# SigLIP 2 + DINOv2: DINOv2 dává nesouvisejícím výřezům nižší podobnost (~0.1–0.4) než SigLIP
HYBRID_FLOOR_AUTO = 0.55
HYBRID_FLOOR_REVIEW = 0.4
# Váhy (kvadráty) částí spojeného vektoru: kosinová podobnost = 0.45·SigLIP + 0.55·DINOv2
HYBRID_WEIGHTS = (0.45, 0.55)
BACKGROUND_SAMPLE = 3000


def compute_thresholds(
    bg_median: float,
    bg_mad: float,
    loo: Optional[float],
    sensitivity: int,
    floor_auto: float = 0.0,
    floor_review: float = 0.0,
) -> Tuple[float, float]:
    """
    Prahy (jistá shoda, návrh ke kontrole) z rozložení podobností pozadí.
    ``sensitivity`` −2 (přísné) … +2 (najde víc, ale s více omyly).
    """
    sens = max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, int(sensitivity)))
    mad = max(0.008, float(bg_mad))
    med = float(bg_median)
    # Horní meze (u velmi rozptýleného pozadí) — návrhy ke kontrole vždy s rozumným odstupem pod jistými
    cap_auto = med + (0.9 - 0.02 * sens) * (1.0 - med)
    cap_review = med + (0.78 - 0.04 * sens) * (1.0 - med)
    t_auto = min(med + (7.0 - 1.25 * sens) * mad, cap_auto)
    t_review = min(med + (4.5 - 0.9 * sens) * mad, cap_review, t_auto - 0.005)
    if loo is not None and loo > t_review:
        # Různé pohledy na tentýž předmět si jsou podobné aspoň takto — shody na této
        # úrovni už jsou spolehlivé, i když vycházejí pod statistickým prahem.
        # (jen napůl: podobné, ale jiné věci mohou ležet hned pod tím — ty patří ke kontrole)
        t_auto = max(t_review + 0.005, min(t_auto, 0.5 * (t_auto + float(loo) - 0.01)))
    shift = 0.04 * sens  # citlivost posouvá i absolutní hranice
    t_review = max(t_review, floor_review - shift) if floor_review else t_review
    t_auto = max(t_auto, floor_auto - shift, t_review + 0.005) if floor_auto else t_auto
    return round(t_auto, 4), round(t_review, 4)


def score_regions(region_vecs: np.ndarray, pos: np.ndarray, neg: Optional[np.ndarray]) -> np.ndarray:
    """Podobnost výřezů k předmětu: nejbližší pozitivní příklad, penalizace za blízkost k negativním."""
    if region_vecs.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    return knn_scores(region_vecs, pos, neg)


@dataclass
class ObjectModel:
    """Vše, co se o předmětu ví při jednom hledání."""

    oid: int
    pos: np.ndarray
    neg: Optional[np.ndarray]
    seen: List[str]
    loo: Optional[float]
    groups: List[Group]
    probe: Optional[Probe] = None
    beta: float = 0.0
    cv_pos: Optional[List[float]] = None
    cv_neg: Optional[List[float]] = None

    @property
    def n_pos_groups(self) -> int:
        return sum(1 for g in self.groups if g.label == 1)

    @property
    def n_neg_groups(self) -> int:
        return sum(1 for g in self.groups if g.label == 0)

    def score(self, V: np.ndarray) -> np.ndarray:
        k = knn_scores(V, self.pos, self.neg)
        p = self.probe.predict(V) if self.probe is not None else None
        return fuse_scores(k, p, self.beta)


def _robust_stats(scores: np.ndarray) -> Tuple[float, float]:
    if scores.size == 0:
        return 0.5, 0.05
    if scores.size > 400_000:
        rng = np.random.default_rng(0)
        scores = rng.choice(scores, 400_000, replace=False)
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med))) * 1.4826
    return med, mad


# ==============================================================================
# Jednotky prohledávání: fotka nebo scéna videa
# ==============================================================================


@dataclass
class Unit:
    key: str
    media_id: int
    frame_id: Optional[int]
    embedding_idx: Optional[int]
    timestamp_sec: Optional[float]
    end_timestamp_sec: Optional[float]
    media_sig: str


def _json_or_none(raw: Any) -> Optional[Dict[str, Any]]:
    try:
        val = json.loads(raw) if raw else None
        return val if isinstance(val, dict) else None
    except Exception:
        return None


def unit_key(media_id: int, frame_id: Optional[int]) -> str:
    return f"f{int(frame_id)}" if frame_id is not None else f"m{int(media_id)}"


def extract_video_frame(path: Path, ts: float, max_side: int = 1280) -> Optional[Image.Image]:
    """Jeden snímek videa v čase ``ts`` (FFmpeg, nouzově PyAV)."""
    ffmpeg = find_ffmpeg_executable()
    if ffmpeg:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{max(0.0, float(ts)):.3f}", "-i", str(path),
            "-frames:v", "1",
            "-vf", f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease",
            "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, creationflags=CREATE_NO_WINDOW)
            if res.returncode == 0 and res.stdout:
                return Image.open(io.BytesIO(res.stdout)).convert("RGB")
        except Exception:
            logger.debug("FFmpeg snímek selhal", exc_info=True)
    try:
        import av  # type: ignore

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            container.seek(int(max(0.0, ts) / float(stream.time_base)), stream=stream, any_frame=False, backward=True)
            for frame in container.decode(stream):
                if frame.time is not None and frame.time + 1e-3 >= ts:
                    img = frame.to_image().convert("RGB")
                    img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                    return img
    except Exception:
        logger.debug("PyAV snímek selhal", exc_info=True)
    return None


# ==============================================================================
# Hlavní služba
# ==============================================================================


class CustomObjectEngine:
    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        visual_store: VectorStore,
        mock_ai: bool = False,
    ) -> None:
        self.config = config
        self.db = db
        self.visual_store = visual_store
        self.mock_ai = mock_ai or visual_store.model_name == "mock-vision-64d"
        self.region_store = VectorStore(config.region_vectors_path)
        self._vision: Any = None
        self._vision_lock = threading.Lock()
        self._lock = threading.RLock()
        # DINOv2 (konkrétní kus) — jen se skutečnými modely; když nejde načíst, jede se jen se SigLIP 2
        self.use_instance = (not self.mock_ai) and bool(getattr(config, "custom_instance_model", ""))
        self._instance: Any = None
        self._instance_failed = False
        self.instance_error: Optional[str] = None
        self._siglip_dim: Optional[int] = None
        # Grafická karta: kódování výřezů a uvolňování VRAM se nesmí překrývat (hledání × učení z odpovědí)
        self._gpu_lock = threading.RLock()
        # Fronta učení z odpovědí Ano/Ne: odpověď se uloží hned, učení (načtení fotky + AI) běží postupně
        self._learn_cv = threading.Condition()
        self._learn_queue: "Dict[int, str]" = {}
        self._learn_thread: Optional[threading.Thread] = None
        self._learn_busy = False
        self._learn_done = 0
        self._learn_errors: List[str] = []
        self._learn_objects: set = set()

    @property
    def hybrid(self) -> bool:
        return self.use_instance and not self._instance_failed

    @property
    def floor_auto(self) -> float:
        return 0.0 if self.mock_ai else (HYBRID_FLOOR_AUTO if self.hybrid else SIGLIP_FLOOR_AUTO)

    @property
    def floor_review(self) -> float:
        return 0.0 if self.mock_ai else (HYBRID_FLOOR_REVIEW if self.hybrid else SIGLIP_FLOOR_REVIEW)

    @property
    def features_label(self) -> str:
        if self.mock_ai:
            return "testovací model"
        return "SigLIP 2 + DINOv2" if self.hybrid else "SigLIP 2"

    def thresholds(self, med: float, mad: float, loo: Optional[float], sens: int) -> Tuple[float, float]:
        return compute_thresholds(med, mad, loo, sens, self.floor_auto, self.floor_review)

    def thresholds_learned(
        self, med: float, mad: float, loo: Optional[float], sens: int, learn: Optional[Dict[str, Any]]
    ) -> Tuple[float, float]:
        """Prahy z rozložení pozadí, doladěné podle křížově validovaných odpovědí uživatele."""
        t_auto, t_rev = self.thresholds(med, mad, loo, sens)
        if learn and learn.get("cv_pos") and learn.get("cv_neg"):
            t_auto, t_rev, _ = calibrate_thresholds(t_auto, t_rev, learn["cv_pos"], learn["cv_neg"], sens)
            # absolutní hranice platí i po kalibraci
            shift = 0.04 * max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, int(sens)))
            if self.floor_review:
                t_rev = max(t_rev, self.floor_review - shift)
                t_auto = max(t_auto, t_rev + 0.005)
        return round(t_auto, 4), round(t_rev, 4)

    # --- Model ---

    def _get_vision(self) -> Any:
        if self._vision is None:
            with self._vision_lock:
                if self._vision is None:
                    from findex.vision import VisionPipeline

                    self._vision = VisionPipeline(self.config, mock_ai=self.mock_ai)
        return self._vision

    @property
    def model_name(self) -> str:
        base = "mock-vision-64d" if self.mock_ai else self.config.siglip_model
        return f"{base}+{self.config.custom_instance_model}" if self.hybrid else base

    def init_features(self) -> None:
        """Načte DINOv2; když to nejde (offline bez cache, stará knihovna), přepne se jen na SigLIP 2."""
        if not self.use_instance or self._instance_failed or (self._instance is not None and self._instance.is_loaded):
            return
        try:
            from findex.hf_models import InstanceEncoder

            if self._instance is None:
                self._instance = InstanceEncoder(self.config)
            self._instance.load()
        except Exception as exc:
            logger.warning("DINOv2 pro vlastní předměty nejde načíst — hledám jen se SigLIP 2 (%s)", exc)
            self._instance_failed = True
            self.instance_error = str(exc)[:300]

    def encode(self, crops: Sequence[Image.Image]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        with self._gpu_lock:
            self.init_features()
            vecs = self._get_vision().encode_images(list(crops))
            if vecs is None:
                raise CustomObjectError("Vizuální AI model (SigLIP 2) je vypnutý — vlastní předměty nejde hledat.")
            sig = l2_normalize(np.asarray(vecs, dtype=np.float32))
            self._siglip_dim = int(sig.shape[1])
            if not self.hybrid:
                return sig
            inst = l2_normalize(np.asarray(self._instance.encode_images(list(crops)), dtype=np.float32))
            if inst.shape[0] != sig.shape[0]:
                raise CustomObjectError(
                    f"DINOv2 vrátil {inst.shape[0]} vektorů místo {sig.shape[0]} — zkuste to znovu, případně restartujte Findex."
                )
            ws, wi = HYBRID_WEIGHTS
            return np.hstack([sig * math.sqrt(ws), inst * math.sqrt(wi)]).astype(np.float32)

    def siglip_part(self, mat: np.ndarray, dim: int) -> np.ndarray:
        """Z (možná spojených) vektorů vrátí jen část SigLIP 2 — pro porovnání s vektory celých fotek."""
        if mat.shape[1] == dim:
            return mat
        if mat.shape[1] < dim:
            return np.zeros((mat.shape[0], dim), dtype=np.float32)
        return l2_normalize(mat[:, :dim].astype(np.float32))

    def release_vram(self) -> None:
        with self._gpu_lock:
            self._release_vram_locked()

    def _release_vram_locked(self) -> None:
        if self._instance is not None:
            try:
                self._instance.unload()
            except Exception:
                pass
        if self._vision is not None:
            try:
                self._vision.release_vram()
            except Exception:
                pass

    # --- Načítání obrazu ---

    def _media_row(self, media_id: int) -> Any:
        row = self.db._get_conn().execute("SELECT * FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        if not row:
            raise CustomObjectError("Soubor nebyl nalezen v indexu.")
        return row

    def load_unit_image(
        self,
        media_row: Any,
        frame_ts: Optional[float] = None,
        frame_thumb: Optional[str] = None,
        prefer_original: bool = True,
    ) -> Tuple[Optional[Image.Image], bool]:
        """Obrázek fotky / snímek videa: originál z HDD, jinak WebP náhled ze SSD."""
        if prefer_original:
            abs_path = resolve_media_abs_path(self.config, str(media_row["rel_path"]), media_row["source_id"])
            if abs_path is not None:
                try:
                    if media_row["media_type"] == "photo":
                        raw = abs_path.read_bytes()
                        _, rgb = open_image_from_bytes(raw)
                        if max(rgb.size) > MAX_WORK_SIDE:
                            rgb = rgb.copy()
                            rgb.thumbnail((MAX_WORK_SIDE, MAX_WORK_SIDE), Image.Resampling.BILINEAR)
                        return rgb, True
                    img = extract_video_frame(abs_path, float(frame_ts or 0.0))
                    if img is not None:
                        return img, True
                except Exception:
                    logger.debug("Originál nejde načíst: %s", media_row["rel_path"], exc_info=True)
        thumb = frame_thumb if frame_thumb else media_row["thumb_rel_path"]
        if thumb:
            p = self.config.thumbs_dir / str(thumb)
            if p.is_file():
                try:
                    with Image.open(p) as im:
                        return ImageOps.exif_transpose(im).convert("RGB"), False
                except Exception:
                    pass
        return None, False

    # --- Správa předmětů ---

    def _get_or_create_object(self, name: str) -> int:
        clean = " ".join((name or "").split())
        if not clean:
            raise CustomObjectError("Zadejte název předmětu.")
        if len(clean) > 80:
            raise CustomObjectError("Název je příliš dlouhý (max. 80 znaků).")
        conn = self.db._get_conn()
        row = conn.execute("SELECT id FROM custom_objects WHERE name = ? COLLATE NOCASE", (clean,)).fetchone()
        if row:
            return int(row["id"])
        with self.db.transaction() as tx:
            cur = tx.execute(
                "INSERT INTO custom_objects(name, created_at) VALUES(?, ?)", (clean, utc_now_iso())
            )
            return int(cur.lastrowid)

    def rename_object(self, object_id: int, new_name: str) -> Dict[str, Any]:
        clean = " ".join((new_name or "").split())
        if not clean:
            raise CustomObjectError("Zadejte název předmětu.")
        conn = self.db._get_conn()
        clash = conn.execute(
            "SELECT id FROM custom_objects WHERE name = ? COLLATE NOCASE AND id != ?", (clean, int(object_id))
        ).fetchone()
        if clash:
            raise CustomObjectError("Předmět s tímto názvem už existuje — použijte jiný název.")
        with self.db.transaction() as tx:
            n = tx.execute("UPDATE custom_objects SET name = ? WHERE id = ?", (clean, int(object_id))).rowcount
        if not n:
            raise CustomObjectError("Předmět nebyl nalezen.")
        self._sync_fts(self._object_media_ids(int(object_id)))
        return self.get_object(int(object_id))

    def delete_object(self, object_id: int) -> None:
        media_ids = self._object_media_ids(int(object_id))
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM custom_objects WHERE id = ?", (int(object_id),))
        self._sync_fts(media_ids)
        crop_dir = self.config.custom_objects_dir / f"obj{int(object_id)}"
        if crop_dir.is_dir():
            for f in crop_dir.glob("*"):
                try:
                    f.unlink()
                except Exception:
                    pass
            try:
                crop_dir.rmdir()
            except Exception:
                pass

    def set_sensitivity(self, object_id: int, sensitivity: int) -> Dict[str, Any]:
        sens = max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, int(sensitivity)))
        before = self._active_media_ids(int(object_id))
        with self.db.transaction() as tx:
            row = tx.execute("SELECT * FROM custom_objects WHERE id = ?", (int(object_id),)).fetchone()
            if not row:
                raise CustomObjectError("Předmět nebyl nalezen.")
            tx.execute("UPDATE custom_objects SET sensitivity = ? WHERE id = ?", (sens, int(object_id)))
            if row["bg_median"] is not None:
                t_auto, t_rev = self.thresholds_learned(
                    row["bg_median"], row["bg_mad"], row["loo_score"], sens, _json_or_none(row["learn_json"])
                )
                tx.execute(
                    "UPDATE custom_objects SET thr_auto = ?, thr_review = ? WHERE id = ?",
                    (t_auto, t_rev, int(object_id)),
                )
        self._refresh_overrides(int(object_id))
        self._sync_fts(before | self._active_media_ids(int(object_id)))
        return self.get_object(int(object_id))

    # --- Příklady ---

    def _unit_for(self, media_row: Any, timestamp_sec: Optional[float]) -> Tuple[Optional[int], Optional[float], Optional[float], Optional[str]]:
        """Pro video najde scénu (reprezentativní snímek), do které čas spadá."""
        if media_row["media_type"] != "video":
            return None, None, None, None
        ts = float(timestamp_sec or 0.0)
        conn = self.db._get_conn()
        row = conn.execute(
            """
            SELECT id, timestamp_sec, end_timestamp_sec, thumb_rel_path FROM video_frames
            WHERE media_id = ? AND (scene_rep_frame_id IS NULL OR scene_rep_frame_id = id) AND timestamp_sec <= ?
            ORDER BY timestamp_sec DESC LIMIT 1
            """,
            (int(media_row["id"]), ts + 0.5),
        ).fetchone()
        if not row:
            row = conn.execute(
                """
                SELECT id, timestamp_sec, end_timestamp_sec, thumb_rel_path FROM video_frames
                WHERE media_id = ? AND (scene_rep_frame_id IS NULL OR scene_rep_frame_id = id) ORDER BY timestamp_sec ASC LIMIT 1
                """,
                (int(media_row["id"]),),
            ).fetchone()
        if not row:
            return None, ts, ts, None
        return int(row["id"]), float(row["timestamp_sec"]), float(row["end_timestamp_sec"]), row["thumb_rel_path"]

    def _unit_detections(self, media_id: int, frame_id: Optional[int]) -> List[Dict[str, Any]]:
        conn = self.db._get_conn()
        if frame_id is None:
            rows = conn.execute(
                "SELECT id, label_en, label_cs, confidence, bbox_json FROM detections WHERE media_id = ? AND frame_id IS NULL",
                (int(media_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, label_en, label_cs, confidence, bbox_json FROM detections WHERE frame_id = ?",
                (int(frame_id),),
            ).fetchall()
        out = []
        for r in rows:
            try:
                bb = json.loads(r["bbox_json"] or "[]")
            except Exception:
                bb = []
            if len(bb) == 4:
                out.append({"id": int(r["id"]), "label_en": r["label_en"], "label_cs": r["label_cs"], "confidence": float(r["confidence"]), "bbox": bb})
        return out

    def _example_vectors(self, img: Image.Image, bbox: Sequence[float], negative: bool) -> np.ndarray:
        w, h = img.size
        pads = NEGATIVE_PADS if negative else POSITIVE_PADS
        crops = [crop_for_encoding(img, square_box_px(bbox, w, h, p)) for p in pads]
        crops.append(crop_for_encoding(img, exact_box_px(bbox, w, h)))
        if not negative:
            # víc pohledů z jednoho označení: zrcadlení, pootočení, jiné světlo, menší předmět
            crops.extend(augment_positive_crops(crops[1]))
        return self.encode(crops)

    def _save_example_crop(self, object_id: int, example_id: int, img: Image.Image, bbox: Sequence[float]) -> str:
        w, h = img.size
        box = square_box_px(bbox, w, h, 0.18)
        crop = img.crop(box)
        crop.thumbnail((320, 320), Image.Resampling.LANCZOS)
        rel = f"obj{object_id}/ex{example_id}.jpg"
        dest = self.config.custom_objects_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest, format="JPEG", quality=88)
        return rel

    def add_example(
        self,
        media_id: int,
        bbox: Sequence[float],
        name: Optional[str] = None,
        object_id: Optional[int] = None,
        timestamp_sec: Optional[float] = None,
        detection_id: Optional[int] = None,
        negative: bool = False,
        source: str = "manual",
        image: Optional[Image.Image] = None,
        unit: Optional[Tuple[Optional[int], Optional[float], Optional[float]]] = None,
        refresh: bool = True,
    ) -> Dict[str, Any]:
        """Naučí předmět z označené oblasti (nebo přidá negativní příklad „tohle to není“)."""
        bbox_n = normalize_bbox(bbox)
        media_row = self._media_row(media_id)
        if object_id is None:
            object_id = self._get_or_create_object(name or "")
        elif not self.db._get_conn().execute("SELECT 1 FROM custom_objects WHERE id = ?", (int(object_id),)).fetchone():
            raise CustomObjectError("Předmět nebyl nalezen.")

        if unit is not None:
            frame_id, ts0, ts1 = unit
            frame_thumb = None
        else:
            frame_id, ts0, ts1, frame_thumb = self._unit_for(media_row, timestamp_sec)
        frame_ts = timestamp_sec if timestamp_sec is not None else ts0

        img = image
        from_original = True
        if img is None:
            img, from_original = self.load_unit_image(media_row, frame_ts=frame_ts, frame_thumb=frame_thumb)
        if img is None:
            raise CustomObjectError("Obrázek nejde načíst — připojte disk s archivem a zkuste to znovu.")

        vecs = self._example_vectors(img, bbox_n, negative)

        # Za co ho YOLO omylem považovalo (překrývající se detekce)
        seen: List[str] = []
        dets = self._unit_detections(int(media_id), frame_id)
        for d in dets:
            if (detection_id is not None and d["id"] == int(detection_id)) or bbox_iou(d["bbox"], bbox_n) >= 0.3:
                if d["label_en"] not in seen:
                    seen.append(d["label_en"])

        with self.db.transaction() as tx:
            cur = tx.execute(
                """
                INSERT INTO custom_object_examples(
                    object_id, media_id, frame_id, timestamp_sec, bbox_json, is_negative, source,
                    seen_as, model_name, vectors, created_at, aspect, vec_dim
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(object_id), int(media_id), frame_id, frame_ts, json.dumps(bbox_n),
                    1 if negative else 0, source, " ".join(seen), self.model_name,
                    vecs.astype(np.float32).tobytes(), utc_now_iso(),
                    round(bbox_aspect(bbox_n, img.size[0], img.size[1]), 4), int(vecs.shape[1]),
                ),
            )
            ex_id = int(cur.lastrowid)
        try:
            crop_rel = self._save_example_crop(int(object_id), ex_id, img, bbox_n)
            with self.db.transaction() as tx:
                tx.execute("UPDATE custom_object_examples SET crop_rel_path = ? WHERE id = ?", (crop_rel, ex_id))
        except Exception:
            logger.debug("Náhled příkladu se nepodařilo uložit", exc_info=True)

        # Označené místo je samo o sobě potvrzená (nebo odmítnutá) shoda
        key = unit_key(int(media_id), frame_id)
        with self.db.transaction() as tx:
            tx.execute(
                """
                INSERT INTO custom_object_matches(
                    object_id, unit_key, media_id, frame_id, timestamp_sec, end_timestamp_sec,
                    bbox_json, score, decision, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(object_id, unit_key) DO UPDATE SET
                    decision = excluded.decision,
                    bbox_json = CASE WHEN excluded.decision = 'confirmed' THEN excluded.bbox_json ELSE bbox_json END,
                    score = CASE WHEN excluded.decision = 'confirmed' THEN MAX(score, excluded.score) ELSE score END,
                    updated_at = excluded.updated_at
                """,
                (
                    int(object_id), key, int(media_id), frame_id, ts0, ts1, json.dumps(bbox_n),
                    0.0 if negative else 1.0, "rejected" if negative else "confirmed", utc_now_iso(),
                ),
            )
            tx.execute("UPDATE custom_objects SET needs_scan = 1 WHERE id = ?", (int(object_id),))
        self._prune_examples(int(object_id))
        if not refresh:
            return {"id": int(object_id), "example_id": ex_id, "from_original": from_original}
        self._refresh_overrides(int(object_id))
        self._sync_fts([int(media_id)])
        out = self.get_object(int(object_id))
        out["example_id"] = ex_id
        out["from_original"] = from_original
        return out

    def _prune_examples(self, object_id: int) -> None:
        """Ruční příklady zůstávají vždy; z automaticky přidaných se drží jen ty nejnovější."""
        with self.db.transaction() as tx:
            for neg, cap in ((0, MAX_POSITIVE_EXAMPLES), (1, MAX_NEGATIVE_EXAMPLES)):
                rows = tx.execute(
                    """
                    SELECT id FROM custom_object_examples
                    WHERE object_id = ? AND is_negative = ? AND source != 'manual'
                    ORDER BY id DESC
                    """,
                    (object_id, neg),
                ).fetchall()
                manual = tx.execute(
                    "SELECT COUNT(*) FROM custom_object_examples WHERE object_id = ? AND is_negative = ? AND source = 'manual'",
                    (object_id, neg),
                ).fetchone()[0]
                keep = max(0, cap - int(manual))
                for r in rows[keep:]:
                    tx.execute("DELETE FROM custom_object_examples WHERE id = ?", (int(r["id"]),))

    def delete_example(self, example_id: int) -> Dict[str, Any]:
        conn = self.db._get_conn()
        row = conn.execute("SELECT object_id FROM custom_object_examples WHERE id = ?", (int(example_id),)).fetchone()
        if not row:
            raise CustomObjectError("Příklad nebyl nalezen.")
        oid = int(row["object_id"])
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM custom_object_examples WHERE id = ?", (int(example_id),))
            tx.execute("UPDATE custom_objects SET needs_scan = 1 WHERE id = ?", (oid,))
        return self.get_object(oid)

    def _load_examples(self, object_id: int) -> Tuple[List[Group], List[str]]:
        """Příklady předmětu po skupinách (jedno označení / jedna odpověď = jedna skupina vektorů)."""
        conn = self.db._get_conn()
        rows = conn.execute(
            """
            SELECT id, media_id, frame_id, is_negative, seen_as, model_name, vectors, vec_dim
            FROM custom_object_examples WHERE object_id = ? ORDER BY id
            """,
            (int(object_id),),
        ).fetchall()
        groups: List[Group] = []
        seen: List[str] = []
        for r in rows:
            if str(r["model_name"]) != self.model_name or r["vectors"] is None:
                continue  # příklad z jiného modelu — přepočítá se v reembed_examples()
            arr = np.frombuffer(r["vectors"], dtype=np.float32)
            if arr.size == 0:
                continue
            if r["vec_dim"]:
                dim = int(r["vec_dim"])
            else:  # starší záznamy: pevný počet vektorů na příklad
                n_old = len(NEGATIVE_PADS) if r["is_negative"] else len(POSITIVE_PADS) + 2
                if arr.size % n_old:
                    continue
                dim = arr.size // n_old
            if dim <= 0 or arr.size % dim:
                continue
            unit = unit_key(int(r["media_id"]), r["frame_id"]) if r["media_id"] is not None else f"x{r['id']}"
            groups.append(Group(unit=unit, label=0 if r["is_negative"] else 1, vecs=arr.reshape(-1, dim)))
            if not r["is_negative"]:
                for lab in str(r["seen_as"] or "").split():
                    if lab not in seen:
                        seen.append(lab)
        return groups, seen

    def _load_example_matrix(self, object_id: int) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], Optional[float]]:
        """Pozitivní a negativní vektory předmětu (+ štítky YOLO, + skóre „leave-one-out“)."""
        groups, seen = self._load_examples(object_id)
        return self._matrices(groups) + (seen, self._loo(groups))

    @staticmethod
    def _matrices(groups: List[Group]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        pos_g = [g.vecs for g in groups if g.label == 1]
        neg_g = [g.vecs for g in groups if g.label == 0]
        if not pos_g:
            return np.zeros((0, 0), dtype=np.float32), None
        dim = pos_g[0].shape[1]
        pos = np.vstack([g for g in pos_g if g.shape[1] == dim])
        negs = [g for g in neg_g if g.shape[1] == dim]
        return pos, (np.vstack(negs) if negs else None)

    @staticmethod
    def _loo(groups: List[Group]) -> Optional[float]:
        """Jak podobné si jsou různé pohledy na předmět (medián přes příklady)."""
        pos_g = [g.vecs for g in groups if g.label == 1]
        if len(pos_g) < 2:
            return None
        vals = []
        for i, g in enumerate(pos_g):
            same = [x for j, x in enumerate(pos_g) if j != i and x.shape[1] == g.shape[1] and x.shape[0]]
            if not same or not g.shape[0]:
                continue  # příklad z jiného modelu / prázdný — nesrovnatelný
            vals.append(float((g @ np.vstack(same).T).max()))
        return float(np.median(vals)) if vals else None

    def build_model(self, object_id: int, background: Optional[np.ndarray] = None) -> Optional[ObjectModel]:
        """Spojí příklady a odpovědi do modelu předmětu (k-NN + naučený klasifikátor + kalibrace)."""
        groups, seen = self._load_examples(object_id)
        pos, neg = self._matrices(groups)
        if pos.shape[0] == 0:
            return None
        m = ObjectModel(oid=int(object_id), pos=pos, neg=neg, seen=seen, loo=self._loo(groups), groups=groups)
        bg = background if background is not None and background.size and background.shape[1] == pos.shape[1] else None
        m.beta = classifier_weight(m.n_pos_groups, m.n_neg_groups)
        m.probe = train_probe(pos, neg, bg) if m.beta > 0 else None
        if m.probe is None:
            m.beta = 0.0
        if m.n_pos_groups >= 2 and m.n_neg_groups >= 2:
            m.cv_pos, m.cv_neg = cross_validated_scores(groups, bg)
        return m

    def reembed_examples(self) -> int:
        """Po změně AI modelu přepočítá vektory příkladů (z originálu, jinak z uloženého náhledu)."""
        conn = self.db._get_conn()
        rows = conn.execute(
            "SELECT * FROM custom_object_examples WHERE model_name != ? OR vectors IS NULL", (self.model_name,)
        ).fetchall()
        done = 0
        for r in rows:
            try:
                bbox = json.loads(r["bbox_json"])
                img = None
                if r["media_id"] is not None:
                    mrow = conn.execute("SELECT * FROM media_files WHERE id = ?", (int(r["media_id"]),)).fetchone()
                    if mrow is not None:
                        img, _ = self.load_unit_image(mrow, frame_ts=r["timestamp_sec"])
                if img is None:
                    continue
                vecs = self._example_vectors(img, bbox, bool(r["is_negative"]))
                with self.db.transaction() as tx:
                    tx.execute(
                        "UPDATE custom_object_examples SET vectors = ?, model_name = ? WHERE id = ?",
                        (vecs.astype(np.float32).tobytes(), self.model_name, int(r["id"])),
                    )
                done += 1
            except Exception:
                logger.debug("Příklad %s nejde přepočítat", r["id"], exc_info=True)
        return done

    # --- Rozhodnutí uživatele (potvrdit / odmítnout návrh) ---

    def decide_match(self, match_id: int, decision: str) -> Dict[str, Any]:
        """
        Uloží odpověď Ano/Ne hned (pár milisekund) a učení z ní zařadí do fronty na pozadí.
        Díky tomu jde odklikat desítky odpovědí rychle za sebou — server nenačítá fotky z disku
        ani nespouští AI souběžně pro každé kliknutí.
        """
        if decision not in ("confirmed", "rejected", "clear"):
            raise CustomObjectError("Neplatné rozhodnutí.")
        conn = self.db._get_conn()
        m = conn.execute("SELECT * FROM custom_object_matches WHERE id = ?", (int(match_id),)).fetchone()
        if not m:
            raise CustomObjectError("Shoda nebyla nalezena.")
        oid = int(m["object_id"])
        with self.db.transaction() as tx:
            tx.execute(
                "UPDATE custom_object_matches SET decision = ?, updated_at = ? WHERE id = ?",
                (None if decision == "clear" else decision, utc_now_iso(), int(match_id)),
            )
            # Odvolaná / změněná odpověď už nesmí učit — smazat příklad, který z ní vznikl
            removed = tx.execute(
                """
                DELETE FROM custom_object_examples
                WHERE object_id = ? AND source IN ('confirmed', 'rejected') AND media_id = ? AND frame_id IS ?
                """,
                (oid, int(m["media_id"]), m["frame_id"]),
            ).rowcount
            if decision != "clear" or removed:
                tx.execute("UPDATE custom_objects SET needs_scan = 1 WHERE id = ?", (oid,))
        self._sync_fts([int(m["media_id"])])
        self._enqueue_learning(int(match_id), decision, oid)
        out = self.get_object(oid)
        out["learning_pending"] = self.learning_pending()
        return out

    # --- Fronta učení z odpovědí ---

    def learning_pending(self) -> int:
        with self._learn_cv:
            return len(self._learn_queue) + (1 if self._learn_busy else 0)

    def learning_status(self) -> Dict[str, Any]:
        with self._learn_cv:
            return {
                "pending": len(self._learn_queue) + (1 if self._learn_busy else 0),
                "done": self._learn_done,
                "recent_errors": list(self._learn_errors[-10:]),
            }

    def wait_learning_idle(self, timeout: float = 180.0) -> bool:
        """Počká, až se doučí všechny odpovědi (hledání pak počítá i s nimi)."""
        deadline = time.monotonic() + timeout
        with self._learn_cv:
            while self._learn_queue or self._learn_busy:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._learn_cv.wait(min(left, 1.0))
        return True

    def _enqueue_learning(self, match_id: int, decision: str, object_id: int) -> None:
        with self._learn_cv:
            # Novější odpověď na tutéž shodu nahradí starší (a jde na konec fronty)
            self._learn_queue.pop(int(match_id), None)
            self._learn_queue[int(match_id)] = decision
            self._learn_objects = getattr(self, "_learn_objects", set())
            self._learn_objects.add(int(object_id))
            if self._learn_thread is None or not self._learn_thread.is_alive():
                self._learn_thread = threading.Thread(target=self._learning_loop, name="findex-object-learning", daemon=True)
                self._learn_thread.start()
            self._learn_cv.notify_all()

    def _learning_loop(self) -> None:
        try:
            while True:
                with self._learn_cv:
                    if not self._learn_queue:
                        # Fronta prázdná: jednou přepočítat skrytí YOLO štítků u dotčených předmětů
                        touched = sorted(getattr(self, "_learn_objects", set()))
                        self._learn_objects = set()
                        if not touched:
                            self._learn_cv.wait(20.0)
                            if not self._learn_queue:
                                self._learn_thread = None
                                self._learn_cv.notify_all()
                                return
                            continue
                        self._learn_busy = True
                    else:
                        touched = []
                        match_id, decision = next(iter(self._learn_queue.items()))
                        del self._learn_queue[match_id]
                        self._learn_busy = True
                try:
                    if touched:
                        for oid in touched:
                            self._refresh_overrides(oid)
                            self._sync_fts(self._active_media_ids(oid))
                    else:
                        self._learn_from_decision(match_id, decision)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Učení z odpovědi u předmětu selhalo: %s", exc, exc_info=True)
                    with self._learn_cv:
                        self._learn_errors.append(f"{time.strftime('%H:%M:%S')} {type(exc).__name__}: {exc}"[:300])
                        self._learn_errors = self._learn_errors[-30:]
                finally:
                    with self._learn_cv:
                        self._learn_busy = False
                        if not touched:
                            self._learn_done += 1
                        self._learn_cv.notify_all()
        finally:
            self.db.close()

    def _learn_from_decision(self, match_id: int, decision: str) -> None:
        """Rozhodnutí se učí: nový pohled na předmět, nebo „tohle to není“."""
        if decision == "clear":
            return
        conn = self.db._get_conn()
        m = conn.execute("SELECT * FROM custom_object_matches WHERE id = ?", (int(match_id),)).fetchone()
        if not m or (m["decision"] or "") != decision:
            return  # mezitím se odpověď změnila nebo shoda zmizela
        oid = int(m["object_id"])
        bbox = json.loads(m["bbox_json"] or "[]")
        if len(bbox) != 4:
            return
        try:
            mrow = self._media_row(int(m["media_id"]))
        except CustomObjectError:
            return
        frame_thumb = None
        if m["frame_id"] is not None:
            fr = conn.execute("SELECT thumb_rel_path FROM video_frames WHERE id = ?", (int(m["frame_id"]),)).fetchone()
            frame_thumb = fr["thumb_rel_path"] if fr else None
        img, _ = self.load_unit_image(mrow, frame_ts=m["timestamp_sec"], frame_thumb=frame_thumb)
        if img is None:
            return
        learn = True
        if decision == "confirmed":
            pos, neg, _, _ = self._load_example_matrix(oid)
            if pos.shape[0]:
                vecs_dim = None
                try:
                    bbox, sc = self.refine_bbox(img, bbox, pos, neg)
                    vecs_dim = True
                except ValueError as exc:  # nesouhlasí rozměry vektorů (jiný model) — bez zpřesnění
                    logger.warning("Zpřesnění polohy předmětu přeskočeno: %s", exc)
                    sc = 0.0
                if vecs_dim:
                    with self.db.transaction() as tx:
                        tx.execute(
                            "UPDATE custom_object_matches SET bbox_json = ? WHERE id = ?",
                            (json.dumps(bbox), int(match_id)),
                        )
                # Jen skutečně nový pohled (jinak by se jen opakovalo totéž)
                learn = sc < 0.97
        if learn:
            # Mezitím (během načítání fotky) mohl uživatel odpověď změnit
            cur = conn.execute("SELECT decision FROM custom_object_matches WHERE id = ?", (int(match_id),)).fetchone()
            if not cur or (cur["decision"] or "") != decision:
                return
            self.add_example(
                int(m["media_id"]), bbox, object_id=oid,
                negative=(decision == "rejected"),
                source="confirmed" if decision == "confirmed" else "rejected",
                image=img,
                unit=(m["frame_id"], m["timestamp_sec"], m["end_timestamp_sec"]),
                refresh=False,
            )

    def _region_vector(self, key: str, bbox: Sequence[float]) -> Optional[np.ndarray]:
        rows = self.db._get_conn().execute(
            "SELECT bbox_json, embedding_idx FROM region_vectors WHERE unit_key = ?", (key,)
        ).fetchall()
        for r in rows:
            if json.loads(r["bbox_json"]) == list(bbox):
                v = self.region_store.get_vectors([int(r["embedding_idx"])])
                return v[0] if v.shape[0] else None
        return None

    def refine_bbox(
        self,
        img: Image.Image,
        bbox: Sequence[float],
        pos: np.ndarray,
        neg: Optional[np.ndarray],
        rounds: int = 2,
    ) -> Tuple[List[float], float]:
        """
        Zpřesní polohu předmětu uvnitř hrubého okna mřížky: zkouší menší/posunutá čtvercová
        okna a vybere nejpodobnější. Díky tomu se učí z předmětu, ne z pozadí kolem něj.
        """
        w, h = img.size
        best_box = square_box_px(bbox, w, h, 0.0)
        best_score = -2.0
        for _ in range(max(1, rounds)):
            x0, y0, x1, y1 = best_box
            side = float(max(x1 - x0, y1 - y0))
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            cands: List[Tuple[int, int, int, int]] = [best_box]
            for scale in (0.82, 0.64, 0.5, 0.38):
                sd = max(24.0, side * scale)
                span = (side - sd) / 2.0
                for dy in (-span, 0.0, span):
                    for dx in (-span, 0.0, span):
                        l = min(max(0.0, cx + dx - sd / 2.0), max(0.0, w - sd))
                        t = min(max(0.0, cy + dy - sd / 2.0), max(0.0, h - sd))
                        cands.append((int(l), int(t), int(min(w, l + sd)), int(min(h, t + sd))))
            cands = list(dict.fromkeys(cands))
            vecs = self.encode([crop_for_encoding(img, b) for b in cands])
            if vecs.shape[1] != pos.shape[1]:
                raise ValueError(f"rozměr výřezů {vecs.shape[1]} ≠ rozměr příkladů {pos.shape[1]}")
            sc = score_regions(vecs, pos, neg)
            j = int(np.argmax(sc))
            if float(sc[j]) <= best_score + 1e-4:
                break
            best_box, best_score = cands[j], float(sc[j])
            if j == 0:
                break
        return px_to_norm(best_box, w, h), best_score

    # --- Dotazy pro UI ---

    def _object_media_ids(self, object_id: int) -> set:
        rows = self.db._get_conn().execute(
            "SELECT DISTINCT media_id FROM custom_object_matches WHERE object_id = ?", (int(object_id),)
        ).fetchall()
        return {int(r["media_id"]) for r in rows}

    def _active_media_ids(self, object_id: int) -> set:
        rows = self.db._get_conn().execute(
            f"""
            SELECT DISTINCT cm.media_id FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.object_id = ? AND {ACTIVE_MATCH_SQL}
            """,
            (int(object_id),),
        ).fetchall()
        return {int(r["media_id"]) for r in rows}

    def _object_to_dict(self, r: Any) -> Dict[str, Any]:
        conn = self.db._get_conn()
        oid = int(r["id"])
        counts = conn.execute(
            """
            SELECT
              SUM(CASE WHEN cm.decision = 'confirmed' THEN 1 ELSE 0 END) AS confirmed,
              SUM(CASE WHEN cm.decision IS NULL AND o.thr_auto IS NOT NULL AND cm.score >= o.thr_auto THEN 1 ELSE 0 END) AS auto,
              SUM(CASE WHEN cm.decision IS NULL AND o.thr_review IS NOT NULL AND cm.score >= o.thr_review
                        AND cm.score < o.thr_auto THEN 1 ELSE 0 END) AS review,
              SUM(CASE WHEN cm.decision = 'rejected' THEN 1 ELSE 0 END) AS rejected
            FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.object_id = ?
            """,
            (oid,),
        ).fetchone()
        media_count = conn.execute(
            f"""
            SELECT COUNT(DISTINCT cm.media_id) FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.object_id = ? AND {ACTIVE_MATCH_SQL}
            """,
            (oid,),
        ).fetchone()[0]
        examples = [
            {
                "id": int(e["id"]),
                "media_id": e["media_id"],
                "is_negative": bool(e["is_negative"]),
                "source": e["source"],
                "crop_rel_path": e["crop_rel_path"],
                "seen_as": [s for s in str(e["seen_as"] or "").split() if s],
            }
            for e in conn.execute(
                "SELECT * FROM custom_object_examples WHERE object_id = ? ORDER BY is_negative, id",
                (oid,),
            ).fetchall()
        ]
        seen: List[str] = []
        for e in examples:
            if not e["is_negative"]:
                for s in e["seen_as"]:
                    if s not in seen:
                        seen.append(s)
        from findex.coco_cz import translate_coco_label

        cover = next((e["crop_rel_path"] for e in examples if not e["is_negative"] and e["crop_rel_path"]), None)
        return {
            "id": oid,
            "name": str(r["name"]),
            "created_at": r["created_at"],
            "sensitivity": int(r["sensitivity"] or 0),
            "thr_auto": r["thr_auto"],
            "thr_review": r["thr_review"],
            "last_scan_at": r["last_scan_at"],
            "scanned_units": int(r["scanned_units"] or 0),
            "needs_scan": bool(r["needs_scan"]),
            "cover_rel_path": cover,
            "media_count": int(media_count or 0),
            "confirmed": int(counts["confirmed"] or 0),
            "auto": int(counts["auto"] or 0),
            "review": int(counts["review"] or 0),
            "rejected": int(counts["rejected"] or 0),
            "positive_examples": sum(1 for e in examples if not e["is_negative"]),
            "negative_examples": sum(1 for e in examples if e["is_negative"]),
            "examples": examples,
            "mistaken_for": [translate_coco_label(s) for s in seen],
            "learning": self._learning_summary(r),
        }

    def _learning_summary(self, r: Any) -> Dict[str, Any]:
        """Co se předmět naučil — pro UI („z čeho se učí a jak dobře rozlišuje“)."""
        learn = _json_or_none(r["learn_json"]) or {}
        return {
            "features": learn.get("features") or self.features_label,
            "classifier": bool(learn.get("classifier")),
            "positives": int(learn.get("n_pos") or 0),
            "negatives": int(learn.get("n_neg") or 0),
            "auc": learn.get("auc"),
            "calibrated": bool(learn.get("cv_pos")) and bool(learn.get("cv_neg")),
            "instance_error": self.instance_error,
        }

    def list_objects(self) -> List[Dict[str, Any]]:
        rows = self.db._get_conn().execute("SELECT * FROM custom_objects ORDER BY name COLLATE NOCASE").fetchall()
        return [self._object_to_dict(r) for r in rows]

    def get_object(self, object_id: int) -> Dict[str, Any]:
        r = self.db._get_conn().execute("SELECT * FROM custom_objects WHERE id = ?", (int(object_id),)).fetchone()
        if not r:
            raise CustomObjectError("Předmět nebyl nalezen.")
        return self._object_to_dict(r)

    def list_matches(self, object_id: int, status: str = "review", limit: int = 60, offset: int = 0) -> Dict[str, Any]:
        conn = self.db._get_conn()
        o = conn.execute("SELECT * FROM custom_objects WHERE id = ?", (int(object_id),)).fetchone()
        if not o:
            raise CustomObjectError("Předmět nebyl nalezen.")
        conds = {
            "review": "cm.decision IS NULL AND o.thr_review IS NOT NULL AND cm.score >= o.thr_review AND cm.score < o.thr_auto",
            "found": ACTIVE_MATCH_SQL,
            "auto": "cm.decision IS NULL AND o.thr_auto IS NOT NULL AND cm.score >= o.thr_auto",
            "confirmed": "cm.decision = 'confirmed'",
            "rejected": "cm.decision = 'rejected'",
            # „Pomozte mi učit se“: nerozhodnutá místa seřazená od nejistých (kolem hranice jistého
            # nálezu) — odpovědi na ně model posunou nejvíc, včetně omylů mezi jistými nálezy
            "learn": "cm.decision IS NULL AND o.thr_review IS NOT NULL AND cm.score >= o.thr_review",
        }
        cond = conds.get(status, conds["review"])
        order = {
            "confirmed": "cm.updated_at DESC",
            "learn": "ABS(cm.score - o.thr_auto) ASC, cm.score DESC",
        }.get(status, "cm.score DESC")
        total = conn.execute(
            f"SELECT COUNT(*) FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id WHERE cm.object_id = ? AND {cond}",
            (int(object_id),),
        ).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT cm.*, m.filename, m.media_type, m.rel_path, m.thumb_rel_path AS media_thumb,
                   vf.thumb_rel_path AS frame_thumb, o.thr_auto
            FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            JOIN media_files m ON m.id = cm.media_id
            LEFT JOIN video_frames vf ON vf.id = cm.frame_id
            WHERE cm.object_id = ? AND {cond}
            ORDER BY {order}
            LIMIT ? OFFSET ?
            """,
            (int(object_id), int(limit), int(offset)),
        ).fetchall()
        items = []
        for r in rows:
            items.append(
                {
                    "id": int(r["id"]),
                    "media_id": int(r["media_id"]),
                    "frame_id": r["frame_id"],
                    "timestamp_sec": r["timestamp_sec"],
                    "end_timestamp_sec": r["end_timestamp_sec"],
                    "bbox": json.loads(r["bbox_json"] or "[]"),
                    "score": round(float(r["score"]), 4),
                    "decision": r["decision"],
                    "is_auto": r["decision"] is None and r["thr_auto"] is not None and float(r["score"]) >= float(r["thr_auto"]),
                    "filename": r["filename"],
                    "media_type": r["media_type"],
                    "rel_path": r["rel_path"],
                    "thumb_rel_path": r["frame_thumb"] or r["media_thumb"],
                }
            )
        return {"total": int(total), "items": items, "status": status}

    def media_annotations(self, media_id: int) -> Dict[str, Any]:
        """Pro lightbox: YOLO rámečky (kliknutelné) a nalezené vlastní předměty s polohou."""
        conn = self.db._get_conn()
        dets = []
        for r in conn.execute(
            """
            SELECT d.id, d.label_en, d.label_cs, d.confidence, d.bbox_json, d.frame_id, d.timestamp_sec,
                   o.object_id AS override_object
            FROM detections d
            LEFT JOIN custom_detection_overrides o ON o.detection_id = d.id
            WHERE d.media_id = ? AND d.frame_id IS NULL
            ORDER BY d.confidence DESC
            """,
            (int(media_id),),
        ).fetchall():
            try:
                bb = json.loads(r["bbox_json"] or "[]")
            except Exception:
                bb = []
            if len(bb) == 4:
                dets.append(
                    {
                        "id": int(r["id"]),
                        "label_en": r["label_en"],
                        "label_cs": r["label_cs"],
                        "confidence": round(float(r["confidence"]), 3),
                        "bbox": bb,
                        "corrected": r["override_object"] is not None,
                    }
                )
        objs = []
        for r in conn.execute(
            f"""
            SELECT cm.id, cm.object_id, o.name, cm.frame_id, cm.timestamp_sec, cm.end_timestamp_sec,
                   cm.bbox_json, cm.score, cm.decision
            FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.media_id = ? AND {ACTIVE_MATCH_SQL}
            ORDER BY cm.timestamp_sec, cm.score DESC
            """,
            (int(media_id),),
        ).fetchall():
            objs.append(
                {
                    "match_id": int(r["id"]),
                    "object_id": int(r["object_id"]),
                    "name": r["name"],
                    "frame_id": r["frame_id"],
                    "timestamp_sec": r["timestamp_sec"],
                    "end_timestamp_sec": r["end_timestamp_sec"],
                    "bbox": json.loads(r["bbox_json"] or "[]"),
                    "score": round(float(r["score"]), 3),
                    "confirmed": r["decision"] == "confirmed",
                }
            )
        return {"detections": dets, "custom_objects": objs}

    # --- Vyhledávání vlastních předmětů v archivu ---

    def _all_units(self) -> List[Unit]:
        conn = self.db._get_conn()
        units: List[Unit] = []
        for r in conn.execute(
            """
            SELECT id, embedding_idx, file_size, mtime FROM media_files
            WHERE status = 'ok' AND media_type = 'photo'
            """
        ).fetchall():
            units.append(Unit(f"m{r['id']}", int(r["id"]), None, r["embedding_idx"], None, None, f"{r['file_size']}:{r['mtime']}"))
        for r in conn.execute(
            """
            SELECT vf.id, vf.media_id, vf.embedding_idx, vf.timestamp_sec, vf.end_timestamp_sec, m.file_size, m.mtime
            FROM video_frames vf JOIN media_files m ON m.id = vf.media_id
            WHERE m.status = 'ok' AND (vf.scene_rep_frame_id IS NULL OR vf.scene_rep_frame_id = vf.id)
            """
        ).fetchall():
            units.append(
                Unit(
                    f"f{r['id']}", int(r["media_id"]), int(r["id"]), r["embedding_idx"],
                    float(r["timestamp_sec"]), float(r["end_timestamp_sec"]), f"{r['file_size']}:{r['mtime']}",
                )
            )
        return units

    def _ensure_region_model(self) -> None:
        """Mezipaměť výřezů je platná jen pro model, kterým vznikla."""
        if self.region_store.count > 0 and self.region_store.model_name not in ("", self.model_name):
            logger.info("Změnil se AI model — mažu mezipaměť výřezů pro vlastní předměty.")
            with self.db.transaction() as tx:
                tx.execute("DELETE FROM region_vectors")
                tx.execute("DELETE FROM region_units")
            self.region_store.reset()

    def _select_candidates(
        self,
        units: List[Unit],
        objects: List[Tuple[int, np.ndarray, List[str]]],
        thorough: bool,
    ) -> List[Unit]:
        """Krok A: rychlý předvýběr kandidátů z vektorů celých snímků + štítků YOLO."""
        if thorough:
            return list(units)
        n = len(units)
        chosen: Dict[str, Unit] = {}
        by_key = {u.key: u for u in units}
        k = min(n, max(300, min(3000, int(0.06 * n))))

        emb_units = [u for u in units if u.embedding_idx is not None]
        if emb_units and self.visual_store.count > 0 and self.visual_store.dim:
            dim = self.visual_store.dim
            best = {oid: np.full(len(emb_units), -2.0, dtype=np.float32) for oid, _, _ in objects}
            chunk = 20000
            for i in range(0, len(emb_units), chunk):
                sub = emb_units[i : i + chunk]
                V = self.visual_store.get_vectors([int(u.embedding_idx) for u in sub])  # type: ignore[arg-type]
                for oid, pos, _ in objects:
                    P = self.siglip_part(pos, dim)
                    best[oid][i : i + len(sub)] = (V @ P.T).max(axis=1)
            for oid, _, _ in objects:
                order = np.argsort(-best[oid])[:k]
                for j in order.tolist():
                    chosen[emb_units[j].key] = emb_units[j]

        labels = sorted({lab for _, _, seen in objects for lab in seen})
        if labels:
            conn = self.db._get_conn()
            ph = ",".join("?" for _ in labels)
            for r in conn.execute(
                f"""
                SELECT d.media_id, d.frame_id, COALESCE(vf.scene_rep_frame_id, vf.id) AS rep, MAX(d.confidence) AS c
                FROM detections d LEFT JOIN video_frames vf ON vf.id = d.frame_id
                WHERE d.label_en IN ({ph})
                GROUP BY d.media_id, rep
                ORDER BY c DESC
                LIMIT 4000
                """,
                tuple(labels),
            ).fetchall():
                key = unit_key(int(r["media_id"]), r["rep"])
                if key in by_key:
                    chosen[key] = by_key[key]
        # Místa, o kterých už uživatel rozhodl, chceme mít vždy v mezipaměti
        oids = [oid for oid, _, _ in objects]
        if oids:
            ph = ",".join("?" for _ in oids)
            for r in self.db._get_conn().execute(
                f"SELECT DISTINCT unit_key FROM custom_object_matches WHERE object_id IN ({ph})", tuple(oids)
            ).fetchall():
                if r["unit_key"] in by_key:
                    chosen[r["unit_key"]] = by_key[r["unit_key"]]
        return list(chosen.values())

    def _units_needing_regions(self, cands: List[Unit], archive_online: bool) -> List[Unit]:
        conn = self.db._get_conn()
        cached: Dict[str, Tuple[str, int]] = {
            str(r["unit_key"]): (str(r["media_sig"]), int(r["from_original"]))
            for r in conn.execute("SELECT unit_key, media_sig, from_original FROM region_units").fetchall()
        }
        need = []
        for u in cands:
            c = cached.get(u.key)
            if c is None or c[0] != u.media_sig or (archive_online and not c[1]):
                need.append(u)
        return need

    def _prepare_unit_regions(self, u: Unit, archive_online: bool) -> Optional[Tuple[Unit, List[Image.Image], List[List[float]], bool]]:
        conn = self.db._get_conn()
        mrow = conn.execute("SELECT * FROM media_files WHERE id = ?", (u.media_id,)).fetchone()
        if mrow is None:
            return None
        frame_thumb = None
        if u.frame_id is not None:
            fr = conn.execute("SELECT thumb_rel_path FROM video_frames WHERE id = ?", (u.frame_id,)).fetchone()
            frame_thumb = fr["thumb_rel_path"] if fr else None
        img, from_original = self.load_unit_image(mrow, frame_ts=u.timestamp_sec, frame_thumb=frame_thumb, prefer_original=archive_online)
        if img is None:
            return None
        w, h = img.size
        boxes = grid_regions_px(w, h)
        for d in self._unit_detections(u.media_id, u.frame_id):
            boxes.append(square_box_px(d["bbox"], w, h, DET_PAD))
        seen_boxes = set()
        crops: List[Image.Image] = []
        norms: List[List[float]] = []
        for b in boxes:
            nb = px_to_norm(b, w, h)
            key = tuple(nb)
            if key in seen_boxes or (b[2] - b[0]) < 8 or (b[3] - b[1]) < 8:
                continue
            seen_boxes.add(key)
            crops.append(crop_for_encoding(img, b))
            norms.append(nb)
        return u, crops, norms, from_original

    def _compute_regions(
        self,
        units: List[Unit],
        archive_online: bool,
        progress: Callable[[int, int, str], None],
        stop_event: threading.Event,
    ) -> int:
        """Krok B: rozřezat kandidáty na výřezy, spočítat jejich vektory a uložit do mezipaměti."""
        if not units:
            return 0
        done = 0
        chunk = 24
        workers = max(2, min(8, int(getattr(self.config, "cpu_workers", 4) or 4)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def submit(batch: List[Unit]):
                return [pool.submit(self._prepare_unit_regions, u, archive_online) for u in batch]

            batches = [units[i : i + chunk] for i in range(0, len(units), chunk)]
            pending = submit(batches[0]) if batches else []
            for bi in range(len(batches)):
                if stop_event.is_set():
                    for f in pending:
                        f.cancel()
                    break
                results = []
                for f in pending:
                    try:
                        results.append(f.result())
                    except Exception:
                        logger.debug("Výřezy nejde připravit", exc_info=True)
                        results.append(None)
                pending = submit(batches[bi + 1]) if bi + 1 < len(batches) else []

                prepared = [r for r in results if r is not None and r[1]]
                all_crops = [c for r in prepared for c in r[1]]
                vecs = self.encode(all_crops) if all_crops else np.zeros((0, 0), dtype=np.float32)
                if vecs.shape[0]:
                    idxs = self.region_store.append(vecs, model_name=self.model_name)
                else:
                    idxs = []
                pos = 0
                with self.db.transaction() as tx:
                    for (u, crops, norms, from_orig) in prepared:
                        tx.execute("DELETE FROM region_units WHERE unit_key = ?", (u.key,))
                        tx.execute(
                            "INSERT INTO region_units(unit_key, media_id, frame_id, media_sig, from_original, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (u.key, u.media_id, u.frame_id, u.media_sig, 1 if from_orig else 0, utc_now_iso()),
                        )
                        tx.executemany(
                            "INSERT INTO region_vectors(unit_key, bbox_json, embedding_idx) VALUES (?, ?, ?)",
                            [(u.key, json.dumps(nb), int(idxs[pos + j])) for j, nb in enumerate(norms)],
                        )
                        pos += len(crops)
                done += len(batches[bi])
                last = batches[bi][-1]
                progress(done, len(units), f"m{last.media_id}")
        return done

    def scan(
        self,
        object_ids: Optional[Sequence[int]] = None,
        thorough: bool = False,
        rescore_only: bool = False,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Najde vybrané (nebo všechny) vlastní předměty v archivu."""
        stop_event = stop_event or threading.Event()

        def emit(**kw: Any) -> None:
            if progress is not None:
                try:
                    progress(kw)
                except Exception:
                    pass

        # Nejdřív doučit čerstvé odpovědi Ano/Ne, ať je hledání bere v úvahu
        if self.learning_pending():
            emit(stage="learning", pending=self.learning_pending())
            self.wait_learning_idle(timeout=300.0)

        with self._lock:
            conn = self.db._get_conn()
            if object_ids:
                ph = ",".join("?" for _ in object_ids)
                obj_rows = conn.execute(f"SELECT * FROM custom_objects WHERE id IN ({ph})", tuple(int(i) for i in object_ids)).fetchall()
            else:
                obj_rows = conn.execute("SELECT * FROM custom_objects").fetchall()
            if not obj_rows:
                return {"objects": 0, "regions_computed": 0, "interrupted": False}

            self.init_features()
            self._ensure_region_model()
            emit(stage="preparing")
            if self.reembed_examples():
                logger.info("Přepočítány příklady vlastních předmětů pro nový model.")

            objects: List[Tuple[int, np.ndarray, List[str]]] = []
            for o in obj_rows:
                pos, _, seen, _ = self._load_example_matrix(int(o["id"]))
                if pos.shape[0] == 0:
                    continue
                objects.append((int(o["id"]), pos, seen))
            if not objects:
                return {"objects": 0, "regions_computed": 0, "interrupted": False}

            from findex.config import resolve_archive_root

            archive_online = bool(resolve_archive_root(self.config).connected)
            computed = 0
            units = self._all_units()
            if not rescore_only:
                emit(stage="candidates", total_units=len(units))
                cands = self._select_candidates(units, objects, thorough)
                need = self._units_needing_regions(cands, archive_online)
                emit(stage="regions", done=0, total=len(need), candidates=len(cands))
                computed = self._compute_regions(
                    need,
                    archive_online,
                    lambda d, t, cur: emit(stage="regions", done=d, total=t, current=cur),
                    stop_event,
                )
                self.release_vram()

            emit(stage="scoring")
            result = self._score_and_store(
                units, [oid for oid, _, _ in objects],
                refine=not rescore_only,
                archive_online=archive_online,
                stop_event=stop_event,
                emit=emit,
            )
            self.release_vram()
            return {
                "objects": len(objects),
                "regions_computed": computed,
                "interrupted": stop_event.is_set(),
                "archive_online": archive_online,
                **result,
            }

    def _load_region_rows(self, unit_by_key: Dict[str, Unit]) -> Tuple[List[str], np.ndarray, List[str], np.ndarray]:
        rows = self.db._get_conn().execute(
            "SELECT unit_key, bbox_json, embedding_idx, object_id FROM region_vectors"
        ).fetchall()
        rows = [r for r in rows if r["unit_key"] in unit_by_key]
        keys = [str(r["unit_key"]) for r in rows]
        emb = np.asarray([int(r["embedding_idx"]) for r in rows], dtype=np.int64)
        bboxes = [str(r["bbox_json"]) for r in rows]
        owner = np.asarray([int(r["object_id"]) if r["object_id"] is not None else -1 for r in rows], dtype=np.int64)
        return keys, emb, bboxes, owner

    def _score_rows(
        self, emb: np.ndarray, owner: np.ndarray, models: Dict[int, ObjectModel]
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Skóre výřezů (s klasifikátorem) a čistá podobnost k příkladům (pro statistiku pozadí)."""
        out = {oid: np.full(len(emb), -2.0, dtype=np.float32) for oid in models}
        raw = {oid: np.full(len(emb), -2.0, dtype=np.float32) for oid in models}
        dim = self.region_store.dim
        chunk = 50000
        for i in range(0, len(emb), chunk):
            V = self.region_store.get_vectors(emb[i : i + chunk].tolist())
            own = owner[i : i + chunk]
            for oid, m in models.items():
                if m.pos.shape[1] != dim:
                    continue
                k = knn_scores(V, m.pos, m.neg)
                sc = fuse_scores(k, m.probe.predict(V) if m.probe is not None else None, m.beta)
                # jemné výřezy jiného předmětu se nepočítají
                foreign = (own != -1) & (own != oid)
                sc[foreign] = -2.0
                k[foreign] = -2.0
                out[oid][i : i + V.shape[0]] = sc
                raw[oid][i : i + V.shape[0]] = k
        return out, raw

    def _background_sample(self, keys: List[str], emb: np.ndarray, owner: np.ndarray, exclude: set) -> Optional[np.ndarray]:
        """Náhodné výřezy archivu jako „tohle to není“ pro klasifikátor (bez míst s nálezy)."""
        idx = [i for i in range(len(keys)) if owner[i] == -1 and keys[i] not in exclude]
        if not idx:
            return None
        rng = np.random.default_rng(1234)
        if len(idx) > BACKGROUND_SAMPLE:
            idx = sorted(rng.choice(np.asarray(idx), BACKGROUND_SAMPLE, replace=False).tolist())
        return self.region_store.get_vectors([int(emb[i]) for i in idx]).astype(np.float32)

    @staticmethod
    def _best_per_unit(keys: List[str], scores: np.ndarray, top: int = 1) -> Dict[str, List[Tuple[float, int]]]:
        best: Dict[str, List[Tuple[float, int]]] = {}
        order = np.argsort(-scores, kind="stable")
        for i in order.tolist():
            sc = float(scores[i])
            if sc <= -1.5:
                break
            lst = best.setdefault(keys[i], [])
            if len(lst) < top:
                lst.append((sc, i))
        return best

    def _refine_units(
        self,
        oid: int,
        pos: np.ndarray,
        neg: Optional[np.ndarray],
        cand: List[Tuple[Unit, List[List[float]]]],
        archive_online: bool,
        stop_event: threading.Event,
        progress: Callable[[int, int], None],
    ) -> int:
        """Jemné dohledání: kolem nejlepších oken nadějných fotek/scén zkusí menší a posunutá okna."""
        conn = self.db._get_conn()
        aspects: List[float] = []
        for r in conn.execute(
            "SELECT aspect FROM custom_object_examples WHERE object_id = ? AND is_negative = 0 AND aspect IS NOT NULL", (oid,)
        ).fetchall():
            a = float(r["aspect"])
            # jen výrazně nečtvercové tvary, a každý jen jednou (±25 %)
            if (a > 1.35 or a < 0.74) and all(abs(math.log(a / b)) > 0.22 for b in aspects):
                aspects.append(a)
        aspects = aspects[:3]
        done = 0
        for unit, seeds in cand:
            if stop_event.is_set():
                break
            mrow = conn.execute("SELECT * FROM media_files WHERE id = ?", (unit.media_id,)).fetchone()
            if mrow is None:
                continue
            frame_thumb = None
            if unit.frame_id is not None:
                fr = conn.execute("SELECT thumb_rel_path FROM video_frames WHERE id = ?", (unit.frame_id,)).fetchone()
                frame_thumb = fr["thumb_rel_path"] if fr else None
            img, _ = self.load_unit_image(mrow, frame_ts=unit.timestamp_sec, frame_thumb=frame_thumb, prefer_original=archive_online)
            if img is None:
                continue
            w, h = img.size
            boxes: List[Tuple[int, int, int, int]] = []
            for seed in seeds:
                x0, y0, x1, y1 = square_box_px(seed, w, h, 0.0)
                side = float(max(x1 - x0, y1 - y0))
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                for scale in (0.72, 0.5, 0.34):
                    sd = max(24.0, side * scale)
                    span = (side - sd) / 2.0
                    for dy in (-span, 0.0, span):
                        for dx in (-span, 0.0, span):
                            l = min(max(0.0, cx + dx - sd / 2.0), max(0.0, w - sd))
                            t = min(max(0.0, cy + dy - sd / 2.0), max(0.0, h - sd))
                            boxes.append((int(l), int(t), int(min(w, l + sd)), int(min(h, t + sd))))
                # Okna s tvarem předmětu (protáhlé věci), stejná plocha jako čtvercová
                for asp in aspects:
                    for scale in (0.8, 0.55, 0.38):
                        area = (side * scale) ** 2
                        bw, bh = math.sqrt(area * asp), math.sqrt(area / asp)
                        bw, bh = min(bw, float(w)), min(bh, float(h))
                        for dy in (-0.25, 0.0, 0.25):
                            for dx in (-0.25, 0.0, 0.25):
                                l = min(max(0.0, cx + dx * side - bw / 2.0), max(0.0, w - bw))
                                t = min(max(0.0, cy + dy * side - bh / 2.0), max(0.0, h - bh))
                                if bw >= 12 and bh >= 12:
                                    boxes.append((int(l), int(t), int(min(w, l + bw)), int(min(h, t + bh))))
            boxes = list(dict.fromkeys(boxes))
            if not boxes:
                continue
            vecs = self.encode([crop_for_encoding(img, b) for b in boxes])
            idxs = self.region_store.append(vecs, model_name=self.model_name)
            with self.db.transaction() as tx:
                if not tx.execute("SELECT 1 FROM region_units WHERE unit_key = ?", (unit.key,)).fetchone():
                    continue
                tx.executemany(
                    "INSERT INTO region_vectors(unit_key, bbox_json, embedding_idx, object_id) VALUES (?, ?, ?, ?)",
                    [(unit.key, json.dumps(px_to_norm(b, w, h)), int(idxs[j]), oid) for j, b in enumerate(boxes)],
                )
            done += 1
            progress(done, len(cand))
        return done

    def _score_and_store(
        self,
        units: List[Unit],
        object_ids: List[int],
        refine: bool = False,
        archive_online: bool = False,
        stop_event: Optional[threading.Event] = None,
        emit: Optional[Callable[..., None]] = None,
    ) -> Dict[str, Any]:
        unit_by_key = {u.key: u for u in units}
        keys, emb, bboxes, owner = self._load_region_rows(unit_by_key)
        conn = self.db._get_conn()
        # pozadí pro klasifikátor: bez míst, kde už je nějaký nalezený/potvrzený předmět
        busy = {
            str(r["unit_key"])
            for r in conn.execute(
                f"""
                SELECT cm.unit_key FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id
                WHERE {ACTIVE_MATCH_SQL}
                """
            ).fetchall()
        }
        bg = self._background_sample(keys, emb, owner, busy) if keys else None
        models: Dict[int, ObjectModel] = {}
        for oid in object_ids:
            m = self.build_model(oid, bg)
            if m is not None:
                models[oid] = m
        if not keys:
            for oid, m in models.items():
                self._finish_object(oid, None, None, m, [], 0)
            return {"scored_units": 0, "refined_units": 0}

        scores, raw = self._score_rows(emb, owner, models)
        refined_total = 0
        if refine:
            n_units = len(set(keys))
            for oid, m in models.items():
                if stop_event is not None and stop_event.is_set():
                    break
                already = {
                    str(r["unit_key"])
                    for r in conn.execute("SELECT DISTINCT unit_key FROM region_vectors WHERE object_id = ?", (oid,)).fetchall()
                }
                rejected = {
                    str(r["unit_key"])
                    for r in conn.execute(
                        "SELECT unit_key FROM custom_object_matches WHERE object_id = ? AND decision = 'rejected'", (oid,)
                    ).fetchall()
                }
                shared = np.where(owner == -1, scores[oid], -2.0)
                best = self._best_per_unit(keys, shared, top=2)
                ranked = sorted(best.items(), key=lambda kv: -kv[1][0][0])
                limit = min(150, max(30, int(0.05 * n_units)))
                cand = []
                for key, lst in ranked:
                    if len(cand) >= limit:
                        break
                    if key in already or key in rejected:
                        continue
                    cand.append((unit_by_key[key], [json.loads(bboxes[i]) for _, i in lst]))
                if cand:
                    if emit:
                        emit(stage="refining", done=0, total=len(cand))
                    refined_total += self._refine_units(
                        oid, m.pos, m.neg, cand, archive_online, stop_event or threading.Event(),
                        lambda d, t: emit(stage="refining", done=d, total=t) if emit else None,
                    )
            if refined_total:
                keys, emb, bboxes, owner = self._load_region_rows(unit_by_key)
                scores, raw = self._score_rows(emb, owner, models)

        scanned = len(set(keys))
        for oid, m in models.items():
            sc = scores[oid]
            med, mad = _robust_stats(raw[oid][owner == -1])  # pozadí jen ze společné mřížky
            best = self._best_per_unit(keys, sc, top=1)
            per_unit = [(key, lst[0][0], json.loads(bboxes[lst[0][1]])) for key, lst in best.items()]
            self._finish_object(oid, med, mad, m, per_unit, scanned, unit_by_key)
        return {"scored_units": scanned, "refined_units": refined_total}

    def _learn_info(self, m: Optional[ObjectModel]) -> Dict[str, Any]:
        if m is None:
            return {"features": self.features_label}
        return {
            "features": self.features_label,
            "classifier": m.probe is not None,
            "beta": round(m.beta, 3),
            "n_pos": m.n_pos_groups,
            "n_neg": m.n_neg_groups,
            "cv_pos": [round(x, 4) for x in (m.cv_pos or [])],
            "cv_neg": [round(x, 4) for x in (m.cv_neg or [])],
            "auc": auc(m.cv_pos or [], m.cv_neg or []),
        }

    def _finish_object(
        self,
        oid: int,
        med: Optional[float],
        mad: Optional[float],
        model: Optional[ObjectModel],
        per_unit: List[Tuple[str, float, List[float]]],
        scanned: int,
        unit_by_key: Optional[Dict[str, Unit]] = None,
    ) -> None:
        before = self._active_media_ids(oid)
        conn = self.db._get_conn()
        o = conn.execute("SELECT sensitivity FROM custom_objects WHERE id = ?", (oid,)).fetchone()
        if o is None:
            return
        now = utc_now_iso()
        loo = model.loo if model is not None else None
        learn = self._learn_info(model)
        with self.db.transaction() as tx:
            if med is None:
                tx.execute(
                    "UPDATE custom_objects SET last_scan_at = ?, needs_scan = 0, learn_json = ? WHERE id = ?",
                    (now, json.dumps(learn), oid),
                )
            else:
                t_auto, t_rev = self.thresholds_learned(med, mad or 0.0, loo, int(o["sensitivity"] or 0), learn)
                # Ukládáme i slabší kandidáty, aby šla citlivost posunout bez nového hledání
                t_store = min(
                    self.thresholds(med, mad or 0.0, None, SENSITIVITY_MAX)[1],
                    self.thresholds_learned(med, mad or 0.0, None, SENSITIVITY_MAX, learn)[1],
                ) - 0.01
                tx.execute(
                    """
                    UPDATE custom_objects SET bg_median = ?, bg_mad = ?, loo_score = ?, thr_auto = ?, thr_review = ?,
                        last_scan_at = ?, scanned_units = ?, needs_scan = 0, learn_json = ?
                    WHERE id = ?
                    """,
                    (round(med, 5), round(mad or 0.0, 5), loo, t_auto, t_rev, now, scanned, json.dumps(learn), oid),
                )
                decided = {
                    str(r["unit_key"]): r["decision"]
                    for r in tx.execute(
                        "SELECT unit_key, decision FROM custom_object_matches WHERE object_id = ? AND decision IS NOT NULL", (oid,)
                    ).fetchall()
                }
                tx.execute("DELETE FROM custom_object_matches WHERE object_id = ? AND decision IS NULL", (oid,))
                for key, score, bbox in per_unit:
                    u = unit_by_key.get(key) if unit_by_key else None
                    if u is None:
                        continue
                    if key in decided:
                        # Potvrzené místo: aktualizovat polohu jen když je nový výřez jistý
                        if decided[key] == "confirmed" and score >= t_auto:
                            tx.execute(
                                "UPDATE custom_object_matches SET score = MAX(score, ?) WHERE object_id = ? AND unit_key = ?",
                                (score, oid, key),
                            )
                        continue
                    if score < t_store:
                        continue
                    tx.execute(
                        """
                        INSERT INTO custom_object_matches(
                            object_id, unit_key, media_id, frame_id, timestamp_sec, end_timestamp_sec,
                            bbox_json, score, decision, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        """,
                        (oid, key, u.media_id, u.frame_id, u.timestamp_sec, u.end_timestamp_sec, json.dumps(bbox), round(score, 5), now),
                    )
        self._refresh_overrides(oid)
        self._sync_fts(before | self._active_media_ids(oid))

    # --- Oprava YOLO štítků + fulltext ---

    def _refresh_overrides(self, object_id: int) -> None:
        conn = self.db._get_conn()
        o = conn.execute("SELECT id FROM custom_objects WHERE id = ?", (int(object_id),)).fetchone()
        if not o:
            return
        _, _, seen, _ = self._load_example_matrix(int(object_id))
        seen_set = set(seen)
        matches = conn.execute(
            f"""
            SELECT cm.media_id, cm.frame_id, cm.bbox_json FROM custom_object_matches cm
            JOIN custom_objects o ON o.id = cm.object_id
            WHERE cm.object_id = ? AND {ACTIVE_MATCH_SQL}
            """,
            (int(object_id),),
        ).fetchall()
        hidden: List[Tuple[int, int, int]] = []
        for m in matches:
            mb = json.loads(m["bbox_json"] or "[]")
            if len(mb) != 4:
                continue
            if m["frame_id"] is None:
                det_rows = conn.execute(
                    "SELECT id, label_en, bbox_json, frame_id FROM detections WHERE media_id = ? AND frame_id IS NULL",
                    (int(m["media_id"]),),
                ).fetchall()
            else:
                det_rows = conn.execute(
                    """
                    SELECT d.id, d.label_en, d.bbox_json, d.frame_id FROM detections d
                    JOIN video_frames vf ON vf.id = d.frame_id
                    WHERE vf.id = ? OR vf.scene_rep_frame_id = ?
                    """,
                    (int(m["frame_id"]), int(m["frame_id"])),
                ).fetchall()
            for d in det_rows:
                db_ = json.loads(d["bbox_json"] or "[]")
                if len(db_) != 4 or d["label_en"] == "person":
                    continue
                same_frame = m["frame_id"] is None or d["frame_id"] == m["frame_id"]
                # detekce leží převážně uvnitř nalezeného předmětu
                inside = bbox_overlap_of(db_, mb)
                if d["label_en"] in seen_set and (inside >= 0.5 or (not same_frame and bbox_iou(db_, mb) >= 0.15)):
                    hidden.append((int(d["id"]), int(object_id), int(m["media_id"])))
                elif same_frame and bbox_iou(db_, mb) >= 0.6:
                    hidden.append((int(d["id"]), int(object_id), int(m["media_id"])))
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM custom_detection_overrides WHERE object_id = ?", (int(object_id),))
            tx.executemany(
                "INSERT OR REPLACE INTO custom_detection_overrides(detection_id, object_id, media_id) VALUES (?, ?, ?)",
                hidden,
            )

    def _sync_fts(self, media_ids: Iterable[int]) -> None:
        ids = sorted({int(i) for i in media_ids})
        if ids:
            self.db.sync_fts_for_media_ids(ids)

    def objects_needing_scan(self) -> List[int]:
        return [
            int(r["id"])
            for r in self.db._get_conn().execute("SELECT id FROM custom_objects WHERE needs_scan = 1").fetchall()
        ]

    def object_count(self) -> int:
        return int(self.db._get_conn().execute("SELECT COUNT(*) FROM custom_objects").fetchone()[0])
