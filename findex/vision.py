"""
GPU AI pipeline pro Findex optimalizovaná pro NVIDIA RTX 5060 Ti (12 GB VRAM, Blackwell):
1. Sémantické vyhledávání (CZ/EN) — SigLIP 2 (``google/siglip2-base-patch16-256``) v BF16/FP16.
2. Detekce běžných předmětů a objektů — YOLO11m / YOLOv8m (``ultralytics``) s EN -> CZ slovníkem.
3. Extrakce snímků videa přesně na 1 FPS přes FFmpeg pipe (s HW CUVID + automatickým SW fallbackem)
   nebo PyAV bez zápisu dočasných souborů na disk.
4. Hlídání rozpočtu VRAM (max ~9–10 GB), automatické zmenšení dávky při CUDA OOM a čisté uvolňování cache.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from findex.coco_cz import translate_coco_label
from findex.config import FindexConfig
from findex.env_check import check_ffmpeg_cuda_decoders, find_ffmpeg_executable
from findex.priority import BG_SUBPROCESS_FLAGS
from findex.vectors import l2_normalize

logger = logging.getLogger(__name__)


def cleanup_cuda_cache() -> None:
    """Uvolní Python referenční cykly a VRAM cache PyTorch."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
    except Exception:
        pass


def select_torch_device(preferred: str = "auto") -> Tuple[str, Optional[Any]]:
    """
    Vybere zařízení (``cuda`` / ``cpu``) a optimální ``torch.dtype`` pro autocast:
    - RTX 5060 Ti (Blackwell) / Ampere+: ``torch.bfloat16``
    - Starší CUDA GPU: ``torch.float16``
    - CPU: ``torch.float32``
    """
    try:
        import torch

        pref = (preferred or "auto").lower().strip()
        if pref in ("auto", "cuda") and torch.cuda.is_available():
            bf16 = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            return "cuda", (torch.bfloat16 if bf16 else torch.float16)
        return "cpu", torch.float32
    except Exception:
        return "cpu", None


def check_vram_pressure(vram_budget_gb: float = 9.5) -> Tuple[bool, float, float]:
    """
    Zkontroluje, zda aktuální spotřeba VRAM překračuje stanovený rozpočet.
    Vrací ``(over_budget, used_gb, total_gb)``.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False, 0.0, 0.0
        free_b, total_b = torch.cuda.mem_get_info(0)
        used_gb = (total_b - free_b) / (1024 ** 3)
        total_gb = total_b / (1024 ** 3)
        return (used_gb >= vram_budget_gb), round(used_gb, 2), round(total_gb, 2)
    except Exception:
        return False, 0.0, 0.0


def _unwrap_feature_tensor(output: Any) -> Any:
    """Bezpečně extrahuje Tensor z výstupu transformers 4.5x i 5.x."""
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    return output


class Siglip2Encoder:
    """Vícejazyčný (CZ/EN) sémantický enkodér SigLIP 2 běžící na GPU v BF16/FP16."""

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.siglip_model
        self.device, self.dtype = select_torch_device(config.device)
        self._model = None
        self._processor = None
        self._dim: Optional[int] = None
        self._lock = threading.RLock()
        self._text_cond = threading.Condition()
        self._text_waiting: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoProcessor

            cache_dir = str(self.config.models_cache_path / "huggingface")
            os.makedirs(cache_dir, exist_ok=True)
            self.device, self.dtype = select_torch_device(self.config.device)

            load_kwargs: Dict[str, Any] = {"cache_dir": cache_dir}
            model_kwargs: Dict[str, Any] = {"cache_dir": cache_dir}
            if self.device == "cuda" and self.dtype is not None:
                model_kwargs["dtype"] = self.dtype

            def _load_processor(kwargs: Dict[str, Any]) -> Any:
                try:
                    return AutoProcessor.from_pretrained(self.model_id, use_fast=True, **kwargs)
                except (TypeError, ImportError, ValueError):
                    return AutoProcessor.from_pretrained(self.model_id, **kwargs)

            try:
                self._processor = _load_processor(load_kwargs)
                try:
                    self._model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
                except TypeError:
                    # Starší transformers používá `torch_dtype` místo `dtype`
                    if "dtype" in model_kwargs:
                        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
                    self._model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
            except Exception as first_err:
                # Plně offline režim — zkusit výhradně z lokální cache bez sítě
                logger.info("SigLIP 2: přepínám na lokální offline cache (%s)", first_err)
                load_kwargs["local_files_only"] = True
                model_kwargs["local_files_only"] = True
                self._processor = _load_processor(load_kwargs)
                try:
                    self._model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
                except TypeError:
                    if "dtype" in model_kwargs:
                        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
                    self._model = AutoModel.from_pretrained(self.model_id, **model_kwargs)

            self._model = self._model.to(self.device)
            self._model.eval()
            cfg = getattr(self._model, "config", None)
            if cfg is not None:
                proj_dim = getattr(cfg, "projection_dim", None)
                if not proj_dim and hasattr(cfg, "vision_config"):
                    proj_dim = getattr(cfg.vision_config, "hidden_size", None)
                if proj_dim:
                    self._dim = int(proj_dim)

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            cleanup_cuda_cache()

    def encode_images(
        self,
        images: Sequence[Image.Image],
        batch_size: Optional[int] = None,
        interactive_gate: Optional[Any] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        if not images:
            return np.zeros((0, self._dim or 768), dtype=np.float32)

        import torch

        bs = max(1, int(batch_size or self.config.siglip_batch_size))
        outputs: List[np.ndarray] = []
        idx = 0
        total = len(images)

        while idx < total:
            # Uživatelský dotaz v hledání má přednost před další GPU dávkou indexace (~5 ms)
            if self._text_waiting > 0:
                with self._text_cond:
                    while self._text_waiting > 0:
                        self._text_cond.wait(timeout=0.05)
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(stop_event=stop_event, max_wait=0.8)

            batch = list(images[idx : idx + bs])
            try:
                with self._lock:
                    self.load()
                    assert self._model is not None and self._processor is not None
                    inputs = self._processor(images=batch, return_tensors="pt")
                    inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
                    with torch.inference_mode():
                        if self.device == "cuda" and self.dtype is not None:
                            with torch.amp.autocast("cuda", dtype=self.dtype):
                                raw_feats = self._model.get_image_features(**inputs)
                        else:
                            raw_feats = self._model.get_image_features(**inputs)
                        feats = _unwrap_feature_tensor(raw_feats).float()
                        feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
                        arr = feats.detach().cpu().numpy().astype(np.float32)
                        self._dim = int(arr.shape[-1])
                        outputs.append(arr)
                idx += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device == "cuda" and bs > 1:
                    bs = max(1, bs // 2)
                    logger.warning("CUDA OOM v SigLIP 2 — zmenšuji batch_size na %d a čistím cache.", bs)
                    cleanup_cuda_cache()
                    continue
                raise

        return np.vstack(outputs) if len(outputs) > 1 else outputs[0]

    def encode_text(self, query: str) -> np.ndarray:
        import torch

        with self._text_cond:
            self._text_waiting += 1
        try:
            with self._lock:
                self.load()
                assert self._model is not None and self._processor is not None

                # SigLIP 2 byl trénován s malými písmeny a pevným padding="max_length", max_length=64
                text_norm = (query or "").strip().lower()
                inputs = self._processor(
                    text=[text_norm],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    if self.device == "cuda" and self.dtype is not None:
                        with torch.amp.autocast("cuda", dtype=self.dtype):
                            raw_feats = self._model.get_text_features(**inputs)
                    else:
                        raw_feats = self._model.get_text_features(**inputs)
                    feats = _unwrap_feature_tensor(raw_feats).float()
                    feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
                    arr = feats.detach().cpu().numpy().reshape(-1).astype(np.float32)
                    self._dim = int(arr.shape[0])
                    return arr
        finally:
            with self._text_cond:
                self._text_waiting = max(0, self._text_waiting - 1)
                if self._text_waiting == 0:
                    self._text_cond.notify_all()


class YoloObjectDetector:
    """Detektor běžných předmětů a objektů (YOLO11m / YOLOv8m) na GPU s EN -> CZ slovníkem."""

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_name = config.yolo_model
        self.conf_threshold = float(config.yolo_conf_threshold)
        self.device, _ = select_torch_device(config.device)
        self._model = None
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from ultralytics import YOLO  # type: ignore

            yolo_dir = self.config.models_cache_path / "ultralytics"
            yolo_dir.mkdir(parents=True, exist_ok=True)
            model_path = Path(self.model_name)
            if not model_path.is_absolute():
                cached_target = yolo_dir / self.model_name
                if cached_target.is_file():
                    model_path = cached_target
                else:
                    # Necháme ultralytics stáhnout váhy do vyhrazené složky
                    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_dir))
                    model_path = cached_target if cached_target.is_file() else Path(self.model_name)

            self.device, _ = select_torch_device(self.config.device)
            self._model = YOLO(str(model_path))

    def unload(self) -> None:
        with self._lock:
            self._model = None
            cleanup_cuda_cache()

    def detect_batch(
        self,
        images: Sequence[Image.Image],
        batch_size: Optional[int] = None,
        interactive_gate: Optional[Any] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> List[List[Dict[str, Any]]]:
        if not images:
            return []

        bs = max(1, int(batch_size or self.config.yolo_batch_size))
        all_detections: List[List[Dict[str, Any]]] = []
        idx = 0
        total = len(images)

        while idx < total:
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(stop_event=stop_event, max_wait=0.8)
            batch = list(images[idx : idx + bs])
            try:
                with self._lock:
                    self.load()
                    assert self._model is not None
                    results = self._model.predict(
                        source=batch,
                        conf=self.conf_threshold,
                        device=0 if self.device == "cuda" else "cpu",
                        half=(self.device == "cuda"),
                        verbose=False,
                        # Fotky se dekódují na 1024 px: ve zmenšení na 640 by malé předměty zmizely. Snímky videa 640 px mají.
                        imgsz=640 if max(max(im.size) for im in batch) <= 700 else 960,
                    )
                for img_obj, res in zip(batch, results):
                    w, h = img_obj.size
                    w = max(1, w)
                    h = max(1, h)
                    names = res.names or {}
                    dets: List[Dict[str, Any]] = []
                    boxes = getattr(res, "boxes", None)
                    if boxes is not None and len(boxes) > 0:
                        cls_ids = boxes.cls.detach().cpu().tolist()
                        confs = boxes.conf.detach().cpu().tolist()
                        xyxy_list = boxes.xyxy.detach().cpu().tolist()
                        for cid, conf, xyxy in zip(cls_ids, confs, xyxy_list):
                            if float(conf) < self.conf_threshold:
                                continue
                            label_en = str(names.get(int(cid), str(int(cid)))).lower()
                            label_cs = translate_coco_label(label_en)
                            x1, y1, x2, y2 = xyxy
                            dets.append(
                                {
                                    "label_en": label_en,
                                    "label_cs": label_cs,
                                    "confidence": round(float(conf), 4),
                                    "bbox": [
                                        round(max(0.0, min(1.0, x1 / w)), 4),
                                        round(max(0.0, min(1.0, y1 / h)), 4),
                                        round(max(0.0, min(1.0, x2 / w)), 4),
                                        round(max(0.0, min(1.0, y2 / h)), 4),
                                    ],
                                }
                            )
                    all_detections.append(dets)
                idx += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device == "cuda" and bs > 1:
                    bs = max(1, bs // 2)
                    logger.warning("CUDA OOM v YOLO — zmenšuji batch_size na %d a čistím cache.", bs)
                    cleanup_cuda_cache()
                    continue
                raise

        return all_detections


class MockVisionPipeline:
    """
    Deterministický lehký backend určený výhradně pro automatické smoke-testy bez GPU/stahování
    gigabajtových vah. Generuje stabilní 64D normalizované vektory (zachovávající podobnost
    po sobě jdoucích snímků videa i jednoduché barevné/tvarové detekce).
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _image_to_vec(self, img: Image.Image) -> np.ndarray:
        small = img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0  # (16, 16, 3)
        # 4x4 bloky průměrných RGB (48 hodnot) + směrodatné odchylky (16 hodnot) = 64D
        blocks = arr.reshape(4, 4, 4, 4, 3).mean(axis=(1, 3)).reshape(-1)  # 48
        gray = arr.mean(axis=-1)
        stds = gray.reshape(4, 4, 4, 4).std(axis=(1, 3)).reshape(-1)  # 16
        vec = np.concatenate([blocks, stds]).astype(np.float32)
        if vec.shape[0] < self.dim:
            vec = np.pad(vec, (0, self.dim - vec.shape[0]))
        return l2_normalize(vec[: self.dim])

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._image_to_vec(im) for im in images])

    def encode_text(self, query: str) -> np.ndarray:
        # Jednoduchý sémantický mapovací vektor pro klíčové barvy/scény v smoke-testu
        q = (query or "").lower()
        vec = np.full(self.dim, 0.05, dtype=np.float32)
        if any(w in q for w in ("modr", "nebe", "more", "moře", "blue", "sky", "sea")):
            vec[2:48:3] += 0.9
        elif any(w in q for w in ("zelen", "les", "prirod", "přírod", "green", "forest")):
            vec[1:48:3] += 0.9
        elif any(w in q for w in ("cerven", "červen", "zapad", "západ", "red", "sunset")):
            vec[0:48:3] += 0.9
        else:
            digest = hashlib.sha256(q.encode("utf-8")).digest()
            raw = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
            vec[: len(raw)] += raw
        return l2_normalize(vec)

    def detect_objects(self, images: Sequence[Image.Image]) -> List[List[Dict[str, Any]]]:
        out: List[List[Dict[str, Any]]] = []
        for im in images:
            arr = np.asarray(im.convert("RGB").resize((32, 32)), dtype=np.float32)
            r, g, b = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
            dets: List[Dict[str, Any]] = []
            if b > r + 35 and b > g + 20:
                dets.append({"label_en": "boat", "label_cs": "loď", "confidence": 0.88, "bbox": [0.2, 0.4, 0.7, 0.8]})
            if g > r + 25 and g > b + 20:
                dets.append({"label_en": "dog", "label_cs": "pes", "confidence": 0.84, "bbox": [0.3, 0.3, 0.7, 0.85]})
            if r > g + 35 and r > b + 35:
                dets.append({"label_en": "car", "label_cs": "auto", "confidence": 0.91, "bbox": [0.15, 0.35, 0.85, 0.8]})
            out.append(dets)
        return out

    def release_vram(self) -> None:
        pass


class VisionPipeline:
    """
    Sjednocený manažer vizuálních AI modelů (SigLIP 2 + YOLO11m) s hlídáním rozpočtu VRAM.
    Podporuje běžný režim (oba modely na RTX 5060 Ti 12 GB zaberou ~1.5–2.5 GB)
    i fázový režim (``phased_gpu_mode=True``), kdy se po každé fázi uvolní VRAM cache.
    """

    def __init__(self, config: FindexConfig, mock_ai: bool = False) -> None:
        self.config = config
        self.mock_ai = mock_ai
        self._mock = MockVisionPipeline() if mock_ai else None
        self.siglip = None if mock_ai else Siglip2Encoder(config)
        self.yolo = None if mock_ai else YoloObjectDetector(config)

    @property
    def embedding_model_name(self) -> str:
        return "mock-vision-64d" if self.mock_ai else self.config.siglip_model

    def encode_images(
        self,
        images: Sequence[Image.Image],
        interactive_gate: Optional[Any] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Optional[np.ndarray]:
        if not self.config.enable_siglip or not images:
            return None
        if self.mock_ai and self._mock is not None:
            return self._mock.encode_images(images)
        assert self.siglip is not None
        over, used_gb, _ = check_vram_pressure(self.config.vram_budget_gb)
        if over and self.yolo is not None and self.yolo.is_loaded:
            logger.info("VRAM %.1f GB >= limit %.1f GB — uvolňuji YOLO před SigLIP 2.", used_gb, self.config.vram_budget_gb)
            self.yolo.unload()
        vecs = self.siglip.encode_images(images, interactive_gate=interactive_gate, stop_event=stop_event)
        if self.config.phased_gpu_mode:
            self.siglip.unload()
        return vecs

    def encode_text(self, query: str) -> Optional[np.ndarray]:
        if not self.config.enable_siglip:
            return None
        if self.mock_ai and self._mock is not None:
            return self._mock.encode_text(query)
        assert self.siglip is not None
        return self.siglip.encode_text(query)

    def detect_objects(
        self,
        images: Sequence[Image.Image],
        interactive_gate: Optional[Any] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> List[List[Dict[str, Any]]]:
        if not self.config.enable_objects or not images:
            return [[] for _ in images]
        if self.mock_ai and self._mock is not None:
            return self._mock.detect_objects(images)
        assert self.yolo is not None
        over, used_gb, _ = check_vram_pressure(self.config.vram_budget_gb)
        if over and self.siglip is not None and self.siglip.is_loaded:
            logger.info("VRAM %.1f GB >= limit %.1f GB — uvolňuji SigLIP 2 před YOLO.", used_gb, self.config.vram_budget_gb)
            self.siglip.unload()
        dets = self.yolo.detect_batch(images, interactive_gate=interactive_gate, stop_event=stop_event)
        if self.config.phased_gpu_mode:
            self.yolo.unload()
        return dets

    def warmup(self, stop_event: Optional[threading.Event] = None) -> None:
        """Předehřeje povolené GPU modely souběžně s prvním čtením fotek z disku."""
        if self.mock_ai or self.config.phased_gpu_mode:
            return
        if self.config.enable_siglip and self.siglip is not None:
            if stop_event is not None and stop_event.is_set():
                return
            self.siglip.load()
        if self.config.enable_objects and self.yolo is not None:
            if stop_event is not None and stop_event.is_set():
                return
            self.yolo.load()

    def release_vram(self) -> None:
        if self.siglip is not None:
            self.siglip.unload()
        if self.yolo is not None:
            self.yolo.unload()
        cleanup_cuda_cache()


# ==============================================================================
# Extrakce snímků videa přesně na 1 FPS (FFmpeg pipe + HW/SW fallback + PyAV)
# ==============================================================================


def _compute_scaled_dims(src_w: int, src_h: int, max_side: int) -> Tuple[int, int]:
    """Spočítá sudé cílové rozlišení (FFmpeg vyžaduje sudé rozměry) se zachováním poměru stran."""
    w = max(2, int(src_w or 640))
    h = max(2, int(src_h or 360))
    longest = max(w, h)
    if longest > max_side:
        scale = float(max_side) / float(longest)
        w = max(2, int(round(w * scale)) // 2 * 2)
        h = max(2, int(round(h * scale)) // 2 * 2)
    else:
        w = max(2, (w // 2) * 2)
        h = max(2, (h // 2) * 2)
    return w, h


def _iter_ffmpeg_1fps(
    video_path: Path,
    target_w: int,
    target_h: int,
    fps: float,
    use_hwaccel: bool,
) -> Iterator[Tuple[float, Image.Image]]:
    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise FileNotFoundError("ffmpeg není dostupný")

    cmd: List[str] = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if use_hwaccel:
        cmd += ["-hwaccel", "cuda"]
    else:
        # SW dekódování nechat na max půlce jader (2–4), ať nezaseká UI ani prohlížeč
        sw_threads = max(2, min(4, (os.cpu_count() or 4) // 2))
        cmd += ["-threads", str(sw_threads)]
    cmd += [
        "-i", str(video_path),
        "-vf", f"fps={fps},scale={target_w}:{target_h}:flags=fast_bilinear",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]

    frame_bytes = target_w * target_h * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=BG_SUBPROCESS_FLAGS,
    )
    frame_idx = 0
    eof = False
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                eof = True
                break
            img = Image.frombytes("RGB", (target_w, target_h), buf)
            ts = round(frame_idx / max(0.01, fps), 3)
            yield ts, img
            frame_idx += 1
    finally:
        if not eof and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        if proc.stdout:
            proc.stdout.close()
        stderr_txt = ""
        if proc.stderr:
            try:
                stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if eof else ""
            except Exception:
                pass
            proc.stderr.close()
        try:
            ret = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            ret = proc.wait(timeout=5)
        if eof and frame_idx == 0 and ret != 0:
            raise RuntimeError(f"FFmpeg dekódování selhalo (code={ret}): {stderr_txt.strip()[:300]}")


def _iter_pyav_1fps(
    video_path: Path,
    max_side: int,
    fps: float,
) -> Iterator[Tuple[float, Image.Image]]:
    import av  # type: ignore
    from findex.metadata import _rotation_from_pyav_frame, apply_video_rotation

    step = 1.0 / max(0.01, float(fps))
    next_ts = 0.0
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        st_meta = {str(k).lower(): str(v) for k, v in (stream.metadata or {}).items()}
        rotation = 0
        if "rotate" in st_meta:
            try:
                rotation = int(st_meta["rotate"])
            except Exception:
                rotation = 0
        rot_checked = rotation != 0
        for frame in container.decode(stream):
            if not rot_checked:
                rotation = _rotation_from_pyav_frame(frame)
                rot_checked = True
            if frame.time is None:
                continue
            t = float(frame.time)
            if t + 1e-3 < next_ts:
                continue
            img = frame.to_image().convert("RGB")
            if rotation:
                img = apply_video_rotation(img, rotation)
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            yield round(next_ts, 3), img
            while next_ts <= t + 1e-3:
                next_ts += step


def iter_video_frames_1fps(
    video_path: Path | str,
    src_width: Optional[int],
    src_height: Optional[int],
    config: FindexConfig,
) -> Iterator[Tuple[float, Image.Image]]:
    """
    Sekvenčně streamuje snímky videa přesně tempem ``config.video_fps`` (výchozí 1.0 FPS).
    Zkusí FFmpeg (na RTX GPU nejprve HW akceleraci CUDA/CUVID, při nepodporovaném kodeku
    okamžitě přepne na softwarový FFmpeg) a v nouzi má čistý PyAV fallback.
    """
    p = Path(video_path)
    fps = float(config.video_fps or 1.0)
    max_side = int(config.video_max_frame_side or 1024)
    ffmpeg_exe = find_ffmpeg_executable()

    if ffmpeg_exe and src_width and src_height:
        tw, th = _compute_scaled_dims(src_width, src_height, max_side)
        hw_pref = (config.video_hwaccel or "auto").lower().strip()
        try_hw = False
        if hw_pref in ("auto", "cuda"):
            dev, _ = select_torch_device(config.device)
            if dev == "cuda" and check_ffmpeg_cuda_decoders(ffmpeg_exe):
                try_hw = True

        if try_hw:
            yielded = False
            try:
                for ts, im in _iter_ffmpeg_1fps(p, tw, th, fps, use_hwaccel=True):
                    yielded = True
                    yield ts, im
                if yielded:
                    return
            except Exception as exc:
                logger.debug("HW FFmpeg dekódování selhalo pro %s (%s), přepínám na SW.", p.name, exc)

        try:
            yielded = False
            for ts, im in _iter_ffmpeg_1fps(p, tw, th, fps, use_hwaccel=False):
                yielded = True
                yield ts, im
            if yielded:
                return
        except Exception as exc:
            logger.debug("SW FFmpeg pipe selhalo pro %s (%s), zkouším PyAV.", p.name, exc)

    # PyAV fallback (i v případě, že neznáme přesné rozlišení dopředu)
    yield from _iter_pyav_1fps(p, max_side=max_side, fps=fps)


def compute_frame_sharpness_score(img: Image.Image) -> float:
    """Jednoduché skóre ostrosti a ne-černosti snímku pro výběr pěkného titulního náhledu videa."""
    gray = np.asarray(img.convert("L").resize((96, 96)), dtype=np.float32)
    mean_lum = float(gray.mean())
    if mean_lum < 12.0:
        return 0.01 * mean_lum
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    edge_var = float(gx.var() + gy.var())
    return edge_var * min(1.0, mean_lum / 40.0)
