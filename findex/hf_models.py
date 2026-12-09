"""
Další AI modely z Hugging Face, které Findex načítá až ve chvíli, kdy je potřebuje:

* ``InstanceEncoder`` (DINOv2): příznaky, které rozliší konkrétní kus věci („moje raketa“),
  ne jen druh věci (SigLIP 2 umí „raketa“). Používají ho vlastní předměty.
* ``VisionCaptioner`` (Qwen-VL nebo jiný vision-language model): česky napsaný popis
  fotky, scény videa a celkové shrnutí videa.
* ``SpeechTranscriber`` (Whisper): přepis mluveného slova ve videích s časy.

Všechny se načítají líně, na GPU v BF16/FP16, a umí běžet úplně offline z lokální cache.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from findex.config import FindexConfig
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Model nejde načíst (chybí v cache a není internet, nebo ho nepodporuje knihovna)."""


def _device_and_dtype(config: FindexConfig):
    from findex.vision import select_torch_device

    return select_torch_device(config.device)


def hf_from_pretrained(loader: Callable[..., Any], model_id: str, config: FindexConfig, dtype: Any = None, **kwargs: Any) -> Any:
    """``from_pretrained`` s cache Findexu, kompatibilitou ``dtype``/``torch_dtype`` a offline fallbackem."""
    cache_dir = str(config.models_cache_path / "huggingface")
    os.makedirs(cache_dir, exist_ok=True)
    base = dict(kwargs, cache_dir=cache_dir)

    def _call(extra: Dict[str, Any]) -> Any:
        kw = dict(base, **extra)
        if dtype is not None:
            try:
                return loader(model_id, dtype=dtype, **kw)
            except TypeError:
                return loader(model_id, torch_dtype=dtype, **kw)
        return loader(model_id, **kw)

    try:
        return _call({})
    except Exception as first_err:
        logger.info("%s: zkouším lokální offline cache (%s)", model_id, first_err)
        try:
            return _call({"local_files_only": True})
        except Exception as exc:
            raise ModelUnavailableError(
                f"Model {model_id} nejde načíst — při prvním použití je potřeba internet ({exc})"
            ) from exc


def _release_cuda() -> None:
    try:
        from findex.vision import cleanup_cuda_cache

        cleanup_cuda_cache()
    except Exception:
        pass


# ==============================================================================
# DINOv2 — příznaky konkrétního kusu (instance retrieval)
# ==============================================================================


class InstanceEncoder:
    """DINOv2: CLS token + průměr patchů, každé L2-normalizované, spojené a znovu normalizované."""

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.custom_instance_model
        self._model = None
        self._processor = None
        self._lock = threading.RLock()
        self.device = "cpu"
        self.dtype = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoImageProcessor, AutoModel

            self.device, self.dtype = _device_and_dtype(self.config)
            self._processor = hf_from_pretrained(AutoImageProcessor.from_pretrained, self.model_id, self.config)
            model = hf_from_pretrained(
                AutoModel.from_pretrained, self.model_id, self.config,
                dtype=self.dtype if self.device == "cuda" else None,
            )
            self._model = model.to(self.device).eval()

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
        _release_cuda()

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        self.load()
        import torch

        assert self._model is not None and self._processor is not None
        out: List[np.ndarray] = []
        bs = max(1, int(batch_size))
        i = 0
        while i < len(images):
            batch = list(images[i : i + bs])
            try:
                inputs = self._processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    if self.device == "cuda" and self.dtype is not None:
                        with torch.amp.autocast("cuda", dtype=self.dtype):
                            hs = self._model(**inputs).last_hidden_state
                    else:
                        hs = self._model(**inputs).last_hidden_state
                hs = hs.float()
                cls = torch.nn.functional.normalize(hs[:, 0], dim=-1)
                patches = torch.nn.functional.normalize(hs[:, 1:].mean(dim=1), dim=-1)
                feat = torch.nn.functional.normalize(torch.cat([cls, patches], dim=-1), dim=-1)
                out.append(feat.cpu().numpy().astype(np.float32))
                i += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bs > 1:
                    bs = max(1, bs // 2)
                    _release_cuda()
                    continue
                raise
        return np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)


# ==============================================================================
# Popisy obrázků — vision-language model
# ==============================================================================

PROMPTS = {
    "cs": {
        "photo": (
            "Popiš česky ve 2 až 3 větách, co je na této fotografii: hlavní předměty a lidi, "
            "co dělají, prostředí a druh místa. Piš věcně a konkrétně, nic si nevymýšlej. "
            "Nezačínej slovy „Na fotografii“. Je-li v obraze čitelný nápis, uveď ho."
        ),
        "scene": "Popiš česky jednou krátkou větou, co je vidět a co se děje na tomto snímku z videa. Nezačínej slovy „Na snímku“.",
        "video": (
            "Toto jsou snímky z jednoho videa v časovém pořadí.{speech} "
            "Shrň česky ve 2 až 4 větách, o čem video je, kde se odehrává a co se v něm postupně děje. "
            "Piš věcně, nic si nevymýšlej a nezačínej slovy „Video“."
        ),
        "speech": " Ve videu zazní: „{text}“.",
        "context": (
            " Soubor je uložený ve složce „{path}“ — název může napovědět, o jakou věc nebo projekt jde "
            "(použij ho pro pojmenování), ale popisuj jen to, co na obraze opravdu vidíš."
        ),
    },
    "en": {
        "photo": (
            "Describe in 2-3 sentences what is in this photo: main objects and people, what they are doing, "
            "the setting and kind of place. Be factual and specific. If there is readable text, quote it."
        ),
        "scene": "Describe in one short sentence what is visible and happening in this video frame.",
        "video": (
            "These are frames of one video in chronological order.{speech} "
            "Summarize in 2-4 sentences what the video is about, where it takes place and what happens."
        ),
        "speech": " Speech in the video: \"{text}\".",
        "context": (
            " The file is stored in the folder \"{path}\" — the name may hint what object or project this is "
            "(use it for naming), but only describe what is actually visible."
        ),
    },
}

_PREFIXES = re.compile(
    r"^(na (této |tomto )?(fotografii|fotce|snímku|obrázku)( je| jsou| vidíme| můžeme vidět)?|"
    r"(this|the) (photo|image|picture|frame) (shows|depicts)|video (zachycuje|ukazuje))[\s,:]*",
    re.IGNORECASE,
)


def clean_caption(text: str) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip().strip('"„“')
    t = _PREFIXES.sub("", t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    # opakující se věty (malé modely se občas zacyklí)
    seen: List[str] = []
    for s in re.split(r"(?<=[.!?])\s+", t):
        if s and s.lower() not in (x.lower() for x in seen):
            seen.append(s)
    return " ".join(seen)[:1200]


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return img


def recommended_caption_batch_size(config: FindexConfig) -> int:
    """Optimální velikost GPU dávky pro Qwen-VL podle dostupné VRAM (případně ruční nastavení)."""
    configured = int(getattr(config, "caption_batch_size", 0) or 0)
    if configured > 0:
        return max(1, min(16, configured))
    if (config.device or "auto").lower().strip() == "cpu":
        return 1
    try:
        import torch

        if not torch.cuda.is_available():
            return 1
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if total_gb >= 14.0:
            return 6
        if total_gb >= 10.0:
            return 4
        if total_gb >= 6.0:
            return 2
        return 1
    except Exception:
        return 1


class VisionCaptioner:
    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.caption_model
        self.lang = config.caption_language if config.caption_language in PROMPTS else "cs"
        self._model = None
        self._processor = None
        self._lock = threading.RLock()
        self.device = "cpu"
        self.dtype = None
        self._batch_supported = True

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import transformers
            from transformers import AutoProcessor

            loader = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq")
            self.device, self.dtype = _device_and_dtype(self.config)
            self._processor = hf_from_pretrained(AutoProcessor.from_pretrained, self.model_id, self.config)
            tok = getattr(self._processor, "tokenizer", None)
            if tok is not None:
                tok.padding_side = "left"
                if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                    tok.pad_token_id = tok.eos_token_id
            model = hf_from_pretrained(
                loader.from_pretrained, self.model_id, self.config,
                dtype=self.dtype if self.device == "cuda" else None,
            )
            self._model = model.to(self.device).eval()

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
        _release_cuda()

    def _generate(self, images: Sequence[Image.Image], prompt: str, max_new_tokens: int) -> str:
        self.load()
        import torch

        assert self._model is not None and self._processor is not None
        content: List[Dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        with self._lock:
            inputs = self._processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05
                )
            new_tokens = out[:, inputs["input_ids"].shape[1]:]
            text = self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return clean_caption(text)

    def _generate_batch(
        self,
        items: Sequence[tuple[Sequence[Image.Image], str]],
        max_new_tokens: int,
    ) -> List[str]:
        if not items:
            return []
        self.load()
        if len(items) == 1 or not self._batch_supported or self.device == "cpu":
            return [self._generate(imgs, prompt, max_new_tokens) for imgs, prompt in items]

        import torch

        assert self._model is not None and self._processor is not None
        batch_messages = [
            [{"role": "user", "content": [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt}]}]
            for imgs, prompt in items
        ]
        try:
            with self._lock:
                tok = getattr(self._processor, "tokenizer", None)
                if tok is not None:
                    tok.padding_side = "left"
                inputs = self._processor.apply_chat_template(
                    batch_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    padding=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
                with torch.inference_mode():
                    out = self._model.generate(
                        **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05
                    )
                prompt_len = inputs["input_ids"].shape[1]
                new_tokens = out[:, prompt_len:]
                texts = self._processor.batch_decode(new_tokens, skip_special_tokens=True)
            if len(texts) != len(items):
                raise RuntimeError(f"Batched decode returned {len(texts)} != {len(items)}")
            return [clean_caption(t) for t in texts]
        except Exception as exc:
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda" in msg and "memory" in msg:
                _release_cuda()
                if len(items) > 1:
                    mid = len(items) // 2
                    logger.info("Qwen-VL batch OOM (n=%d) — půlím dávku", len(items))
                    return self._generate_batch(items[:mid], max_new_tokens) + self._generate_batch(items[mid:], max_new_tokens)
                raise
            logger.info("Qwen-VL dávkový režim nepodporován (%s) — přepínám na jednotlivé snímky", exc)
            self._batch_supported = False
            return [self._generate(imgs, prompt, max_new_tokens) for imgs, prompt in items]

    def _context(self, context: str) -> str:
        context = re.sub(r"\s+", " ", context or "").strip()
        return PROMPTS[self.lang]["context"].format(path=context[:160]) if context else ""

    def describe_photo(self, img: Image.Image, context: str = "") -> str:
        return self._generate([_fit(img, 896)], PROMPTS[self.lang]["photo"] + self._context(context), 180)

    def describe_photos_batch(self, items: Sequence[tuple[Image.Image, str]]) -> List[str]:
        if not items:
            return []
        prepared = [([_fit(img, 896)], PROMPTS[self.lang]["photo"] + self._context(ctx)) for img, ctx in items]
        bs = recommended_caption_batch_size(self.config)
        out: List[str] = []
        for i in range(0, len(prepared), bs):
            out.extend(self._generate_batch(prepared[i : i + bs], 180))
        return out

    def describe_scene(self, img: Image.Image) -> str:
        return self._generate([_fit(img, 640)], PROMPTS[self.lang]["scene"], 70)

    def describe_scenes_batch(self, images: Sequence[Image.Image]) -> List[str]:
        if not images:
            return []
        prompt = PROMPTS[self.lang]["scene"]
        prepared = [([_fit(img, 640)], prompt) for img in images]
        bs = min(8, max(2, recommended_caption_batch_size(self.config)))
        out: List[str] = []
        for i in range(0, len(prepared), bs):
            out.extend(self._generate_batch(prepared[i : i + bs], 70))
        return out

    def describe_video(self, frames: Sequence[Image.Image], speech: str = "", context: str = "") -> str:
        p = PROMPTS[self.lang]
        speech = re.sub(r"\s+", " ", speech or "").strip()
        sp = p["speech"].format(text=speech[:700]) if speech else ""
        prompt = p["video"].format(speech=sp) + self._context(context)
        return self._generate([_fit(f, 448) for f in frames[:6]], prompt, 220)


class MockCaptioner:
    """Testovací náhrada: popíše převládající barvu (deterministicky, bez GPU)."""

    model_id = "mock-captioner"
    is_loaded = True

    _COLORS = (
        ("červená", (200, 40, 40)), ("zelená", (40, 160, 60)), ("modrá", (40, 70, 200)),
        ("bílá", (240, 240, 240)), ("černá", (15, 15, 15)), ("žlutá", (230, 210, 40)), ("šedá", (128, 128, 128)),
    )

    def _color(self, img: Image.Image) -> str:
        arr = np.asarray(img.convert("RGB").resize((32, 32))).reshape(-1, 3).mean(axis=0)
        return min(self._COLORS, key=lambda c: float(np.sum((arr - np.array(c[1])) ** 2)))[0]

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def describe_photo(self, img: Image.Image, context: str = "") -> str:
        return f"Obrázek, ve kterém převládá {self._color(img)} barva."

    def describe_photos_batch(self, items: Sequence[tuple[Image.Image, str]]) -> List[str]:
        return [self.describe_photo(img, ctx) for img, ctx in items]

    def describe_scene(self, img: Image.Image) -> str:
        return f"Scéna s převahou barvy: {self._color(img)}."

    def describe_scenes_batch(self, images: Sequence[Image.Image]) -> List[str]:
        return [self.describe_scene(img) for img in images]

    def describe_video(self, frames: Sequence[Image.Image], speech: str = "", context: str = "") -> str:
        cols = ", ".join(dict.fromkeys(self._color(f) for f in frames))
        return f"Video se scénami v barvách: {cols}." + (f" Mluví se v něm: {speech[:80]}" if speech else "")


# ==============================================================================
# Přepis řeči — Whisper
# ==============================================================================

SAMPLE_RATE = 16000

# Typické „halucinace“ Whisperu na tichu nebo hudbě (hlavně z titulků, na kterých se učil)
_HALLUCINATIONS = re.compile(
    r"(titulky vytvořil|titulky (pro|od)|www\.|\.cz\b|\.com\b|děkuji za pozornost|díky za sledování|"
    r"thanks? (you )?for watching|subtitles? by|amara\.org|odebírejte|subscribe|♪|\[hudba\]|\[music\])",
    re.IGNORECASE,
)


def extract_audio(path: str, max_seconds: Optional[float] = None) -> Optional[np.ndarray]:
    """Zvuk videa jako mono float32 16 kHz (FFmpeg do paměti). ``None`` = video nemá zvuk."""
    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        return None
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-vn", "-sn", "-dn"]
    if max_seconds:
        cmd += ["-t", f"{float(max_seconds):.1f}"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800, creationflags=CREATE_NO_WINDOW)
    except Exception:
        logger.debug("FFmpeg: zvuk nejde načíst", exc_info=True)
        return None
    if not res.stdout:
        return None
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def speech_activity(audio: np.ndarray, win_sec: float = 0.5) -> np.ndarray:
    """RMS hlasitost (dBFS) po půlsekundových oknech."""
    n = int(SAMPLE_RATE * win_sec)
    if audio.size < n:
        return np.full(1, -120.0)
    k = audio.size // n
    frames = audio[: k * n].reshape(k, n).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9
    return 20.0 * np.log10(rms)


def has_audible_sound(audio: Optional[np.ndarray], db_threshold: float = -45.0, min_fraction: float = 0.03) -> bool:
    if audio is None or audio.size < SAMPLE_RATE // 2:
        return False
    levels = speech_activity(audio)
    return float(np.mean(levels > db_threshold)) >= min_fraction


def clean_segments(segments: List[Dict[str, Any]], audio: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Vyhodí halucinace na tichu, známé fráze z titulků a zacyklená opakování."""
    levels = speech_activity(audio) if audio is not None and audio.size else None
    out: List[Dict[str, Any]] = []
    for seg in segments:
        text = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        if len(text) < 2 or _HALLUCINATIONS.search(text):
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        if end < start:
            end = start
        if levels is not None and levels.size:
            a, b = int(start / 0.5), max(int(start / 0.5) + 1, int(np.ceil(end / 0.5)))
            window = levels[a:b]
            if window.size and float(window.max()) < -48.0:
                continue  # v tu chvíli je ticho — Whisper si to vymyslel
        if out and out[-1]["text"].lower() == text.lower():
            out[-1]["end"] = max(out[-1]["end"], end)
            continue
        out.append({"start": round(start, 2), "end": round(end, 2), "text": text})
    # celý přepis z jedné opakované fráze = halucinace
    if len(out) >= 4 and len({s["text"].lower() for s in out}) == 1:
        return []
    return out


class SpeechTranscriber:
    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.whisper_model
        self._pipe = None
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    def load(self) -> None:
        with self._lock:
            if self._pipe is not None:
                return
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

            device, _ = _device_and_dtype(self.config)
            dt = torch.float16 if device == "cuda" else torch.float32
            model = hf_from_pretrained(
                AutoModelForSpeechSeq2Seq.from_pretrained,
                self.model_id,
                self.config,
                dtype=dt,
                low_cpu_mem_usage=True,
            )
            model = model.to(device).eval()
            processor = hf_from_pretrained(AutoProcessor.from_pretrained, self.model_id, self.config)
            common: Dict[str, Any] = dict(
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=0 if device == "cuda" else -1,
            )
            try:
                self._pipe = pipeline("automatic-speech-recognition", dtype=dt, **common)
            except TypeError:
                try:
                    self._pipe = pipeline("automatic-speech-recognition", torch_dtype=dt, **common)
                except TypeError:
                    self._pipe = pipeline("automatic-speech-recognition", **common)

    def unload(self) -> None:
        with self._lock:
            self._pipe = None
        _release_cuda()

    def transcribe_audio(self, audio: Optional[np.ndarray]) -> Dict[str, Any]:
        if not has_audible_sound(audio):
            return {"segments": [], "text": "", "has_audio": audio is not None, "language": None}
        self.load()
        assert self._pipe is not None
        with self._lock:
            res = self._pipe(
                {"raw": audio, "sampling_rate": SAMPLE_RATE},
                return_timestamps=True,
                chunk_length_s=30,
                batch_size=8,
                generate_kwargs={"task": "transcribe"},
            )
        raw = []
        for ch in res.get("chunks") or []:
            ts = ch.get("timestamp") or (0.0, None)
            start = float(ts[0] or 0.0)
            end = float(ts[1]) if ts[1] is not None else start + 5.0
            raw.append({"start": start, "end": end, "text": ch.get("text", "")})
        if not raw and res.get("text"):
            raw = [{"start": 0.0, "end": float(audio.size) / SAMPLE_RATE, "text": res["text"]}]  # type: ignore[union-attr]
        segs = clean_segments(raw, audio)
        return {
            "segments": segs,
            "text": " ".join(s["text"] for s in segs),
            "has_audio": True,
            "language": None,
        }

    def transcribe(self, path: str) -> Dict[str, Any]:
        return self.transcribe_audio(extract_audio(path))


class MockTranscriber:
    model_id = "mock-whisper"
    is_loaded = True

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def transcribe_audio(self, audio: Optional[np.ndarray]) -> Dict[str, Any]:
        return {"segments": [], "text": "", "has_audio": False, "language": None}

    def transcribe(self, path: str) -> Dict[str, Any]:
        return {"segments": [], "text": "", "has_audio": False, "language": None}
