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
import zlib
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


RETRYABLE_GPU_ERROR_PATTERNS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cuda error",
    "cuda kernel error",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "hip out of memory",
)


def is_retryable_gpu_error(err: Any) -> bool:
    """True pro dočasnou chybu GPU/VRAM (CUDA out of memory apod.), kterou má smysl zkusit znovu."""
    if err is None:
        return False
    if isinstance(err, BaseException) and "outofmemory" in type(err).__name__.lower():
        return True
    msg = str(err).lower()
    if not msg:
        return False
    if any(pat in msg for pat in RETRYABLE_GPU_ERROR_PATTERNS):
        return True
    return "cuda" in msg and ("memory" in msg or "alloc" in msg or "oom" in msg)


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
        self._adaptive_batch_cap: Optional[int] = None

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
            processor = hf_from_pretrained(AutoProcessor.from_pretrained, self.model_id, self.config)
            tok = getattr(processor, "tokenizer", None)
            if tok is not None:
                tok.padding_side = "left"
                if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                    tok.pad_token_id = tok.eos_token_id
            model = hf_from_pretrained(
                loader.from_pretrained, self.model_id, self.config,
                dtype=self.dtype if self.device == "cuda" else None,
            )
            try:
                self._model = model.to(self.device).eval()
                self._processor = processor
            except Exception as exc:
                self._model = None
                self._processor = None
                if is_retryable_gpu_error(exc):
                    _release_cuda()
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            self._adaptive_batch_cap = None
        _release_cuda()

    def _effective_batch_size(self, maximum: int = 16) -> int:
        bs = max(1, min(maximum, recommended_caption_batch_size(self.config)))
        if self._adaptive_batch_cap is not None:
            bs = max(1, min(bs, self._adaptive_batch_cap))
        return bs

    def _generate(self, images: Sequence[Image.Image], prompt: str, max_new_tokens: int) -> str:
        self.load()
        import torch

        assert self._model is not None and self._processor is not None
        content: List[Dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = None
        out = None
        try:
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
        except Exception as exc:
            inputs = None
            out = None
            if is_retryable_gpu_error(exc):
                _release_cuda()
            raise
        finally:
            del inputs, out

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
        inputs = None
        out = None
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
            inputs = None
            out = None
            if is_retryable_gpu_error(exc):
                _release_cuda()
                if len(items) > 1:
                    mid = len(items) // 2
                    self._adaptive_batch_cap = (
                        min(self._adaptive_batch_cap, mid) if self._adaptive_batch_cap is not None else mid
                    )
                    logger.info("Qwen-VL batch OOM (n=%d) — půlím dávku na %d", len(items), mid)
                    return self._generate_batch(items[:mid], max_new_tokens) + self._generate_batch(items[mid:], max_new_tokens)
                raise
            logger.info("Qwen-VL dávkový režim nepodporován (%s) — přepínám na jednotlivé snímky", exc)
            self._batch_supported = False
            return [self._generate(imgs, prompt, max_new_tokens) for imgs, prompt in items]
        finally:
            del inputs, out

    def _context(self, context: str) -> str:
        context = re.sub(r"\s+", " ", context or "").strip()
        return PROMPTS[self.lang]["context"].format(path=context[:160]) if context else ""

    def describe_photo(self, img: Image.Image, context: str = "") -> str:
        prompt = PROMPTS[self.lang]["photo"] + self._context(context)
        sides = (896, 512, 384)
        for idx, side in enumerate(sides):
            try:
                return self._generate([_fit(img, side)], prompt, 180)
            except Exception as exc:
                if not is_retryable_gpu_error(exc) or idx + 1 >= len(sides):
                    raise
                logger.info("Qwen-VL OOM u fotky (%d px) — zkouším menší rozlišení (%d px)", side, sides[idx + 1])
                _release_cuda()
        raise RuntimeError("Nepodařilo se popsat fotku")

    def describe_photos_batch(self, items: Sequence[tuple[Image.Image, str]]) -> List[str]:
        if not items:
            return []
        prepared = [([_fit(img, 896)], PROMPTS[self.lang]["photo"] + self._context(ctx)) for img, ctx in items]
        out: List[str] = []
        i = 0
        while i < len(prepared):
            bs = self._effective_batch_size(16)
            out.extend(self._generate_batch(prepared[i : i + bs], 180))
            i += bs
        return out

    def describe_scene(self, img: Image.Image) -> str:
        prompt = PROMPTS[self.lang]["scene"]
        sides = (640, 384)
        for idx, side in enumerate(sides):
            try:
                return self._generate([_fit(img, side)], prompt, 70)
            except Exception as exc:
                if not is_retryable_gpu_error(exc) or idx + 1 >= len(sides):
                    raise
                logger.info("Qwen-VL OOM u snímku videa (%d px) — zkouším menší rozlišení (%d px)", side, sides[idx + 1])
                _release_cuda()
        raise RuntimeError("Nepodařilo se popsat snímek videa")

    def describe_scenes_batch(self, images: Sequence[Image.Image]) -> List[str]:
        if not images:
            return []
        prompt = PROMPTS[self.lang]["scene"]
        prepared = [([_fit(img, 640)], prompt) for img in images]
        out: List[str] = []
        i = 0
        while i < len(prepared):
            bs = self._effective_batch_size(8)
            out.extend(self._generate_batch(prepared[i : i + bs], 70))
            i += bs
        return out

    def describe_video(self, frames: Sequence[Image.Image], speech: str = "", context: str = "") -> str:
        p = PROMPTS[self.lang]
        speech = re.sub(r"\s+", " ", speech or "").strip()
        sp = p["speech"].format(text=speech[:700]) if speech else ""
        prompt = p["video"].format(speech=sp) + self._context(context)
        src = list(frames)
        profiles = ((6, 448), (4, 336), (2, 280))
        for idx, (max_n, side) in enumerate(profiles):
            if len(src) <= max_n:
                picked = src
            else:
                step = (len(src) - 1) / max(1, max_n - 1)
                picked = [src[round(i * step)] for i in range(max_n)]
            try:
                return self._generate([_fit(f, side) for f in picked], prompt, 220)
            except Exception as exc:
                if not is_retryable_gpu_error(exc) or idx + 1 >= len(profiles):
                    raise
                nxt_n, nxt_side = profiles[idx + 1]
                logger.info(
                    "Qwen-VL OOM u shrnutí videa (%d snímků, %d px) — zkouším %d snímků (%d px)",
                    len(picked),
                    side,
                    min(len(src), nxt_n),
                    nxt_side,
                )
                _release_cuda()
        raise RuntimeError("Nepodařilo se popsat video")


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

# Typické „halucinace“ Whisperu na tichu, větru nebo hudbě (hlavně z YouTube titulků v různých jazycích)
_HALLUCINATIONS = re.compile(
    r"(titulky vytvořil|titulky (pro|od)|děkuji za pozornost|díky za sledování|"
    r"thanks? (you )?for watching|thank you for listening|subtitles? by|amara\.org|odebírejte|subscribe|"
    r"♪|\[hudba\]|\[music\]|\[applause\]|\[potlesk\]|köszönöm,?\s*hogy|köszönöm a figyelmet|"
    r"feliratot készítette|untertitel von|sous-titres|ご視聴ありがとう|请不吝点赞|mbc\s*뉴스)",
    re.IGNORECASE,
)

# Samotná webová adresa bez věty kolem je taky z cizích titulků; ve větě („najdete to na firma.cz“) ale patří do řeči
_URL = re.compile(r"\b(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:cz|com|sk|eu|org|net|de|pl)\b\S*", re.IGNORECASE)


def _is_bare_url(text: str) -> bool:
    return bool(_URL.search(text)) and len(_WORD_RE.findall(_URL.sub(" ", text))) < 3


# Krátké výplně, které Whisper sype po zacyklení nebo do šumu/hudby
_TRAILING_NOISE = re.compile(
    r"^(sorry|thank you|thanks|thank you very much|bye|bye-bye|okay|ok|oh|ah|uh|um|hmm|hm|huh|"
    r"köszönöm|köszönöm szépen|danke|vielen dank|merci|gracias|obrigado|спасибо|you)[.!?,…\s]*$",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def _is_looping_text(text: str) -> bool:
    """Detekuje zacyklený výstup Whisperu uvnitř jednoho segmentu (např. „hogy megtaláltad“ × 50)."""
    raw = text.strip()
    if not raw:
        return True
    # 1. Vysoký kompresní poměr = text je z většiny opakující se smyčka
    raw_bytes = raw.encode("utf-8", errors="ignore")
    if len(raw_bytes) >= 48:
        ratio = len(raw_bytes) / max(1, len(zlib.compress(raw_bytes, level=6)))
        if ratio >= 2.2:
            return True

    words = [w.lower() for w in _WORD_RE.findall(raw)]
    n = len(words)
    if n < 3:
        return False

    # 2. Stejná 1–6slovná fráze opakovaná těsně za sebou (>= 4× pro 1 slovo, >= 3× pro víceslovnou)
    max_k = min(6, n // 3)
    for k in range(1, max_k + 1):
        need = 4 if k == 1 else 3
        run = 1
        i = 0
        while i + 2 * k <= n:
            if words[i : i + k] == words[i + k : i + 2 * k]:
                run += 1
                if run >= need:
                    return True
                i += k
            else:
                run = 1
                i += 1

    # 3. Extrémně nízká pestrost slov v delším segmentu (např. „Sorry. Sorry. ...“ promíchané s dalším slovem)
    if n >= 8 and len(set(words)) / n <= 0.30:
        return True

    return False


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
    return pcm_f32le_to_array(res.stdout)


def pcm_f32le_to_array(raw: Optional[bytes]) -> Optional[np.ndarray]:
    """Surový výstup FFmpegu (f32le) → pole. Useknutý konec (poškozené video) se ořízne na celé vzorky."""
    if not raw:
        return None
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return None
    audio = np.frombuffer(raw[:usable], dtype=np.float32).copy()
    np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return audio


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


def loudest_windows(audio: np.ndarray, win_sec: float, count: int) -> List[int]:
    """Začátky (ve vzorcích) nejhlasitějších nepřekrývajících se oken; krátká nahrávka = jedno okno od začátku."""
    n = int(win_sec * SAMPLE_RATE)
    if audio.size <= n:
        return [0]
    levels = speech_activity(audio)
    per = max(1, int(win_sec / 0.5))
    scored = [(float(np.mean(levels[i : i + per])), i) for i in range(0, max(1, levels.size - per // 2), per)]
    return [i * (SAMPLE_RATE // 2) for _, i in sorted(scored, reverse=True)[:count]]


def pick_language(probs: Dict[str, float], home: str) -> Optional[str]:
    """
    Který jazyk použít pro celé video. Domácí jazyk vyhrává i těsně, když si ho model plete s příbuzným
    (cs ↔ sk, pl, hr…); cizí jazyk se vybere, jen když je model opravdu jistý.
    """
    if not probs:
        return None
    top = max(probs, key=lambda k: probs[k])
    close = {"cs": {"sk", "pl", "sl", "hr", "bs", "sr"}, "sk": {"cs", "pl", "sl", "hr"}}.get(home, set())
    if top == home or (top in close and probs.get(home, 0.0) >= 0.15):
        return home
    return top if probs[top] >= 0.75 else None


def clean_segments(segments: List[Dict[str, Any]], audio: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Vyhodí halucinace na tichu/hudbě, známé fráze z titulků a zacyklená opakování."""
    levels = speech_activity(audio) if audio is not None and audio.size else None
    out: List[Dict[str, Any]] = []
    dropped_loop_at: Optional[float] = None
    for seg in segments:
        text = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        if end < start:
            end = start
        if len(text) < 2 or _HALLUCINATIONS.search(text) or _is_bare_url(text):
            dropped_loop_at = end
            continue
        if _is_looping_text(text):
            dropped_loop_at = end
            continue
        # Fyzikálně nemožná rychlost řeči (zkolabovaný timestamp Whisperu: např. 40 slov za 1 s)
        dur = max(0.5, end - start)
        words = _WORD_RE.findall(text)
        if len(words) >= 12 and (len(words) / dur) > 10.0:
            dropped_loop_at = end
            continue
        # Dozvuková krátká halucinace hned za vyhozenou smyčkou (např. [0:26] Sorry.)
        if dropped_loop_at is not None and (start - dropped_loop_at) <= 5.0 and _TRAILING_NOISE.match(text):
            continue
        if levels is not None and levels.size:
            a, b = int(start / 0.5), max(int(start / 0.5) + 1, int(np.ceil(end / 0.5)))
            window = levels[a:b]
            if window.size and float(window.max()) < -48.0:
                continue  # v tu chvíli je ticho — Whisper si to vymyslel
        if out and out[-1]["text"].lower() == text.lower():
            out[-1]["end"] = max(out[-1]["end"], end)
            continue
        out.append({"start": round(start, 2), "end": round(end, 2), "text": text})
    # Celý přepis jen z jednoho opakovaného šumu („Sorry.“ × 3) nebo dominantní opakující se fráze
    if len(out) >= 2 and all(_TRAILING_NOISE.match(s["text"]) for s in out):
        return []
    if len(out) >= 4 and len({s["text"].lower() for s in out}) == 1:
        return []
    if len(out) >= 5:
        from collections import Counter

        counts = Counter(s["text"].lower() for s in out)
        top_text, top_n = counts.most_common(1)[0]
        if top_n >= 4 and top_n / len(out) >= 0.55:
            out = [s for s in out if s["text"].lower() != top_text]
    return out


class SpeechTranscriber:
    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.whisper_model
        self._pipe = None
        self._lock = threading.RLock()
        self._adaptive_batch_cap = 8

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
            try:
                model = model.to(device).eval()
            except Exception as exc:
                if is_retryable_gpu_error(exc):
                    _release_cuda()
                raise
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
            self._adaptive_batch_cap = 8
        _release_cuda()

    def detect_language(self, audio: np.ndarray) -> Optional[str]:
        """
        Jazyk celého videa z nejhlasitějších úseků. Whisper ho jinak hádá pro každých 30 s zvlášť a v šumu nebo
        u krátkých vět přepíná češtinu do slovenštiny, polštiny… ``None`` = není jistý, ať si vybírá po úsecích.
        """
        import torch

        model, fe = self._pipe.model, self._pipe.feature_extractor
        lang_ids: Dict[str, int] = dict(getattr(model.generation_config, "lang_to_id", None) or {})
        if not lang_ids:
            return None
        probs = np.zeros(len(lang_ids))
        for a in loudest_windows(audio, 30.0, 3):
            feats = fe(audio[a : a + 30 * SAMPLE_RATE], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            start = torch.tensor([[model.config.decoder_start_token_id]], device=model.device)
            with torch.inference_mode():
                logits = model(input_features=feats.to(model.device, model.dtype), decoder_input_ids=start).logits[0, -1]
            probs += torch.softmax(logits[list(lang_ids.values())].float(), dim=0).cpu().numpy()
        probs /= max(1e-9, probs.sum())
        codes = [k.strip("<|>") for k in lang_ids]
        return pick_language(dict(zip(codes, probs.tolist())), str(getattr(self.config, "caption_language", "cs") or "cs"))

    def transcribe_audio(self, audio: Optional[np.ndarray]) -> Dict[str, Any]:
        if not has_audible_sound(audio):
            return {"segments": [], "text": "", "has_audio": audio is not None, "language": None}
        self.load()
        assert self._pipe is not None and audio is not None
        base_gen: Dict[str, Any] = {"task": "transcribe"}
        lang = getattr(self.config, "whisper_language", None)
        if not lang:
            try:
                with self._lock:
                    lang = self.detect_language(audio)
            except Exception as exc:  # noqa: BLE001 — bez rozpoznání jazyka se přepisuje jako dřív
                if is_retryable_gpu_error(exc):
                    _release_cuda()
                logger.debug("Jazyk řeči nejde určit předem", exc_info=True)
        if lang:
            base_gen["language"] = str(lang).strip()
        # Ochrana proti zacyklení a halucinacím Whisperu na hudbě/šumu (s fallbackem pro starší transformers).
        # ``temperature`` musí být zadaná: bez ní novější transformers s prahy (logprob/compression) spadnou
        # až PO celém průchodu modelem („'>' not supported … NoneType“) a video se přepisovalo dvakrát.
        # Seznam teplot (fallback) v pipeline s ``chunk_length_s`` nefunguje, proto jen 0.0.
        gen_candidates = [
            {
                **base_gen,
                "temperature": 0.0,
                "condition_on_prev_tokens": False,
                "compression_ratio_threshold": 1.6,
                "logprob_threshold": -1.0,
                "no_speech_threshold": 0.6,
                "no_repeat_ngram_size": 6,
                "repetition_penalty": 1.08,
            },
            {
                **base_gen,
                "no_repeat_ngram_size": 6,
                "repetition_penalty": 1.08,
            },
            base_gen,
        ]
        with self._lock:
            res = None
            last_err: Optional[Exception] = None
            bs = max(1, min(8, int(self._adaptive_batch_cap)))
            for gen_kw in gen_candidates:
                while True:
                    try:
                        res = self._pipe(
                            {"raw": audio, "sampling_rate": SAMPLE_RATE},
                            return_timestamps=True,
                            chunk_length_s=30,
                            batch_size=bs,
                            generate_kwargs=gen_kw,
                        )
                        break
                    except (TypeError, ValueError) as exc:
                        last_err = exc
                        break
                    except Exception as exc:
                        if is_retryable_gpu_error(exc):
                            _release_cuda()
                            if bs > 1:
                                bs = max(1, bs // 2)
                                self._adaptive_batch_cap = min(self._adaptive_batch_cap, bs)
                                logger.info("Whisper OOM — snižuji batch_size na %d", bs)
                                continue
                        raise
                if res is not None:
                    break
            if res is None:
                assert last_err is not None
                raise last_err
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
            "language": str(lang) if lang else None,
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
