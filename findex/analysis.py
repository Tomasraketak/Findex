"""
Analýza záběrů pro střih — co je použitelné a kde je to nejlepší.

Pro každé video (na pozadí, po indexaci a AI popisech):

* **Kvalita po sekundách** — ostrost (rozptyl Laplaciánu), expozice (jas, přepaly, slité stíny),
  stabilita (roztřesení = rychlé „cukání“ celého obrazu, odečtené od plynulého švenku) a pohyb
  v záběru (rozdíl snímků po vyrovnání pohybu kamery). Uloží se do ``video_seconds``.
* **Souhrn souboru** — skóre kvality 0–1 a štítky (rozmazané, roztřesené, tmavé, přepálené,
  statické) do ``media_analysis``; filtr „jen použitelné záběry“ a odznaky na kartách.
* **Nejlepší momenty** — okna s nejvyšší kombinací kvality, děje, hlasitosti a lidí v obraze.
* **Zvuky** (CLAP) — úseky po 5 s s vektorem (hledání „motor“, „potlesk“, „smích“) a rozpoznanými
  zvuky ze slovníku. Bez modelu (offline, chybí knihovna) se zvuky přeskočí a zbytek běží dál.
* **Typ záběru** — detail / blízký / polocelek / celek / letecký pohled, zero-shot ze snímků SigLIP.

Fotky dostanou ostrost a expozici. Originály se jen čtou (FFmpeg / Pillow).
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import logging
import math
import os
import subprocess
import threading
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from findex.config import FindexConfig, resolve_media_abs_path
from findex.db import FindexDB, utc_now_iso
from findex.env_check import CREATE_NO_WINDOW, find_ffmpeg_executable
from findex.hf_models import ModelUnavailableError
from findex.vectors import VectorStore, l2_normalize

# Nižší priorita pro FFmpeg na pozadí, aby počítač zůstal plynulý pro běžnou práci
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000 if os.name == "nt" else 0
BG_CREATION_FLAGS = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS


def _bg_popen_kwargs() -> Dict[str, Any]:
    # Na Windows sníží prioritu FFmpegu; na POSIX nepoužíváme preexec_fn (fork v vícevláknovém procesu může deadlockovat)
    return {"creationflags": BG_CREATION_FLAGS} if os.name == "nt" else {}


def recommended_analysis_workers(config: FindexConfig) -> int:
    """Počet CPU vláken pro analýzu záběrů — šetrný, aby zůstal výkon pro kancelářskou práci."""
    configured = int(getattr(config, "analysis_cpu_workers", 0) or 0)
    if configured > 0:
        return max(1, min(8, configured))
    cpus = os.cpu_count() or 4
    # Na 16vláknovém Ryzenu 9700X = 4 vlákna (~35–50 % CPU), na 8vláknovém = 2 vlákna
    return max(2, min(4, cpus // 4)) if cpus >= 6 else 1

logger = logging.getLogger(__name__)

ANALYSIS_VERSION = 1
FRAME_W, FRAME_H = 320, 180
AUDIO_SR = 48000
AUDIO_SEG_SEC = 5.0
SILENCE_DB = -50.0

FLAG_LABELS = {
    "blurry": "rozmazané",
    "shaky": "roztřesené",
    "dark": "tmavé",
    "overexposed": "přepálené",
    "static": "bez pohybu",
}

# Slovník zvuků: český štítek → anglický popis pro CLAP
SOUND_LABELS: List[Tuple[str, str]] = [
    ("řeč", "people talking"),
    ("zpěv", "a person singing"),
    ("hudba", "music playing"),
    ("potlesk", "applause and clapping"),
    ("smích", "people laughing"),
    ("dav", "a cheering crowd"),
    ("křik", "people shouting and screaming"),
    ("motor", "an engine revving"),
    ("auto", "a car driving past"),
    ("letadlo", "an airplane flying overhead"),
    ("raketa", "the roar of a rocket launch"),
    ("výbuch", "an explosion"),
    ("ohňostroj", "fireworks exploding"),
    ("dron", "a drone buzzing"),
    ("vítr", "wind blowing into a microphone"),
    ("déšť", "rain falling"),
    ("voda", "water splashing"),
    ("moře", "ocean waves"),
    ("ptáci", "birds chirping"),
    ("pes", "a dog barking"),
    ("kroky", "footsteps"),
    ("pípání", "electronic beeping"),
    ("siréna", "a siren wailing"),
    ("zvon", "a bell ringing"),
    ("bubny", "drums playing"),
    ("kytara", "a guitar playing"),
    ("oheň", "crackling fire"),
    ("vlak", "a train passing"),
    ("nářadí", "power tools drilling"),
    ("ticho", "silence"),
]

# Typ záběru: český štítek → popis pro SigLIP
SHOT_TYPES: List[Tuple[str, str]] = [
    ("detail", "an extreme close-up photo of a small object or detail"),
    ("blízký záběr", "a close-up photo of a person's face"),
    ("polocelek", "a medium shot of people from the waist up"),
    ("celek", "a wide shot of a large scene or landscape"),
    ("letecký (dron)", "an aerial drone photo looking down from high above"),
]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


# ==============================================================================
# Skóre z naměřených hodnot
# ==============================================================================


def sharp_score(value: float) -> float:
    """Ostrost je už uložená jako skóre 0..1 (viz ``frame_sharpness``)."""
    return _clamp(float(value or 0.0))


def frame_sharpness(g: np.ndarray) -> float:
    """
    Ostrost šedotónového snímku 320 px → 0..1. Bere lepší ze dvou měřítek: absolutní detail
    (rozptyl Laplaciánu) a detail vůči kontrastu snímku (ostrý, ale tmavý záběr není „rozmazaný“).
    """
    import cv2

    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    var = float(g.var())
    abs_sc = _clamp((math.log10(lap) - 1.3) / 1.4) if lap > 0 else 0.0
    rel_sc = _clamp((math.log10(lap / var) + 2.2) / 1.9) if var >= 20 and lap > 0 else 0.0
    return max(abs_sc, rel_sc)


def photo_sharpness(g: np.ndarray) -> float:
    """
    Ostrost fotky (šedotónový snímek, delší strana ~640 px) → 0..1.

    Snímek se ještě rozostří a měří se, o kolik hrany zeslábly: ostrá hrana hodně, už rozmazaná skoro vůbec.
    Nezáleží tak na kontrastu, světle ani námětu. Měří se ve čtyřech směrech a platí nejhorší z nich (pohybové
    rozmazání maže hrany jen v jednom), a bere se nejostřejší osmina plochy — portrét s rozostřeným pozadím
    rozmazaný není.
    """
    import cv2

    n = 8
    th, tw = g.shape[0] // n, g.shape[1] // n
    if min(th, tw) < 8:
        return frame_sharpness(g)
    f = g.astype(np.float32)

    def edges(sigma: float) -> List[np.ndarray]:
        x = cv2.GaussianBlur(f, (0, 0), sigma)
        gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return [e[: th * n, : tw * n].reshape(n, th, n, tw).mean((1, 3)).ravel()
                for e in (gx * gx, gy * gy, (gx + gy) ** 2 / 2, (gx - gy) ** 2 / 2)]

    ratios = []
    for a, b in zip(edges(1.0), edges(2.0)):
        ok = b > 4.0  # dlaždice bez kresby (nebe, zeď) o ostrosti nic neříkají
        if int(ok.sum()) >= 3:
            ratios.append(float(np.percentile(a[ok] / b[ok], 88)))
    if not ratios:
        return frame_sharpness(g)
    return _clamp((min(ratios) - 1.3) / 1.7)


def exposure_score(brightness: float, clip_hi: float, clip_lo: float) -> float:
    off = max(0.0, abs(brightness - 0.47) - 0.2) / 0.25
    return _clamp(1.0 - off - max(0.0, clip_hi - 0.02) * 2.5 - max(0.0, clip_lo - 0.05) * 1.5)


def stability_score(shake_pct: float) -> float:
    """Roztřesení v % šířky obrazu na snímek → 0..1."""
    return _clamp(1.0 - shake_pct / 1.6)


def activity_score(motion: float) -> float:
    return _clamp(motion * 9.0)


def second_quality(row: Dict[str, float]) -> float:
    return (0.5 * sharp_score(row.get("sharpness") or 0.0)
            + 0.25 * exposure_score(row.get("brightness") or 0.0, row.get("clip_hi") or 0.0, row.get("clip_lo") or 0.0)
            + 0.25 * stability_score(row.get("shake") or 0.0))


def summarize(seconds: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Souhrn souboru ze sekund (nebo z jednoho „snímku“ u fotky)."""
    if not seconds:
        return {"quality": None, "sharpness": None, "exposure": None, "stability": None, "activity": None, "flags": []}
    sh = [sharp_score(s.get("sharpness") or 0.0) for s in seconds]
    ex = [exposure_score(s.get("brightness") or 0.0, s.get("clip_hi") or 0.0, s.get("clip_lo") or 0.0) for s in seconds]
    st = [stability_score(s.get("shake") or 0.0) for s in seconds]
    ac = [activity_score(s.get("motion") or 0.0) for s in seconds]
    q = [second_quality(s) for s in seconds]
    bright = float(np.mean([s.get("brightness") or 0.0 for s in seconds]))
    hi = float(np.mean([s.get("clip_hi") or 0.0 for s in seconds]))
    lo = float(np.mean([s.get("clip_lo") or 0.0 for s in seconds]))
    flags: List[str] = []
    if float(np.median(sh)) < 0.35:
        flags.append("blurry")
    if len(seconds) > 1 and float(np.mean(st)) < 0.55:
        flags.append("shaky")
    if bright < 0.16 or lo > 0.45:
        flags.append("dark")
    if hi > 0.22:
        flags.append("overexposed")
    if len(seconds) > 2 and float(np.mean(ac)) < 0.04:
        flags.append("static")
    return {
        "quality": round(float(np.mean(q)), 3),
        "sharpness": round(float(np.mean(sh)), 3),
        "exposure": round(float(np.mean(ex)), 3),
        "stability": round(float(np.mean(st)), 3),
        "activity": round(float(np.mean(ac)), 3),
        "flags": flags,
    }


def find_highlights(
    seconds: Sequence[Dict[str, float]],
    length: float = 4.0,
    count: int = 5,
    face_secs: Optional[Iterable[float]] = None,
    duration: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Nejlepší momenty: posuvné okno ``length`` s, skóre = kvalita × (děj + hlasitost + lidi).
    Vrací nepřekrývající se okna seřazená podle skóre.
    """
    if not seconds:
        return []
    rows = sorted(seconds, key=lambda r: r["t_sec"])
    faces = {int(round(t)) for t in (face_secs or [])}
    louds = [r.get("loudness") for r in rows if r.get("loudness") is not None]
    loud_ref = float(np.percentile(louds, 90)) if louds else None
    per: List[Tuple[float, float, Dict[str, float]]] = []
    for r in rows:
        q = second_quality(r)
        act = activity_score(r.get("motion") or 0.0)
        loud = 0.0
        if loud_ref is not None and r.get("loudness") is not None:
            loud = _clamp(1.0 - (loud_ref - float(r["loudness"])) / 18.0) * 0.25
        face = 0.15 if int(round(r["t_sec"])) in faces else 0.0
        per.append((float(r["t_sec"]), q * (0.3 + act + loud + face), {"q": q, "act": act, "loud": loud, "face": face}))
    win = max(1, int(round(length)))
    dur = float(duration) if duration else per[-1][0] + 1.0
    cands: List[Tuple[float, int]] = []
    for i in range(len(per)):
        chunk = per[i : i + win]
        if not chunk:
            continue
        cands.append((float(np.mean([c[1] for c in chunk])), i))
    cands.sort(reverse=True)
    picked: List[Dict[str, Any]] = []
    used: List[Tuple[float, float]] = []
    for sc, i in cands:
        t0 = per[i][0]
        t_in = max(0.0, t0)
        t_out = min(dur, t_in + length)
        if t_out - t_in < min(length, dur) * 0.6:
            continue
        if any(not (t_out <= a or t_in >= b) for a, b in used):
            continue
        chunk = per[i : i + win]
        parts = {k: float(np.mean([c[2][k] for c in chunk])) for k in ("q", "act", "loud", "face")}
        why = []
        if parts["act"] > 0.2:
            why.append("hodně se děje")
        if parts["loud"] > 0.15:
            why.append("hlasité místo")
        if parts["face"] > 0.07:
            why.append("lidé v záběru")
        if parts["q"] > 0.7:
            why.append("ostré a stabilní")
        picked.append({"in_sec": round(t_in, 2), "out_sec": round(t_out, 2), "score": round(sc, 3),
                       "quality": round(parts["q"], 2), "reason": ", ".join(why) or "nejlepší dostupné místo"})
        used.append((t_in, t_out))
        if len(picked) >= count:
            break
    return picked


# ==============================================================================
# Měření obrazu
# ==============================================================================


def measure_gray_frames(frames: Sequence[np.ndarray], fps: float) -> List[Dict[str, float]]:
    """Šedotónové snímky (H×W uint8) v rovnoměrném čase → hodnoty po sekundách."""
    import cv2

    if not frames:
        return []
    n = len(frames)
    sharp = np.zeros(n)
    bright = np.zeros(n)
    hi = np.zeros(n)
    lo = np.zeros(n)
    motion = np.zeros(n)
    shift = np.zeros((n, 2))
    win = None
    prev_f: Optional[np.ndarray] = None
    for i, g in enumerate(frames):
        sharp[i] = frame_sharpness(g)
        bright[i] = float(g.mean()) / 255.0
        hi[i] = float(np.mean(g >= 250))
        lo[i] = float(np.mean(g <= 6))
        f = g.astype(np.float32)
        if prev_f is not None:
            if win is None:
                win = cv2.createHanningWindow((f.shape[1], f.shape[0]), cv2.CV_32F)
            (dx, dy), _resp = cv2.phaseCorrelate(prev_f, f, win)
            if not (np.isfinite(dx) and np.isfinite(dy)):
                dx, dy = 0.0, 0.0
            shift[i] = (dx, dy)
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            aligned = cv2.warpAffine(f, m, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            pad = 8
            motion[i] = float(np.mean(np.abs(aligned[pad:-pad, pad:-pad] - prev_f[pad:-pad, pad:-pad]))) / 255.0
        prev_f = f
    if n > 1:
        motion[0] = motion[1]
    # Roztřesení = odchylka posunu od plynulého (švenk je v pořádku, cukání ne)
    k = max(3, int(round(fps)) | 1)
    kernel = np.ones(k) / k
    pad_w = k // 2
    jitter = np.zeros(n)
    for ax in range(2):
        sig = shift[:, ax]
        smooth = np.convolve(np.pad(sig, pad_w, mode="edge"), kernel, mode="valid")
        jitter += (sig - smooth) ** 2
    jitter = np.sqrt(jitter) / frames[0].shape[1] * 100.0

    out: List[Dict[str, float]] = []
    secs = defaultdict(list)
    for i in range(n):
        secs[int(i / fps)].append(i)
    for sec, idx in sorted(secs.items()):
        ii = np.array(idx)
        out.append({
            "t_sec": float(sec),
            "sharpness": round(float(np.median(sharp[ii])), 3),
            "brightness": round(float(bright[ii].mean()), 4),
            "clip_hi": round(float(hi[ii].mean()), 4),
            "clip_lo": round(float(lo[ii].mean()), 4),
            "motion": round(float(motion[ii].mean()), 5),
            "shake": round(float(jitter[ii].mean()), 4),
        })
    return out


def decode_gray_frames(path: str, fps: float, max_seconds: Optional[float] = None,
                       stop_event: Optional[threading.Event] = None) -> List[np.ndarray]:
    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("Nenašel jsem ffmpeg")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2", "-i", path, "-an", "-sn", "-dn"]
    if max_seconds:
        cmd += ["-t", f"{float(max_seconds):.2f}"]
    cmd += ["-vf", f"fps={fps},scale={FRAME_W}:{FRAME_H},format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    frame_bytes = FRAME_W * FRAME_H
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **_bg_popen_kwargs())
    frames: List[np.ndarray] = []
    try:
        assert proc.stdout is not None
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(FRAME_H, FRAME_W))
    finally:
        proc.kill()
        proc.wait(timeout=10)
    return frames


def decode_audio(path: str, sr: int = AUDIO_SR) -> Optional[np.ndarray]:
    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        return None
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2", "-i", path, "-vn", "-sn", "-dn",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600, **_bg_popen_kwargs())
    except Exception:
        return None
    from findex.hf_models import pcm_f32le_to_array

    return pcm_f32le_to_array(res.stdout)


def loudness_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


# ==============================================================================
# Zvukové modely (CLAP) — skutečný i testovací
# ==============================================================================


class ClapAudioEncoder:
    """LAION CLAP: zvuk i text do stejného prostoru (hledání zvuků popisem)."""

    sample_rate = AUDIO_SR

    def __init__(self, config: FindexConfig) -> None:
        self.config = config
        self.model_id = config.audio_model
        self._model = None
        self._processor = None
        self._lock = threading.RLock()
        self.device = "cpu"
        self.logit_scale = 33.0

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                from transformers import ClapModel, ClapProcessor
            except Exception as exc:  # noqa: BLE001
                raise ModelUnavailableError(f"Knihovna transformers neumí CLAP ({exc})") from exc
            from findex.hf_models import _device_and_dtype, hf_from_pretrained

            self.device, _dtype = _device_and_dtype(self.config)
            self._processor = hf_from_pretrained(ClapProcessor.from_pretrained, self.model_id, self.config)
            model = hf_from_pretrained(ClapModel.from_pretrained, self.model_id, self.config)
            self._model = model.to(self.device).eval()
            try:
                self.logit_scale = float(model.logit_scale_a.exp().item())
            except Exception:
                pass

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
        try:
            from findex.vision import cleanup_cuda_cache

            cleanup_cuda_cache()
        except Exception:
            pass

    def _feats(self, fn: Callable[..., Any], inputs: Dict[str, Any]) -> np.ndarray:
        import torch

        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = fn(**inputs)
        if not isinstance(out, torch.Tensor):  # novější transformers vrací objekt
            pool = getattr(out, "pooler_output", None)
            out = pool if pool is not None else out[0]
        return l2_normalize(out.float().cpu().numpy())

    def encode_audio(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        self.load()
        assert self._processor is not None and self._model is not None
        arrays = [np.asarray(c, dtype=np.float32) for c in clips]
        try:
            inputs = self._processor(audio=arrays, sampling_rate=self.sample_rate, return_tensors="pt")
        except TypeError:
            inputs = self._processor(audios=arrays, sampling_rate=self.sample_rate, return_tensors="pt")
        return self._feats(self._model.get_audio_features, dict(inputs))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        assert self._processor is not None and self._model is not None
        inputs = self._processor(text=list(texts), return_tensors="pt", padding=True)
        return self._feats(self._model.get_text_features, dict(inputs))


class MockAudioEncoder:
    """Testovací CLAP: zvuk podle hlasitosti a „tónovosti“, text podle klíčových slov."""

    sample_rate = AUDIO_SR
    model_id = "mock-clap"
    logit_scale = 30.0
    dim = 16

    _GROUPS = {
        "tone": ("pípání", "beep", "tón", "tone", "siréna", "siren", "zvon", "bell"),
        "noise": ("hluk", "noise", "vítr", "wind", "déšť", "rain", "voda", "water", "moře", "ocean", "motor", "engine"),
        "silence": ("ticho", "silence"),
    }

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def _vec(self, group: str) -> np.ndarray:
        v = np.full(self.dim, 0.02, dtype=np.float32)
        v[{"tone": 0, "noise": 4, "silence": 8, "other": 12}[group]] = 1.0
        return l2_normalize(v)

    def encode_audio(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        out = []
        for c in clips:
            if loudness_db(c) < SILENCE_DB:
                out.append(self._vec("silence"))
                continue
            power = np.square(np.abs(np.fft.rfft(c[: AUDIO_SR])))
            top = np.sort(power)[::-1][: max(1, power.size // 200)]  # nejsilnějších 0,5 % frekvencí
            out.append(self._vec("tone" if float(top.sum() / (power.sum() + 1e-12)) > 0.5 else "noise"))
        return np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            low = str(t).lower()
            grp = next((g for g, words in self._GROUPS.items() if any(w in low for w in words)), "other")
            out.append(self._vec(grp))
        return np.vstack(out)


# ==============================================================================
# Engine
# ==============================================================================


class ShotAnalyzer:
    def __init__(
        self,
        config: FindexConfig,
        db: FindexDB,
        visual_store: Optional[VectorStore] = None,
        text_encoder: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        mock_ai: bool = False,
    ) -> None:
        self.config = config
        self.db = db
        self.visual_store = visual_store
        self.text_encoder = text_encoder
        self.mock_ai = mock_ai
        self.audio_store = VectorStore(config.data_path / "audio_embeddings.f16")
        self._audio: Any = None
        self._audio_failed: Optional[str] = None
        self._label_vecs: Optional[np.ndarray] = None
        self._shot_vecs: Optional[np.ndarray] = None
        self._lock = threading.RLock()

    # --- modely ---

    @property
    def audio_encoder(self) -> Any:
        if self._audio is None:
            self._audio = MockAudioEncoder() if self.mock_ai else ClapAudioEncoder(self.config)
        return self._audio

    @property
    def audio_model_name(self) -> str:
        return "mock-clap" if self.mock_ai else self.config.audio_model

    def release_vram(self) -> None:
        if self._audio is not None:
            try:
                self._audio.unload()
            except Exception:
                pass

    def label_vectors(self) -> np.ndarray:
        if self._label_vecs is None:
            self._label_vecs = self.audio_encoder.encode_text([en for _cs, en in SOUND_LABELS])
        return self._label_vecs

    def encode_sound_query(self, text: str) -> Optional[np.ndarray]:
        """Textový popis zvuku → vektor (pro hledání). ``None``, když model není k dispozici."""
        if not text.strip() or self._audio_failed:
            return None
        try:
            return self.audio_encoder.encode_text([text.strip()])[0]
        except ModelUnavailableError as exc:
            self._audio_failed = str(exc)
            return None
        except Exception:
            logger.debug("CLAP text selhal", exc_info=True)
            return None

    # --- co je potřeba zpracovat ---

    def _pending_where(self) -> str:
        return (
            "m.status = 'ok' AND (a.media_id IS NULL OR a.version < ? OR a.analyzed_at IS NULL "
            "OR (m.indexed_at IS NOT NULL AND a.analyzed_at < m.indexed_at))"
        )

    def pending_count(self) -> int:
        if not self.config.enable_shot_analysis:
            return 0
        return int(self.db._get_conn().execute(
            f"SELECT COUNT(*) FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id WHERE {self._pending_where()}",
            (ANALYSIS_VERSION,),
        ).fetchone()[0])

    PHOTO_METHOD = "2"  # způsob měření ostrosti fotek; starší výsledky platí, dokud je uživatel nenechá přeměřit

    def old_photo_count(self) -> int:
        """Kolik fotek má ostrost změřenou starým, hrubším způsobem."""
        if self.db.get_meta("photo_sharpness_method", "") == self.PHOTO_METHOD:
            return 0
        n = int(self.db._get_conn().execute(
            "SELECT COUNT(*) FROM media_analysis a JOIN media_files m ON m.id = a.media_id "
            "WHERE m.media_type != 'video' AND a.analyzed_at IS NOT NULL"
        ).fetchone()[0])
        if n == 0:  # čistý index: všechno se změří rovnou nově
            self.db.set_meta("photo_sharpness_method", self.PHOTO_METHOD)
        return n

    def queue_photos_again(self) -> int:
        """Zařadí fotky k přeměření. Dosavadní hodnocení zůstává, dokud nevznikne nové."""
        with self.db.transaction() as tx:
            n = int(tx.execute(
                "UPDATE media_analysis SET version = 0 WHERE analyzed_at IS NOT NULL "
                "AND media_id IN (SELECT id FROM media_files WHERE media_type != 'video')"
            ).rowcount)
        self.db.set_meta("photo_sharpness_method", self.PHOTO_METHOD)
        return n

    def pending_workload(self) -> Dict[str, float]:
        if not self.config.enable_shot_analysis:
            return {"photos": 0, "videos": 0, "video_sec": 0.0}
        r = self.db._get_conn().execute(
            f"""
            SELECT
                SUM(CASE WHEN m.media_type = 'video' THEN 0 ELSE 1 END) AS photos,
                SUM(CASE WHEN m.media_type = 'video' THEN 1 ELSE 0 END) AS videos,
                SUM(CASE WHEN m.media_type = 'video' THEN MAX(1.0, COALESCE(m.duration_sec, 10.0)) ELSE 0.0 END) AS video_sec
            FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id
            WHERE {self._pending_where()}
            """,
            (ANALYSIS_VERSION,),
        ).fetchone()
        return {
            "photos": int(r["photos"] or 0),
            "videos": int(r["videos"] or 0),
            "video_sec": float(r["video_sec"] or 0.0),
        }

    def pending_ids(self, limit: Optional[int] = 100) -> List[int]:
        """ID čekajících souborů (videa první); ``limit=None`` = všechny."""
        if not self.config.enable_shot_analysis:
            return []
        rows = self.db._get_conn().execute(
            f"""
            SELECT m.id FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id
            WHERE {self._pending_where()}
            ORDER BY (m.media_type = 'video') DESC, COALESCE(m.taken_at, '') DESC, m.id DESC LIMIT ?
            """,
            (ANALYSIS_VERSION, -1 if limit is None else int(limit)),
        ).fetchall()
        return [int(r["id"]) for r in rows]

    def totals(self) -> Dict[str, int]:
        r = self.db._get_conn().execute(
            """
            SELECT COUNT(*) AS media,
                   SUM(CASE WHEN a.analyzed_at IS NOT NULL THEN 1 ELSE 0 END) AS analyzed,
                   SUM(CASE WHEN a.quality IS NOT NULL AND a.quality >= 0.5 THEN 1 ELSE 0 END) AS usable,
                   SUM(CASE WHEN a.audio_done = 1 THEN 1 ELSE 0 END) AS with_audio
            FROM media_files m LEFT JOIN media_analysis a ON a.media_id = m.id WHERE m.status = 'ok'
            """
        ).fetchone()
        out = {k: int(r[k] or 0) for k in ("media", "analyzed", "usable", "with_audio")}
        out["pending"] = self.pending_count()
        return out

    # --- zpracování ---

    def process_media(self, media_id: int, stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        conn = self.db._get_conn()
        row = conn.execute("SELECT * FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        if row is None:
            raise KeyError(media_id)
        row_d = dict(row)
        abs_path = resolve_media_abs_path(self.config, str(row_d["rel_path"]), row_d["source_id"])
        if abs_path is None:
            # Bez originálu nejde měřit — zkusí se příště, až bude disk připojený
            return {"skipped": "disk není připojený"}
        if row_d["media_type"] == "video":
            fps = max(1.0, min(15.0, float(self.config.analysis_fps or 5.0)))
            measured = self._measure_video(str(abs_path), fps, bool(self.config.enable_audio_tags), stop_event)
            with self._lock:
                return self._finalize_video(row_d, measured)
        measured = self._measure_photo(str(abs_path))
        with self._lock:
            return self._finalize_photo(row_d, measured)

    @staticmethod
    def _measure_photo(path: str) -> Dict[str, Any]:
        """Čistý CPU výpočet ostrosti/expozice fotky (bez DB/GPU — bezpečně paralelizovatelný)."""
        import cv2
        from PIL import Image, ImageOps

        try:
            with Image.open(path) as im:
                im.draft("L", (1280, 1280))
                img = ImageOps.exif_transpose(im).convert("L")
            img.thumbnail((FRAME_W * 2, FRAME_W * 2))
            arr = np.asarray(img, dtype=np.uint8)
            scale = FRAME_W / max(1, arr.shape[1])
            g = cv2.resize(arr, (FRAME_W, max(1, int(arr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            sec = measure_gray_frames([g], 1.0)[0]
            sec["sharpness"] = round(photo_sharpness(arr), 3)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}
        summary = summarize([sec])
        summary["flags"] = [f for f in summary["flags"] if f not in ("shaky", "static")]
        return {"summary": summary}

    def _finalize_photo(self, row: Dict[str, Any], measured: Dict[str, Any]) -> Dict[str, Any]:
        mid = int(row["id"])
        if "error" in measured:
            self._save(mid, {"error": str(measured["error"])[:300]}, [], None, None)
            return {"error": measured["error"]}
        summary = measured["summary"]
        self._save(mid, summary, [], None, self._media_shot_type(mid, None, None))
        return summary

    @staticmethod
    def _measure_video(
        path: str,
        fps: float,
        want_audio: bool,
        stop_event: Optional[threading.Event],
    ) -> Dict[str, Any]:
        """Čistý CPU/FFmpeg výpočet kvality videa + vytažení audia (běží paralelně na více vláknech)."""
        try:
            frames = decode_gray_frames(path, fps, stop_event=stop_event)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}
        if stop_event is not None and stop_event.is_set():
            return {"interrupted": True}
        seconds = measure_gray_frames(frames, fps)
        del frames
        audio: Optional[np.ndarray] = None
        if want_audio and not (stop_event is not None and stop_event.is_set()):
            audio = decode_audio(path)
            if audio is not None and audio.size:
                per_sec = {}
                for s in range(int(audio.size // AUDIO_SR) + 1):
                    chunk = audio[s * AUDIO_SR : (s + 1) * AUDIO_SR]
                    if chunk.size >= AUDIO_SR // 4:
                        per_sec[s] = round(loudness_db(chunk), 1)
                for r in seconds:
                    if int(r["t_sec"]) in per_sec:
                        r["loudness"] = per_sec[int(r["t_sec"])]
        return {"seconds": seconds, "audio": audio}

    def _finalize_video(self, row: Dict[str, Any], measured: Dict[str, Any]) -> Dict[str, Any]:
        mid = int(row["id"])
        if measured.get("interrupted"):
            return {"interrupted": True}
        if "error" in measured:
            self._save(mid, {"error": str(measured["error"])[:300]}, [], None, None)
            return {"error": measured["error"]}
        seconds = measured["seconds"]
        audio = measured.get("audio")
        audio_done = False
        segments: List[Dict[str, Any]] = []
        if self.config.enable_audio_tags:
            if audio is not None and audio.size:
                segments, audio_done = self._audio_segments(audio)
            else:
                audio_done = True  # video bez zvuku — není co dělat
        summary = summarize(seconds)
        face_secs = [float(r["timestamp_sec"]) for r in self.db._get_conn().execute(
            "SELECT DISTINCT timestamp_sec FROM faces WHERE media_id = ? AND timestamp_sec IS NOT NULL", (mid,)
        ).fetchall()]
        highlights = find_highlights(seconds, length=4.0, count=6, face_secs=face_secs, duration=row["duration_sec"])
        summary["audio_done"] = audio_done
        self._save(mid, summary, seconds, highlights, self._media_shot_type(mid, None, None), segments)
        return {**summary, "highlights": highlights, "audio_segments": len(segments)}

    def _audio_segments(self, audio: np.ndarray) -> Tuple[List[Dict[str, Any]], bool]:
        seg_n = int(AUDIO_SEG_SEC * AUDIO_SR)
        chunks: List[Tuple[float, float, np.ndarray, float]] = []
        for i in range(0, audio.size, seg_n):
            c = audio[i : i + seg_n]
            if c.size < AUDIO_SR * 1.5:
                break
            chunks.append((i / AUDIO_SR, (i + c.size) / AUDIO_SR, c, loudness_db(c)))
        if not chunks:
            return [], True
        out = [{"start_sec": round(a, 2), "end_sec": round(b, 2), "loudness_db": round(ld, 1), "labels": "ticho" if ld < SILENCE_DB else "",
                "vec": None} for a, b, _c, ld in chunks]
        loud_idx = [i for i, (_a, _b, _c, ld) in enumerate(chunks) if ld >= SILENCE_DB]
        if not loud_idx or self._audio_failed:
            return out, not loud_idx
        try:
            vecs: List[np.ndarray] = []
            for k in range(0, len(loud_idx), 16):
                vecs.append(self.audio_encoder.encode_audio([chunks[i][2] for i in loud_idx[k : k + 16]]))
            emb = np.vstack(vecs)
            labels = self.label_vectors()
        except ModelUnavailableError as exc:
            self._audio_failed = str(exc)
            logger.warning("Zvuky se nerozpoznávají: %s", exc)
            return out, False
        except Exception as exc:  # noqa: BLE001 — chyba CLAPu nesmí shodit analýzu obrazu a highlightů
            logger.warning("Rozpoznání zvuků selhalo (analýza obrazu pokračuje): %s", exc, exc_info=True)
            return out, False
        sims = emb @ labels.T
        logits = sims * float(getattr(self.audio_encoder, "logit_scale", 30.0))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        for row_i, seg_i in enumerate(loud_idx):
            order = np.argsort(-probs[row_i])[:3]
            names = [SOUND_LABELS[j][0] for j in order if probs[row_i, j] >= 0.15 and SOUND_LABELS[j][0] != "ticho"]
            out[seg_i]["labels"] = ",".join(names)
            out[seg_i]["vec"] = emb[row_i]
        return out, True

    def _save(self, media_id: int, summary: Dict[str, Any], seconds: Sequence[Dict[str, Any]],
              highlights: Optional[List[Dict[str, Any]]], shot_type: Optional[str],
              segments: Optional[List[Dict[str, Any]]] = None) -> None:
        vec_rows = [s for s in (segments or []) if s.get("vec") is not None]
        idxs: List[int] = []
        if vec_rows:
            idxs = self.audio_store.append(np.vstack([s["vec"] for s in vec_rows]), model_name=self.audio_model_name)
        idx_iter = iter(idxs)
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM video_seconds WHERE media_id = ?", (media_id,))
            tx.executemany(
                "INSERT INTO video_seconds(media_id, t_sec, sharpness, brightness, clip_hi, clip_lo, motion, shake, loudness) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(media_id, s["t_sec"], s.get("sharpness"), s.get("brightness"), s.get("clip_hi"), s.get("clip_lo"),
                  s.get("motion"), s.get("shake"), s.get("loudness")) for s in seconds],
            )
            if segments is not None:
                tx.execute("DELETE FROM audio_segments WHERE media_id = ?", (media_id,))
                tx.executemany(
                    "INSERT INTO audio_segments(media_id, start_sec, end_sec, loudness_db, embedding_idx, labels) VALUES (?, ?, ?, ?, ?, ?)",
                    [(media_id, s["start_sec"], s["end_sec"], s["loudness_db"],
                      next(idx_iter) if s.get("vec") is not None else None, s["labels"]) for s in segments],
                )
            tx.execute(
                """
                INSERT INTO media_analysis(media_id, quality, sharpness, exposure, stability, activity, flags, shot_type,
                                           highlights_json, audio_done, audio_model, version, analyzed_at, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET quality=excluded.quality, sharpness=excluded.sharpness,
                  exposure=excluded.exposure, stability=excluded.stability, activity=excluded.activity,
                  flags=excluded.flags, shot_type=excluded.shot_type, highlights_json=excluded.highlights_json,
                  audio_done=excluded.audio_done, audio_model=excluded.audio_model, version=excluded.version,
                  analyzed_at=excluded.analyzed_at, error=excluded.error
                """,
                (media_id, summary.get("quality"), summary.get("sharpness"), summary.get("exposure"),
                 summary.get("stability"), summary.get("activity"), ",".join(summary.get("flags") or []), shot_type,
                 json.dumps(highlights, ensure_ascii=False) if highlights is not None else None,
                 1 if summary.get("audio_done") else 0, self.audio_model_name if segments else None,
                 ANALYSIS_VERSION, utc_now_iso(), summary.get("error")),
            )

    # --- typ záběru (SigLIP zero-shot) ---

    def _shot_type_vectors(self) -> Optional[np.ndarray]:
        if self._shot_vecs is None and self.text_encoder is not None:
            vecs = []
            for _cs, en in SHOT_TYPES:
                v = self.text_encoder(en)
                if v is None:
                    return None
                vecs.append(np.asarray(v, dtype=np.float32))
            self._shot_vecs = l2_normalize(np.vstack(vecs))
        return self._shot_vecs

    def _frame_vectors(self, media_id: int, t_in: Optional[float], t_out: Optional[float]) -> Optional[np.ndarray]:
        if self.visual_store is None or self.visual_store.count <= 0:
            return None
        conn = self.db._get_conn()
        if t_in is None:
            rows = conn.execute(
                "SELECT embedding_idx FROM video_frames WHERE media_id = ? AND embedding_idx IS NOT NULL", (media_id,)
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT embedding_idx FROM media_files WHERE id = ? AND embedding_idx IS NOT NULL", (media_id,)
                ).fetchall()
        else:
            rows = conn.execute(
                """SELECT embedding_idx FROM video_frames WHERE media_id = ? AND embedding_idx IS NOT NULL
                   AND timestamp_sec >= ? AND timestamp_sec <= ?""",
                (media_id, float(t_in) - 0.5, float(t_out if t_out is not None else t_in) + 0.5),
            ).fetchall()
        idx = [int(r["embedding_idx"]) for r in rows if r["embedding_idx"] is not None]
        if not idx:
            return None
        vecs = self.visual_store.get_vectors(idx)
        return vecs if vecs.size else None

    def shot_type(self, media_id: int, t_in: Optional[float] = None, t_out: Optional[float] = None) -> Optional[str]:
        try:
            types = self._shot_type_vectors()
            vecs = self._frame_vectors(media_id, t_in, t_out)
            if types is None or vecs is None or vecs.shape[1] != types.shape[1]:
                return None
            mean = l2_normalize(np.asarray(vecs, dtype=np.float32).mean(axis=0))
            return SHOT_TYPES[int(np.argmax(types @ mean))][0]
        except Exception:
            logger.debug("Typ záběru", exc_info=True)
            return None

    def _media_shot_type(self, media_id: int, t_in: Optional[float], t_out: Optional[float]) -> Optional[str]:
        return self.shot_type(media_id, t_in, t_out)

    # --- pro UI / agenta ---

    def media_analysis(self, media_id: int) -> Optional[Dict[str, Any]]:
        r = self.db._get_conn().execute("SELECT * FROM media_analysis WHERE media_id = ?", (int(media_id),)).fetchone()
        if r is None or r["analyzed_at"] is None:
            return None
        flags = [f for f in str(r["flags"] or "").split(",") if f]
        try:
            highlights = json.loads(r["highlights_json"] or "[]")
        except Exception:
            highlights = []
        sounds = self.sounds(int(media_id))
        return {
            "quality": r["quality"],
            "sharpness": r["sharpness"],
            "exposure": r["exposure"],
            "stability": r["stability"],
            "activity": r["activity"],
            "flags": flags,
            "flag_labels": [FLAG_LABELS.get(f, f) for f in flags],
            "usable": r["quality"] is not None and float(r["quality"]) >= 0.5 and not ({"blurry", "shaky"} & set(flags)),
            "shot_type": r["shot_type"],
            "highlights": highlights,
            "sounds": sounds,
            "audio_done": bool(r["audio_done"]),
            "error": r["error"],
        }

    def sounds(self, media_id: int, t_in: Optional[float] = None, t_out: Optional[float] = None) -> List[Dict[str, Any]]:
        params: List[Any] = [int(media_id)]
        where = "media_id = ? AND labels != '' AND labels != 'ticho'"
        if t_in is not None:
            where += " AND end_sec > ? AND start_sec < ?"
            params += [float(t_in), float(t_out if t_out is not None else t_in)]
        rows = self.db._get_conn().execute(
            f"SELECT start_sec, end_sec, labels, loudness_db FROM audio_segments WHERE {where} ORDER BY start_sec", params
        ).fetchall()
        return [{"start_sec": r["start_sec"], "end_sec": r["end_sec"], "labels": str(r["labels"]).split(","),
                 "loudness_db": r["loudness_db"]} for r in rows]

    def seconds(self, media_id: int, t_in: Optional[float] = None, t_out: Optional[float] = None) -> List[Dict[str, Any]]:
        params: List[Any] = [int(media_id)]
        where = "media_id = ?"
        if t_in is not None:
            where += " AND t_sec >= ? AND t_sec < ?"
            params += [math.floor(float(t_in)), float(t_out if t_out is not None else t_in) + 1e-6]
        return [dict(r) for r in self.db._get_conn().execute(
            f"SELECT * FROM video_seconds WHERE {where} ORDER BY t_sec", params).fetchall()]

    def range_quality(self, media_id: int, t_in: float, t_out: float) -> Optional[Dict[str, Any]]:
        secs = self.seconds(media_id, t_in, t_out)
        if not secs:
            return None
        s = summarize(secs)
        s["flag_labels"] = [FLAG_LABELS.get(f, f) for f in s["flags"]]
        return s

    def highlights(self, media_id: int, length: float = 4.0, count: int = 5) -> List[Dict[str, Any]]:
        secs = self.seconds(media_id)
        if not secs:
            return []
        conn = self.db._get_conn()
        dur = conn.execute("SELECT duration_sec FROM media_files WHERE id = ?", (int(media_id),)).fetchone()
        faces = [float(r["timestamp_sec"]) for r in conn.execute(
            "SELECT DISTINCT timestamp_sec FROM faces WHERE media_id = ? AND timestamp_sec IS NOT NULL", (int(media_id),)
        ).fetchall()]
        return find_highlights(secs, length=max(1.0, float(length)), count=max(1, int(count)), face_secs=faces,
                               duration=dur["duration_sec"] if dur else None)

    def sound_hits(self, text: str, allowed: Optional[set] = None) -> Tuple[Dict[int, List[Dict[str, Any]]], str]:
        """
        Hledání podle zvuku: nejdřív slovník štítků (rychlé, přesné), pak volný popis přes CLAP
        (např. „startující motorka“). Vrací ({media_id: [úseky]}, popis pro důvod shody).
        """
        conn = self.db._get_conn()
        labels = sound_labels_in(text)
        hits = sound_hits_by_label(conn, labels, allowed)
        why = ", ".join(labels) if labels else text.strip()
        if self.audio_store.count > 0:
            vec = self.encode_sound_query(text)
            if vec is not None and vec.shape[0] == self.audio_store.dim:
                rows = conn.execute(
                    "SELECT media_id, start_sec, end_sec, embedding_idx FROM audio_segments WHERE embedding_idx IS NOT NULL"
                ).fetchall()
                emb_map = {int(r["embedding_idx"]): r for r in rows if allowed is None or int(r["media_id"]) in allowed}
                if emb_map:
                    idx, sc = self.audio_store.search(vec, allowed_indices=np.fromiter(emb_map.keys(), dtype=np.int64),
                                                      top_k=min(2000, len(emb_map)), min_score=-1.0)
                    if sc.size:
                        top = float(sc[0])
                        # CLAP: shoda bývá ~0.25–0.5; bereme jen úseky blízko nejlepšímu
                        cut = max(0.12 if not self.mock_ai else 0.5, top - 0.12)
                        for i, s in zip(idx.tolist(), sc.tolist()):
                            if s < cut:
                                break
                            r = emb_map[int(i)]
                            hits[int(r["media_id"])].append({"start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"]),
                                                             "score": round(0.6 + 0.35 * float(s) / max(top, 1e-6), 3)})
        return dict(hits), why

    def _fetch_pending_rows(self, ids: Sequence[int]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        by_id: Dict[int, Dict[str, Any]] = {}
        conn = self.db._get_conn()
        clean = [int(i) for i in ids]
        for start in range(0, len(clean), 500):
            chunk = clean[start : start + 500]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT id, filename, rel_path, source_id, media_type, duration_sec FROM media_files WHERE id IN ({ph})",
                chunk,
            ).fetchall()
            for r in rows:
                by_id[int(r["id"])] = dict(r)
        return [by_id[i] for i in clean if i in by_id]

    def run_pending(self, progress: Optional[Callable[[Dict[str, Any]], None]] = None,
                    stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        stop_event = stop_event or threading.Event()
        wl = self.pending_workload()
        photos_total = int(wl["photos"])
        videos_total = int(wl["videos"])
        video_sec_total = float(wl["video_sec"])
        total = photos_total + videos_total
        video_work_total = 4.0 * videos_total + video_sec_total
        # 1 fotka ≈ 0,06 s, 1 jednotka videa ≈ 0,25 s -> váha 0,25 pro fotku vs 1,0 pro jednotku videa
        work_total = 0.25 * float(photos_total) + video_work_total

        workers = recommended_analysis_workers(self.config)
        fps = max(1.0, min(15.0, float(self.config.analysis_fps or 5.0)))
        want_audio = bool(self.config.enable_audio_tags)

        done = failed = skipped = 0
        last_error: Optional[str] = None
        photos_done = videos_done = 0
        video_work_done = 0.0
        # Reálný (wall-clock) čas paralelního průchodu — měří skutečnou rychlost všech CPU vláken dohromady
        video_phase_t0: Optional[float] = None
        video_work_at_t0: float = 0.0
        video_wall_sec: float = 0.0
        video_work_sampled: float = 0.0
        first_video_rate: Optional[float] = None
        photo_phase_t0: Optional[float] = None
        photo_wall_sec: float = 0.0
        photo_samples: int = 0
        seen: set = set()

        def _estimate_eta() -> Optional[float]:
            rem_photos = max(0, photos_total - photos_done)
            rem_vwork = max(0.0, video_work_total - video_work_done)
            if rem_photos == 0 and rem_vwork <= 0.0:
                return 0.0
            if photo_samples == 0 and video_work_sampled <= 0.0 and first_video_rate is None:
                return None
            sec_per_photo = (photo_wall_sec / photo_samples) if (photo_samples > 0 and photo_wall_sec > 0.0) else (0.06 / max(1, workers))
            if video_work_sampled > 0.0 and video_wall_sec > 0.0:
                sec_per_vunit = video_wall_sec / video_work_sampled
            elif first_video_rate is not None:
                sec_per_vunit = first_video_rate
            else:
                sec_per_vunit = 0.25 / max(1, workers)
            return round(rem_photos * sec_per_photo + rem_vwork * sec_per_vunit, 1)

        def _emit(current: str) -> None:
            if not progress:
                return
            work_done = 0.25 * float(photos_done) + video_work_done
            progress({
                "done": done,
                "total": max(total, done),
                "current": current,
                "photos_done": photos_done,
                "photos_total": max(photos_total, photos_done),
                "videos_done": videos_done,
                "videos_total": max(videos_total, videos_done),
                "skipped": skipped,
                "errors": failed,
                "work_done": round(work_done, 2),
                "work_total": round(max(work_total, work_done), 2),
                "eta_sec": _estimate_eta(),
            })

        def _worker_measure(row_d: Dict[str, Any], abs_path: str) -> Dict[str, Any]:
            if stop_event.is_set():
                return {"interrupted": True}
            if row_d["media_type"] == "video":
                return self._measure_video(abs_path, fps, want_audio, stop_event)
            return self._measure_photo(abs_path)

        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="findex-analysis") as pool:
                while not stop_event.is_set():
                    # Vždy celá fronta bez už zkusených souborů: co nejde zpracovat (chybí originál, chyba),
                    # zůstává čekat na příští běh, ale nesmí zablokovat zbytek fronty.
                    batch_ids = [i for i in self.pending_ids(None) if i not in seen][:64]
                    if not batch_ids:
                        break
                    for i in batch_ids:
                        seen.add(i)
                    rows = self._fetch_pending_rows(batch_ids)
                    if not rows:
                        break

                    queue_idx = 0
                    in_flight: Dict[Future[Dict[str, Any]], Tuple[Dict[str, Any], float]] = {}

                    def _submit_more() -> None:
                        nonlocal queue_idx, skipped, done, photos_done, videos_done, video_work_done
                        nonlocal video_phase_t0, photo_phase_t0
                        while queue_idx < len(rows) and len(in_flight) < workers and not stop_event.is_set():
                            r = rows[queue_idx]
                            queue_idx += 1
                            try:
                                abs_path = resolve_media_abs_path(self.config, str(r["rel_path"]), r["source_id"])
                            except (OSError, ValueError):
                                abs_path = None
                            if abs_path is None:
                                skipped += 1
                                done += 1
                                if r["media_type"] == "video":
                                    videos_done += 1
                                    video_work_done += 4.0 + max(1.0, float(r.get("duration_sec") or 10.0))
                                else:
                                    photos_done += 1
                                continue
                            now_m = time.monotonic()
                            if r["media_type"] == "video":
                                if video_phase_t0 is None:
                                    video_phase_t0 = now_m
                            else:
                                if photo_phase_t0 is None:
                                    photo_phase_t0 = now_m
                            fut = pool.submit(_worker_measure, r, str(abs_path))
                            in_flight[fut] = (r, now_m)

                    _submit_more()
                    if in_flight:
                        first_name = next(iter(in_flight.values()))[0]["filename"]
                        label = f"{first_name} ({len(in_flight)} vlákna)" if len(in_flight) > 1 else first_name
                        _emit(label)

                    while in_flight:
                        finished_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                        for fut in finished_futs:
                            r, submitted_at = in_flight.pop(fut)
                            is_video = r["media_type"] == "video"
                            dur = max(1.0, float(r.get("duration_sec") or 10.0)) if is_video else 0.0
                            if stop_event.is_set():
                                continue
                            had_audio = self._audio is not None
                            try:
                                measured = fut.result()
                                with self._lock:
                                    res = self._finalize_video(r, measured) if is_video else self._finalize_photo(r, measured)
                                if res.get("interrupted"):
                                    continue
                                if res.get("error"):
                                    failed += 1
                                    last_error = f"{r['filename']}: {res['error']}"[:300]
                            except Exception as exc:  # noqa: BLE001 — soubor zůstane ve frontě na příští běh
                                failed += 1
                                last_error = f"{r['filename']}: {exc}"[:300]
                                logger.exception("Analýza %s selhala", r["id"])
                            now_m = time.monotonic()
                            done += 1
                            if is_video:
                                videos_done += 1
                                w_vid = 4.0 + dur
                                video_work_done += w_vid
                                if had_audio or not want_audio:
                                    if video_phase_t0 is None:
                                        video_phase_t0 = submitted_at
                                    video_wall_sec = max(0.05, now_m - video_phase_t0)
                                    video_work_sampled = max(w_vid, video_work_done - video_work_at_t0)
                                elif first_video_rate is None:
                                    # První video načetlo CLAP: orientační sazba hned, od druhého přesná bez load time
                                    dt_first = max(0.05, now_m - submitted_at)
                                    first_video_rate = min(2.0, max(0.04, (dt_first / w_vid) / max(1, workers)))
                                    video_phase_t0 = now_m
                                    video_work_at_t0 = video_work_done
                            else:
                                photos_done += 1
                                photo_samples += 1
                                if photo_phase_t0 is None:
                                    photo_phase_t0 = submitted_at
                                photo_wall_sec = max(0.01, now_m - photo_phase_t0)
                        _submit_more()
                        active_names = [v[0]["filename"] for v in in_flight.values()]
                        if active_names:
                            lbl = f"{active_names[0]} (+{len(active_names) - 1} vl.)" if len(active_names) > 1 else active_names[0]
                            _emit(lbl)
                    _emit("")
        finally:
            self.release_vram()
        return {"processed": done, "failed": failed, "skipped": skipped, "interrupted": stop_event.is_set(),
                "last_error": last_error, "audio_error": self._audio_failed}


def flag_counts(db: FindexDB) -> Dict[str, int]:
    c: Counter = Counter()
    for r in db._get_conn().execute("SELECT flags FROM media_analysis WHERE flags != ''").fetchall():
        c.update(f for f in str(r["flags"]).split(",") if f)
    return dict(c)


# ==============================================================================
# Pro vyhledávání: kvalita v kartách výsledků, filtr „jen použitelné“, hledání zvuků
# ==============================================================================

# Médium je „nepoužitelné“, když ho analýza označila za rozmazané nebo roztřesené nebo má nízké skóre.
# Neanalyzované se neskrývají (o nich zatím nic nevíme).
UNUSABLE_SQL = (
    "EXISTS (SELECT 1 FROM media_analysis qa WHERE qa.media_id = m.id AND qa.analyzed_at IS NOT NULL AND ("
    "qa.quality < 0.5 OR (',' || qa.flags || ',') LIKE '%,blurry,%' OR (',' || qa.flags || ',') LIKE '%,shaky,%'))"
)


def quality_info(r: Any) -> Dict[str, Any]:
    flags = [f for f in str(r["flags"] or "").split(",") if f]
    q = r["quality"]
    return {
        "score": round(float(q), 2) if q is not None else None,
        "flags": flags,
        "flag_labels": [FLAG_LABELS.get(f, f) for f in flags],
        "usable": q is not None and float(q) >= 0.5 and not ({"blurry", "shaky"} & set(flags)),
        "shot_type": r["shot_type"],
    }


def media_quality_map(conn: Any, ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    ids = [int(i) for i in ids]
    for i in range(0, len(ids), 900):
        sub = ids[i : i + 900]
        for r in conn.execute(
            f"SELECT media_id, quality, flags, shot_type, highlights_json FROM media_analysis "
            f"WHERE analyzed_at IS NOT NULL AND media_id IN ({','.join('?' for _ in sub)})",
            sub,
        ).fetchall():
            info = quality_info(r)
            try:
                info["highlights"] = json.loads(r["highlights_json"] or "[]")
            except Exception:
                info["highlights"] = []
            out[int(r["media_id"])] = info
    return out


def seconds_map(conn: Any, ids: Sequence[int]) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    ids = [int(i) for i in ids]
    for i in range(0, len(ids), 900):
        sub = ids[i : i + 900]
        for r in conn.execute(
            f"SELECT * FROM video_seconds WHERE media_id IN ({','.join('?' for _ in sub)}) ORDER BY media_id, t_sec", sub
        ).fetchall():
            out[int(r["media_id"])].append(dict(r))
    return out


def range_summary(seconds: Sequence[Dict[str, Any]], t_in: float, t_out: float) -> Optional[Dict[str, Any]]:
    rows = [s for s in seconds if math.floor(t_in) <= s["t_sec"] < max(t_out, t_in + 1e-3)]
    if not rows:
        return None
    s = summarize(rows)
    return {
        "score": s["quality"],
        "flags": s["flags"],
        "flag_labels": [FLAG_LABELS.get(f, f) for f in s["flags"]],
        "usable": s["quality"] is not None and s["quality"] >= 0.5 and not ({"blurry", "shaky"} & set(s["flags"])),
        "activity": s["activity"],
    }


def _fold_cz(text: str) -> str:
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def sound_labels_in(text: str) -> List[str]:
    """České štítky zvuků, které dotaz zmiňuje („potlesk na konci“ → potlesk)."""
    words = set(_fold_cz(text).replace(",", " ").split())
    out = []
    for cs, _en in SOUND_LABELS:
        f = _fold_cz(cs)
        if cs == "ticho":
            continue
        if f in words or any(w.startswith(f) and len(w) - len(f) <= 3 for w in words if len(f) >= 4):
            out.append(cs)
    return out


def sound_hits_by_label(conn: Any, labels: Sequence[str], allowed: Optional[set] = None) -> Dict[int, List[Dict[str, Any]]]:
    """Úseky videí, kde byl rozpoznán některý zvuk ze slovníku."""
    hits: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for lab in labels:
        for r in conn.execute(
            "SELECT media_id, start_sec, end_sec FROM audio_segments WHERE (',' || labels || ',') LIKE ?",
            (f"%,{lab},%",),
        ).fetchall():
            mid = int(r["media_id"])
            if allowed is None or mid in allowed:
                hits[mid].append({"start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"]), "score": 0.9,
                                  "label": lab})
    return hits


def segment_hits_as_timestamps(segs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Zvukové úseky → body po sekundách (stejný tvar jako vizuální shody ve videu)."""
    out: List[Dict[str, Any]] = []
    for s in segs:
        t = float(s["start_sec"])
        while t < float(s["end_sec"]) - 0.25:
            out.append({"timestamp_sec": round(t, 2), "thumb_rel_path": None, "score": float(s["score"])})
            t += 1.0
    return out
