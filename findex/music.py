"""
Střih do hudby: detekce tempa a beatů (čisté NumPy, bez librosa) a srovnání záběrů na beaty.

* ``analyze_music`` — síla nástupů (spektrální tok), tempo z autokorelace, sledování beatů
  dynamickým programováním (Ellis 2007), takty 4/4 (fáze podle nejsilnějších dob) a hlasitost.
* ``fit_clips_to_beats`` — délky záběrů zarovná tak, aby každý střih padl přesně na beat
  (nebo na začátek taktu). Video se posune, když by konec vyjel za konec souboru.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 22050
HOP = 512
N_FFT = 2048
ONSET_LAG = 0.07  # vrchol toku je o ~3/4 okna dřív než skutečný úder
LOW_BINS = 19      # ~0–200 Hz (basa, kopák) — určuje, co je doba a co mezidoba


def _norm(env: np.ndarray) -> np.ndarray:
    env = env - np.convolve(env, np.ones(16) / 16, mode="same")  # odečíst pomalý trend
    env = np.maximum(env, 0.0)
    sd = env.std()
    return env / sd if sd > 0 else env


def onset_envelope(y: np.ndarray, sr: int = SR) -> np.ndarray:
    return onset_envelopes(y, sr)[0]


def onset_envelopes(y: np.ndarray, sr: int = SR) -> Tuple[np.ndarray, np.ndarray]:
    """Spektrální tok (celé pásmo a basy), normalizovaný, 1 hodnota na HOP vzorků."""
    if y.size < N_FFT:
        return np.zeros(1), np.zeros(1)
    n_frames = 1 + (y.size - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    win = np.hanning(N_FFT).astype(np.float32)
    env = np.zeros(n_frames, dtype=np.float64)
    low = np.zeros(n_frames, dtype=np.float64)
    prev = None
    # po blocích kvůli paměti (dlouhé skladby)
    for a in range(0, n_frames, 2048):
        frames = y[idx[a : a + 2048]] * win
        mag = np.log1p(np.abs(np.fft.rfft(frames, axis=1))[:, : N_FFT // 4] * 10.0)
        if prev is not None:
            mag_full = np.vstack([prev[None, :], mag])
        else:
            mag_full = np.vstack([mag[:1], mag])
        pos_diff = np.maximum(0.0, np.diff(mag_full, axis=0))
        env[a : a + len(pos_diff)] = pos_diff.sum(axis=1)
        low[a : a + len(pos_diff)] = pos_diff[:, :LOW_BINS].sum(axis=1)
        prev = mag[-1]
    return _norm(env), _norm(low)


def estimate_tempo(env: np.ndarray, sr: int = SR, lo_bpm: float = 60.0, hi_bpm: float = 190.0) -> float:
    fps = sr / HOP
    ac = np.correlate(env - env.mean(), env - env.mean(), mode="full")[env.size - 1 :]
    lags = np.arange(ac.size)
    bpm = np.where(lags > 0, 60.0 * fps / np.maximum(lags, 1), 0.0)
    valid = (bpm >= lo_bpm) & (bpm <= hi_bpm)
    if not valid.any():
        return 120.0
    # preference kolem 120 BPM (log-gauss), ať nevychází dvojnásobné / poloviční tempo
    weight = np.exp(-0.5 * (np.log2(np.maximum(bpm, 1e-6) / 120.0) / 1.0) ** 2)
    score = np.where(valid, ac * weight, -np.inf)
    lag = int(np.argmax(score))
    # zpřesnit parabolou
    if 1 <= lag < ac.size - 1:
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        den = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        lag_f = lag + float(np.clip(shift, -0.5, 0.5))
    else:
        lag_f = float(lag)
    return float(60.0 * fps / lag_f)


def track_beats(env: np.ndarray, bpm: float, sr: int = SR, tightness: float = 100.0) -> np.ndarray:
    """Ellis (2007): DP přes nástupy s penalizací za odchylku od periody. Vrací časy beatů (s)."""
    fps = sr / HOP
    period = 60.0 * fps / bpm
    n = env.size
    if n < 4:
        return np.zeros(0)
    score = env.astype(np.float64).copy()
    back = np.full(n, -1, dtype=np.int64)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for t in range(lo, n):
        a, b = max(0, t - hi), t - lo
        if b <= a:
            continue
        prev = np.arange(a, b)
        pen = -tightness * np.log((t - prev) / period) ** 2
        cand = score[a:b] + pen
        k = int(np.argmax(cand))
        if cand[k] > 0:
            score[t] = env[t] + cand[k]
            back[t] = a + k
    # konec: nejlepší skóre v poslední periodě
    tail = max(0, n - int(period * 1.5))
    t = tail + int(np.argmax(score[tail:]))
    beats = [t]
    while back[t] >= 0:
        t = int(back[t])
        beats.append(t)
    beats = np.array(beats[::-1], dtype=np.float64)
    # odstranit slabé beaty na začátku/konci (ticho)
    strong = env[beats.astype(int)] > 0.05 * env.max() if env.max() > 0 else np.ones(beats.size, bool)
    if strong.any():
        first, last = int(np.argmax(strong)), int(len(strong) - 1 - np.argmax(strong[::-1]))
        beats = beats[first : last + 1]
    return beats / fps


def analyze_music(y: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """Mono signál → tempo, beaty, začátky taktů a hlasitost (pro výběr dramatických míst)."""
    duration = y.size / sr
    env, low = onset_envelopes(y, sr)
    bpm = estimate_tempo(env, sr)
    beats = track_beats(env, bpm, sr)
    fps = sr / HOP
    if beats.size >= 4:
        # doba, nebo mezidoba? rozhodne basa (kopák bývá na době, hi-hat mezi)
        half = float(np.median(np.diff(beats))) / 2
        def low_at(ts: np.ndarray) -> float:
            ii = np.clip(np.round(ts * fps).astype(int), 0, low.size - 1)
            return float(np.mean([low[max(0, i - 1) : i + 2].max() for i in ii]))
        if low_at(beats + half) > 1.3 * low_at(beats):
            beats = beats + half
            beats = beats[beats < duration - ONSET_LAG]
    beats = beats + ONSET_LAG
    if beats.size >= 2:
        bpm = float(60.0 * (beats.size - 1) / (beats[-1] - beats[0]))
    strength = low[np.clip(((beats - ONSET_LAG) * fps).astype(int), 0, low.size - 1)] if beats.size else np.zeros(0)
    # fáze taktu 4/4: která ze 4 pozic má nejsilnější nástupy
    phase = int(np.argmax([strength[p::4].mean() if strength[p::4].size else 0 for p in range(4)])) if beats.size >= 8 else 0
    bars = beats[phase::4]
    # hlasitost po sekundách (RMS dB)
    sec = int(sr)
    k = max(1, y.size // sec)
    rms = np.sqrt(np.mean(np.square(y[: k * sec].reshape(k, sec).astype(np.float64)), axis=1)) + 1e-9
    energy = (20 * np.log10(rms)).round(1)
    return {
        "duration": round(float(duration), 3),
        "tempo": round(float(bpm), 2),
        "beats": [round(float(b), 3) for b in beats],
        "bars": [round(float(b), 3) for b in bars],
        "energy_db": [float(e) for e in energy],
    }


def load_music(path: str) -> np.ndarray:
    from findex.analysis import decode_audio

    y = decode_audio(path, sr=SR)
    if y is None or y.size < SR:
        raise ValueError("Ze souboru nejde přečíst zvuk (podporované jsou běžné formáty: mp3, wav, m4a, flac, ogg…).")
    return y


def _cut_points(analysis: Dict[str, Any], unit: str, offset: float) -> List[float]:
    pts = analysis.get("bars" if unit == "bars" else "beats") or []
    return [round(float(b) - offset, 3) for b in pts if float(b) - offset > 0.05]


def fit_clips_to_beats(
    items: Sequence[Dict[str, Any]],
    analysis: Dict[str, Any],
    offset_sec: float = 0.0,
    beats_per_clip: Optional[int] = None,
    unit: str = "beats",
    min_clip_sec: float = 0.4,
) -> Tuple[List[Tuple[int, float, float]], Dict[str, Any]]:
    """
    Vrátí nové (item_id, in_sec, out_sec) tak, aby každý střih ležel na beatu hudby.

    ``beats_per_clip`` = pevný počet dob na záběr; None = podle původní délky záběru
    (nejbližší rozumný počet: 1, 2, 4, 8, 16 dob). ``unit="bars"`` stříhá jen na začátky taktů.
    Časová osa začíná v čase hudby ``offset_sec``.
    """
    beats = analysis.get("beats") or []
    if len(beats) < 2:
        raise ValueError("V hudbě se nepodařilo najít rytmus.")
    period = float((beats[-1] - beats[0]) / (len(beats) - 1))  # průměr přes celou skladbu (přesnější než medián)
    cuts = _cut_points(analysis, unit, offset_sec)
    unit_len = period * (4 if unit == "bars" else 1)
    out: List[Tuple[int, float, float]] = []
    pos = 0.0
    ci = 0
    beyond = 0
    for it in items:
        length = float(it["length_sec"])
        if beats_per_clip:
            n = max(1, int(beats_per_clip) // (4 if unit == "bars" else 1))
        else:
            options = [1, 2, 4, 8, 16] if unit == "beats" else [1, 2, 3, 4]
            n = min(options, key=lambda k: abs(k * unit_len - length) + (0.15 * unit_len if k * unit_len < min_clip_sec else 0))
        # najít střih: n-tý bod za aktuální pozicí
        while ci < len(cuts) and cuts[ci] <= pos + 0.05:
            ci += 1
        target_i = ci + n - 1
        if target_i < len(cuts):
            end = cuts[target_i]
        else:
            beyond += 1
            end = pos + n * unit_len  # za koncem hudby pokračuje stejné tempo
        new_len = max(min_clip_sec, end - pos)
        t_in = float(it["in_sec"])
        if it.get("media_type") == "video":
            dur = float(it.get("duration_sec") or 0.0)
            if dur and t_in + new_len > dur:
                # posunout začátek dřív, ať záběr vyplní celý úsek
                t_in = max(0.0, dur - new_len)
                if dur - t_in < new_len - 0.02:
                    # video je kratší než úsek — zkrátit na celý počet dob, které se vejdou
                    fit = [c for c in cuts if pos < c <= pos + dur]
                    end = fit[-1] if fit else pos + dur
                    new_len = max(min_clip_sec, end - pos)
                    t_in = max(0.0, min(float(it["in_sec"]), dur - new_len))
        out.append((int(it["id"]), round(t_in, 3), round(t_in + new_len, 3)))
        pos += new_len
        ci = max(ci, target_i + 1) if target_i < len(cuts) else len(cuts)
    music_len = float(analysis.get("duration") or 0.0) - offset_sec
    return out, {
        "tempo": analysis.get("tempo"),
        "beat_sec": round(period, 3),
        "total_sec": round(pos, 3),
        "music_sec": round(music_len, 3),
        "clips_after_music_end": beyond,
        "unit": unit,
    }


def suggest_offset(analysis: Dict[str, Any]) -> float:
    """Začátek hudby: první silná doba (přeskočí ticho na začátku skladby)."""
    bars = analysis.get("bars") or analysis.get("beats") or []
    return float(bars[0]) if bars else 0.0


def beats_in_range(analysis: Dict[str, Any], offset: float, total: float) -> List[float]:
    return [round(b - offset, 3) for b in analysis.get("beats") or [] if 0 <= b - offset <= total + 1e-6]

