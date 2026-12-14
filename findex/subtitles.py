"""
Titulky střihu: přepisy řeči (Whisper) z jednotlivých záběrů přepočítané na časovou osu projektu.

Výstup jako SRT (Premiere, DaVinci, YouTube) nebo WebVTT (prohlížeč) a jako seznam „cues“
pro vypálení do náhledového MP4.
"""

from __future__ import annotations

import json
import textwrap
from typing import Any, Dict, List, Optional

MIN_CUE_SEC = 0.35
MAX_LINE = 42


def _segments(db: Any, media_id: int, cache: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if media_id not in cache:
        row = db._get_conn().execute(
            "SELECT transcript_json FROM media_ai_text WHERE media_id = ?", (int(media_id),)
        ).fetchone()
        try:
            cache[media_id] = list(json.loads(row["transcript_json"] or "[]")) if row else []
        except Exception:
            cache[media_id] = []
    return cache[media_id]


def _voiceover_cues(project: Dict[str, Any]) -> List[Dict[str, Any]]:
    cues: List[Dict[str, Any]] = []
    for vo in project.get("voiceovers") or []:
        start_on_tl = float(vo.get("start_sec") or 0.0)
        vo_in = float(vo.get("in_sec") or 0.0)
        vo_out = vo.get("out_sec")
        for seg in vo.get("transcript") or []:
            s = float(seg.get("start") or 0.0)
            e = float(seg.get("end") or 0.0)
            text = str(seg.get("text") or "").strip()
            if not text or e <= vo_in:
                continue
            if vo_out is not None and s >= float(vo_out):
                continue
            a = start_on_tl + max(s, vo_in) - vo_in
            end_cap = min(e, float(vo_out)) if vo_out is not None else e
            b = start_on_tl + end_cap - vo_in
            if b - a < MIN_CUE_SEC:
                continue
            cues.append({"start": round(a, 3), "end": round(b, 3), "text": text, "item": 0, "source": "voiceover"})
    return cues


def project_cues(db: Any, project: Dict[str, Any], source: str = "auto") -> List[Dict[str, Any]]:
    """[{start, end, text, item}] — časy na ose projektu (s), seřazené, bez překryvů."""
    from findex.video_render import clip_timeline_positions

    if source == "none":
        return []
    vo_cues = _voiceover_cues(project) if source in ("auto", "voiceover", "both") else []
    if source == "voiceover" or (source == "auto" and vo_cues):
        cues = vo_cues
    else:
        cache: Dict[int, List[Dict[str, Any]]] = {}
        cues = list(vo_cues) if source == "both" else []
        items = project.get("items") or []
        positions, _total = clip_timeline_positions(items)
        for n, (it, pos_info) in enumerate(zip(items, positions), start=1):
            length = float(it.get("length_sec") or 0.0)
            speed = float((it.get("effects") or {}).get("speed") or 1.0)
            if it.get("media_type") == "video" and length > 0:
                t_in, t_out = float(it["in_sec"]), float(it["out_sec"])
                pos = float(pos_info["start_sec"])
                for seg in _segments(db, int(it["media_id"]), cache):
                    s, e = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
                    text = str(seg.get("text") or "").strip()
                    if not text or e <= t_in or s >= t_out:
                        continue
                    a = pos + (max(s, t_in) - t_in) / max(0.25, speed)
                    b = pos + (min(e, t_out) - t_in) / max(0.25, speed)
                    if b - a < MIN_CUE_SEC:
                        continue
                    cues.append({"start": round(a, 3), "end": round(b, 3), "text": text, "item": n, "source": "clip"})
    cues.sort(key=lambda c: c["start"])
    for i in range(len(cues) - 1):
        if cues[i]["end"] > cues[i + 1]["start"]:
            cues[i]["end"] = cues[i + 1]["start"]
    return [c for c in cues if c["end"] - c["start"] >= 0.2]


def _ts(sec: float, sep: str) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _wrap(text: str) -> str:
    lines = textwrap.wrap(text, MAX_LINE) or [text]
    if len(lines) > 2:  # víc než dva řádky — zalomit rovnoměrněji do dvou
        lines = textwrap.wrap(text, max(MAX_LINE, (len(text) + 1) // 2 + 4))
    return "\n".join(lines)


def to_srt(cues: List[Dict[str, Any]]) -> str:
    out = []
    for i, c in enumerate(cues, start=1):
        out.append(f"{i}\n{_ts(c['start'], ',')} --> {_ts(c['end'], ',')}\n{_wrap(c['text'])}\n")
    return "\n".join(out)


def to_vtt(cues: List[Dict[str, Any]]) -> str:
    body = "\n".join(f"{_ts(c['start'], '.')} --> {_ts(c['end'], '.')}\n{_wrap(c['text'])}\n" for c in cues)
    return "WEBVTT\n\n" + body


def summary(cues: List[Dict[str, Any]]) -> Optional[str]:
    if not cues:
        return None
    return f"{len(cues)} titulků, {sum(c['end'] - c['start'] for c in cues):.0f} s řeči"


__all__ = ["project_cues", "to_srt", "to_vtt"]
