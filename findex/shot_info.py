"""
Popis záběrů pro AI agenta (MCP) i pro UI — „co je v tomhle úseku videa“ v jednom volání.

Pro každý záběr (media_id + volitelně in/out) složí: typ záběru (detail / celek / dron…),
kvalitu a štítky (rozmazané, roztřesené…), míru děje, osoby a předměty v daném úseku,
popis scény (AI), mluvené slovo (přepis), rozpoznané zvuky a nejlepší moment uvnitř úseku.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from findex.analysis import FLAG_LABELS, ShotAnalyzer, find_highlights, range_summary
from findex.db import FindexDB, format_time_mmss


def _in_range(t: Optional[float], a: Optional[float], b: Optional[float]) -> bool:
    if a is None or t is None:
        return True
    return a - 0.5 <= float(t) <= (b if b is not None else a) + 0.5


def describe_shot(db: FindexDB, analyzer: Optional[ShotAnalyzer], media_id: int,
                  in_sec: Optional[float] = None, out_sec: Optional[float] = None) -> Dict[str, Any]:
    conn = db._get_conn()
    m = conn.execute(
        "SELECT id, filename, folder, media_type, duration_sec, width, height, fps, taken_at, city, country "
        "FROM media_files WHERE id = ?",
        (int(media_id),),
    ).fetchone()
    if m is None:
        raise KeyError(media_id)
    is_video = m["media_type"] == "video"
    dur = float(m["duration_sec"] or 0.0)
    a = float(in_sec) if (is_video and in_sec is not None) else None
    b = float(out_sec) if (is_video and out_sec is not None) else (dur if a is not None else None)
    out: Dict[str, Any] = {
        "media_id": int(m["id"]),
        "filename": m["filename"],
        "folder": m["folder"],
        "media_type": m["media_type"],
        "in_sec": a,
        "out_sec": b,
        "length_sec": round(b - a, 2) if a is not None and b is not None else (dur or None),
        "time_range": f"{format_time_mmss(a)} – {format_time_mmss(b)}" if a is not None else None,
        "taken_at": m["taken_at"],
        "place": ", ".join(p for p in (m["city"], m["country"]) if p) or None,
        "resolution": f"{m['width']}×{m['height']}" if m["width"] else None,
        "fps": m["fps"],
    }

    # --- analýza: typ záběru, kvalita, děj, nejlepší moment ---
    an = conn.execute("SELECT * FROM media_analysis WHERE media_id = ?", (int(media_id),)).fetchone()
    shot_type = None
    if analyzer is not None and a is not None:
        shot_type = analyzer.shot_type(int(media_id), a, b)
    if shot_type is None and an is not None:
        shot_type = an["shot_type"]
    out["shot_type"] = shot_type
    secs = [dict(r) for r in conn.execute(
        "SELECT * FROM video_seconds WHERE media_id = ? ORDER BY t_sec", (int(media_id),)).fetchall()]
    if secs and a is not None:
        q = range_summary(secs, a, b or a)
        out["quality"] = q
        in_rng = [s for s in secs if a - 0.01 <= s["t_sec"] < (b or a)]
        if in_rng and (b or a) - a >= 2.5:
            best = find_highlights(in_rng, length=min(3.0, (b or a) - a), count=1)
            out["best_moment"] = best[0] if best else None
    elif an is not None and an["analyzed_at"]:
        flags = [f for f in str(an["flags"] or "").split(",") if f]
        out["quality"] = {"score": an["quality"], "flags": flags, "flag_labels": [FLAG_LABELS.get(f, f) for f in flags],
                          "usable": an["quality"] is not None and an["quality"] >= 0.5 and not ({"blurry", "shaky"} & set(flags)),
                          "activity": an["activity"]}
        try:
            hl = json.loads(an["highlights_json"] or "[]")
        except Exception:
            hl = []
        out["best_moment"] = hl[0] if hl else None
    else:
        out["quality"] = None

    # --- osoby a předměty v úseku ---
    persons: Dict[str, int] = {}
    for r in conn.execute(
        "SELECT f.timestamp_sec, p.name, p.is_named FROM faces f JOIN persons p ON p.id = f.person_id "
        "WHERE f.media_id = ? AND p.is_hidden = 0",
        (int(media_id),),
    ).fetchall():
        if _in_range(r["timestamp_sec"], a, b):
            persons[str(r["name"])] = persons.get(str(r["name"]), 0) + 1
    out["persons"] = sorted(persons, key=lambda k: -persons[k])
    objects: Dict[str, float] = {}
    for r in conn.execute(
        "SELECT timestamp_sec, label_cs, confidence FROM detections WHERE media_id = ?", (int(media_id),)
    ).fetchall():
        if _in_range(r["timestamp_sec"], a, b):
            objects[str(r["label_cs"])] = max(objects.get(str(r["label_cs"]), 0.0), float(r["confidence"]))
    out["objects"] = sorted(objects, key=lambda k: -objects[k])[:10]
    try:
        from findex.db import ACTIVE_MATCH_SQL

        mine = conn.execute(
            f"SELECT DISTINCT o.name, cm.timestamp_sec FROM custom_object_matches cm JOIN custom_objects o ON o.id = cm.object_id "
            f"WHERE cm.media_id = ? AND {ACTIVE_MATCH_SQL}",
            (int(media_id),),
        ).fetchall()
        out["my_objects"] = sorted({str(r["name"]) for r in mine if _in_range(r["timestamp_sec"], a, b)})
    except Exception:
        out["my_objects"] = []

    # --- AI popis scény a řeč ---
    ai = conn.execute("SELECT caption, transcript_json FROM media_ai_text WHERE media_id = ?", (int(media_id),)).fetchone()
    scene = None
    if is_video:
        caps = conn.execute(
            "SELECT timestamp_sec, caption FROM frame_captions WHERE media_id = ? ORDER BY timestamp_sec", (int(media_id),)
        ).fetchall()
        inside = [str(r["caption"]) for r in caps if _in_range(r["timestamp_sec"], a, b)]
        if not inside and caps and a is not None:
            mid_t = (a + (b or a)) / 2
            inside = [str(min(caps, key=lambda r: abs(float(r["timestamp_sec"]) - mid_t))["caption"])]
        scene = " / ".join(dict.fromkeys(inside[:3])) or None
    out["scene"] = scene
    out["caption"] = (str(ai["caption"]) if ai is not None and ai["caption"] else None)
    speech: List[str] = []
    if ai is not None:
        try:
            for sg in json.loads(ai["transcript_json"] or "[]"):
                s, e = float(sg.get("start") or 0.0), float(sg.get("end") or 0.0)
                if a is None or (e > a and s < (b or a)):
                    speech.append(str(sg.get("text") or "").strip())
        except Exception:
            pass
    out["speech"] = " ".join(t for t in speech if t)[:600] or None

    # --- zvuky ---
    sounds: Dict[str, int] = {}
    loud: List[float] = []
    for r in conn.execute(
        "SELECT start_sec, end_sec, labels, loudness_db FROM audio_segments WHERE media_id = ?", (int(media_id),)
    ).fetchall():
        if a is not None and not (float(r["end_sec"]) > a and float(r["start_sec"]) < (b or a)):
            continue
        if r["loudness_db"] is not None:
            loud.append(float(r["loudness_db"]))
        for lab in str(r["labels"] or "").split(","):
            if lab and lab != "ticho":
                sounds[lab] = sounds.get(lab, 0) + 1
    out["sounds"] = sorted(sounds, key=lambda k: -sounds[k])
    out["loudness_db"] = round(max(loud), 1) if loud else None
    out["summary"] = summary_line(out)
    return out


def summary_line(d: Dict[str, Any]) -> str:
    """Jedna česká věta pro agenta: typ · kvalita · co je vidět · co je slyšet."""
    parts: List[str] = []
    if d.get("shot_type"):
        parts.append(str(d["shot_type"]))
    q = d.get("quality") or {}
    if q.get("score") is not None:
        word = "použitelné" if q.get("usable") else "slabší kvalita"
        flags = ", ".join(q.get("flag_labels") or [])
        parts.append(f"{word} {float(q['score']):.2f}" + (f" ({flags})" if flags else ""))
    if q.get("activity") is not None:
        act = float(q["activity"])
        parts.append("hodně děje" if act > 0.35 else "mírný pohyb" if act > 0.08 else "klidný záběr")
    who = (d.get("persons") or [])[:3] + (d.get("my_objects") or [])[:2] + (d.get("objects") or [])[:3]
    if who:
        parts.append("vidět: " + ", ".join(dict.fromkeys(who)))
    if d.get("scene"):
        parts.append(f"scéna: {d['scene'][:140]}")
    if d.get("speech"):
        parts.append(f"řeč: „{d['speech'][:120]}“")
    if d.get("sounds"):
        parts.append("zvuky: " + ", ".join(d["sounds"][:4]))
    bm = d.get("best_moment")
    if bm:
        parts.append(f"nejlepší moment {format_time_mmss(bm['in_sec'])}–{format_time_mmss(bm['out_sec'])}")
    return " · ".join(parts) or "bez analýzy (zatím nezpracováno)"


__all__ = ["describe_shot", "summary_line"]
