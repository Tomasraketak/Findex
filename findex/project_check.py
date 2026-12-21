"""
Kontrola střihu před renderem: co ve výsledku nejspíš bude vadit a jak to opravit.

Stejné nálezy vidí uživatel v záložce Střih i AI agent přes MCP (``check_project``). Nic se samo nemění.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from findex.analysis import FLAG_LABELS, range_summary
from findex.video_render import MAX_REVERSE_SEC, normalize_clip_effects, resolve_canvas_size, normalize_project_settings

LEVELS = ("error", "warning", "info")


def _upscale(it: Dict[str, Any], canvas: tuple, fit: str, zoom: float, rotate: int) -> float:
    w, h = int(it.get("width") or 0), int(it.get("height") or 0)
    if not w or not h:
        return 1.0
    if rotate in (90, 270):
        w, h = h, w
    pick = max if fit == "cover" else min
    return pick(canvas[0] / w, canvas[1] / h) * zoom


def check_project(db: Any, project: Dict[str, Any], exists: Callable[[Dict[str, Any]], bool]) -> Dict[str, Any]:
    """``{"issues": [{level, text, fix, item_id?, position?, at_sec?}], "ok": bool}`` — nejzávažnější první."""
    items: List[Dict[str, Any]] = project.get("items") or []
    settings = normalize_project_settings(project.get("settings"))
    total = float(project.get("total_sec") or 0.0)
    issues: List[Dict[str, Any]] = []

    def add(level: str, text: str, fix: str = "", it: Optional[Dict[str, Any]] = None, n: int = 0, at: Optional[float] = None) -> None:
        row: Dict[str, Any] = {"level": level, "text": text, "fix": fix}
        if it is not None:
            row.update(item_id=it["id"], position=n, at_sec=it.get("start_sec"))
        if at is not None:
            row["at_sec"] = round(at, 2)
        issues.append(row)

    if not items:
        add("error", "Projekt nemá žádné záběry.", "Přidejte je z Galerie nebo z Prohlídky videa.")
        return {"issues": issues, "ok": False}

    canvas = resolve_canvas_size(items, settings, quality="final")
    conn = db._get_conn()
    seen: List[Dict[str, Any]] = []
    for n, it in enumerate(items, start=1):
        eff = normalize_clip_effects(it.get("effects"))
        name = f"Záběr {n} ({it['filename']})"
        length = float(it.get("length_sec") or 0.0)
        video = it.get("media_type") == "video"
        split = bool(eff["panels"])
        fit = eff["fit_mode"] if eff["fit_mode"] != "auto" else settings["fit_mode"]
        if not exists(it):
            add("error", f"{name}: soubor není dostupný, ve videu by místo něj bylo černo.", "Připojte disk, nebo záběr odeberte.", it, n)
        for p in (it.get("effects") or {}).get("panels") or []:
            if p.get("rel_path") and not exists(p):
                add("error", f"{name}: vedlejší záběr {p.get('filename')} není dostupný.", "Připojte disk, nebo ho odeberte.", it, n)
        if length < 0.4:
            add("warning", f"{name} trvá jen {length:.2f} s, oko ho nestihne přečíst.", "Prodlužte ho aspoň na 0,7 s.", it, n)
        elif length > 15:
            add("info", f"{name} trvá {length:.0f} s bez střihu.", "Zkuste ho rozdělit a proložit detailem.", it, n)
        if video and float(eff["speed"]) < 0.75 and it.get("fps"):
            real = float(it["fps"]) * float(eff["speed"])
            if real < 20:
                add("warning", f"{name}: zpomalení na {eff['speed']:.2g}× z {it['fps']:.0f} fps bude trhané ({real:.0f} obrázků/s).",
                    "Zpomalujte záběry natočené na 60 a víc fps.", it, n)
        if eff["reverse"] and video and length > MAX_REVERSE_SEC:
            add("warning", f"{name}: pozpátku jde nejvýš {MAX_REVERSE_SEC:.0f} s, záběr poběží popředu.", "Zkraťte ho.", it, n)
        if not split:
            up = _upscale(it, canvas, fit, float(eff["zoom"]), int(eff["rotate"]))
            if up > 1.6:
                add("warning", f"{name} se zvětšuje {up:.1f}× ({it.get('width')}×{it.get('height')}), bude neostrý.",
                    "Zmenšete přiblížení, zvolte rozmazané pozadí, nebo jiný záběr.", it, n)
            w, h = int(it.get("width") or 0), int(it.get("height") or 0)
            if fit == "cover" and w and h and int(eff["rotate"]) not in (90, 270):
                a, b = w / h, canvas[0] / canvas[1]
                if min(a, b) / max(a, b) < 0.45 and it.get("face_crop_x") is None and eff["crop_x"] is None:
                    add("info", f"{name}: ořez ukáže jen {min(a, b) / max(a, b) * 100:.0f} % obrazu a není v něm obličej, podle kterého centrovat.",
                        "Nastavte ořez ručně, nebo rozmazané pozadí.", it, n)
        if video:
            secs = [dict(r) for r in conn.execute(
                "SELECT * FROM video_seconds WHERE media_id = ? AND t_sec >= ? AND t_sec < ? ORDER BY t_sec",
                (int(it["media_id"]), float(it["in_sec"]) - 0.5, float(it["out_sec"])),
            ).fetchall()]
            if secs:
                q = range_summary(secs, float(it["in_sec"]), float(it["out_sec"])) or {}
                bad = [f for f in (q.get("flags") or []) if f in ("blurry", "shaky", "dark", "overexposed", "bright")]
                if "shaky" in bad and eff["stabilize"]:
                    bad.remove("shaky")
                if bad:
                    fix = "Zapněte stabilizaci, nebo zvolte jiný úsek." if bad == ["shaky"] else "Zvolte jiný úsek (nejlepší momenty jsou v Prohlídce)."
                    add("warning", f"{name}: " + ", ".join(FLAG_LABELS.get(f, f) for f in bad) + ".", fix, it, n)
        for prev in seen:
            if prev["media_id"] == it["media_id"] and video:
                overlap = min(float(prev["out_sec"]), float(it["out_sec"])) - max(float(prev["in_sec"]), float(it["in_sec"]))
                if overlap > 0.5 * min(float(prev["out_sec"]) - float(prev["in_sec"]), float(it["out_sec"]) - float(it["in_sec"])):
                    add("info", f"{name} opakuje stejné místo jako dřívější záběr.", "Pokud to není záměr, vyměňte ho.", it, n)
                    break
        seen.append(it)

    overlays = sorted(project.get("overlays") or [], key=lambda o: float(o["start_sec"]))
    for i, ov in enumerate(overlays):
        s, e, text = float(ov["start_sec"]), float(ov["end_sec"]), str(ov.get("text") or "")
        label = f"Text „{text[:30]}“"
        if s >= total:
            add("error", f"{label} začíná až po konci videa, nebude vidět.", "Posuňte ho dřív.", at=s)
        elif e > total + 0.05:
            add("info", f"{label} přesahuje konec videa.", "Zkraťte ho.", at=s)
        need = 0.6 + len(text) / 17
        if min(e, total) - s < need * 0.7:
            add("warning", f"{label} je vidět {min(e, total) - s:.1f} s, na přečtení je potřeba asi {need:.1f} s.", "Nechte ho déle.", at=s)
        for other in overlays[i + 1:]:
            if float(other["start_sec"]) < e and other.get("position") == ov.get("position"):
                add("warning", f"{label} se překrývá s dalším textem na stejném místě.", "Změňte pozici nebo čas.", at=float(other["start_sec"]))
                break

    for vo in project.get("voiceovers") or []:
        s = float(vo.get("start_sec") or 0.0)
        dur = float(vo.get("out_sec") or vo.get("duration_sec") or 0.0) - float(vo.get("in_sec") or 0.0)
        if dur > 0 and s + dur > total + 0.2:
            add("warning", f"Dabing {vo.get('name')} je o {s + dur - total:.1f} s delší než video, konec se uřízne.",
                "Prodlužte záběry nebo dabing zkraťte.", at=s)

    music = project.get("music") or {}
    has_vo = bool(project.get("voiceovers"))
    if music:
        left = float((music.get("analysis") or {}).get("duration") or 0.0) - float(music.get("offset_sec") or 0.0)
        if 0 < left < total - 0.5:
            add("info", f"Hudba skončí v {left:.0f} s, video trvá {total:.0f} s; " + (
                "začne znovu od začátku." if settings["music_loop"] else "zbytek bude bez hudby."),
                "Vyberte delší skladbu, nebo dřívější začátek.", at=left)
    elif not has_vo and all(it.get("media_type") == "photo" or normalize_clip_effects(it.get("effects"))["muted"] for it in items):
        add("info", "Video nebude mít žádný zvuk.", "Přidejte hudbu nebo dabing.")

    issues.sort(key=lambda x: LEVELS.index(x["level"]))
    return {"issues": issues, "ok": not any(x["level"] != "info" for x in issues)}


__all__ = ["check_project"]
