"""
Hledání přirozenou větou: „Pepa se psem u moře v létě 2023“ → osoba Pepa + roční období + rok + zbytek „se psem u moře“
pro AI (SigLIP, popisy, předměty).

Bez jazykového modelu (rychlé, offline, předvídatelné): rozpoznává
* pojmenované osoby (i ve tvarech „s Pepou“, „Tomášovi“),
* místa z archivu (města a státy, které v něm opravdu jsou: „v Praze“, „z Itálie“, „na Slovensku“),
* data: rok, rozsah let, měsíc, roční období, „loni“, „letos“, „včera“, „minulý týden“, „posledních 30 dní“, 15. 8. 2023,
* denní dobu (ráno, večer, v noci…), typ (fotky / videa), orientaci (na výšku), 4K, zpomalené záběry.

Co nepozná, nechá v dotazu — hledání podle obsahu fotky dál funguje jako dřív.
"""

from __future__ import annotations

import datetime as _dt
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from findex.coco_cz import strip_diacritics
from findex.czech import word_matches
from findex.place_names import czech_city, czech_region

_PLACE_PREPS = {"v", "ve", "na", "u", "z", "ze", "do", "kolem", "okoli", "pobliz", "blizko", "pres", "k", "ke", "in", "at"}
_PERSON_PREPS = {"s", "se", "a", "i", "s", "with", "od", "pro", "k", "ke"}
_PERIOD_PREPS = {"v", "ve", "o", "na", "z", "ze", "od", "do", "behem", "pres", "in"}

_MONTHS: Dict[str, int] = {}
for _num, _forms in enumerate(
    [
        "leden ledna lednu lednem",
        "unor unora unoru unorem",
        "brezen brezna breznu breznem",
        "duben dubna dubnu dubnem",
        "kveten kvetna kvetnu kvetnem",
        "cerven cervna cervnu cervnem",
        "cervenec cervence cervenci cervencem",
        "srpen srpna srpnu srpnem",
        "zari zarim",
        "rijen rijna rijnu rijnem",
        "listopad listopadu listopadem",
        "prosinec prosince prosinci prosincem",
    ],
    start=1,
):
    for _f in _forms.split():
        _MONTHS[_f] = _num

_SEASONS = {
    "jaro": [3, 4, 5], "jare": [3, 4, 5], "jara": [3, 4, 5], "jarni": [3, 4, 5], "spring": [3, 4, 5],
    "leto": [6, 7, 8], "lete": [6, 7, 8], "leta": [6, 7, 8], "letni": [6, 7, 8], "summer": [6, 7, 8],
    "prazdniny": [7, 8], "prazdninach": [7, 8], "prazdnin": [7, 8],
    "podzim": [9, 10, 11], "podzimu": [9, 10, 11], "podzimni": [9, 10, 11], "autumn": [9, 10, 11], "fall": [9, 10, 11],
    "zima": [12, 1, 2], "zime": [12, 1, 2], "zimy": [12, 1, 2], "zimni": [12, 1, 2], "winter": [12, 1, 2],
    "vanoce": [12], "vanocich": [12], "vanoc": [12], "vanocni": [12], "christmas": [12],
}

_MONTH_NAMES = ["leden", "únor", "březen", "duben", "květen", "červen", "červenec", "srpen", "září", "říjen",
                "listopad", "prosinec"]
_MONTHS_LABEL: Dict[Tuple[int, ...], str] = {(m,): name for m, name in enumerate(_MONTH_NAMES, start=1)}
_MONTHS_LABEL.update({(3, 4, 5): "jaro", (6, 7, 8): "léto", (7, 8): "prázdniny", (9, 10, 11): "podzim", (1, 2, 12): "zima"})
_MONTHS_LABEL[(12,)] = "prosinec"

_DAYPARTS = {
    "rano": ("05:00", "09:59"), "ranni": ("05:00", "09:59"), "morning": ("05:00", "09:59"),
    "dopoledne": ("09:00", "11:59"),
    "poledne": ("11:30", "13:30"),
    "odpoledne": ("12:00", "17:59"), "odpoledni": ("12:00", "17:59"), "afternoon": ("12:00", "17:59"),
    "vecer": ("18:00", "21:59"), "vecerni": ("18:00", "21:59"), "evening": ("18:00", "21:59"),
    "noc": ("22:00", "04:59"), "noci": ("22:00", "04:59"), "nocni": ("22:00", "04:59"), "night": ("22:00", "04:59"),
}

_VIDEO_WORDS = {"video", "videa", "videu", "videi", "videich", "videem", "videim", "videos", "klip", "klipy", "klipu"}
_PHOTO_WORDS = {
    "fotka", "fotky", "fotku", "fotce", "fotek", "fotkach", "fotkami", "foto", "fotografie", "fotografii",
    "fotografii", "obrazky", "obrazek", "obrazku", "photo", "photos", "picture", "pictures",
}
_NUM_WORDS = {"jeden": 1, "jedna": 1, "dva": 2, "dve": 2, "tri": 3, "ctyri": 4, "pet": 5, "sest": 6, "deset": 10}


@dataclass
class Token:
    raw: str          # jak uživatel napsal
    fold: str         # malými písmeny bez diakritiky
    used: bool = False


@dataclass
class Understood:
    q: str = ""
    person_ids: List[int] = field(default_factory=list)
    location: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    months: List[int] = field(default_factory=list)
    time_from: Optional[str] = None
    time_to: Optional[str] = None
    media_type: Optional[str] = None
    orientation: Optional[str] = None
    min_resolution: Optional[int] = None
    min_fps: Optional[float] = None
    chips: List[Dict[str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.chips)

    def to_dict(self) -> Dict[str, Any]:
        return {"q": self.q, "chips": self.chips}


def _fold(s: str) -> str:
    return strip_diacritics(s or "").lower()


def _tokenize(text: str) -> List[Token]:
    return [Token(raw=m.group(0), fold=_fold(m.group(0))) for m in re.finditer(r"[\w][\w.\-/]*", text or "", flags=re.UNICODE)]


def _month_end(y: int, m: int) -> str:
    nxt = _dt.date(y + (m == 12), 1 if m == 12 else m + 1, 1)
    return (nxt - _dt.timedelta(days=1)).isoformat()


class QueryParser:
    """Drží seznam osob a míst z databáze (obnoví se, když se změní)."""

    def __init__(self, db: Any) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._sig: Optional[Tuple[Any, ...]] = None
        self._persons_sig: Optional[Tuple[Any, ...]] = None
        self._media_count: int = 0
        self._media_max_id: int = 0
        self._place_map: Dict[str, List[str]] = {}
        self._persons: List[Tuple[int, str, List[str]]] = []
        self._places: List[Tuple[str, List[str]]] = []

    @staticmethod
    def _add_place_name(place_map: Dict[str, List[str]], raw: Any) -> bool:
        found = str(raw or "").strip()
        if not found:
            return False
        added = False
        for name in ({found, czech_city(found), czech_region(found)} - {""}):  # „Prague“ → i „Praha“
            if name in place_map:
                continue
            words = [w for w in re.findall(r"\w+", name, flags=re.UNICODE) if len(w) >= 2]
            if words and len(_fold(name)) >= 3:
                place_map[name] = words
                added = True
        return added

    def _refresh(self) -> None:
        conn = self.db._get_conn()
        p_sig = tuple(conn.execute("SELECT COUNT(*), MAX(updated_at) FROM persons WHERE is_named = 1").fetchone())
        m_row = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM media_files").fetchone()
        m_cnt, m_max = int(m_row[0]), int(m_row[1])
        sig = (p_sig, (m_cnt, m_max))
        with self._lock:
            if sig == self._sig:
                return
            prev_p_sig = self._persons_sig
            prev_m_cnt = self._media_count
            prev_m_max = self._media_max_id
            has_places = self._sig is not None

        persons: Optional[List[Tuple[int, str, List[str]]]] = None
        if prev_p_sig != p_sig or not has_places:
            persons = []
            for r in conn.execute("SELECT id, name FROM persons WHERE is_named = 1 AND is_hidden = 0"):
                words = [w for w in re.findall(r"\w+", str(r["name"] or ""), flags=re.UNICODE) if len(w) >= 2]
                if words:
                    persons.append((int(r["id"]), str(r["name"]), words))

        # Přírůstkové doplnění míst během indexace (jen nové řádky id > prev_m_max místo 3 plných skenů tabulky)
        incremental_ok = False
        new_place_rows: List[Tuple[Any, Any, Any]] = []
        if has_places and m_cnt >= prev_m_cnt and m_max >= prev_m_max:
            if m_cnt == prev_m_cnt and m_max == prev_m_max:
                incremental_ok = True
            else:
                delta_cnt = int(conn.execute("SELECT COUNT(*) FROM media_files WHERE id > ?", (prev_m_max,)).fetchone()[0])
                if prev_m_cnt + delta_cnt == m_cnt:
                    incremental_ok = True
                    new_place_rows = conn.execute(
                        "SELECT DISTINCT city, country, admin1 FROM media_files "
                        "WHERE id > ? AND (COALESCE(city, '') != '' OR COALESCE(country, '') != '' OR COALESCE(admin1, '') != '')",
                        (prev_m_max,),
                    ).fetchall()

        full_place_map: Optional[Dict[str, List[str]]] = None
        if not incremental_ok:
            full_place_map = {}
            for r in conn.execute(
                "SELECT DISTINCT city AS p FROM media_files WHERE COALESCE(city, '') != '' "
                "UNION SELECT DISTINCT country FROM media_files WHERE COALESCE(country, '') != '' "
                "UNION SELECT DISTINCT admin1 FROM media_files WHERE COALESCE(admin1, '') != ''"
            ):
                self._add_place_name(full_place_map, r["p"])

        with self._lock:
            self._sig = sig
            self._persons_sig = p_sig
            self._media_count = m_cnt
            self._media_max_id = m_max
            if persons is not None:
                self._persons = persons
            if full_place_map is not None:
                self._place_map = full_place_map
                self._places = sorted(self._place_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))  # víceslovná místa první
            elif new_place_rows:
                changed = False
                for r in new_place_rows:
                    for val in (r[0], r[1], r[2]):
                        if self._add_place_name(self._place_map, val):
                            changed = True
                if changed:
                    self._places = sorted(self._place_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    # ------------------------------------------------------------------
    def parse(self, text: str, today: Optional[_dt.date] = None) -> Understood:
        today = today or _dt.date.today()
        toks = _tokenize(text)
        res = Understood()
        if not toks:
            return res
        try:
            self._refresh()
        except Exception:  # noqa: BLE001 — bez DB jen data a typy
            pass
        self._parse_dates(toks, res, today)
        self._parse_dayparts(toks, res)
        self._parse_kinds(toks, res)
        self._parse_persons(toks, res)
        self._parse_places(toks, res)
        rest = [t.raw for t in toks if not t.used]
        res.q = " ".join(rest).strip() if res.changed else (text or "").strip()
        return res

    # --- jednotlivé části ---------------------------------------------
    @staticmethod
    def _use_prep(toks: List[Token], i: int, preps: set) -> None:
        if i > 0 and not toks[i - 1].used and toks[i - 1].fold in preps:
            toks[i - 1].used = True

    def _set_range(self, res: Understood, d_from: str, d_to: str, label: str) -> None:
        res.date_from = max(res.date_from, d_from) if res.date_from else d_from
        res.date_to = min(res.date_to, d_to) if res.date_to else d_to
        res.chips.append({"kind": "date", "label": label})

    def _parse_dates(self, toks: List[Token], res: Understood, today: _dt.date) -> None:
        n = len(toks)
        months: List[int] = []
        years: List[int] = []
        month_label = ""
        for i, t in enumerate(toks):
            if t.used:
                continue
            f = t.fold
            # 15.8.2023 / 2023-08-15 / 8/2023 / 08.2023
            m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", f) or None
            if m:
                try:
                    d = _dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
                    t.used = True
                    self._use_prep(toks, i, _PERIOD_PREPS)
                    self._set_range(res, d.isoformat(), d.isoformat(), f"{d.day}. {d.month}. {d.year}")
                except ValueError:
                    pass
                continue
            m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", f)
            if m:
                try:
                    d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    t.used = True
                    self._set_range(res, d.isoformat(), d.isoformat(), d.isoformat())
                except ValueError:
                    pass
                continue
            m = re.fullmatch(r"(\d{1,2})[./](\d{4})", f)
            if m and 1 <= int(m.group(1)) <= 12:
                y, mo = int(m.group(2)), int(m.group(1))
                t.used = True
                self._use_prep(toks, i, _PERIOD_PREPS)
                self._set_range(res, f"{y:04d}-{mo:02d}-01", _month_end(y, mo), f"{mo}/{y}")
                continue
            # „15. 8. 2023“ rozdělené mezerami
            if re.fullmatch(r"\d{1,2}\.", f) and i + 2 < n and re.fullmatch(r"\d{1,2}\.", toks[i + 1].fold) \
                    and re.fullmatch(r"(19|20)\d{2}", toks[i + 2].fold):
                try:
                    d = _dt.date(int(toks[i + 2].fold), int(toks[i + 1].fold[:-1]), int(f[:-1]))
                    for k in (i, i + 1, i + 2):
                        toks[k].used = True
                    self._use_prep(toks, i, _PERIOD_PREPS)
                    self._set_range(res, d.isoformat(), d.isoformat(), f"{d.day}. {d.month}. {d.year}")
                except ValueError:
                    pass
                continue
            # Rozsah let „2019-2021“, „2019–2021“
            m = re.fullmatch(r"((?:19|20)\d{2})[-–/]((?:19|20)\d{2})", f)
            if m:
                a, b = sorted((int(m.group(1)), int(m.group(2))))
                t.used = True
                self._use_prep(toks, i, _PERIOD_PREPS)
                self._set_range(res, f"{a}-01-01", f"{b}-12-31", f"{a}–{b}")
                continue
            if re.fullmatch(r"(19|20)\d{2}", f) and 1900 <= int(f) <= today.year + 1:
                y = int(f)
                # „2019 až 2021“, „od 2019 do 2021“
                if i + 2 < n and toks[i + 1].fold in ("az", "-", "do") and re.fullmatch(r"(19|20)\d{2}", toks[i + 2].fold):
                    a, b = sorted((y, int(toks[i + 2].fold)))
                    for k in (i, i + 1, i + 2):
                        toks[k].used = True
                    self._use_prep(toks, i, _PERIOD_PREPS)
                    self._set_range(res, f"{a}-01-01", f"{b}-12-31", f"{a}–{b}")
                    continue
                t.used = True
                self._use_prep(toks, i, _PERIOD_PREPS)
                years.append(y)
                continue
            if f in _MONTHS:
                months.append(_MONTHS[f])
                month_label = month_label or t.raw
                t.used = True
                self._use_prep(toks, i, _PERIOD_PREPS)
                continue
            if f in _SEASONS:
                # „letní tábor“ i „v létě“ — roční období; „leta“ jako „roky“ („před lety“) přeskočit
                if f == "leta" and i > 0 and toks[i - 1].fold in ("pred", "za", "pres"):
                    continue
                months.extend(_SEASONS[f])
                month_label = month_label or t.raw
                t.used = True
                self._use_prep(toks, i, _PERIOD_PREPS)
                continue
            rel = self._relative(toks, i, today)
            if rel:
                d_from, d_to, label, used = rel
                for k in used:
                    toks[k].used = True
                self._set_range(res, d_from, d_to, label)
        year = years[-1] if years else None
        if months:
            res.months = sorted(set(months))
            month_label = _MONTHS_LABEL.get(tuple(res.months), month_label)
            if year:
                if res.months == [1, 2, 12]:  # zima 2023 = prosinec 2022 – únor 2023 i prosinec 2023
                    self._set_range(res, f"{year - 1}-12-01", f"{year}-12-31", f"{month_label} {year}")
                else:
                    self._set_range(res, f"{year}-01-01", f"{year}-12-31", f"{month_label} {year}")
                res.chips[-1]["kind"] = "date"
            else:
                res.chips.append({"kind": "date", "label": month_label})
        elif year:
            self._set_range(res, f"{year}-01-01", f"{year}-12-31", str(year))

    @staticmethod
    def _relative(toks: List[Token], i: int, today: _dt.date) -> Optional[Tuple[str, str, str, List[int]]]:
        f = toks[i].fold
        nxt = toks[i + 1].fold if i + 1 < len(toks) else ""
        nxt2 = toks[i + 2].fold if i + 2 < len(toks) else ""
        iso = lambda d: d.isoformat()  # noqa: E731
        if f == "dnes":
            return iso(today), iso(today), "dnes", [i]
        if f == "vcera":
            d = today - _dt.timedelta(days=1)
            return iso(d), iso(d), "včera", [i]
        if f == "predevcirem":
            d = today - _dt.timedelta(days=2)
            return iso(d), iso(d), "předevčírem", [i]
        if f == "letos":
            return f"{today.year}-01-01", iso(today), "letos", [i]
        if f in ("loni", "vloni"):
            y = today.year - 1
            return f"{y}-01-01", f"{y}-12-31", "loni", [i]
        if f == "predloni":
            y = today.year - 2
            return f"{y}-01-01", f"{y}-12-31", "předloni", [i]
        if f in ("tento", "tenhle", "minuly", "minulem", "minuleho", "lonsky", "posledni") and nxt:
            prev = f != "tento" and f != "tenhle"
            if nxt in ("tyden", "tydnu", "tydne"):
                start = today - _dt.timedelta(days=today.weekday())
                if prev:
                    start -= _dt.timedelta(days=7)
                    return iso(start), iso(start + _dt.timedelta(days=6)), "minulý týden", [i, i + 1]
                return iso(start), iso(today), "tento týden", [i, i + 1]
            if nxt in ("mesic", "mesice", "mesici"):
                if prev:
                    last = today.replace(day=1) - _dt.timedelta(days=1)
                    return iso(last.replace(day=1)), iso(last), "minulý měsíc", [i, i + 1]
                return iso(today.replace(day=1)), iso(today), "tento měsíc", [i, i + 1]
            if nxt in ("rok", "roce", "roku"):
                y = today.year - 1 if prev else today.year
                return f"{y}-01-01", f"{y}-12-31" if prev else iso(today), f"{'minulý' if prev else 'tento'} rok", [i, i + 1]
        # „posledních 30 dní“, „za poslední 2 týdny“, „před 3 lety“ (= ten rok)
        if f in ("poslednich", "posledni", "poslednim", "last") and nxt:
            num = int(nxt) if nxt.isdigit() else _NUM_WORDS.get(nxt)
            unit = nxt2 if num is not None else nxt
            num = num or 1
            used = [i, i + 1, i + 2] if nxt2 and (nxt.isdigit() or nxt in _NUM_WORDS) else [i, i + 1]
            days = None
            if unit.startswith(("dn", "den", "day")):
                days = num
            elif unit.startswith(("tyd", "week")):
                days = 7 * num
            elif unit.startswith(("mes", "month")):
                days = 31 * num
            elif unit.startswith(("rok", "let", "year")):
                days = 365 * num
            if days:
                return iso(today - _dt.timedelta(days=days)), iso(today), f"posledních {num} {unit}", used
        if f == "pred" and nxt and (nxt.isdigit() or nxt in _NUM_WORDS) and nxt2.startswith(("let", "rok")):
            y = today.year - (int(nxt) if nxt.isdigit() else _NUM_WORDS[nxt])
            return f"{y}-01-01", f"{y}-12-31", f"před {nxt} lety", [i, i + 1, i + 2]
        if f == "pred" and nxt in ("rokem",):
            y = today.year - 1
            return f"{y}-01-01", f"{y}-12-31", "před rokem", [i, i + 1]
        return None

    def _parse_dayparts(self, toks: List[Token], res: Understood) -> None:
        for i, t in enumerate(toks):
            if t.used or t.fold not in _DAYPARTS:
                continue
            # „noční obloha“, „večerní město“ = čas; ale „poledne“ jen s předložkou („v poledne“)
            if t.fold == "poledne" and not (i > 0 and toks[i - 1].fold in ("v", "kolem", "o")):
                continue
            res.time_from, res.time_to = _DAYPARTS[t.fold]
            t.used = True
            self._use_prep(toks, i, {"v", "ve", "za", "o", "kolem", "pres", "at", "in"})
            res.chips.append({"kind": "time", "label": t.raw})
            break

    def _parse_kinds(self, toks: List[Token], res: Understood) -> None:
        for i, t in enumerate(toks):
            if t.used:
                continue
            f = t.fold
            if f in _VIDEO_WORDS and res.media_type is None:
                res.media_type = "video"
                t.used = True
                res.chips.append({"kind": "type", "label": "videa"})
            elif f in _PHOTO_WORDS and res.media_type is None:
                res.media_type = "photo"
                t.used = True
                res.chips.append({"kind": "type", "label": "fotky"})
            elif f == "na" and i + 1 < len(toks) and toks[i + 1].fold in ("vysku", "sirku"):
                res.orientation = "portrait" if toks[i + 1].fold == "vysku" else "landscape"
                t.used = toks[i + 1].used = True
                res.chips.append({"kind": "format", "label": f"na {toks[i + 1].raw}"})
            elif f in ("4k", "uhd"):
                res.min_resolution = 3840
                t.used = True
                res.chips.append({"kind": "format", "label": "4K"})
            elif f in ("zpomalene", "zpomaleny", "zpomalena", "slowmo", "slow-motion"):
                res.min_fps = 50.0
                res.media_type = res.media_type or "video"
                t.used = True
                res.chips.append({"kind": "format", "label": "zpomalené (50+ fps)"})

    def _match_multi(self, toks: List[Token], i: int, words: Sequence[str]) -> int:
        """Kolik po sobě jdoucích tokenů od ``i`` odpovídá slovům (0 = žádné)."""
        k = 0
        while k < len(words) and i + k < len(toks):
            t = toks[i + k]
            if t.used or not word_matches(words[k], t.fold):
                break
            k += 1
        return k

    def _parse_persons(self, toks: List[Token], res: Understood) -> None:
        if not self._persons:
            return
        for i, t in enumerate(toks):
            if t.used or len(t.fold) < 2:
                continue
            cands: List[Tuple[int, int, str]] = []
            for pid, name, words in self._persons:
                k = self._match_multi(toks, i, words)
                if k == len(words) or (k >= 1 and len(words) > 1 and k == 1):
                    cands.append((k, pid, name))
            if not cands:
                continue
            best = max(c[0] for c in cands)
            top = [c for c in cands if c[0] == best]
            if len(top) != 1:
                continue  # „Jan“ u dvou různých Janů — nechat na hybridním hledání
            k, pid, name = top[0]
            for j in range(i, i + k):
                toks[j].used = True
            self._use_prep(toks, i, _PERSON_PREPS)
            if pid not in res.person_ids:
                res.person_ids.append(pid)
                res.chips.append({"kind": "person", "label": name})

    def _parse_places(self, toks: List[Token], res: Understood) -> None:
        if not self._places:
            return
        for i, t in enumerate(toks):
            if t.used:
                continue
            has_prep = i > 0 and toks[i - 1].fold in _PLACE_PREPS
            if not (has_prep or (i > 0 and t.raw[:1].isupper())):
                continue  # „most“ (most přes řeku) ≠ město Most; velké písmeno na začátku věty nic neznamená
            for name, words in self._places:
                k = self._match_multi(toks, i, words)
                if k == len(words):
                    for j in range(i, i + k):
                        toks[j].used = True
                    if has_prep:
                        toks[i - 1].used = True
                    res.location = name
                    res.chips.append({"kind": "place", "label": name})
                    return
