"""
Čeština pro hledání: skloňování, varianty kmenů pro fulltext a slovníček CZ → EN pro obrazovou AI.

Proč slovníček: SigLIP 2 česky umí, ale anglicky vidí přesněji. Na 900 fotkách z COCO (78 tříd) měl český
dotaz mAP 0,625, anglický 0,703 a průměr obou vektorů 0,695. Dotaz proto hledá oběma jazyky najednou, kdykoli
jde převést; neznámá slova zůstávají česky a nic se tím nezhorší.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from findex.coco_cz import COCO_EN_TO_CZ, COCO_SEARCH_ALIASES, strip_diacritics

# Koncovky českých pádů (bez diakritiky) — „Pepa“ → pepou, pepy, pepovi; „Praha“ → praze; „Brno“ → brne, brnem
ENDINGS: Tuple[str, ...] = (
    "", "a", "e", "i", "o", "u", "y", "ou", "em", "ovi", "um", "ech", "ami", "emi", "ach", "ove", "ova", "ovou", "ii",
    "ie", "iich", "ich", "im", "ym", "ych", "ho", "mu",
)
_STRIP = tuple(sorted((e for e in ENDINGS if e and e not in ("ho", "mu")), key=len, reverse=True)) + ("eho", "emu", "ymi", "imi")
_STRIP = tuple(sorted(set(_STRIP), key=len, reverse=True))
_VOWELS = "aeiouy"


def fold(s: str) -> str:
    return strip_diacritics(s or "").lower()


def stems(word: str) -> List[str]:
    """Kmeny pro skloňování (bez diakritiky): pepa → pep; praha → prah, praz; marek → mark; pavel → pavl."""
    w = fold(word)
    out = {w}
    if len(w) >= 3 and w[-1] in _VOWELS:
        base = w[:-1]
        out.add(base)
        for a, b in (("ch", "s"), ("h", "z"), ("k", "c"), ("g", "z")):
            if base.endswith(a) and len(base) > len(a) + 1:
                out.add(base[: -len(a)] + b)
    if len(w) >= 4 and w.endswith(("ek", "el", "ec", "en")):  # Marek → Markem, Pavel → Pavla, Plzeň → Plzni
        out.add(w[:-2] + w[-1])
    return [s for s in out if len(s) >= 2]


def word_matches(word: str, token_fold: str) -> bool:
    """Je ``token`` tvarem slova ``word`` (Pepa / Pepou, Praha / Praze, Chorvatsko / Chorvatsku)?"""
    if not token_fold:
        return False
    for st in stems(word):
        if token_fold.startswith(st) and token_fold[len(st):] in ENDINGS:
            return True
    return False


def _strip_ending(tok: str) -> Tuple[str, str]:
    for end in _STRIP:
        if tok.endswith(end) and len(tok) - len(end) >= 3:
            return tok[: -len(end)], end
    return tok, ""


def fts_variants(token: str) -> Tuple[List[str], List[str]]:
    """
    Tvary slova pro fulltext: ``(předpony, přesná slova)``, vše bez diakritiky.

    raketami → raket*; Praze → praz*, prah*; domku → domk*, domek*; autem → auto, auta, autu… (kmen „aut“ je moc
    krátký na předponu — našel by i „autobus“); psem → pes, psa, psi…
    """
    t = fold(token)
    if not t:
        return [], []
    if t.isdigit() or any(ch.isdigit() for ch in t) or len(t) < 3:
        return ([t] if len(t) >= 2 else []), ([] if len(t) >= 2 else [t])
    prefixes: List[str] = [t]
    exact: List[str] = []
    stem, end = _strip_ending(t)
    if end:
        cands = [stem]
        if end[0] in "ei":  # Praze → Prah-a, ruce → ruk-a, mouše → mouch-a
            for a, b in (("z", "h"), ("c", "k"), ("s", "ch")):
                if stem.endswith(a):
                    cands.append(stem[:-1] + b)
        if len(stem) >= 3 and stem[-1] in "klcn" and stem[-2] not in _VOWELS:  # domk-u → domek, Pavl-a → Pavel
            cands.append(stem[:-1] + "e" + stem[-1])
        for c in cands:
            if len(c) >= 4:
                prefixes.append(c)
            else:
                exact.extend(c + e for e in ENDINGS)
    elif len(t) >= 5 and t.endswith(("ek", "el", "ec")):  # domek → domk-u
        prefixes.append(t[:-2] + t[-1])
    elif len(t) in (3, 4) and t[:2].isalpha() and not set(t[:2]) & set(_VOWELS) and t[2:] in ENDINGS:
        # psa, psem, psi → pes
        exact.append(t[0] + "e" + t[1])
        exact.extend(t[:2] + e for e in ENDINGS if e)
    # Delší předpona je zbytečná, když ji pokrývá kratší
    prefixes = [p for p in dict.fromkeys(prefixes)
                if not any(q != p and p.startswith(q) for q in prefixes)]
    exact = [e for e in dict.fromkeys(exact) if not any(e.startswith(p) for p in prefixes)]
    return prefixes, exact


# --- Předměty (COCO) v libovolném pádu ---

# Tvary, které pravidla nepostihnou
_IRREGULAR: Dict[str, str] = {
    "dog": "psa psu psi psy psem psovi psum psech psik stenata stenat",
    "person": "clovek cloveka cloveku clovekem lide lidi lidem lidmi lidech muz muze muzi zena zeny zenu deti ditete dite divka chlapec",
    "horse": "kun kone koni konem konmi konich konim",
    "boat": "lod lodi lode lodi lodemi lodich",
    "cat": "kocek kocici kotata kotat",
    "bird": "ptaci ptaku ptak",
    "dining table": "stul stolu stole stolem stoly stolech",
    "knife": "nuz noze nozem",
    "bottle": "lahve lahvi lahvemi flasek",
    "bicycle": "kolech kol cykliste",
    "airplane": "letadel",
    "car": "aut vozu vozy vozem",
    "chair": "zidli zidlemi zidlich",
    "book": "knih knize knihy",
    "mouse": "mysi mysich",
    "cup": "hrnku hrnky hrnkem salku",
    "bed": "posteli postele",
    "umbrella": "destniku destniky",
    "sheep": "ovci ovcemi",
    "cow": "krav",
    "backpack": "batuzku batohu",
}
# Tvar, který v češtině znamená něco jiného („kolem jezera“ není jízdní kolo)
_NOT_OBJECT = {"kolem", "stoji", "surfovat"}


# Anglické názvy se česky neskloňují: jinak je „plán“ letadlo (plane) a „čára“ auto (car). Stačí množné číslo.
_ENGLISH_ALIASES = {"people", "bike", "plane", "aircraft", "ship", "puppy", "kitten", "phone", "computer", "television",
                    "table", "plant", "ski", "ball"}


def _build_lexicon() -> Tuple[Dict[str, Set[str]], List[Tuple[Tuple[str, ...], str]]]:
    exact: Dict[str, Set[str]] = {}
    entries: List[Tuple[Tuple[str, ...], str]] = []
    for en, cz in COCO_EN_TO_CZ.items():
        for name in {en, cz, *COCO_SEARCH_ALIASES.get(en, [])}:
            words = tuple(fold(name).split())
            if not words:
                continue
            exact.setdefault(" ".join(words), set()).add(en)
            if (name == en and fold(cz) != en) or name in _ENGLISH_ALIASES:
                for plural in ("s", "es"):
                    exact.setdefault(" ".join(words) + plural, set()).add(en)
            else:
                entries.append((words, en))
        for form in _IRREGULAR.get(en, "").split():
            exact.setdefault(form, set()).add(en)
    entries.sort(key=lambda e: -len(e[0]))
    return exact, entries


_LEX_EXACT, _LEX_ENTRIES = _build_lexicon()


def query_tokens(query: str) -> List[str]:
    return [t for t in re.findall(r"\w+", fold(query), flags=re.UNICODE) if t.strip("_")]


def match_coco_spans(query: str) -> List[Tuple[int, int, str]]:
    """Předměty v dotazu jako ``(začátek, konec, label_en)`` v pořadí slov; delší název má přednost."""
    toks = query_tokens(query)
    used = [False] * len(toks)
    found: List[Tuple[int, int, str]] = []
    for size in (3, 2, 1):
        for i in range(0, len(toks) - size + 1):
            if any(used[i : i + size]):
                continue
            part = toks[i : i + size]
            labels = set(_LEX_EXACT.get(" ".join(part), ()))
            if size == 1 and part[0] in _NOT_OBJECT:
                continue
            if not labels:
                for words, en in _LEX_ENTRIES:
                    if len(words) != size or any(len(w) < 3 for w in words if size == 1):
                        continue
                    if all(word_matches(w, t) for w, t in zip(words, part)):
                        labels.add(en)
            if labels:
                for k in range(i, i + size):
                    used[k] = True
                found.extend((i, i + size, en) for en in sorted(labels))
    found.sort()
    return found


# --- Slovníček CZ → EN pro obrazovou AI ---

_VISUAL_WORDS = """
moře=sea|oceán=ocean|pláž=beach|vlna=wave|voda=water|řeka=river|jezero=lake|rybník=pond|vodopád=waterfall|bazén=swimming pool
ostrov=island|přístav=harbor|most=bridge|hora=mountain|kopec=hill|skála=rock|údolí=valley|les=forest|strom=tree|louka=meadow
pole=field|tráva=grass|zahrada=garden|park=park|květ=flower|růže=rose|slunečnice=sunflower|list=leaf|houba=mushroom|jeskyně=cave
poušť=desert|sopka=volcano|nebe=sky|obloha=sky|mrak=cloud|slunce=sun|měsíc=moon|hvězda=star|duha=rainbow|bouřka=storm
blesk=lightning|déšť=rain|sníh=snow|led=ice|mlha=fog|noc=night|západ=sunset|východ=sunrise|úsvit=dawn|stín=shadow
město=city|vesnice=village|ulice=street|silnice=road|dálnice=highway|náměstí=town square|hrad=castle|zámek=castle|kostel=church
katedrála=cathedral|věž=tower|dům=house|chata=cottage|chalupa=cottage|budova=building|mrakodrap=skyscraper|garáž=garage|škola=school
nádraží=railway station|letiště=airport|obchod=shop|restaurace=restaurant|kavárna=cafe|kuchyně=kitchen|koupelna=bathroom
ložnice=bedroom|obývák=living room|kancelář=office|dílna=workshop|laboratoř=laboratory|továrna=factory|stadion=stadium|hřiště=playground
schody=stairs|dveře=door|okno=window|zeď=wall|plot=fence|stan=tent|oheň=fire|ohniště=campfire|táborák=campfire|kouř=smoke
ohňostroj=fireworks|svíčka=candle|světlo=light|lampa=lamp|vánoce=christmas|stromeček=christmas tree|dárek=gift|narozeniny=birthday
svatba=wedding|nevěsta=bride|ženich=groom|oslava=party|koncert=concert|tanec=dance|divadlo=theatre|pódium=stage|závod=race
raketa=rocket|dron=drone|robot=robot|motor=engine|turbína=turbine|tiskárna=printer|obvod=circuit board|deska=board|drát=wire
kabel=cable|nářadí=tools|šroub=screw|kladivo=hammer|stroj=machine|traktor=tractor|jeřáb=crane|tank=tank|vrtulník=helicopter
padák=parachute|balon=balloon|vesmír=space|družice=satellite|start=launch|výbuch=explosion|plamen=flame|jiskra=spark
muž=man|žena=woman|dítě=child|děti=children|miminko=baby|kluk=boy|holka=girl|dívka=girl|chlapec=boy|rodina=family|dav=crowd
babička=grandmother|děda=grandfather|obličej=face|úsměv=smile|ruka=hand|noha=leg|oko=eye|vlasy=hair|brýle=glasses|vousy=beard
klobouk=hat|čepice=cap|šaty=dress|bunda=jacket|tričko=t-shirt|boty=shoes|helma=helmet|uniforma=uniform|plavky=swimsuit
zajíc=hare|králík=rabbit|liška=fox|vlk=wolf|srnka=deer|jelen=deer|veverka=squirrel|ježek=hedgehog|prase=pig|kachna=duck
slepice=hen|labuť=swan|sova=owl|orel=eagle|ryba=fish|žralok=shark|delfín=dolphin|had=snake|žába=frog|želva=turtle|motýl=butterfly
včela=bee|pavouk=spider|křeček=hamster|lev=lion|tygr=tiger|opice=monkey|jídlo=food|snídaně=breakfast|oběd=lunch|večeře=dinner
polévka=soup|maso=meat|chleba=bread|sýr=cheese|ovoce=fruit|zelenina=vegetables|jahoda=strawberry|zmrzlina=ice cream|pivo=beer
víno=wine|káva=coffee|čaj=tea|talíř=plate|gril=grill|kytara=guitar|klavír=piano|buben=drum|mapa=map|graf=chart|tabulka=table
dokument=document|text=text|papír=paper|faktura=invoice|účtenka=receipt|snímek=screenshot|kresba=drawing|obraz=painting|socha=statue
plakát=poster|cedule=sign|vlajka=flag|nápis=sign|koupání=swimming|plavání=swimming|běh=running|fotbal=football|hokej=ice hockey
lyžování=skiing|horolezec=climber|výlet=trip|túra=hike|stopa=trail|sáňky=sledge|snehulák=snowman|loďka=boat|kajak=kayak|karavan=caravan
červený=red|modrý=blue|zelený=green|žlutý=yellow|oranžový=orange|bílý=white|černý=black|šedý=gray|hnědý=brown|růžový=pink|fialový=purple
velký=big|malý=small|starý=old|nový=new|mladý=young|mokrý=wet|dřevěný=wooden|kovový=metal|zasněžený=snowy|noční=night|hořící=burning
běžící=running|spící=sleeping|sedící=sitting|stojící=standing|letící=flying|skákající=jumping|usmívající=smiling
"""
_FUNCTION_WORDS = {
    "na": "on", "v": "in", "ve": "in", "u": "by", "s": "with", "se": "with", "pod": "under", "nad": "above", "a": "and",
    "před": "in front of", "pred": "in front of", "za": "behind", "vedle": "next to", "mezi": "between", "bez": "without",
    "do": "into", "z": "from", "ze": "from", "při": "during", "pri": "during", "k": "to", "ke": "to",
}
_PHRASES = {"zapad slunce": "sunset", "vychod slunce": "sunrise", "polarni zare": "northern lights", "mlecna draha": "milky way",
            "vanocni stromecek": "christmas tree", "horici ohen": "burning fire", "horkovzdusny balon": "hot air balloon",
            "nocni obloha": "night sky", "detske hriste": "playground"}
_IRREGULAR_EN = {
    "hor": "mountains", "snehu": "snow", "snehem": "snow", "snih": "snow", "ohni": "fire", "ohne": "fire", "ohnem": "fire",
    "destem": "rain", "desti": "rain", "mosty": "bridges", "kouri": "smoke", "koure": "smoke", "kourem": "smoke",
    "deti": "children", "detmi": "children", "detem": "children", "ditete": "child", "ditetem": "child", "rece": "river",
    "domu": "house", "domem": "house", "domy": "houses", "horach": "mountains", "hory": "mountains", "stromy": "trees", "stromu": "tree",
    "kvetiny": "flowers", "kvetina": "flower", "snehulaka": "snowman", "zene": "woman", "muze": "man", "ruce": "hands", "ocima": "eyes",
    "plazi": "beach", "nebi": "sky", "mori": "sea", "more": "sea", "slunci": "sun", "leti": "flying", "startu": "launch",
}


def _build_visual() -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    direct: Dict[str, str] = {}
    entries: List[Tuple[str, str]] = []
    for part in re.split(r"[|\n]+", _VISUAL_WORDS):
        if "=" not in part:
            continue
        cz, en = part.strip().split("=", 1)
        direct.setdefault(fold(cz), en)
        entries.append((fold(cz), en))
    direct.update(_IRREGULAR_EN)
    return direct, entries


_VIS_DIRECT, _VIS_ENTRIES = _build_visual()
_ADJ_ENDINGS = ("y", "a", "e", "i", "ou", "eho", "emu", "em", "ym", "ych", "ymi", "ich", "im", "imi", "iho", "imu")


def _translate_token(tok: str) -> Optional[str]:
    if tok in _VIS_DIRECT:
        return _VIS_DIRECT[tok]
    for cz, en in _VIS_ENTRIES:
        if len(cz) < 3:
            continue
        if word_matches(cz, tok):
            return en
        if cz.endswith(("y", "i")) and len(cz) >= 5 and tok.startswith(cz[:-1]) and tok[len(cz) - 1:] in _ADJ_ENDINGS:
            return en
    return None


def to_english(query: str) -> Optional[str]:
    """
    Anglická podoba dotazu pro obrazovou AI („pes na pláži“ → „dog on beach“), nebo ``None``, když se dotaz
    převést nedá (převedla by se méně než polovina významových slov) nebo je už anglicky.
    """
    toks = query_tokens(query)
    if not toks or len(toks) > 14:
        return None
    spans = {i: (j, en) for i, j, en in reversed(match_coco_spans(query))}
    out: List[str] = []
    known = content = changed = 0
    i = 0
    while i < len(toks):
        pair = " ".join(toks[i : i + 2])
        if pair in _PHRASES:
            out.append(_PHRASES[pair])
            known, content, changed, i = known + 2, content + 2, changed + 1, i + 2
            continue
        tok = toks[i]
        if tok in _FUNCTION_WORDS:
            out.append(_FUNCTION_WORDS[tok])
            i += 1
            continue
        # Přesnější slovo ze slovníčku má přednost před obecnou třídou předmětu (žena → woman, ne person)
        en = _VIS_DIRECT.get(tok)
        step = 1
        if en is None and i in spans:
            j, en = spans[i]
            step = j - i
        if en is None:
            en = _translate_token(tok)
        content += step
        if en is not None:
            known += step
            if en != " ".join(toks[i : i + step]):
                changed += 1
            out.append(en)
        else:
            out.append(tok)
        i += step
    if not changed or not content or known * 2 < content:
        return None
    text = " ".join(out)
    return text if text != " ".join(toks) else None


def name_in_query(name_words: Sequence[str], query_words: Sequence[str]) -> bool:
    """
    Jméno (osoby, vlastního předmětu) je v dotazu — i skloňované: „Pepa“ ↔ „s Pepou“, „Jana Nováková“ ↔ „Janu Novákovou“.
    Dotaz o ≥ 3 znacích může být i začátkem některého slova jména („tom“ → „Tomáš“).
    """
    names = [fold(w) for w in name_words if w]
    words = [fold(w) for w in query_words if w]
    if not names or not words:
        return False
    if all(any(w == n or (len(n) >= 3 and word_matches(n, w)) for w in words) for n in names):
        return True
    joined = " ".join(words)
    return len(joined) >= 3 and any(w.startswith(joined) for w in names)
