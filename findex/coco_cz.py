"""
Kompletní 80-třídní mapovací slovník COCO objektů (EN -> CZ) + synonymický vyhledávač
pro české i anglické dotazy bez ohledu na diakritiku.
"""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Set

# Všech 80 standardních COCO tříd (YOLO11 / YOLOv8) -> srozumitelné české označení
COCO_EN_TO_CZ: Dict[str, str] = {
    "person": "osoba",
    "bicycle": "kolo",
    "car": "auto",
    "motorcycle": "motorka",
    "airplane": "letadlo",
    "bus": "autobus",
    "train": "vlak",
    "truck": "nákladní auto",
    "boat": "loď",
    "traffic light": "semafor",
    "fire hydrant": "hydrant",
    "stop sign": "značka stop",
    "parking meter": "parkovací automat",
    "bench": "lavička",
    "bird": "pták",
    "cat": "kočka",
    "dog": "pes",
    "horse": "kůň",
    "sheep": "ovce",
    "cow": "kráva",
    "elephant": "slon",
    "bear": "medvěd",
    "zebra": "zebra",
    "giraffe": "žirafa",
    "backpack": "batoh",
    "umbrella": "deštník",
    "handbag": "kabelka",
    "tie": "kravata",
    "suitcase": "kufr",
    "frisbee": "frisbee",
    "skis": "lyže",
    "snowboard": "snowboard",
    "sports ball": "míč",
    "kite": "drak",
    "baseball bat": "baseballová pálka",
    "baseball glove": "baseballová rukavice",
    "skateboard": "skateboard",
    "surfboard": "surf",
    "tennis racket": "tenisová raketa",
    "bottle": "láhev",
    "wine glass": "sklenice na víno",
    "cup": "hrnek",
    "fork": "vidlička",
    "knife": "nůž",
    "spoon": "lžíce",
    "bowl": "miska",
    "banana": "banán",
    "apple": "jablko",
    "sandwich": "sendvič",
    "orange": "pomeranč",
    "broccoli": "brokolice",
    "carrot": "mrkev",
    "hot dog": "párek v rohlíku",
    "pizza": "pizza",
    "donut": "kobliha",
    "cake": "dort",
    "chair": "židle",
    "couch": "gauč",
    "potted plant": "rostlina",
    "bed": "postel",
    "dining table": "stůl",
    "toilet": "záchod",
    "tv": "televize",
    "laptop": "notebook",
    "mouse": "myš",
    "remote": "ovladač",
    "keyboard": "klávesnice",
    "cell phone": "mobil",
    "microwave": "mikrovlnka",
    "oven": "trouba",
    "toaster": "topinkovač",
    "sink": "dřez",
    "refrigerator": "lednice",
    "book": "kniha",
    "clock": "hodiny",
    "vase": "váza",
    "scissors": "nůžky",
    "teddy bear": "plyšový medvídek",
    "hair drier": "fén",
    "toothbrush": "zubní kartáček",
}

# Doplňkové české a anglické aliasy pro vyhledávání (včetně skloňovaných tvarů a hovorových názvů)
COCO_SEARCH_ALIASES: Dict[str, List[str]] = {
    "person": ["člověk", "lidé", "clovek", "lide", "osoby", "postava", "people"],
    "bicycle": ["bicykl", "jízdní kolo", "bike", "cyklista"],
    "car": ["automobil", "vozidlo", "auta", "vůz", "auto"],
    "motorcycle": ["motocykl", "skútr", "skutr", "moto"],
    "airplane": ["letoun", "plane", "aircraft"],
    "boat": ["člun", "clun", "loďka", "lodka", "jachta", "plachetnice", "ship"],
    "dog": ["pejsek", "štěně", "stene", "psi", "puppy"],
    "cat": ["kočička", "kocicka", "kocour", "kotě", "kote", "kitten"],
    "cell phone": ["telefon", "smartphone", "iphone", "phone", "mobilní telefon"],
    "laptop": ["počítač", "pocitac", "macbook", "computer"],
    "couch": ["pohovka", "sedačka", "sedacka", "sofa"],
    "tv": ["monitor", "obrazovka", "televizor", "television"],
    "cup": ["šálek", "salek", "kelímek", "kelimek", "káva", "kava"],
    "bottle": ["lahev", "flaška", "flaska"],
    "dining table": ["jídelní stůl", "table"],
    "potted plant": ["květina", "kvetina", "kytka", "plant"],
    "cake": ["koláč", "kolac", "zákusek", "zakusek", "narozeniny"],
    "backpack": ["bágl", "bagl", "ruksak"],
    "suitcase": ["zavazadlo", "kufřík"],
    "skis": ["lyžování", "lyzovani", "ski"],
    "sports ball": ["balón", "balon", "fotbal", "ball"],
    "truck": ["kamion", "dodávka", "dodavka"],
    "food": ["jídlo", "jidlo"],
}

# Mapování běžných ISO-2 kódů zemí na české názvy pro offline reverse_geocoder
COUNTRY_CODE_TO_CZ: Dict[str, str] = {
    "CZ": "Česko",
    "SK": "Slovensko",
    "DE": "Německo",
    "AT": "Rakousko",
    "PL": "Polsko",
    "HU": "Maďarsko",
    "HR": "Chorvatsko",
    "SI": "Slovinsko",
    "IT": "Itálie",
    "FR": "Francie",
    "ES": "Španělsko",
    "PT": "Portugalsko",
    "GR": "Řecko",
    "CH": "Švýcarsko",
    "NL": "Nizozemsko",
    "BE": "Belgie",
    "GB": "Velká Británie",
    "IE": "Irsko",
    "DK": "Dánsko",
    "SE": "Švédsko",
    "NO": "Norsko",
    "FI": "Finsko",
    "IS": "Island",
    "US": "USA",
    "CA": "Kanada",
    "MX": "Mexiko",
    "BR": "Brazílie",
    "JP": "Japonsko",
    "KR": "Jižní Korea",
    "TH": "Thajsko",
    "VN": "Vietnam",
    "ID": "Indonésie",
    "AU": "Austrálie",
    "NZ": "Nový Zéland",
    "EG": "Egypt",
    "TR": "Turecko",
    "AE": "Spojené arabské emiráty",
    "BG": "Bulharsko",
    "RO": "Rumunsko",
    "ME": "Černá Hora",
    "CY": "Kypr",
    "MT": "Malta",
}


def strip_diacritics(text: str) -> str:
    """Odstraní diakritiku a převede na malá písmena pro robustní porovnání."""
    norm = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower().strip()


def translate_coco_label(label_en: str) -> str:
    """Přeloží název COCO třídy do češtiny (s bezpečným fallbackem na originál)."""
    key = (label_en or "").strip().lower()
    return COCO_EN_TO_CZ.get(key, key)


def _build_reverse_lookup() -> Dict[str, Set[str]]:
    lookup: Dict[str, Set[str]] = {}
    for en, cz in COCO_EN_TO_CZ.items():
        tokens = {strip_diacritics(en), strip_diacritics(cz)}
        for alias in COCO_SEARCH_ALIASES.get(en, []):
            tokens.add(strip_diacritics(alias))
        for tok in tokens:
            if tok:
                lookup.setdefault(tok, set()).add(en)
    return lookup


_REVERSE_LOOKUP = _build_reverse_lookup()


def match_query_to_coco_labels(query: str) -> List[str]:
    """
    Rozpozná v uživatelském dotazu české nebo anglické názvy COCO předmětů
    (např. ``pes na kole`` -> ``['dog', 'bicycle']``).
    """
    norm_q = strip_diacritics(query)
    if not norm_q:
        return []
    matched: Set[str] = set()
    # Přesná shoda na celý dotaz nebo více slov
    if norm_q in _REVERSE_LOOKUP:
        matched.update(_REVERSE_LOOKUP[norm_q])
    words = [w for w in norm_q.replace(",", " ").replace("+", " ").split() if w]
    for w in words:
        if w in _REVERSE_LOOKUP:
            matched.update(_REVERSE_LOOKUP[w])
    # Dvousegmentové fráze (např. "nakladni auto", "cell phone")
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i + 1]}"
        if bigram in _REVERSE_LOOKUP:
            matched.update(_REVERSE_LOOKUP[bigram])
    return sorted(matched)


def country_name_cz(country_code: Optional[str]) -> str:
    """Převede ISO-2 kód země z reverse_geocoder na český název."""
    if not country_code:
        return ""
    code = country_code.strip().upper()
    return COUNTRY_CODE_TO_CZ.get(code, code)
