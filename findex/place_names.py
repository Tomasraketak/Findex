"""
České názvy měst a krajů → názvy v offline databázi míst (GeoNames).

Databáze zná „Prague“, „Vienna“ nebo „South Moravian“; uživatel píše „Praha“, „Vídeň“, „Jihomoravský kraj“.
Index se kvůli tomu nemění, překládá se až dotaz. Praha a další velká města jsou v databázi rozdělená na čtvrti,
proto se hledá i v názvu kraje.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from findex.czech import fold

# český název → (název města v GeoNames, …)
CITIES: Dict[str, Tuple[str, ...]] = {
    "Praha": ("Prague",), "Plzeň": ("Pilsen",),
    "Vídeň": ("Vienna",), "Štýrský Hradec": ("Graz",), "Linec": ("Linz",), "Solnohrad": ("Salzburg",),
    "Mnichov": ("Munich",), "Berlín": ("Berlin",), "Drážďany": ("Dresden",), "Lipsko": ("Leipzig",),
    "Norimberk": ("Nuernberg", "Nuremberg", "Nurnberg"), "Kolín nad Rýnem": ("Koeln", "Cologne", "Koln"),
    "Řezno": ("Regensburg",), "Pasov": ("Passau",), "Žitava": ("Zittau",), "Hamburk": ("Hamburg",),
    "Frankfurt nad Mohanem": ("Frankfurt am Main",), "Saská Kamenice": ("Chemnitz",), "Budyšín": ("Bautzen",),
    "Varšava": ("Warsaw",), "Krakov": ("Krakow",), "Vratislav": ("Wroclaw",), "Katovice": ("Katowice",),
    "Osvětim": ("Oswiecim",), "Gdaňsk": ("Gdansk",),
    "Budapešť": ("Budapest",), "Bukurešť": ("Bucharest",), "Bělehrad": ("Belgrade",), "Záhřeb": ("Zagreb",),
    "Lublaň": ("Ljubljana",), "Terst": ("Trieste",), "Sofie": ("Sofia",), "Istanbul": ("Istanbul",),
    "Řím": ("Rome",), "Benátky": ("Venice",), "Milán": ("Milano", "Milan"), "Florencie": ("Florence",),
    "Neapol": ("Napoli", "Naples"), "Turín": ("Turin",), "Janov": ("Genoa",), "Vatikán": ("Vatican City",),
    "Paříž": ("Paris",), "Štrasburk": ("Strasbourg",), "Marseille": ("Marseille",),
    "Londýn": ("London",), "Edinburgh": ("Edinburgh",), "Dublin": ("Dublin",),
    "Brusel": ("Brussels",), "Bruggy": ("Brugge",), "Lucemburk": ("Luxembourg",), "Haag": ("The Hague",),
    "Kodaň": ("Copenhagen",), "Stockholm": ("Stockholm",), "Helsinky": ("Helsinki",), "Oslo": ("Oslo",),
    "Curych": ("Zuerich", "Zurich"), "Ženeva": ("Geneve", "Geneva"), "Basilej": ("Basel",),
    "Lisabon": ("Lisbon",), "Barcelona": ("Barcelona",), "Sevilla": ("Sevilla",), "Atény": ("Athens",),
    "Soluň": ("Thessaloniki",), "Moskva": ("Moscow",), "Petrohrad": ("Saint Petersburg",), "Kyjev": ("Kiev", "Kyiv"),
    "Lvov": ("L'viv", "Lviv"), "Káhira": ("Cairo",), "Jeruzalém": ("Jerusalem",), "Peking": ("Beijing",),
    "Šanghaj": ("Shanghai",), "Tokio": ("Tokyo",), "Soul": ("Seoul",), "Singapur": ("Singapore",),
    "New York": ("New York City",),
}
# český kraj → admin1 v GeoNames
REGIONS: Dict[str, Tuple[str, ...]] = {
    "Praha": ("Praha", "Hlavni mesto Praha"), "Středočeský kraj": ("Central Bohemia",),
    "Jihočeský kraj": ("Jihocesky", "South Bohemian"), "Plzeňský kraj": ("Plzensky", "Pilsen"),
    "Karlovarský kraj": ("Karlovarsky", "Karlovy Vary"), "Ústecký kraj": ("Ustecky", "Usti nad Labem"),
    "Liberecký kraj": ("Liberecky", "Liberec"), "Královéhradecký kraj": ("Kralovehradecky", "Hradec Kralove"),
    "Pardubický kraj": ("Pardubicky", "Pardubice"), "Vysočina": ("Vysocina",),
    "Jihomoravský kraj": ("South Moravian",), "Olomoucký kraj": ("Olomoucky", "Olomouc"),
    "Zlínský kraj": ("Zlin", "Zlinsky"), "Moravskoslezský kraj": ("Moravskoslezsky", "Moravian-Silesian"),
    "Vídeň": ("Vienna",), "Berlín": ("Berlin",), "Budapešť": ("Budapest",), "Lombardie": ("Lombardy",),
    "Toskánsko": ("Tuscany",), "Bavorsko": ("Bavaria",), "Sasko": ("Saxony",), "Tyrolsko": ("Tyrol",),
    "Istrie": ("Istarska", "Istria"),
}

_CITY_ALT = {fold(k): tuple(fold(x) for x in v) for k, v in CITIES.items()}
_REGION_ALT = {fold(k): tuple(fold(x) for x in v) for k, v in REGIONS.items()}
_CITY_CZ = {fold(x): k for k, v in CITIES.items() for x in v}
_REGION_CZ = {fold(x): k for k, v in REGIONS.items() for x in v}


def czech_city(name: str) -> str:
    """„Prague“ → „Praha“; neznámé jméno zůstane."""
    return _CITY_CZ.get(fold(name), name)


def czech_region(name: str) -> str:
    return _REGION_CZ.get(fold(name), "")


def location_clause(location: str, alias: str = "m") -> Tuple[str, List[str]]:
    """SQL podmínka na místo: město (i část názvu), stát, nebo celý kraj; „Město, Stát“ hledá obojí zároveň."""
    p = f"{alias}." if alias else ""
    loc = (location or "").strip()
    if "," in loc:
        city, country = (fold(x.strip()) for x in loc.split(",", 1))
        parts, params = [], []
        if city:
            sql, vals = _city_sql(city, p)
            parts.append(sql)
            params += vals
        if country:
            parts.append(f"fold({p}country) LIKE ?")
            params.append(f"%{country}%")
        return (" AND ".join(parts) or "1 = 1"), params
    key = fold(loc)
    sql, params = _city_sql(key, p)
    return f"({sql} OR fold({p}country) LIKE ?)", [*params, f"%{key}%"]


def _city_sql(key: str, p: str) -> Tuple[str, List[str]]:
    likes = [f"%{key}%", *_CITY_ALT.get(key, ())]
    regions = list(_REGION_ALT.get(key, ()))
    sql = [f"fold({p}city) LIKE ?"] * len(likes) + [f"fold({p}admin1) = ?"] * len(regions)
    return "(" + " OR ".join(sql) + ")", [*likes, *regions]


def place_labels(city: str, region: str, country: str) -> List[str]:
    """Popisky, pod kterými se soubor nabízí: „Karlin, Česko“, a u měst rozdělených na čtvrti i „Praha, Česko“."""
    city, country = (city or "").strip(), (country or "").strip()
    names = [czech_city(city)] if city else []
    whole = czech_region(region or "")
    if whole in CITIES and whole not in names:
        names.append(whole)
    return [f"{n}, {country}" if country else n for n in names]
