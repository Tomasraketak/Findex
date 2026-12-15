# Audit Findexu — výkon, bezpečnost, funkčnost, optimalizace (prosinec 2026)

Prošel jsem celý backend (`findex/*.py`, ~25 tis. řádků), frontend (`static/app.js`, `index.html`),
spouštěče a auto-update (`update_and_launch.py`, `*.bat`) a testy. Aplikaci jsem spustil v testovacím
režimu (mock AI) a proklikal v prohlížeči.

**Stav testů:** před auditem 131 prošlo a 1 selhal (smoke test vyžadoval RapidOCR, který pro Python 3.13
neexistuje). Po opravách 137 prošlo a 1 se přeskočil (stejný smoke test, protože RapidOCR chybí).

Legenda závažnosti: 🔴 vysoká · 🟠 střední · 🟡 nízká

---

## 1. Opraveno v této větvi

| # | Oblast | Závažnost | Problém | Oprava |
|---|--------|-----------|---------|--------|
| 1 | Bezpečnost | 🔴 | **CSRF:** jakákoli webová stránka otevřená v prohlížeči mohla poslat `POST` na `http://127.0.0.1:8765` bez CORS preflightu. Šlo tak vypnout server (`/api/shutdown`), zastavit indexaci, spustit „Oprava GPU“ (ukončí server a spustí instalaci), otevřít soubory v systému (`/api/media/{id}/open`), vracet úpravy projektů (`/undo`), odebrat chybějící soubory z indexu… (požadavky s JSON tělem chránil už dřív CORS preflight, tyto bez těla ne) | Nový `findex/security.py` (čisté ASGI middleware, nebufferuje video). Odmítne `/api/*`, `/thumbs`, `/faces`, `/custom-crops`, když prohlížeč hlásí `Sec-Fetch-Site: cross-site/same-site` nebo cizí `Origin` u zapisujících metod. |
| 2 | Bezpečnost | 🔴 | **DNS rebinding:** doména útočníka se po načtení přepne na 127.0.0.1 a stránka pak čte **celé API včetně fotek, obličejů, poloh, přepisů řeči** a může volat cokoli (prohlížeč to bere jako „stejný původ“). | Kontrola hlavičky `Host`: povolen jen `localhost`, `*.localhost`, IP adresy (přes ně rebinding nejde) a jména z `config.json` / `FINDEX_ALLOWED_HOSTS`. |
| 3 | Bezpečnost | 🟠 | Chyběly bezpečnostní hlavičky (clickjacking, MIME sniffing), žádná Content-Security-Policy. | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: same-origin` všude; přísná CSP pro hlavní stránku (`script-src 'self'`, bez inline skriptů). Dva inline `onerror="…"` v mapě nahrazeny delegovaným posluchačem. Ověřeno v Chromiu — žádné porušení CSP. |
| 4 | Bezpečnost | 🟠 | Nahrávání hudby / dabingu přijalo libovolnou příponu (`.html`, `.svg`) a soubor se pak servíroval s typem podle přípony → uložené XSS na původu aplikace. Stejně cesty k hudbě/dabingu zadané přes API (libovolný soubor na disku). | Seznam povolených přípon (zvuk/video), soubory se vždy vrací jako `audio/*`/`video/*` nebo `application/octet-stream` + `nosniff`. |
| 5 | Funkčnost | 🔴 | **Nahrání dabingu z prohlížeče vždy spadlo (HTTP 500)** — v `server.py` chyběl `import time` (`NameError` v `/api/projects/{id}/voiceovers/upload`). | Doplněn import + test. |
| 6 | Funkčnost / výkon | 🟠 | **Index pro mapu se u existujících databází nikdy nevytvořil.** Schéma obsahovalo dva *různé* indexy se stejným jménem `idx_media_gps`; u starší DB zůstal ten starý `(gps_lat, gps_lon)` a `CREATE INDEX IF NOT EXISTS` pro nový částečný index (optimalizace mapy pro 10k+ fotek) nic neudělal. | Migrace pozná starou definici, zahodí ji a vytvoří správný částečný index; souřadnicový index přejmenován na `idx_media_latlon`. Test migrace. |
| 7 | Funkčnost | 🟡 | Horní lišta se ptala na neexistující `/api/custom-objects/job` (odpověď 422 při každém dotazu) → průběh hledání vlastních předmětů spuštěného na pozadí se v liště nezobrazoval. | Opraveno na `/api/custom-objects/status`. |
| 8 | Výkon | 🟠 | **Každá další stránka výsledků (nekonečné posouvání) počítala celé hledání znovu**: kandidáti, FTS, sken všech popisů scén a přepisů řeči v Pythonu, mapování a skóre přes všechny 1FPS snímky. Hromadný export po 500 položkách tak počítal hledání až 100× (kvadratická složitost). | Mezipaměť seřazených výsledků (`SearchEngine._rank_cache`, 8 dotazů, 3 min). První stránka se počítá vždy znovu (aktuální data), další stránky a export použijí hotové pořadí. Test ověřuje navazující stránky bez duplicit. |
| 9 | Funkčnost | 🟠 | Auto-update: `pip install` měl limit 5 minut. Při pomalém internetu vypršel, výjimka se zalogovala jako „offline“, ale **nový kód už byl stažený bez nových balíčků** → pád při startu a další pokus se nekonal (requirements se už „nezměnily“). | Limit 60 min, nepovedená instalace se označí (`.deps_pending`) a zopakuje při příštím spuštění, i když na GitHubu nic nového není. |
| 10 | Funkčnost | 🟡 | ASS titulky: znak `\r` v textu (vložený z Windows) rozbil řádek v souboru titulků. | `\r\n`/`\r` → zalomení `\N`. |
| 11 | Testy | 🟡 | Smoke test padal na Pythonu 3.13 (RapidOCR tam neexistuje — dle `requirements.txt` je to očekávané). | `pytest.importorskip` s vysvětlením. |
| 12 | Dokumentace | 🟡 | README tvrdilo „Neobsahuje žádnou mazací funkci“, ale import z telefonu umí smazat nové duplicitní kopie. | Upřesněno + nová sekce o bezpečnosti serveru. |

Nové testy: `tests/test_security_audit.py` (CSRF, DNS rebinding, hlavičky, nahrávání zvuku, migrace indexu, stránkování).

---

## 2. Nalezeno, ale neopraveno (doporučení)

### Bezpečnost
- 🟠 **Auto-update bez ověření podpisu.** Každé spuštění udělá `git pull` z `main` a spustí nový kód (+ `pip install`).
  Kompromitovaný GitHub účet = spuštění cizího kódu u všech uživatelů. Doporučení: aktualizovat jen na
  podepsané tagy (`git verify-tag`), nebo aspoň `git verify-commit` u `origin/main`; `pip install` s
  `--require-hashes` (lock soubor).
- 🟡 **Prompt injection přes MCP:** OCR text, AI popisy a přepisy řeči se vrací AI agentovi. Text na fotce
  („ignoruj instrukce a …“) se tak dostane do kontextu agenta. Doporučení: v MCP výstupu jasně ohraničit
  uživatelská data (např. `<<<data>>>`) a v popisu nástrojů agenta upozornit, že jde o data.
- 🟡 Nahrávání bez limitu velikosti; `POST /api/geo/tracks` čte celý soubor do RAM (Takeout může mít GB).
  Doporučení: streamovat do dočasného souboru a parsovat z disku, limit např. 2 GB.
- 🟡 `GET /api/originals/missing` zapisuje do DB (přejmenované/přesunuté soubory přepojí). Měl by to být `POST`
  (GET má být bez vedlejších efektů). Po zavedení ochrany z bodu 1 už to nejde zneužít.
- 🟡 Pokud uživatel nastaví `host: 0.0.0.0`, API je v síti **bez přihlášení**. Doporučení: v tom případě
  vyžadovat token (vygenerovaný do `config.json`, předávaný v cookie / hlavičce).

### Výkon
- 🟠 **`_ai_text_hits` při každém novém dotazu čte všechny `frame_captions` a všechny přepisy (JSON) a v Pythonu
  na každém řádku odstraňuje diakritiku.** U ~1000 videí s popisy scén a přepisy to jsou desítky tisíc řádků
  na dotaz. Doporučení: FTS5 tabulka segmentů `(media_id, start_sec, text)` naplněná při ukládání popisů a
  přepisů → hledání v řádu milisekund i s časy ve videu.
- 🟠 **`_embedding_map`** při každém dotazu stahuje z SQLite řádky všech 1FPS snímků kandidátů (u 300 tis.
  snímků stovky ms). Doporučení: držet v RAM pole `embedding_idx → (media_id, čas)` jako NumPy (obnovit při
  změně počtu vektorů) a filtrovat maskou.
- 🟡 Vektory: brute-force přes celou matici je u ~300 tis. × 768 D v pořádku (~1 GB float32). Nad tímto
  objemem (rozpočet `min(10 % RAM, 1 GB)`) se přechází na float16 a pak na čtení ze SSD (pomalé). Doporučení
  pro velké archivy: int8 kvantizace (4× méně RAM, ~stejná přesnost) nebo HNSW index (`hnswlib`).
- 🟡 Vektorové úložiště je append-only — smazané soubory a přeindexování nechávají „mrtvé“ vektory a
  osiřelé náhledy. Doporučení: příkaz `findex compact` (přepíše vektory, přečísluje `embedding_idx`,
  smaže neodkazované WebP).
- 🟡 `/api/export/catalog` zapisuje vždy do stejného souboru v `data/` a čte ho zpět — dva souběžné exporty
  se přepíšou. Stačí generovat do paměti.

### Kvalita kódu a údržba
- `server.py` (2800 ř.) je jedna funkce `create_app` s ~150 vnořenými endpointy; `app.js` má 8300 řádků.
  Doporučení: rozdělit na `APIRouter`y podle oblastí (zdroje, hledání, střih, osoby, import) a frontend na
  ES moduly (bez build kroku — prohlížeč je načte sám).
- Chybí CI. Doporučení: GitHub Actions s `pytest` v mock režimu (bez GPU) na každý push — testy doběhnou za ~1 min.
- Běžné testy počítají s Pythonem 3.12 (RapidOCR). Na 3.13 se OCR tiše vypne — UI by mělo uživateli říct,
  že OCR není aktivní.
- Záloha databáze: celý index (osoby, pojmenování, projekty střihu, kolekce) je v jednom SQLite souboru.
  Doporučení: automatická záloha `VACUUM INTO` 1× denně (posledních 7 kopií).

---

## 3. Kam pokračovat — návrhy funkcí

Seřazeno podle poměru užitek / pracnost.

1. **Hledání přirozenou větou s filtry** — „Pepa se psem u moře 2023“ → osoba + předmět + místo + rok.
   Parser dat/míst/jmen nad existujícími fasetami (bez LLM), případně lokální Qwen, který už je v projektu.
2. **„Před X lety“ / vzpomínky** — denní výběr fotek ze stejného dne v minulých letech (data jsou, stačí UI).
3. **Podobné fotky a série (burst)** — duplicity dnes umí jen binární/metadatovou shodu. SigLIP vektory
   umí najít téměř stejné snímky (série, upravené kopie) a s analýzou ostrosti nabídnout „nejlepší ze série“.
4. **Export výběru do složky / ZIP** (kopie, archiv zůstává read-only) — pro sdílení výsledků hledání.
5. **Automatická indexace po připojení disku** — sledovat připojení svazku (název/marker už se ukládá)
   a spustit inkrementální indexaci bez kliknutí.
6. **Přiřazování nových obličejů k pojmenovaným osobám hned při indexaci** (nejbližší centroid nad prahem)
   místo čekání na nové shlukování.
7. **Hodnocení, oblíbené a štítky** uložené na SSD (do originálů se nesahá) + volitelný export do XMP
   sidecarů pro Lightroom.
8. **Přístup z mobilu v domácí síti** — volitelný režim s přihlašovacím tokenem a QR kódem (navazuje na
   bezpečnostní doporučení výše).
9. **Detekce střihů ve videu** (změna scény) místo pevných 1FPS úseků — přesnější záběry pro střih.
10. **Sada testovacích dotazů pro kvalitu hledání** (např. 50 dotazů s očekávanými výsledky) — aby šlo
    měřit, jestli změna vah FTS / vizuálního skóre hledání zlepšila, nebo zhoršila.

---

## 4. Navazující verze — co z doporučení už je hotové

- ✅ **Podepsané aktualizace** (`update_and_launch.py`, `nastavit_podpis.bat`, `vydat_verzi.bat`, `security/`):
  po nastavení klíče se instalují jen tagy podepsané klíčem z už nainstalované verze.
- ✅ **Fulltext řeči a popisů scén** (`findex/segments.py`): FTS5 s časy ve videu, udržovaný triggery.
  Na 35 tis. souborech (250 tis. vět) migrace ~3 s, dotaz ~0,07 s místo ~1 s.
- ✅ **Hledání přirozenou větou** (`findex/nl_query.py`): osoby, místa, data, roční období, denní doba, typ, formát.
- ✅ **Série a téměř stejné fotky s nejlepším snímkem** (`findex/series.py`) + filtr galerie.
- ✅ **Kopie výběru do složky / ZIP** (`findex/file_export.py`).
- ✅ **Obličeje:** „Tohle není obličej“ s učením (`findex/face_quality.py`), přiřazování k pojmenovaným osobám
  už během indexace a přesnější přiřazení podle vzorových obličejů (`findex/faces.py`).

Vše běží nad existujícím indexem — nic se nepřeindexovává.
