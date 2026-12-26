# 🔍 Findex — Lokální offline AI vyhledávač fotek a videí

**Findex** je 100 % lokální a offline Python aplikace pro indexaci a okamžité vyhledávání velkých archivů fotek a videí (vyzkoušeno se 150 000 položkami) uložených na externím USB plotnovém HDD.

Veškerá indexovaná data (SQLite + FTS5 databáze, normalizované `float16` embeddingy, offline WebP náhledy a výřezy obličejů) jsou uložena na **interním SSD**, takže plné vyhledávání, filtrování podle osob a předmětů i prohlížení duplicit funguje **okamžitě i při odpojeném externím disku**.

> **🔒 Originály Findex jen čte.** Na disku něco změní jen dvě akce, které sami potvrdíte: [sloučení duplicit](#-sloučení-duplicit-jeden-soubor-ve-všech-složkách) (stejné kopie začnou sdílet jedna data, ve složkách zůstanou všechny) a smazání **nových kopií** po importu, které jsou obsahem shodné s už existujícím souborem (do Koše).

---

## 📖 Jak Findex používat

Stejný návod máte přímo ve Findexu: tlačítko **?** v horní liště nebo klávesa `?`. Jde v něm hledat a otevře se
rovnou u části, ve které právě jste.

**1. První spuštění.** Nainstalujte ho [jedním příkazem](#-instalace-a-auto-update-zástupce-na-ploše-jedním-cmd-příkazem),
otevřete ikonou na ploše, klikněte na stav disku vpravo nahoře → **Přidat složku nebo disk…** a potom **Indexovat →
Spustit indexaci**. Hledat jde hned, jak se objeví první fotky. Příště indexujte jen po přidání nových souborů.

**2. Hledání.** Pište normální větou. Skloňování ani chybějící háčky nevadí.

| Chci najít | Napíšu |
|---|---|
| co je na fotce | `západ slunce nad mořem`, `červené auto`, `pes a kočka` |
| osobu, místo a čas | `Pepa se psem u moře v létě 2023`, `videa z Prahy loni večer` |
| text na fotce nebo větu z videa | slovo z cedule, kus věty |
| podle složky nebo názvu souboru | `daidalos zážeh` |

Pod hledáním je vidět, co Findex z věty pochopil; **Hledat doslova** to vypne. Zúžit výsledky jde filtry vlevo.
Stejnou fotku nebo video ve více složkách Findex ve vyhledávání, na mapě i v albech zobrazí jen jednou (všechny kopie zůstávají v záložce **Duplicity**).

**3. Lidé a vlastní věci.** V záložce **Lidé** osobu pojmenujte, rozdělenou osobu spojte přes **Sloučit**. Vlastní věc
označíte v detailu fotky klávesou `M`; nejisté nálezy potvrdíte v **Moje předměty → Rychlá kontrola**.

**4. Mapa.** Vyberte rok, skočte na místo přes **Najít místo** (česky, třeba „Vídeň“), **Trasa** spojí fotky podle času.
Klikněte na shluk a **Zobrazit v galerii** otevře přesně ty fotky.

**Screenshoty a přijaté fotky.** Ve filtru **Původ souboru** odškrtněte, co nechcete vidět (snímky obrazovky,
WhatsApp, Instagram, stažené), nebo klikněte na **jen** a zobrazte právě to. Volba se pamatuje. Na **Mapě** se tyto
soubory neukazují, dokud nezapnete **I přijaté a screenshoty**. Původ se pozná podle názvu, složky a foťáku v EXIF,
takže fotka od někoho jiného, která si údaje o foťáku ponechala, se počítá jako vyfocená (skryjete ji přes
**Zařízení**).

**5. Střih videa.**
1. V galerii přepněte na **Záběry z videí** a klikněte na **+**. Přesný úsek vyberete v přehrávači: `I` začátek, `O` konec, `P` přidat.
2. V záložce **Střih** zvolte formát (9:16 Reels, 16:9 YouTube) a seřaďte záběry.
3. Na časové ose táhněte za okraj záběru (zkrácení) nebo za text (posun). `S` rozdělí, `D` zdvojí, `Delete` odebere.
4. Přidejte přechody, efekty, hudbu, dabing a texty. **Střih do rytmu** zarovná střihy na doby.
5. Projděte upozornění nad renderem a klikněte na **Vyrenderovat finální MP4**, nebo exportujte do Premiere / DaVinci.

Každou změnu vrátí `Ctrl+Z`. **Kopie** založí druhou verzi střihu na zkoušení.

**6. Práce s AI.** Findex se k nalezeným AI aplikacím připojí sám při startu. Restartujte AI aplikaci a řekněte jí třeba: „Sestav 30s Reels ze
startu rakety, jen ostré záběry, a vyrenderuj ho.“ Snímky a popisy, které si AI vyžádá, odcházejí do služby, kterou
používáte; všechno ostatní zůstává v počítači.

**YouTube a zvuk z videa.** **YouTube / zvuk** v horní liště stáhne z odkazu video (MP4, MOV, MKV, WebM), nebo jen zvuk.
Zvuk z videa v archivu vytáhnete v jeho detailu přes **Vytáhnout zvuk** (MP3, M4A, AAC, WAV, FLAC, OGG, Opus), i jen z úseku. Soubory se
ukládají do zvolené složky (napoprvé *Stažené soubory/Findex*), nikdy do archivu. Stahování je jediná z těchto funkcí,
která potřebuje internet. Když přestane fungovat, YouTube nejspíš něco změnil:
`.venv\Scripts\pip install -U "yt-dlp[default,deno]"` a restart Findexu.

**7. Starší archiv.** Po aktualizaci otevřete **Indexovat → Vylepšit starší soubory**. Přečte znovu české nápisy, přeměří
ostrost fotek a přepíše řeč. Nová indexace není potřeba. Přesnější hledání obličejů a předmětů platí pro nově
indexované soubory.

| Klávesa | Kde | Co dělá |
|---|---|---|
| `?` · `/` | všude | nápověda · skok do hledání |
| `←` `→` | detail · Střih | předchozí a další · posun o 0,1 s (se Shiftem o 1 s) |
| `Mezerník` | přehrávač, Střih | přehrát / zastavit |
| `I` `O` `P` | přehrávač | začátek, konec, přidat do střihu |
| `M` · `K` | detail | označit předmět · přidat do alba |
| `S` `D` `Delete` | Střih | rozdělit, zdvojit, odebrat záběr |
| `,` `.` · `Home` `End` | Střih | o snímek zpět / vpřed · začátek / konec |
| `Ctrl+Z` `Ctrl+Y` | Střih | zpět / znovu |

**Když něco nefunguje:** pomalá indexace → okno **Indexovat** ukáže, zda běží grafická karta (**Opravit automaticky**).
Neotevře se originál → disk je odpojený. Prázdná mapa → fotky nemají polohu, viz
[Když fotkám chybí poloha](#-když-fotkám-chybí-poloha).
Jiná chyba → **Export diagnostiky** v okně složek.

---

## ⚡ Cílový hardware & výkonnostní optimalizace

- **GPU: NVIDIA RTX 5060 Ti (12 GB VRAM, Blackwell)**
  - PyTorch s podporou **CUDA 12.8+** (`torch.amp.autocast` BF16/FP16) + `onnxruntime-gpu` s řízeným `gpu_mem_limit`.
  - Hlídání rozpočtu VRAM (`vram_budget_gb: 9.5`), automatické zmenšení dávky při CUDA OOM a volitelný fázový režim (`--phased`) s průběžným uvolňováním cache.
- **CPU: AMD Ryzen 7 9700X (8 jader / 16 vláken)**
  - Paralelní dekódování obrázků (`Pillow` + `pillow-heif` pro HEIC/HEIF), tvorba 360px WebP náhledů, extrakce EXIF/metadat, offline geocoding (`reverse_geocoder` v režimu `mode=1`) a `RapidOCR` běží na CPU, zatímco GPU počítá AI inferenci.
- **Rychlost bez ztráty kvality**
  - Videa: další video se začne dekódovat (NVDEC) hned, jak je to aktuální celé přečtené — grafika mezi
    videi nečeká. Disk přitom nikdy nečte dva soubory naráz.
  - Náhledy, ostrost a OCR klíčových snímků běží v poolu CPU vláken mimo GPU vlákno; modely i výsledky
    jsou stejné jako dřív.
  - Hledání: vektory se po startu načtou do RAM jako float32 matice (max. 10 % RAM a 3 GB na úložiště,
    nastavitelné `FINDEX_VECTOR_RAM_MB`). Podobnost se počítá jedním násobením přes všechna jádra —
    ~16× rychleji než čtení ze SSD a se stejnými výsledky. SQLite má větší cache a memory-mapping.
  - Náhled střihu: NVENC na RTX, jinak paralelní kódování úseků na více jádrech.
- **Externí USB plotnový HDD**
  - Producer-consumer pipeline: **1 sekvenční čtecí vlákno** do omezené fronty v RAM → žádné agresivní náhodné seeky po plotně.
  - Odolnost vůči změně písmene disku ve Windows: ukládají se výhradně relativní cesty (`2024/Dovolena/IMG_001.jpg`) a připojený disk lze identifikovat přes název svazku (`archive_volume_label`) nebo read-only značkovací soubor (`archive_marker_file`).

---

## 🧠 AI Pipeline

1. **Sémantické vyhledávání (CZ i EN):** `google/siglip2-base-patch16-256` (konfigurovatelné v `config.json`) v BF16/FP16 na GPU.
2. **Indexace videí přesně na 1 FPS:** Streamování přes `ffmpeg` pipe (HW CUVID s automatickým SW fallbackem a `PyAV` zálohou) bez dočasných souborů. Každý 1FPS snímek projde SigLIP 2, YOLO i InsightFace. Po sobě jdoucí téměř totožné snímky (`cos_sim > 0.96`) sdílejí jeden WebP náhled scény pro úsporu SSD. Při hledání se souvislé sekundy seskupují do časových úseků (např. `00:14 – 00:22`).
3. **Detekce předmětů a objektů:** `YOLO11m` (`ultralytics`) na GPU s kompletním 80-třídním slovníkem COCO **EN → CZ** (`pes`, `kočka`, `kolo`, `auto`, `loď`, `mobil`, `notebook`…).
4. **Rozpoznávání a shlukování osob:** `insightface` (`buffalo_l` na `onnxruntime-gpu`, 512D embeddingy + 160px WebP výřezy) a paměťově úsporný dvoufázový kosinový DBSCAN (zachovává pojmenované osoby, umožňuje v UI přejmenování, sloučení dvou shluků i skrytí šumu).
5. **OCR & EXIF / offline lokace:** `rapidocr-onnxruntime` s latinkovým modelem (čte i ě, š, č, ř, ž) → SQLite FTS5 (`remove_diacritics 2`), `Pillow` + `pillow-heif`, `ffprobe`, offline `reverse_geocoder`.
6. **Popisy fotek a videí (česky):** `Qwen/Qwen3-VL-2B-Instruct` popíše, co je na fotce, co se děje v jednotlivých scénách videa, a napíše celkové shrnutí videa. Popisy jdou vyhledávat.
7. **Přepis mluveného slova:** `openai/whisper-large-v3-turbo` s časy jednotlivých vět (filtr halucinací na tichu a hudbě). Hledání v řeči skočí přímo na správné místo videa.
8. **Vlastní předměty:** SigLIP 2 + `facebook/dinov2-base` (rozezná konkrétní kus, ne jen druh věci) a klasifikátor, který se učí z každého Ano/Ne.
9. **Detekce duplicitních fotek a videí (jen čte):** Identická velikost + klíčová EXIF metadata (`DateTimeOriginal`, rozlišení, fotoaparát) + volitelný částečný BLAKE2b hash (první + poslední 64 KB) s jasným rozlišením *„100% binární kopie (velikost + metadata + hash)“* vs. *„Shoda velikosti a metadat“* a exportem do `.csv` / `.txt`.
   **Úspora pevnými odkazy (jen kontrola):** v záložce Duplicity tlačítko *Zkontrolovat úsporu* (nebo `findex hardlink-check`) zjistí formát disku (NTFS / APFS / ext4 pevné odkazy umí, FAT32 / exFAT ne), které kopie už jsou propojené pevným odkazem (sdílí data, místo navíc nezabírají) a kolik místa by se uvolnilo, kdyby každá 100% kopie na stejném disku byla jeden soubor viditelný ve více složkách. Čte jen metadata souborů — nic nepropojuje ani nemění. Samotné sloučení viz [Sloučení duplicit](#-sloučení-duplicit-jeden-soubor-ve-všech-složkách).

---

## ⚡ Instalace a Auto-Update zástupce na Ploše jedním CMD příkazem

Otevřete **Příkazový řádek (CMD)** a vložte tento jediný příkaz — stáhne nebo zaktualizuje Findex z GitHubu, nainstaluje prostředí (`.venv` + **PyTorch CUDA 12.8+** pro RTX 5060 Ti + `onnxruntime-gpu`), **vytvoří na Ploše zástupce `Findex` (který se při každém spuštění automaticky aktualizuje z GitHubu a otevře aplikaci)** a rovnou Findex spustí:

```cmd
cd /d "%USERPROFILE%" && (if exist "Findex\.git" (cd /d "Findex" && git pull origin main) else (git clone https://github.com/Tomasraketak/Findex.git && cd /d "Findex")) && call setup.bat
```

### Jen vytvoření / obnovení auto-update zástupce na Ploše (CMD)

Pokud už repozitář `Findex` máte stažený a nainstalovaný v `%USERPROFILE%\Findex` a chcete pouze vytvořit nebo obnovit aktualizující a spouštěcí zástupce `Findex` na Ploše:

```cmd
cd /d "%USERPROFILE%\Findex" && git pull origin main && (if exist ".venv\Scripts\python.exe" (".\.venv\Scripts\python.exe" generate_icon.py && ".\.venv\Scripts\python.exe" create_shortcut.py) else (python generate_icon.py && python create_shortcut.py))
```

> **Pokud máte Findex v jiné složce** (např. `C:\Projekty\Findex`), stačí nahradit `%USERPROFILE%\Findex` vaší cestou:
> ```cmd
> cd /d "C:\Projekty\Findex" && git pull origin main && call setup.bat
> ```

### Co auto-update zástupce `Findex` na Ploše dělá při každém kliknutí?
1. Tiše zkontroluje novou verzi na větvi `main` na GitHubu (pokud jste **offline**, krok okamžitě přeskočí a pokračuje bez zdržení).
2. Pokud je k dispozici aktualizace, stáhne ji (`git pull --ff-only`) a při změně `requirements.txt` automaticky doinstaluje nové balíčky do `.venv`.
3. Spustí lokální FastAPI server Findex a automaticky otevře webové rozhraní v prohlížeči (`http://127.0.0.1:8765`).

### Ruční instalace (Linux / macOS / vlastní venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
# Pro NVIDIA RTX 5060 Ti (Blackwell) s CUDA 12.8+:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps -e .
findex check-env
```

---

## 🖱️ Nejjednodušší použití — vše ve webovém rozhraní

1. Spusťte Findex zástupcem na Ploše (otevře se v prohlížeči na `http://127.0.0.1:8765`).
2. Klikněte na odznak HDD v horní liště → **Přidat složku nebo disk…**, vyberte složku s fotkami a pojmenujte ji
   (např. „Rakety“, „Mobil“, „Starý disk“). Název svazku se uloží sám, takže nevadí, když disk příště dostane jiné písmeno.
3. Klikněte na **Indexovat** → **Spustit indexaci**. Průběh, zbývající čas a aktuální soubor vidíte v okně
   i v horní liště; okno můžete zavřít a indexaci kdykoli **Zastavit** — příště naváže tam, kde skončila.
4. Po připojení nového disku nebo přidání fotek stačí znovu kliknout na **Indexovat** — zpracují se jen nové a změněné soubory.

## 📁 Více složek a disků

- Zdrojů může být libovolně mnoho — každý má vlastní **název (alias)**. Spravují se kliknutím na odznak v horní liště.
- V galerii se pak dá filtrovat podle zdroje (štítky **Zdroj** vlevo); v okně **Indexovat** zaškrtnete, které zdroje zpracovat.
- **Index je trvalý** (databáze na SSD vedle `config.json`). Po vypnutí programu nebo restartu počítače se nic neindexuje
  znovu — jen nové a změněné soubory. Přesunuté či přejmenované soubory se jen přepojí, posun času o hodinu
  (letní čas, disky FAT/exFAT) se nepovažuje za změnu. Odpojený disk zůstává v indexu a dá se dál prohledávat.
- **Cesta k souboru pomáhá hledat:** do fulltextu jde alias zdroje, všechny názvy složek i název souboru, takže
  `daidalos zážeh` najde fotky z `rakety/daidalos/motor/zážeh 1/` (bez diakritiky i v jiném pádu, třeba „motoru“).
  Složky se předávají i AI popisům jako nápověda. V detailu fotky je cesta klikací — kliknutím na složku zobrazíte vše v ní.

## 🔗 Sloučení duplicit: jeden soubor ve všech složkách

Stejná fotka ve třech složkách zabírá místo třikrát. Po sloučení je na disku fyzicky **jen jednou** a ze všech tří
složek se otevře jako dřív. Windows to umí samy (pevné odkazy, hard links).

1. Záložka **Duplicity → Najít, co jde sloučit**. Findex projde fotky, videa i RAW ve svých složkách. Zatím jen čte.
2. Ukáže, kolik souborů jde sloučit a kolik místa se uvolní. Teprve po potvrzení začne slučovat.
3. Před každým sloučením porovná **celý obsah** obou souborů. Když se liší byť jen v jednom bajtu nebo se soubor
   mezitím změnil, nechá ho být. Nejdřív vytvoří nový odkaz a teprve jím kopii nahradí;
   na ponechaná data se přitom vůbec nezapisuje.
4. Nakonec projde všechny dotčené cesty a napíše, jestli některý soubor nechybí. Seznam všeho, co se sloučilo, je v `<datová složka>/protokoly/propojeni-….csv`.

**Když se disk během slučování odpojí** nebo vypadne proud, nic se neztratí: ponechaná data se před nahrazením kopie
vynuceně zapíšou až na disk a rozdělaný soubor je poznamenaný na SSD. Findex hned přestane. Disk připojte (klidně pod
jiným písmenem) a klikněte znovu na **Najít, co jde sloučit**: nejdřív se zkontroluje přerušená práce a případně
chybějící soubor se vrátí na místo. Schválně ale disk neodpojujte, samotný disk to může poškodit.

**Co je dobré vědět**
- Sloučené soubory jsou **jeden soubor na více místech**. Když ho některý program přepíše na místě, změní se ve všech
  složkách. Kdo chce upravenou verzi vedle původní, ať ji uloží pod jiným názvem.
- Smazání v jedné složce ostatní nechá. Místo se uvolní, až když smažete poslední.
- Datum změny a práva mají společné; zůstanou ty z nejstarší kopie.
- Funguje jen v rámci **jednoho disku (oddílu) s NTFS**. exFAT a FAT32, které mívají externí disky a karty z výroby,
  pevné odkazy neumí a Findex to napíše.
- Při kopírování na jiný disk se z odkazů stanou zase samostatné soubory. Sloučení **není záloha**.

---

## 📷 Import z fotoaparátu Sony (A6300 a podobné)

Tlačítko **Import** v horní liště → **Fotoaparát Sony**.

1. Vložte kartu do čtečky. Nebo připojte foťák kabelem a v jeho menu nastavte **USB Connection → Mass Storage**.
2. Vyberte kartu. Findex ji projde celou a ukáže, co kde je:

   | Složka na kartě | Co v ní je |
   |---|---|
   | `DCIM/100MSDCF` | fotky JPG a RAW (ARW) |
   | `PRIVATE/M4ROOT/CLIP` | videa XAVC S (4K / Full HD, `C0001.MP4`) |
   | `PRIVATE/AVCHD/BDMV/STREAM` | videa AVCHD (`00000.MTS`) |
   | `MP_ROOT` | videa MP4 |

   Miniatury (`THMBNL`), zmenšené kopie videí (`SUB`) a soubory databáze foťáku vynechá.
3. Vyberte, kam kopírovat, a potvrďte. Z karty se jen čte, nic se na ní nemaže.

Co už na cílovém disku je, se přeskočí stejně jako u telefonu. Foťák po čase čísluje znovu od začátku; soubor se
stejným názvem a jiným obsahem se uloží vedle, nic se nepřepíše. **RAW soubory se zkopírují, ale Findex je zatím
nezobrazuje ani v nich nehledá.**

---

## 🛸 Import z dronu DJI (Mini 2 SE a podobné)

Tlačítko **Import** v horní liště → **Dron DJI (Mini 2 SE…)**.

1. **Z microSD karty:** vyjměte kartu z dronu a vložte ji do čtečky v počítači (nejrychlejší a šetří baterii dronu).
   **Nebo přímo z dronu:** zapněte dron (s vloženou baterií a SD kartou) a připojte ho datovým **USB-C kabelem** — v počítači se objeví jako vyměnitelný disk.
2. Vyberte kartu nebo dron. Findex rozpozná kartu DJI automaticky (i když vyberete podsložku `DCIM/100MEDIA`) a ukáže, co na ní je:

   | Složka na kartě | Co v ní je |
   |---|---|
   | `DCIM/100MEDIA` (příp. `101MEDIA`, `DJI_001`) | fotky JPG i RAW (`.DNG`), videa `.MP4` / `.MOV` a telemetrie `.SRT` |
   | `DCIM/PANORAMA`, `DCIM/HYPERLAPSE` | jednotlivé snímky pro složení (předem nezaškrtnuté, jde je jedním klikem vybrat) |

   Miniatury a logy v `MISC/` (`MISC/THM`, `IDX`, `LOG`, `GIS`) i náhledové `.LRF` / `.THM` soubory automaticky vynechá.
3. Vyberte cílovou složku na disku a klikněte na **Kopírovat**. Z karty se jen čte, nic se na ní nemaže.
   - K videím, která mají vedle sebe soubor **`.SRT`** (Video Subtitles v DJI Fly), ho Findex zkopíruje automaticky se stejným názvem (i při přejmenování po naformátování karty, např. `DJI_0001_1.MP4` + `DJI_0001_1.SRT`), takže se videa při indexaci objeví i na **Mapě**.
   - Po dokončení kopírování Findex ukáže, že kartu nebo dron můžete odpojit (a vypnout), cílovou složku případně přidá jako zdroj a nové fotky a videa rovnou zaindexuje.
   - Historie importů platí pro kartu ve čtečce i přímo v dronu stejně, takže už zkopírované soubory se příště přeskočí. **RAW (`.DNG`) soubory se bezpečně zkopírují, v galerii ale Findex ukazuje JPG a videa.**

---

## 📱 Import z telefonu (kabelem)

Tlačítko **Import** v horní liště → **Telefon** (nebo *Importovat z telefonu nebo foťáku…* v okně se složkami a disky).

1. Připojte telefon kabelem a odemkněte ho. **Android:** v oznámení „Nabíjení přes USB“ zvolte **Přenos souborů**.
   **iPhone:** potvrďte **Důvěřovat**.
2. Findex telefon najde (Windows ho vidí stejně jako Průzkumník) — klikněte na úložiště, obvykle **Interní úložiště**.
   Paměťovou kartu nebo telefon připojený jako disk vyberete stejně, případně přes *Vybrat složku ručně*.
3. Findex projde celé úložiště a ukáže, kolik je v něm fotek a videí a v jakých složkách (Fotoaparát, WhatsApp,
   Snímky obrazovky…). Vynechá miniatury, koš telefonu (`.trashed`) a data aplikací. Složky jde odškrtnout.
4. Vyberte, **kam kopírovat** (složka na PC nebo na externím disku), a uspořádání: *podle data* (`2025/2025-08`) nebo
   *složky jako v telefonu*.
5. **Kopírovat.** Fotky a videa **v telefonu zůstanou** — Findex z telefonu jen čte, nic v něm nemaže ani nepřesouvá.
   Soubor se v cílové složce objeví až celý zkopírovaný (nedokončené kopie zůstávají ve skryté dočasné složce).
6. Jakmile se objeví **„Hotovo — telefon můžete odpojit“**, je hotovo. Nové soubory se samy zaindexují
   (cílová složka se přidá jako zdroj, pokud ještě není).

**Duplicity**
- Se zapnutou volbou *Nekopírovat to, co už na cílovém disku je* (výchozí) se každý soubor porovná s **celým cílovým
  diskem** — nejdřív velikost, pak obsah. Shodný soubor se nezkopíruje. Soubory, které už jednou z telefonu přišly,
  Findex pozná podle historie importů a ani je z telefonu nepřenáší. Když je stejná fotka v telefonu dvakrát
  (třeba ve Fotoaparátu i ve WhatsAppu), zůstane ta z Fotoaparátu.
- Po kopírování Findex nové soubory ještě jednou porovná s celým diskem. Případné duplicity (např. když byla volba
  vypnutá) jen **nabídne** — nic se nesmaže samo. Smazat jde vždy jen **novou kopii**; před smazáním se znovu ověří, že
  původní soubor existuje a je stejný. Ve Windows jdou smazané soubory do Koše.
- **Pokračování po přerušení:** každý hotový soubor se hned zapíše do databáze, takže odpojený kabel, zastavení,
  pád nebo zavření Findexu nic nezničí. Po dalším připojení telefonu okno ukáže **Minulý import se nedokončil**
  (kolik je hotovo a kolik zbývá) a tlačítko **Pokračovat v importu** obnoví stejný cíl, uspořádání i vybrané
  složky. Už zkopírované soubory se přeskočí bez přenášení (i když je vypnuté přeskakování duplicit), rozkopírovaný
  soubor se po restartu z dočasné složky uklidí a zkopíruje znovu celý.

**Doplnit jen polohy**
- **Odpojil se telefon?** Import počká (až 12 hodin) a po připojení sám pokračuje. Počítač během importu neusne.
- **Chybí fotky?** Po načtení telefonu se podívejte na *Podle měsíců*. V části *Chybí vám konkrétní fotka?* zadejte název
  souboru a Findex řekne, co se s ním stalo. Fotky, které na disku jsou ve složce mimo Findex, jde přidat tlačítkem.
- Fotky už v archivu máte, ale bez polohy, a originály jsou ještě v telefonu? Po načtení telefonu se nad výběrem složek
  ukáže **Doplnit jen polohy**. Findex najde originály podle názvu a času, přečte z nich polohu a zapíše ji do své databáze.
  Na disk nic nekopíruje a soubory na disku ani v telefonu nemění.
- Shodu ověřuje i podle vzhledu, takže se nespletou dvě různé fotky se stejným názvem. Videa jsou volitelná (čtou se celá).
- Přerušené doplňování příště naváže. Ručně zadanou polohu nepřepíše.

## 📍 Když fotkám chybí poloha

Okno **Indexovat → Poloha → Proč některé soubory polohu nemají** ukáže příčiny a u každého telefonu, kolik jeho fotek
polohu má. Co s tím:

| Příčina | Co pomůže |
|---|---|
| Pole pro polohu je prázdné | Kopii mohla vymazat jiná aplikace. Připojte telefon a zvolte **Doplnit jen polohy**. |
| Uložené bez souřadnic | Ve fotoaparátu telefonu zapněte ukládání polohy (Nastavení fotoaparátu) a povolte mu přesnou polohu. |
| WhatsApp, Messenger | Pokud je v archivu i originál, kopie polohu převezme sama. |
| V souboru není nic | Naimportujte časovou osu Google nebo trasu GPX, případně polohu zadejte ručně. |

Fotoaparáty bez GPS (třeba Sony ILCE-6300) dostanou aspoň odhad podle telefonu, trasy, téhož dne nebo ostatních snímků ze
složky. Přehled ukazuje i roky, kde polohy chybí (pomůže starší historie polohy Google), a **největší složky bez polohy**,
kterým ji nastavíte najednou.

Po aktualizaci Findex sám znovu projde hlavičky souborů bez polohy (disk musí být připojený). Nic se nepřeindexovává.

## ✂️ Střih videa — hledání záběrů a export do Premiere / DaVinci

- **Záběry z videí:** v Galerii přepněte nad výsledky na **Záběry z videí**. Místo celých souborů uvidíte
  jednotlivé úseky, které odpovídají hledání (např. „start rakety“, „západ slunce“, jméno osoby), včetně
  okraje ±1–2 s. Po najetí myší se úsek rovnou přehraje.
- **Filtry pro střih** (vlevo „Video pro střih“): délka, orientace (na šířku / na výšku pro Reels), rozlišení
  (Full HD, 4K) a snímková frekvence (50+ fps pro zpomalené záběry).
- **Podobné záběry:** v přehrávači tlačítko **Podobné** (klávesa `S`) najde vizuálně podobná místa v celém
  archivu — hodí se na B-roll nebo když hledáte další záběr „stejného typu“.
- **Přesný začátek a konec:** v přehrávači klávesy `I` (začátek) a `O` (konec), `P` přidá záběr do střihu.
  Na kartě ve výsledcích stačí kliknout na **+**.
- **Záložka Střih:** záběry seřazené za sebou (přetažením nebo šipkami), úprava časů, poznámky a přehrání
  celého sestřihu jako hrubého střihu. Projektů může být víc.
- **Přehrávací hlava na časové ose:** svislá čára ukazuje, kde v sestřihu právě jste. Tažením po pravítku s časy
  nebo posuvníkem pod náhledem se plynule posouváte po celém sestřihu. Mezerník přehraje / zastaví, šipky ←/→
  posunou o 0,1 s (se Shiftem o 1 s).
- **Export:** *Premiere Pro / DaVinci Resolve (XML)* — časová osa se záběry za sebou, odkazuje přímo na
  originály (Premiere: Soubor → Importovat, DaVinci: File → Import → Timeline). Dále *seznam záběrů (CSV)*
  a *Vyřezat záběry do složky* (ffmpeg; rychle bez ztráty kvality, nebo přesně na snímek). Do složek
  archivu se nikdy nezapisuje.

## 🎬 Střih s AI — kvalita záběrů, hudba, titulky, kolekce

Po indexaci Findex na pozadí **analyzuje každé video** (5 snímků/s + zvuk). Běží souběžně s AI popisy
a ustoupí, když se indexuje nebo učí předměty. Stav ukazuje panel „Kvalita a zvuk“ vlevo; v přehrávači jde
analýza konkrétního videa spustit hned tlačítkem **Analyzovat**.

- **Kvalita záběru:** ostrost, expozice, stabilita (roztřesení) a množství děje. Ve výsledcích má každý
  záběr odznak (zelená = použitelné, oranžová = pozor, červená = rozmazané / tmavé / roztřesené).
  Filtr **Jen použitelné záběry** (vlevo „Kvalita a zvuk“) vyřadí nepoužitelné úseky.
- **Typ záběru:** celek, polocelek, detail, statický, švenk, z ruky… (filtr i informace pro agenta).
- **Nejlepší momenty:** u každého videa až 3 nejsilnější úseky (ostré, stabilní, lidé v záběru, hlasité
  místo, děj). Bez hledání se místo celého videa nabídnou rovnou tyto úseky (ikona blesku).
- **Hledání podle zvuku a řeči:** pole **Zvuk** — *potlesk, smích, hudba, motor, vítr, déšť, siréna,
  pípání, ticho…* Funguje i v běžném dotazu („start rakety motor“). Řeč se hledá podle přepisu (Whisper).
- **Akce (události):** fotky a videa se samy seskupí podle data a místa („Výlet Krkonoše, 12.–14. 7.“).
  Akci jde přejmenovat a kliknutím zobrazit všechno z ní. Záložka **Akce & alba**.
  Počítají se jen vlastní záběry: screenshoty a soubory z WhatsAppu, Instagramu apod. akci netvoří. Přejmenované
  nebo ručně sloučené akce zůstanou.
- **Alba (vlastní výběry, třeba podklady pro jedno video):**
  - Nad výsledky v Galerii vyberte **cílové album** (nebo *+ Nové album…*). **Hvězdička** na kartě pak fotku/video
    jedním klikem přidá do alba nebo z něj odebere (karty v albu mají hvězdičku stále zvýrazněnou).
  - **Vybrat do alba** zapne hromadný výběr: klik vybírá, Shift+klik rozsah, *Vybrat zobrazené*,
    *Přidat všechny vyfiltrované* (celé hledání), *Odebrat z alba*. V zobrazení **Záběry z videí** se uloží i in/out úseku.
  - V přehrávači **Do alba** (klávesa `K`) uloží záběr i s vybraným in/out.
  - **Složka pro DaVinci…** (záložka Akce & alba) vytvoří z alba **skutečnou složku v počítači**, kterou v DaVinci Resolve
    naimportujete do Media Poolu (*Import Media Folder…* nebo přetažením):
    - **Odkazy na originály** — nezabírají místo, DaVinci čte soubory přímo z archivu (disk musí být připojený).
      Ve Windows symbolické odkazy vyžadují *Nastavení → Systém → Pro vývojáře → Režim pro vývojáře*; bez něj Findex
      použije pevný odkaz (jen když cíl leží na stejném disku jako archiv) a jinak soubor zkopíruje — v dialogu to uvidíte.
    - **Kopie souborů** — samostatná složka (např. na rychlém SSD), funguje i bez archivu.
    - Volitelně podsložky **Fotky / Videa** (v DaVinci dva biny). Vedle je `_findex_album.txt` se seznamem souborů,
      označenými úseky videí a poznámkami.
    - Když album doplníte, stačí kliknout znovu (**Aktualizovat složku**): přidá jen nové soubory, nic nezdvojí a odebere
      jen to, co tam dřív dal Findex a co už v albu není (`.findex_album.json`). Cizí soubory ve složce zůstanou.
    - Do složky se zdroji archivu Findex nezapisuje; originály se jen čtou (odkaz obsah ani umístění originálu nemění).
- **Uložená hledání:** nad výsledky **Uložit hledání** (dotaz + všechny filtry). Alba i uložená hledání vidí i AI agent.
- **Hudba a střih do rytmu (záložka Střih):** nahrajte hudbu (MP3/WAV/M4A…). Findex najde tempo a doby
  (BPM) a ukáže je nad časovou osou. **Střih do rytmu** zarovná konce záběrů na nejbližší doby (volitelně
  jen na začátky taktů) a hudbu posune, aby první záběr začínal na dobu. ♪ u záběru = konec sedí na dobu. Režim zvuku: *mix* (hudba + zvuk klipů),
  *jen hudba*, *jen originál*.
- **Titulky:** z přepisu řeči se poskládají titulky přesně na časovou osu střihu. Export **SRT** / **VTT**;
  k exportu XML se titulky (`.srt`) uloží vedle — v Premiere/DaVinci je stačí přetáhnout na osu.
- **Formát plátna, efekty a přechody (záložka Střih):** přepínač plátna (**9:16 Reels 1080×1920**, **16:9 Landscape 1920×1080**, 1:1, 4:5), FPS (25/30/60), chytrý ořez na obličeje / rozmazané pozadí, přechody (`xfade`: prolnutí, přes černou, posun, zoom…), rychlost (`0.25×`–`4×`), Ken Burns na fotkách a barevné styly.
- **2 nebo 3 vertikální videa vedle sebe (split-screen):** pokud děláte landscape (16:9) video a máte jen dobré vertikální záběry, můžete 2–3 záběry jedním klikem (nebo přes AI) sloučit vedle sebe do jednoho slotu a kdykoli zase rozdělit.
- **Dabing (voiceover) + auto-ducking:** nahrajte vlastní namluvenou stopu; Findex ji přepíše Whisperem (pro titulky i časování pro AI) a při renderu pod ní automaticky ztiší hudbu.
- **Texty a dynamické Reels titulky:** vlastní nadpisy/popisky/lower-thirds na časové ose + automatické Reels titulky (tučné, karaoke po slovech, klasické, minimální) z dabingu nebo řeči v záběrech.
- **Vizuální časová osa a inspektor:** vícevrstvá časová osa (Video / Texty / Dabing / Hudba s beaty) s přímou lidskou editací efektů a živým náhledem v prohlížeči.
- **Finální render MP4 (GPU NVENC / CPU) i rychlý náhled:** v záložce Střih tlačítko **Vyrenderovat finální MP4** (plné 1080p, NVENC CQ 18 na RTX kartě nebo více jader CPU) i rychlý **Náhled MP4** (360p–720p).
- **Úpravy na časové ose:** rozdělení, zdvojení a odebrání záběru, zkracování tažením, posun textů, zoom osy, kopie projektu.
- **Další efekty:** otočení, zrcadlení, přehrání pozpátku, ztmavené okraje, doostření, odšumění, stabilizace, náběh a doznění
  zvuku, závěr do černé, srovnání hlasitosti a smyčka hudby. Stabilizace, odšumění a doostření jsou vidět až v MP4.
- **Kontrola před renderem:** upozorní na chybějící soubory, příliš zvětšené, rozmazané nebo moc krátké záběry a texty mimo střih.
- **Historie změn:** každá úprava projektu (i od agenta — efekty, split-screen, texty, dabing) jde vrátit — `Ctrl+Z` / `Ctrl+Y`
  (nebo tlačítka ↶ ↷ v záložce Střih).

## 🤖 AI agenti (Claude Code, Antigravity) — MCP server

Findex umí pustit AI agenta přímo do archivu: agent si sám hledá záběry, **prohlíží si snímky** (vidí je
jako obrázky), skládá je do projektu střihu (včetně 2–3× split-screenu, přechodů, efektů, textů a dabingu),
kouká na **storyboard** celého střihu a nechá vyrenderovat **finální MP4** (GPU NVENC / CPU) nebo náhled.
Projekty jsou tytéž jako v záložce **Střih** — ta se při změnách od agenta sama obnovuje a cokoli můžete
kdykoli doladit ručně. Originály se jen čtou.

### Návod: jak propojit Findex s AI (krok za krokem)

**0. Předpoklady**
- Findex je nainstalovaný (`setup.bat` proběhl) a aspoň jednou zaindexovaný.
- Máte nainstalovaný [Claude Code](https://claude.com/claude-code) a/nebo Google Antigravity (případně Claude Desktop).
- Findex je aktuální — stačí ho jednou spustit ikonou na ploše (auto-update stáhne novou verzi).

**1. Připojení**

MCP je ve výchozím stavu zapnuté: Findex se při startu sám připojí ke Claude Code, Antigravity a Claude Desktopu, pokud
je na počítači najde. Konfiguraci před změnou zálohuje a každou aplikaci řeší jen jednou, takže když ho z ní odeberete,
zpátky se nevrátí. Vypnout to jde v okně **AI / MCP** nebo přes `"mcp_auto_connect": false` v `config.json`.
AI aplikaci potom restartujte. Ručně:

1. Otevřete Findex v prohlížeči a v horní liště klikněte na tlačítko **AI / MCP**.
2. Uvidíte aktuální stav připojení pro **Claude Code**, **Antigravity** i **Claude Desktop** a klikněte na **Připojit jedním klikem** (dělá totéž co `mcp_pripojit.bat`, včetně automatické zálohy JSON configů).
3. Případně můžete i mimo prohlížeč dvojkliknout na **`mcp_pripojit.bat`** ve složce Findexu.
4. V Antigravity dejte v *MCP Servers* **Refresh**; v Claude Desktopu aplikaci restartujte.

**2. Ověření v Claude Code**
1. Otevřete terminál ve složce s vaším video projektem a spusťte `claude`.
2. Napište `/mcp` — v seznamu musí být **findex** se stavem *connected* (z terminálu: `claude mcp list`).
3. Zkuste: *„Co je ve Findexu za disky a projekty?“* — agent zavolá `findex_status`.

**3. Ověření v Antigravity**
1. Otevřete Antigravity, v panelu agenta klikněte na **…** → **MCP Servers** → **Manage MCP Servers**.
2. Dejte **Refresh** — u serveru **findex** se objeví seznam nástrojů (`search_media`, `view_project`, `render_video`…).
3. Zkuste: *„Najdi ve Findexu záběry západu slunce a ukaž mi je.“*

**4. Ruční nastavení** (když skript nenašel Claude Code / Antigravity, nebo pro Cursor / VS Code)

Přesný JSON i příkaz si zkopírujete jedním klikem přímo v okně **AI / MCP** ve Findexu (nebo přes `mcp_pripojit.bat`).

- **Claude Code** (v terminálu):
  ```bat
  claude mcp add --scope user findex -- "C:\cesta\k\Findex\.venv\Scripts\python.exe" -m findex.mcp_server
  ```
- **Antigravity** (*Manage MCP Servers → View raw config*), **Claude Desktop** (*Settings → Developer → Edit Config*),
  **Cursor** (`~/.cursor/mcp.json`) — do `mcpServers` doplňte:
  ```json
  {
    "mcpServers": {
      "findex": {
        "command": "C:\\cesta\\k\\Findex\\.venv\\Scripts\\python.exe",
        "args": ["-m", "findex.mcp_server"]
      }
    }
  }
  ```
  (V JSONu musí být zpětná lomítka zdvojená `\\`.) Po uložení aplikaci restartujte / dejte Refresh.

**5. Když to nefunguje**

| Příznak | Řešení |
|---|---|
| `Claude Code: přeskočeno — příkaz 'claude' není v PATH` | Claude Code není nainstalovaný nebo ho terminál nezná — použijte ruční příkaz výše v terminálu, kde `claude` funguje. |
| Server findex je *failed* / *disconnected* | Zkontrolujte cestu k `python.exe` (musí to být `.venv` Findexu). Test: `.venv\Scripts\python.exe -m findex.mcp_server --help`. |
| Agent hlásí „Findex neběží“ | Spusťte Findex ikonou; při automatickém spuštění se podívejte do `data\mcp_findex_server.log`. |
| Agent hlásí chybu 404 u snímků/storyboardu | Běží starší verze Findexu — zavřete jeho okno a spusťte ho znovu ikonou (aktualizuje se). |
| Snímky jsou rozmazané / „z náhledu“ | Disk s archivem není připojený — agent vidí jen uložené náhledy (1 snímek/s); render tyto záběry vynechá. |
| Findex běží na jiném portu nebo počítači | Do konfigurace serveru přidejte `"env": {"FINDEX_URL": "http://127.0.0.1:8765"}`. Automatické spouštění vypne `"FINDEX_MCP_AUTOSTART": "0"`. |

**6. Jak s tím pracovat** — agentovi stačí říct, co chcete (např. dát mu článek, hudbu a dabing); celý postup
zná sám. Během práce mějte otevřenou záložku **Střih** — změny tam uvidíte živě na časové ose a cokoli
můžete hned ručně opravit. Hotové video vyrenderujte přímo ve Findexu (**Finální render MP4** / `render_video`)
nebo exportujte do Premiere / DaVinci (XML).

Nástroje, které agent dostane:

| Nástroj | Co dělá |
|---|---|
| `search_media` | Hledání popisem + filtry (datum, místo, osoby, objekty, orientace, rozlišení, fps, délka, jen použitelné, zvuk, typ záběru, akce, kolekce); vrací záběry s in/out, kvalitou a očíslovanou mřížku náhledů |
| `similar_shots` | Vizuálně podobné záběry k místu ve videu |
| `get_media` | Popis, přepis řeči s časy, scény, osoby a objekty ve videu |
| `view_media` | Přesné snímky z originálu — jeden snímek nebo průběh záběru |
| `configure_project` | Plátno (`9:16` Reels, `16:9` landscape, `1:1`, `4:5`), FPS (25/30/60), ořez/blur_bg, ducking hudby a styl Reels titulků |
| `create_project`, `add_clips`, `update_clip`, `remove_clip`, `reorder_clips`, `rename_project` | Skládání střihu včetně efektů (přechod, rychlost, Ken Burns, barvy, ořez, split-screen `panels`) |
| `combine_split_clips`, `unsplit_clip` | Spojení 2–3 (vertikálních) záběrů vedle sebe v landscape videu a rozdělení zpět |
| `add_text`, `update_text`, `remove_text` | Textové vrstvy (nadpisy, štítky, lower-thirds) na časové ose |
| `add_voiceover`, `update_voiceover`, `remove_voiceover` | Dabing na časové ose s automatickým přepisem Whisperem a auto-duckingem hudby |
| `list_projects`, `get_project`, `view_project` | Časová osa a storyboard (včetně náhledu 2–3× split-screenu vedle sebe) |
| `render_video`, `render_preview` | Finální MP4 v plné kvalitě (GPU NVENC / CPU, `data/exports/renders`) i rychlý náhled (`data/exports/previews`) |
| `export_project` | XML pro Premiere Pro / DaVinci Resolve, CSV nebo titulky SRT/VTT (`data/exports`) |
| `describe_shots` | Popis záběrů jedním voláním: typ záběru, kvalita, nejlepší moment, osoby, objekty, scéna, řeč, zvuky, hlasitost |
| `highlights` | Nejlepší momenty videa (nebo celého výběru) s důvodem |
| `set_music`, `fit_to_beats` | Hudba ke střihu (soubor, posun, hlasitost, režim) a zarovnání záběrů na doby |
| `extract_audio` | Zvuk z videa do MP3 / M4A / WAV… (video z archivu i odjinud, i jen úsek); cesta jde rovnou do `set_music` |
| `youtube_info`, `download_youtube` | Informace o videu na YouTube a stažení videa nebo jen zvuku |
| `media_job_status` | Průběh nebo zastavení vytahování zvuku a stahování |
| `check_project` | Kontrola střihu před renderem (chybějící soubory, neostré nebo krátké záběry, texty mimo video) |
| `render_status` | Průběh renderu; dlouhý render neblokuje ostatní práci agenta |
| `split_clip`, `duplicate_clip`, `duplicate_project` | Rozdělení a zdvojení záběru, kopie projektu na zkoušení |
| `library_overview` | Co v archivu je: roky, místa, osoby, předměty |
| `undo`, `redo` | Vrácení / zopakování změny projektu |
| `list_events`, `list_collections`, `get_collection`, `add_to_collection` | Akce podle data a místa, kolekce a uložená hledání |
| `findex_status` | Disky, počty, projekty, pojmenované osoby |

Příklad zadání pro agenta: *„Chci 45s Reelsko 9:16 ze startu rakety — tady máš můj článek a hudbu C:\hudba.mp3.
Vyber jen ostré záběry, přidej nadpisy, zarovnej střihy na beaty, napiš mi časovaný scénář na dabing a po dodání
dabingu vyrenderuj finální MP4 s Reels titulky.“*

## 🎮 Indexace běží jen na procesoru? (GPU akcelerace)

V okně **Indexovat** je panel, který ukazuje, na čem běží jednotlivé AI modely (popis scény, předměty, obličeje, text) — **GPU** nebo **CPU**.
Když něco běží na CPU, Findex napíše proč. Nejčastější příčiny a jejich automatická oprava:

* **PyTorch bez CUDA** (z PyPI se na Windows instaluje verze jen pro procesor) → přeinstaluje se verze pro CUDA 12.8 (RTX 50xx / Blackwell ji vyžaduje).
* **CPU `onnxruntime` přepsal `onnxruntime-gpu`** (stáhne ho knihovna RapidOCR) → CPU balíček se odinstaluje a GPU verze se nainstaluje znovu.
* **onnxruntime-gpu nenajde CUDA/cuDNN** → knihovny se doinstalují jako pip balíčky.

Oprava proběhne **automaticky při dalším spuštění zástupcem Findex** (jednou; průběh je vidět v okně konzole, stahuje se cca 3 GB).
Ručně ji spustíte dvojklikem na **`opravit_gpu.bat`** (nebo `.venv\Scripts\python.exe -m findex.gpu_repair`).
OCR na GPU běží jako jediná sdílená instance, takže zbytečně nezabírá VRAM.

## 🏷️ Moje předměty — naučte Findex vaše vlastní věci

Obecná AI nezná váš **Voltino TriSense senzor** ani **vaši raketu** — senzor nazve „ovladač“, raketu „kartonová trubka“. Naučte ji to:

1. Otevřete fotku (nebo video, zastavené na správném místě) a klikněte na **Označit předmět** (klávesa **M**).
2. Tažením orámujte věc — nebo klikněte na rámeček, který AI pojmenovala špatně — a napište, co to doopravdy je.
3. Findex okamžitě prohledá celý archiv (fotky i scény videí) a předmět najde i tam, kde je menší, natočený nebo v jiném prostředí.
   Špatné označení AI se u nalezených výskytů skryje a předmět jde vyhledat jménem i filtrovat v postranním panelu.

Spolehlivost: jisté nálezy se zaindexují samy, nejisté čekají v záložce **Moje předměty → Ke kontrole**.
Každé **Ano / Ne** se Findex učí (potvrzený výřez přidá jako další příklad, odmítnutý jako protipříklad) a výsledky se hned přepočítají.
Posuvník **Citlivost** volí mezi „méně omylů“ a „najde víc“; **Hledat důkladně** projde úplně všechny fotky, nejen předvybrané.
Po každé indexaci se nové fotky prohledají automaticky. Čím víc příkladů (různé úhly, vzdálenosti, světlo), tím přesnější hledání.

**Jak se Findex učí:** z každého označení si vytvoří i otočené, zrcadlené, tmavší a zmenšené varianty. Po prvním odmítnutém omylu
si natrénuje vlastní klasifikátor, který se naučí, čím se předmět liší od podobných věcí, a hranice nastaví podle toho,
jak dobře zatím rozlišuje (ukazuje to v procentech). Tlačítko **Rychlá kontrola** ukazuje jen místa, kde si není jistý —
odpovídejte klávesami **A** (ano) / **N** (ne) / **mezerník** (nevím) / **Z** (zpět). Po každých 5 odpovědích hledá znovu.

## 🔎 Hledání přirozenou větou, série fotek a export souborů

- **Hledání větou:** „Pepa se psem u moře v létě 2023“, „fotky z Prahy loni večer“, „videa s Markem minulý týden“,
  „západ slunce na výšku 4K“. Findex z dotazu pozná pojmenované osoby (i „s Pepou“), místa z archivu („v Brně“,
  „v Chorvatsku“), data (rok, měsíc, roční období, „loni“, „posledních 30 dní“, 15. 8. 2023), denní dobu, typ
  a orientaci — pod hledáním ukáže, co pochopil. Zbytek dotazu hledá AI v obraze, popisech a řeči.
  **Hledat doslova** to vypne.
- **Řeč a popisy scén** se hledají přes vlastní fulltext s časem ve videu (i bez diakritiky a v jiném pádu).
- **Série a podobné fotky** (záložka Duplicity → *Série a podobné fotky*): snímky pořízené rychle za sebou
  a téměř stejné fotky ze stejného dne, s vybraným **nejlepším snímkem** (ostrost, expozice, rozlišení —
  jde změnit ručně). Filtr galerie *Ze sérií jen nejlepší fotku* skryje ostatní. Počítá se z hotového indexu.
- **Kopie výsledků do složky nebo ZIP** (menu *Exportovat vše…*): vyfiltrované fotky a videa se zkopírují
  (volitelně se složkami jako v archivu). Originály se jen čtou, do archivu se nikdy nezapisuje.

## 🙂 Lidé: opravy „tohle není obličej“

Detektor občas považuje za obličej vzor na tričku, sochu nebo kolo. V detailu osoby jsou tlačítka
**Tohle není obličej** (jeden výřez) a **Nejsou to obličeje** (celá „osoba“ ze samých nesmyslů), v detailu fotky
křížek u rámečku obličeje. Findex se z oprav učí: podobné chyby sám schová a nabídne je ke kontrole
(*Možná nejsou obličeje* v záložce Lidé). Obličeje pojmenovaných osob nikdy neschová sám. Nové obličeje se
k pojmenovaným osobám přiřazují už **během indexace**.

- **Rychlé klikání:** odpovědi Ano/Ne u předmětů, sloučení z návrhů a „není obličej“ jde odklikat desítky za sebou.
  Karta zmizí hned, server je zpracuje po jednom na pozadí (při výpadku spojení je sám zopakuje) a učení
  proběhne jednou po krátké pauze, ne po každém kliknutí. U předmětů se odpověď uloží okamžitě a z fotky se
  Findex učí ve frontě na pozadí — hledání počká, až se všechno doučí.
- **Rozpustit osobu:** tlačítko **Rozpustit** na kartě osoby zruší osobu; obličeje ani fotky se nemažou, jen
  zůstanou bez přiřazení a při příštím seskupení osob se rozdělí znovu. Když je víc osob se stejným jménem
  (třeba po opakovaném přejmenování špatných shluků), nabídne rozpuštění **všech** najednou (jméno se porovnává
  bez ohledu na velikost písmen a diakritiku).

## 🩺 Diagnostika chyb

Když se něco pokazí („Failed to fetch“, chyba při učení předmětu…), stiskněte **Export diagnostiky** — je u
každé chybové hlášky i v okně *Složky a disky*. Stáhne se soubor `findex-diagnostika-….json` s poslední chybou
serveru (včetně tracebacku), pomalými/neúspěšnými požadavky, chybami z prohlížeče, stavem úloh, počty v databázi,
verzemi knihoven a GPU a koncem logu. Soubor zůstává v počítači, nic se nikam neodesílá — pošlete ho při hlášení
problému. Varování a chyby serveru se navíc průběžně zapisují do `<datová složka>/logs/findex.log`, takže
přežijí i pád serveru. Nečekaná chyba na serveru se v aplikaci ukáže čitelně i s ID chyby místo holého „HTTP 500“.

> Přechod na tuto verzi nic nepřeindexovává: fulltext řeči, série fotek i učení obličejů se spočítají
> z existujících dat (u 35 tis. souborů v řádu sekund).

## 📝 Popisy, přepis řeči a mapa

- **Popisy:** po indexaci Findex na pozadí popíše každou fotku a video (nejnovější první). V detailu fotky je nahoře
  „Co je na fotce“, u videa celkové shrnutí, co se děje v jednotlivých časech a **přepis řeči** — kliknutím na řádek
  video skočí na dané místo. Průběh a pozastavení jsou v okně **Indexovat**. Když GPU potřebuje indexace nebo hledání předmětů,
  popisy počkají. Modely se stáhnou při prvním použití (≈ 4,5 GB popisy + 1,6 GB Whisper + 0,35 GB DINOv2) — potřeba internet.
- **Mapa:** záložka **Mapa** ukáže tečky (shluky) nebo heatmapu míst, kde jste fotili a natáčeli (z GPS v EXIF).
  Jde vybrat rok, skočit na místo nebo zobrazit trasu. Přibližte si místo — vpravo jsou fotky z výřezu, **Zobrazit v galerii** je otevře s filtry. Filtry galerie
  (osoba, předmět, datum…) platí i na mapě. Podklad mapy (tmavá / OSM / satelit) potřebuje internet, tečky fungují i offline.

## 💻 Použití (CLI i Webové rozhraní)

### 1. Ověření prostředí
```bash
findex check-env
```

### 2. Indexace archivu (inkrementální a přerušitelná přes `Ctrl+C`)
```bash
# První indexace + navazující shlukování osob a detekce duplicit
findex index --archive "E:\Archiv" --with-post

# Pokud máte na GPU málo volné VRAM, použijte fázový režim:
findex index --archive "E:\Archiv" --phased
```
Při přerušení (`Ctrl+C`) se bezpečně uloží rozpracovaná dávka a příští spuštění automaticky přeskočí všechny nezměněné soubory (relativní cesta + velikost + `mtime`).

### 3. Další CLI příkazy
```bash
findex cluster-faces                     # Shlukování obličejů do osob (zachovává pojmenované)
findex find-duplicates                   # Detekce duplicitních fotek a videí (jen čte)
findex hardlink-check                    # Kolik by ušetřily pevné odkazy (jen kontrola)
findex serve                             # Spuštění webového UI na http://127.0.0.1:8765
findex export-txt -o archiv.txt          # Export čitelného textového rejstříku archivu
findex export-txt -f csv -o archiv.csv   # Export CSV rejstříku celého archivu
findex status                            # Stav připojeného HDD a statistiky indexu
findex mcp                               # MCP server (stdio) pro AI agenty
findex mcp-setup                         # Zaregistruje MCP server v Claude Code a Antigravity
```
Nebo jedním příkazem spustíte rovnou webové rozhraní a otevřete prohlížeč:
```bash
python app.py
```

---

## 🛡️ Bezpečnost lokálního serveru

Findex poslouchá jen na `127.0.0.1` a nemá přihlašování. Proti cizím webovým stránkám otevřeným ve stejném
prohlížeči (CSRF, DNS rebinding) server odmítá:

- požadavky na `/api/…`, náhledy a výřezy obličejů z jiné stránky (hlavičky `Origin` / `Sec-Fetch-Site`),
- adresy (`Host`) jiné než `localhost` nebo IP adresa. Další jméno (např. název počítače v síti) povolíte
  proměnnou prostředí `FINDEX_ALLOWED_HOSTS=pocitac.local` nebo nastavením `host` v `config.json`.

Klienti mimo prohlížeč (MCP server pro AI agenty, `findex` v příkazové řádce) fungují beze změny.

### Podepsané aktualizace

Auto-update umí instalovat **jen vydání podepsaná vaším klíčem** — i kdyby někdo získal přístup ke GitHub
účtu, cizí kód se u uživatelů nespustí.

1. Jednou na počítači, odkud vydáváte verze: **`nastavit_podpis.bat`** (vytvoří SSH klíč a přidá ho do
   `security/allowed_signers`), pak `git add security/allowed_signers && git commit -m "Podpisový klíč" && git push`.
2. Každé vydání: sloučit změny do `main` a spustit **`vydat_verzi.bat`** (podepsaný tag `vRRRR.MM.DD`).

Dokud klíč nastavený není, aktualizace fungují postaru (`main`). Podrobnosti: `security/README.md`.
Podrobný audit a doporučení dalšího vývoje: [`docs/AUDIT.md`](docs/AUDIT.md).

## 🗂️ Struktura projektu

```text
Findex/
├── app.py                   # Jednopříkazový spouštěč (Web UI nebo CLI)
├── pyproject.toml           # Definice balíčku a CLI entry point `findex`
├── requirements.txt         # Závislosti Pythonu
├── setup.bat / run.bat      # Windows instalátor (CUDA 12.8) a spouštěč
├── mcp_pripojit.bat         # Připojí Findex k AI agentům (Claude Code, Antigravity)
├── update_and_launch.py     # Offline-safe auto-update z GitHubu
├── generate_icon.py         # Generátor app_icon.ico
├── create_shortcut.py       # Zástupce na Plochu Windows
├── findex/
│   ├── config.py            # Konfigurace (config.json) + read-only detekce HDD podle svazku/značky
│   ├── env_check.py         # Ověření Pythonu, PyTorch/CUDA, onnxruntime-gpu, FFmpeg, FTS5
│   ├── db.py                # SQLite + FTS5 schéma, fasety, správa osob, Lightbox detail, export
│   ├── vectors.py           # Append-only float16 memmap vektorové úložiště (bez C++ kompilace)
│   ├── czech.py             # Skloňování, předměty v libovolném pádu, překlad dotazu pro obrazovou AI
│   ├── place_names.py       # České názvy měst a krajů (Praha = Prague, Vídeň = Vienna)
│   ├── nl_query.py          # Hledání větou: osoby, místa, data
│   ├── refresh.py           # Zpřesnění textů starších souborů bez nové indexace
│   ├── analysis.py          # Kvalita záběrů, ostrost, zvuky
│   ├── video_render.py      # Finální MP4 i náhled (přechody, efekty, titulky, hudba)
│   ├── project_check.py     # Kontrola střihu před renderem
│   ├── coco_cz.py           # 80-třídní COCO slovník EN -> CZ + aliasy
│   ├── metadata.py          # EXIF (Pillow + pillow-heif), ffprobe/PyAV, GPS -> město/stát, RapidOCR, hash
│   ├── vision.py            # SigLIP 2 (BF16/FP16), YOLO11m, VRAM rozpočet, 1FPS FFmpeg/PyAV dekodér
│   ├── faces.py             # InsightFace (buffalo_l, onnxruntime-gpu) + chunked kosinový DBSCAN
│   ├── duplicates.py        # Detekce duplicitních fotek a videí (jen čte) + export CSV/TXT
│   ├── hardlink_check.py    # Kontrola úspory pevnými odkazy (formát disku, už propojené kopie)
│   ├── link_duplicates.py   # Sloučení duplicit pevnými odkazy (jediný soubor, viditelný ve všech složkách)
│   ├── diagnostics.py       # Log chyb, měření požadavků a export diagnostiky
│   ├── indexer.py           # HDD-friendly producer-consumer indexer s tqdm progress barem
│   ├── object_learning.py   # Učení vlastních předmětů: augmentace, klasifikátor, křížová validace, prahy
│   ├── hf_models.py         # DINOv2, Qwen3-VL (popisy), Whisper (přepis řeči)
│   ├── ai_text.py           # Popisy fotek/scén/videí a přepisy řeči na pozadí
│   ├── search.py            # Hybridní vyhledávač + seskupování 1FPS video úseků (00:14 – 00:22)
│   ├── server.py            # FastAPI server (100% lokální, read-only originály & OS akce)
│   ├── edit_export.py       # Export střihu: FCP7 XML (Premiere/DaVinci), CSV, vyřezání záběrů ffmpeg
│   ├── storyboard.py        # Snímky z videa, mřížky/storyboardy, náhledové MP4 složeného střihu
│   ├── media_tools.py       # Zvuk z videa (ffmpeg) a stahování z YouTube (yt-dlp)
│   ├── mcp_server.py        # MCP server pro AI agenty (Claude Code, Antigravity) — stdio JSON-RPC
│   ├── mcp_setup.py         # Registrace MCP serveru v Claude Code a Antigravity (mcp_pripojit.bat)
│   ├── cli.py               # CLI příkazy `findex`
│   └── static/              # Tmavé responzivní UI (index.html, styles.css, app.js, vendor/leaflet — bez Node.js/CDN)
└── tests/
    ├── test_*.py            # Testy (mock AI, bez grafické karty)
    └── smoke_test.py        # End-to-end test celé pipeline + FastAPI
```

---

## 🧪 Spuštění testů

```bash
pytest tests                     # všechny testy
pytest tests/smoke_test.py -v
# nebo přímo:
python tests/smoke_test.py
```
