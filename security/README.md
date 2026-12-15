# Podepsané aktualizace

`allowed_signers` = veřejné SSH klíče, kterými smí být podepsaná vydání Findexu (tagy `v…`).

* Dokud soubor neobsahuje žádný klíč, auto-update stahuje `main` jako dřív (jen zapíše varování do `auto_update.log`).
* Jakmile v nainstalované verzi klíč je, spouštěč přejde **jen na tagy podepsané tímto klíčem** —
  i kdyby někdo získal přístup ke GitHub účtu, cizí kód se nespustí.
* Klíče se vždy čtou z **už nainstalované** verze, takže stahovaná verze je nemůže podvrhnout. Nový klíč
  se k uživatelům dostane jen ve vydání podepsaném původním klíčem.

Nastavení klíče: `nastavit_podpis.bat` (jednou, na počítači, kde vydáváte verze).
Vydání nové verze: `vydat_verzi.bat` (vytvoří podepsaný tag `vRRRR.MM.DD` a pošle ho na GitHub).
Nouzové vypnutí ověřování na jednom počítači: proměnná prostředí `FINDEX_UPDATE_UNSIGNED=1`.
