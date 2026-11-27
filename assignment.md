# Co lze získat z ruky na běžné fotografii: biometrická informace z dlaně a prstů in the wild

*What Can Be Extracted from a Hand in the Wild: Palm and Finger Biometrics from Ordinary Photographs*

**Vedoucí projektu:** Tomáš Goldmann, [goldmann@fit.vut.cz](mailto:goldmann@fit.vut.cz)

**Počet řešitelů:** 2

**Popis:** Na běžné fotografii bývá ruka někde v obraze, malá, rozmazaná a v náhodné pozici. Takové snímky jsou přitom běžným materiálem ve forenzní praxi. Cílem projektu je sestavit řetězec, který z libovolné fotografie najde ruku a získá z ní maximum biometricky použitelné informace, a hlavně určit hranici použitelnosti: při jaké velikosti a kvalitě ruky v obraze ještě jde o identifikovatelný materiál a kdy už ne.

## Zadání

- Sestavte řetězec zpracování: detekce ruky v obraze, určení strany (levá/pravá, dlaňová/hřbetní), zarovnání podle význačných bodů a extrakce oblastí zájmu (dlaň a konečky prstů). [x]
- Pro každý článek řetězce definujte, co se z ruky dá získat, a vyhodnoťte to samostatně:
  - detekce ruky a určení strany, [x]
  - kvalita extrahované oblasti (např. odhad počtu pixelů na milimetr a přítomnost papilárních linií ve frekvenčním spektru), [X]
  - dále použijte NFIQ pro hodnocení kvality otisků prstů [x]
- Hranice použitelnosti: Na kontrolovaných datech simulujte podmínky běžné fotografie: zmenšení ruky v obraze, rozmazání, JPEG kompresi a alespoň 2 obrazové filtry běžné na sociálních sítích (např. vyhlazení pleti, doostření, odšumění, barevný filtr), každou degradaci alespoň ve 4 úrovních (síla efektu/konfigurace). Pro každý článek řetězce určete prahovou hodnotu (např. minimální šířku dlaně v pixelech), od které přestává fungovat, a porovnejte, který článek selže jako první. [x]
- Ověření v reálné scéně: Zkuste najít volně dostupné fotografie na internetu a provést analýzu vaším algoritmem. [x]
- Zlepšení obrazu: Ověřte, zda lze ztracenou informaci alespoň částečně obnovit zvýrazňujícími filtry nebo zvýšením rozlišení (např. vyrovnání kontrastu, Gaborovy filtry, super-rozlišení). Vyhodnoťte, zda se tím posune prahová hodnota použitelnosti, nebo zda metody jen vytvářejí struktury, které v původním snímku nejsou. [x]
- Shrňte, jaká biometrická informace je z ruky na běžné fotografii reálně získatelná a za jakých podmínek. [x]

Výběr detektoru, metod porovnávání, metrik kvality a způsobu simulace je vaší prací; zdůvodníte ho v dokumentaci a u obhajoby.

**Data:** Kontrolovanou referencí je 11k Hands – 11 076 snímků rukou 190 osob ve velkém rozlišení, z dlaňové i hřbetní strany, s metadaty (strana ruky, věk, barva kůže, přítomnost šperků a laku na nehty). Sada je volně ke stažení pro akademické použití.

**Očekávaný výstup:** Program, který pro libovolnou fotografii najde ruce, vrátí extrahované oblasti dlaně a prstů, odhad jejich kvality a skóre porovnání proti referenční sadě spolu s verdiktem, zda je snímek pro identifikaci použitelný. Dále skript, který vygeneruje všechny výsledky z dokumentace (výkon každého článku řetězce v závislosti na úrovni degradace a zjištěné prahové hodnoty).

## Hodnocení

**Hodnocení:** Každé kritérium níže se hodnotí **binárně**: splněno = uvedené body, nesplněno = 0 b.; dílčí body se neudělují.

**Jazykové modely:** Použít můžete libovolný jazykový model (LLM). LLM je pomocník, ne autor: každé části kódu i dokumentace musíte rozumět a umět ji vysvětlit u obhajoby. V dokumentaci jednou větou uveďte, jaký model jste použili a k čemu. Do LLM **nevkládejte biometrická data** (fotky obličejů, otisky apod.) ani jiné osobní údaje.

**AI asistent MetaCentra:** Studenti mohou zdarma využít [AI asistenta MetaCentra](https://docs.metacentrum.cz/en/docs/tutorials/chat-help). Otevře se ikonou *Ask GPT AI* vpravo dole na stránce dokumentace a přihlašuje se univerzitním účtem; je však potřeba platný účet MetaCentra, o který je vhodné zažádat s předstihem. Asistent má dva režimy: *Local Search* odpovídá z dokumentace MetaCentra (dotaz formulujte jako otázku zakončenou otazníkem), *Problem Solver* je obecný model pro vysvětlení chyb, pomoc se skripty a obecné dotazy. Nejlepších výsledků dosáhnete konkrétními dotazy na jednu věc s přiloženou chybovou hláškou nebo úsekem kódu. Účet MetaCentra lze navíc využít i pro výpočty na GPU (trénování modelů).

### Části projektu a bodování

#### Dokumentace (2 body)

Dokumentace je **podmínkou připuštění k obhajobě**. PDF v rozsahu 1–5 stran (počet stran podle tématu a vlastního uvážení), česky, slovensky nebo anglicky. Stručně a věcně, bez dlouhých „generovaných“ textů. Dokumentace, která neobsahuje větu o použití LLM (jaký model a k čemu), se považuje za neodevzdanou.

- Popis způsobu řešení, postup od vstupu k výstupu (0,5 b.)
- Výčet použitých metod, každá s citací zdroje – článek, knihovna, model, data (0,5 b.)
- Popis experimentu s konkrétními čísly – velikosti sad a způsob rozdělení dat (0,5 b.)
- Tabulka výsledků ve zvolených metrikách a jejich zhodnocení (0,5 b.)

#### Implementace (7 bodů)

Implementace je **podmínkou připuštění k obhajobě**. Hodnotí vedoucí projektu z odevzdaného archivu.

- Soubor závislostí/sestavení je přítomen a v čistém prostředí se nainstaluje bez chyby (u Pythonu s verzemi balíčků); sestavení a spuštění podle README proběhne bez jakékoli ruční úpravy (1 b.)
- Použití relevantních algoritmů (2 b.)
- **Program pro vstup dodaný vedoucím vrátí výstup uvedený v zadání (1 b.)**
- Data jsou rozdělena na trénovací, validační a testovací část bez překryvu (místo validační sady lze použít křížovou validaci na trénovacích datech); u biometrických dat disjunktně podle osob (1 b.)
- Testovací data jsou použita pouze pro závěrečné vyhodnocení; práh rozhodnutí, hyperparametry i výběr modelu jsou určeny na trénovacích/validačních datech (2 b.)

#### Obhajoba projektu (12 bodů)

Prezentace 6 minut + 6 minut diskuse.

- Porozumění tématu (4 b.)
- Metriky hodnocení (3 b.)
- Dosažené výsledky (3 b.)
- Praktická ukázka – demo (2 b.)

#### Odevzdání

Jeden archiv `xlogin00.zip` (max. 10 MB; za tým odevzdává vedoucí týmu) s následující strukturou:

```text
xlogin00/
  src/              zdrojový kód
  README.md         závislosti, postup spuštění, odkaz na data
  <soubor závislostí/sestavení dle jazyka, viz níže>
  doc.pdf           dokumentace
  prezentace.pdf    prezentace k obhajobě
  letacek.pdf       letáček (nebo odkaz na video v README)
  Dockerfile        (volitelné)
```

**Povinný soubor závislostí a sestavení podle jazyka:**

- **Python:** `requirements.txt` s uvedenými verzemi balíčků (např. `numpy==1.26.4`), v README verze Pythonu.
- **C++:** `CMakeLists.txt`; řešení musí jít sestavit příkazy `cmake -B build` a `cmake --build build`. Externí knihovny (např. OpenCV) uveďte v README.
- **C#:** projektový soubor `.csproj` (případně `.sln`) se závislostmi jako NuGet balíčky (`PackageReference`); řešení musí jít sestavit příkazem `dotnet build`, v README verze .NET.
- **Jiný jazyk:** po dohodě s vedoucím projektu.

Neodevzdávejte datové sady ani velké natrénované modely – uveďte odkaz ke stažení. Výsledky musí jít reprodukovat podle README.

**Letáček:** jedna strana A4 / A5 pro nevýzkumníka – co projekt řeší, jak funguje a hlavní výsledek. Místo letáčku lze odevzdat krátkou videoprezentaci (odkazem).

**Bonusové body (až 3 body)**

Deploy řešení v Docker\Podman (1b). U vybraných projektů možnost získat až 2b za praktické nasazení.

---

## Doplnění z konzultace: třídění fotografií pro forenzní kontrolu

Scénář doplněný vedoucím projektu podle poznámky řešitele:

1. Forenzní pracovník má přístup k fotografiím z již odemčeného notebooku nebo telefonu podezřelého. Zpřístupnění zařízení je mimo rozsah programu.
2. Pracovník **ručně spustí** analýzu kolekce. Program projde fotografie a vyhledá místa, která mohou obsahovat použitelný otisk prstu.
3. Program vytvoří nové pořadí fotografií pro následnou kontrolu člověkem. **Originály se nekopírují ani nepřesouvají**; použije se seznam, index nebo symbolické odkazy.
4. U každé fotografie musí být možné otevřít původní snímek, prohlédnout nalezenou oblast a zjistit důvod jejího umístění v pořadí.

Základem zůstává analýza jedné fotografie. Třídění kolekce ji používá opakovaně. Pro prezentaci má být k dispozici ruční tlačítko pro existující demonstrační sadu pěti fotografií. Pořadí pomáhá vybrat materiál ke kontrole; samo nepotvrzuje totožnost ani použitelnost pro identifikaci.
