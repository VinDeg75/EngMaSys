# AGENTS.md — Hybride Solis/Dyness EMS (Standalone Windows + Home Assistant AppDaemon)

## 1. Projectdoel & Architectuurprincipe
Bouw een deterministisch, lokaal draaiend **Energy Management System (EMS)** in Python dat zonder codewijzigingen in de kernlogica kan draaien in twee omgevingen:
1. **Standalone Modus (Windows 11 Laptop / Linux):** Zelfstandige Python-applicatie met ingebouwde lichte Web GUI (FastAPI + vanilla HTML/JS + Chart.js) en een `dry_run`-modus voor veilige simulatie en live testen.
2. **AppDaemon Modus (Home Assistant Green):** Een dunne AppDaemon-wrapper (`appdaemon/apps/solis_ems_app.py`) die dezelfde `core/`-modules aanroept, sensoren uit HA (of rechtstreeks via Modbus TCP) inleest en de berekende planning publiceert naar Home Assistant-entiteiten.

### Strikte scheiding van verantwoordelijkheden
- **`core/` mag GEEN imports bevatten van `appdaemon`, `hassapi`, `fastapi` of `uvicorn`.**
- Alle wiskunde, database-logica (SQLite), weer/tarief-fetchers, zelflerende verbruiksvoorspelling en Modbus TCP-communicatie wonen uitsluitend in `core/`.
- Beide runners injecteren hun configuratie via één gedeeld dataclass/config-object (`EMSConfig`).

---

## 2. Hardware- & Domeincontext (Vaste Parameters)
- **Locatie & PV-installatie:** Nazareth, België (`lat: 50.958`, `lon: 3.596`), 13.92 kWp (Longi 480 Wp), hellingshoek `45°`, azimut `148°` (OZO).
- **Omvormer:** Solis S6-EH3P10K-H-EU (10 kW 3-fase hybride).
- **Batterij:** Dyness Stack100 hoogspanningsbatterij (`60.0 kWh` nominaal, `10.0 kW` max laden/ontladen).
- **Net & Tarieven:** 3x25A aansluiting (~17.3 kW limiet), Energy Knights dynamische kwartiertarieven, en **Fluvius capaciteitstarief** (maandelijkse kwartierpiek weging, minimumvloer `2.5 kW`).
- **Hardwarebescherming (KRITIEK):** Schrijf hoogfrequente laad-/ontlaadcommando's **uitsluitend naar vluchtige RAM-registers** op de Solis S6 (bijv. via Modbus TCP proxy op poort `1502`). Schrijf **NOOIT** in een lus naar niet-vluchtige EEPROM-registers.

### Fluvius capaciteitstarief — verplichte EMS-regels
Het capaciteitstarief is geen extra kWh-kost, maar een netkost op basis van gelijktijdig afnemen:

- Met een digitale meter meet Fluvius het elektrische verbruik per **15 minuten**.
- De **maandpiek** is de hoogste gemiddelde afname in één kwartier gedurende die maand, uitgedrukt in kW.
- De minimale bijdrage bedraagt **2,5 kW**. Onder deze waarde geldt de maandpiek als 2,5 kW.
- Injectiepieken tellen niet mee voor het capaciteitstarief. Een batterij die PV terug levert kan dus geen afnamepiek verhogen; een batterij die tegelijk uit het net laadt wel.
- De geoptimaliseerde EMS-piek is een **voorspelde of geplande kW-piek**, geen kWh-hoeveelheid. Eén kwartier van 3,0 kW is 0,75 kWh in dat kwartier.
- De netto-afname voor elk kwartier is:

  $$
  P_{net,import,t}=\max(0,P_{huis,t}-P_{PV,t}+P_{batterij\ laden,t}-P_{batterij\ ontladen,t})
  $$

- Elke netlading maakt de geplande maandpiek groter:

  $$
  P_{maand}=\max(P_{capaciteit\,vloer},\ \max_t P_{net,import,t},\ P_{gemeten\,maandpiek})
  $$

- De huidige code bewaakt `capacity_peak_kw` en de gemeten P1-maandpiek als ondergrenzen. De MILP-piekvariabele moet altijd gelijk zijn aan of groter zijn dan de maximum kwartierimport.
- Confort-, Trading- en Self-use-profielen mogen netladen alleen als het totale voordeel de verwachte extra `kW × capaciteitstarief/kW` plus omvormerverlies en geschatte batterijsleeftijd rechtvaardigt.
- Sla op in tests: een kwartier met 2 kW huisbelasting plus 3 kW netladen moet een maandpiek van minstens 5 kW plannen; injectie zonder netafname blijft buiten de capaciteitspiek.

Officiële bronnen:

- [Vlaamse Nutsregulator: capaciteitstarief](https://www.vlaamsenutsregulator.be/elektriciteit-en-aardgas/nettarieven/capaciteitstarief)
- [Fluvius: hoe wordt het capaciteitstarief aangerekend](https://www.fluvius.be/nl/factuur-en-tarieven/capaciteitstarief/gezinnen-en-kleine-ondernemingen/aangerekend)
- [Fluvius: hoe kan ik mijn factuur verlagen](https://www.fluvius.be/nl/factuur-en-tarieven/capaciteitstarief/gezinnen-en-kleine-ondernemingen/factuur-verlagen)

---

## 3. Mappenstructuur
```text
EngMaSys/
├── AGENTS.md
├── config.yaml                 # Gedeelde instellingen (IP, poort, batterijlimieten, dry_run)
├── requirements.txt            # Lean dependencies (zie sectie 4)
├── core/
│   ├── __init__.py
│   ├── models.py               # Dataclasses (SystemState, ForecastData, ScheduleResult, EMSConfig)
│   ├── storage.py              # SQLite opslag (metingen, geleerde dagprofielen, audit-logs)
│   ├── learner.py              # Zelflerende verbruiksvoorspeller (EWMA + intraday bias-correctie)
│   ├── forecasters.py          # Open-Meteo GTI zonnestraling & dynamische kwartierprijzen
│   ├── location.py             # Adresgeocodering naar gemeente en coördinaten
│   ├── fluvius.py              # Officiële Fluvius-netgebieden en afnametarieven
│   ├── optimizer.py            # MILP optimalisatie met scipy.optimize.milp (HiGHS)
│   ├── modbus_client.py        # Modbus TCP client (pymodbus) met dry_run & watchdog fallback
│   └── engine.py               # Orkestrator: voert 1 volledige EMS-cyclus uit (run_cycle())
├── standalone/
│   ├── main.py                 # Start FastAPI webserver + achtergrondscheduler (elke 15 min)
│   └── static/
│       └── index.html          # Enkelvoudige, zelfvoorzienende Web GUI (geen zware JS build-tools)
└── appdaemon/
    └── apps/
        ├── apps.yaml           # AppDaemon configuratie
        └── solis_ems_app.py    # Wrapper rond core.engine.EMSEngine
```

## 4. Technische Randvoorwaarden & Code-standaarden

1. Lean & Compatible met HA Green (ARM64, 4 GB RAM):
   - Gebruik uitsluitend lichte packages: numpy, scipy, pymodbus>=3.6.0, requests, pyyaml, en (alleen voor standalone) fastapi, uvicorn.
   - Geen zware ML-frameworks (geen PyTorch/TensorFlow/Pandas). Gebruik standaard sqlite3 en numpy arrays.
2. Zelflerende Verbruiksvoorspelling (`core/learner.py`):
   - Bereken het werkelijke huishoudverbruik (`P_load`) los van PV-opbrengst en batterijacties.
   - Houd per dagtype (weekday, weekend) en per kwartier (0..95) een basisprofiel bij in SQLite, bijgewerkt via Exponentially Weighted Moving Average (EWMA) (`alpha ~= 0.20`).
   - Pas intraday bias-correctie toe: als het actuele verbruik in de afgelopen uren significant afwijkt van het verwachte profiel (bijv. thuiswerkdag of weekenddienst), schaal dan de voorspelling voor de komende 3 uur proportioneel bij met exponentiële demping.
3. MILP Optimalisatie (`core/optimizer.py`):
   - Gebruik `scipy.optimize.milp` (HiGHS solver) over een rollende horizon van 96 kwartieren (24 uur).
   - Minimaliseer: `sum(Import_t * Prijs_in,t - Export_t * Prijs_uit,t + Slijtagekost) + Piekboete_Fluvius`.
   - Zorg dat de uitvoertijd ruim onder 200 ms blijft.
4. Veiligheid & Foutafhandeling (`core/modbus_client.py`):
   - Ondersteun `dry_run: true` (leest wel uit of gebruikt simulatiedata, logt geplande schrijfacties zonder Modbus-schrijfcommando's te sturen).
   - Implementeer een fail-safe: als een API-call (weer of prijzen) faalt, val terug op de laatst bekende geldige voorspelling; als de solver faalt, schakel terug naar standaard self-use modus.
5. Specificatie Web GUI (`standalone/`):
   - Bouw één strakke, lokaal gehoste webpagina (`standalone/static/index.html`) bediend door FastAPI:
     - Live Status Kaarten: Huidige batterij-SoC (%), PV-vermogen (kW), Huisverbruik (kW), Actief EMS-setpoint (kW laden/ontladen) en Modus (DRY-RUN / LIVE).
     - Interactieve 24-uurs Grafiek: Gecombineerde tijdlijn per kwartier met voorspeld huishoudverbruik, PV-opbrengst, batterijvermogen, SoC-curve en tarieven.
     - Besturingselementen: "Nu herberekenen", "Schakel Dry-Run / Live" en "Simuleer dagprofiel".
6. Specificatie AppDaemon Wrapper (`appdaemon/apps/solis_ems_app.py`):
   - Gebruik `hassapi.Hass` en plan `run_every` op elke kwartierwissel (00, 15, 30, 45).
   - Roep `EMSEngine.run_cycle()` aan met dezelfde `config.yaml` en SQLite-pad (`/config/appdaemon/apps/solis_ems/ems_data.sqlite`).
   - Schrijf de uitkomsten van het 24-uurs plan naar HA-entiteiten, met attributen voor de kwartierlijst.
7. Bouwvolgorde voor de Agent:
   - Implementeer eerst `core/models.py`, `core/storage.py` en `core/learner.py` met unit-tests voor de EWMA-leercurve en intraday-correctie.
   - Implementeer `core/forecasters.py` (Open-Meteo GTI voor 45°/148° + mock/live tarief-adapter) en `core/optimizer.py` (MILP solver).
   - Implementeer `core/modbus_client.py` en `core/engine.py` met volledige ondersteuning voor dry-run en offline simulatie.
   - Bouw `standalone/main.py` en `standalone/static/index.html` zodat alles direct op Windows 11 te starten en te testen is via `python -m standalone.main`.
   - Voeg als laatste `appdaemon/apps/solis_ems_app.py` en `apps.yaml` toe zonder wijzigingen aan `core/`.

### Direct starten op Windows
1. Maak een lege map `solis-ems` aan en sla bovenstaande tekst op als `AGENTS.md`.
2. Geef de terminal-agent de opdracht: "Lees AGENTS.md en bouw stap 1 tot en met 4 zodat ik de Web GUI op Windows kan starten in dry-run modus."
3. Zodra het op je laptop naar wens werkt, kopieer je de map (inclusief `ems_data.sqlite`) naar `/config/appdaemon/apps/solis-ems/` op Home Assistant Green en voeg je de app toe in `apps.yaml`.

<ElicitationsGroup message="Wil je meteen een volgende bouwsteen voorbereiden?">
  <Elicitation label="Open-Meteo & tarieven code" query="Schrijf de exacte Python-code voor core/forecasters.py met Open-Meteo GTI (45° helling, 148° azimut in Nazareth) en een parser voor kwartiertarieven."/>
  <Elicitation label="Solis S6 RAM-registers checken" query="Welke exacte Modbus TCP holding- en inputregisters gebruikt de Solis S6-EH3P10K-H-EU voor RAM-sturing en uitlezing?"/>
  <Elicitation label="AppDaemon apps.yaml opzetten" query="Geef de volledige apps.yaml en solis_ems_app.py wrapper voor Home Assistant AppDaemon inclusief ApexCharts-compatibele output."/>
</ElicitationsGroup>
