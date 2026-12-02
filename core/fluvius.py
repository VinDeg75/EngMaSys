from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import urljoin
from zipfile import BadZipFile, ZipFile
import xml.etree.ElementTree as ET

import requests

FLUVIUS_TARIFFS_URL = (
    "https://www.fluvius.be/nl/factuur-en-tarieven/netkosten/"
    "netkosten-afname-elektriciteit"
)

NETWORK_AREAS = {
    "fluvius_antwerpen": "Fluvius Antwerpen",
    "fluvius_halle_vilvoorde": "Fluvius Halle-Vilvoorde",
    "fluvius_imewo": "Fluvius Imewo",
    "fluvius_kempen": "Fluvius Kempen",
    "fluvius_limburg": "Fluvius Limburg",
    "fluvius_midden_vlaanderen": "Fluvius Midden-Vlaanderen",
    "fluvius_west": "Fluvius West",
    "fluvius_zenne_dijle": "Fluvius Zenne-Dijle",
}

_MUNICIPALITY_AREAS = {
    "nazareth": "fluvius_imewo",
    "nazareth-de pinte": "fluvius_imewo",
    "de pinte": "fluvius_imewo",
}
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class FluviusTariffError(RuntimeError):
    pass


@dataclass(frozen=True)
class FluviusTariff:
    operator: str
    year: int
    capacity_eur_kw_month: float
    consumption_eur_kwh: float
    source_url: str


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join(" ".join(self._text).split())))
            self._href = None
            self._text = []


def operator_for_municipality(name: str) -> str:
    return _MUNICIPALITY_AREAS.get(name.strip().casefold(), "")


def _links(html: str) -> list[tuple[str, str]]:
    parser = _LinkParser()
    parser.feed(html)
    return parser.links


def _xlsx_rates(contents: bytes) -> tuple[float, float]:
    try:
        with ZipFile(BytesIO(contents)) as workbook:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in workbook.namelist():
                root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
                shared = [
                    "".join(node.text or "" for node in item.findall(".//m:t", _NS))
                    for item in root.findall("m:si", _NS)
                ]
            sheet_name = next(
                name for name in workbook.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            )
            root = ET.fromstring(workbook.read(sheet_name))
    except (BadZipFile, ET.ParseError, StopIteration, KeyError) as exc:
        raise FluviusTariffError("Fluvius-publicatie is geen leesbaar XLSX-tariefbestand") from exc

    table_rows: list[dict[str, str]] = []
    for row in root.findall(".//m:sheetData/m:row", _NS):
        cells: dict[str, str] = {}
        for cell in row.findall("m:c", _NS):
            value = cell.find("m:v", _NS)
            text = value.text if value is not None else ""
            if cell.get("t") == "s" and text:
                text = shared[int(text)]
            inline = cell.find("m:is/m:t", _NS)
            if inline is not None:
                text = inline.text or ""
            cells[cell.get("r", "")] = text.strip()
        table_rows.append({
            "label": cells.get(f"B{row.get('r')}", ""),
            "unit": cells.get(f"D{row.get('r')}", ""),
            "peak_value": cells.get(f"N{row.get('r')}", ""),
        })

    peak_rate = None
    kwh_rate = None
    peak_metering_group = False
    for index, row in enumerate(table_rows):
        if row["label"].startswith("Afnameklanten op laagspanningsnet"):
            peak_metering_group = "met piekmeting" in row["label"]
        if not peak_metering_group:
            continue
        if row["label"] == "Gemiddelde maandpiek":
            peak_rate = next(
                (
                    candidate["peak_value"]
                    for candidate in table_rows[index:index + 3]
                    if candidate["unit"] == "EUR/kW/maand"
                ),
                None,
            )
        if (
            row["label"] == "kWh-tarief"
            and row["unit"] == "EUR/kWh"
            and row["peak_value"]
        ):
            kwh_rate = row["peak_value"]

    try:
        if peak_rate is None or kwh_rate is None:
            raise ValueError("De laagspanningskolom 'piekmeting' ontbreekt")
        return float(peak_rate), float(kwh_rate)
    except ValueError as exc:
        raise FluviusTariffError(f"Tariefbedragen ontbreken of zijn ongeldig: {exc}") from exc


class FluviusTariffProvider:
    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout

    def fetch(self, operator: str, year: int) -> FluviusTariff:
        if operator not in NETWORK_AREAS:
            raise ValueError("Selecteer een geldig Fluvius-netgebied")
        response = requests.get(FLUVIUS_TARIFFS_URL, timeout=self.timeout)
        response.raise_for_status()
        area_name = NETWORK_AREAS[operator]
        publication = next(
            (
                href for href, label in _links(response.text)
                if area_name.casefold() in label.casefold()
                and "afname elektriciteit" in label.casefold()
                and str(year) in label
            ),
            None,
        )
        if not publication:
            raise FluviusTariffError(
                f"Fluvius heeft geen officiële afname-tarieflijst gevonden voor {area_name} in {year}"
            )
        publication_url = urljoin(FLUVIUS_TARIFFS_URL, publication)
        page = requests.get(publication_url, timeout=self.timeout)
        page.raise_for_status()
        xlsx_path = next(
            (href for href, _ in _links(page.text) if ".xlsx" in href.casefold()),
            None,
        )
        if not xlsx_path:
            raise FluviusTariffError(f"De Fluvius-publicatiepagina voor {area_name} bevat geen XLSX-tariefbestand")
        source_url = urljoin(publication_url, xlsx_path)
        workbook = requests.get(source_url, timeout=self.timeout)
        workbook.raise_for_status()
        capacity_rate, consumption_rate = _xlsx_rates(workbook.content)
        return FluviusTariff(
            operator=operator,
            year=year,
            capacity_eur_kw_month=capacity_rate,
            consumption_eur_kwh=consumption_rate,
            source_url=source_url,
        )
