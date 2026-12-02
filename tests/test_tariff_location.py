import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import Mock, patch
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from core.fluvius import FluviusTariffProvider, _xlsx_rates, operator_for_municipality
from core.forecasters import TariffAdapter, quarter_hours
from core.location import geocode_address
from core.models import EMSConfig


class TariffLocationTests(unittest.TestCase):
    def test_energy_knights_official_formulas_apply_to_belpex_quarters(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        stamps = [start, start + timedelta(minutes=15)]
        config = EMSConfig()
        response = Mock()
        response.json.return_value = {
            "unix_seconds": [stamp.timestamp() for stamp in stamps],
            "price": [100.0, 200.0],
            "unit": "EUR / MWh",
        }
        with patch("core.forecasters.requests.get", return_value=response) as get:
            purchase, injection = TariffAdapter(config).fetch_energy_knights_prices(stamps)
        self.assertAlmostEqual(purchase[0], 0.1166)
        self.assertAlmostEqual(purchase[1], 0.22578)
        self.assertAlmostEqual(injection[0], 0.088)
        self.assertAlmostEqual(injection[1], 0.188)
        self.assertEqual(get.call_args.kwargs["params"]["bzn"], "BE")

    def test_energy_knights_estimates_unpublished_prices_from_four_matching_weekdays(self):
        brussels = ZoneInfo("Europe/Brussels")
        target = datetime(2026, 11, 28, 12, 0, tzinfo=brussels)
        history = [
            target - timedelta(days=7 * weeks)
            for weeks in range(1, 5)
        ]
        stamps = [*history, target + timedelta(minutes=15)]
        response = Mock()
        response.json.return_value = {
            "unix_seconds": [stamp.timestamp() for stamp in stamps],
            "price": [100.0, 200.0, 300.0, 400.0, 500.0],
            "unit": "EUR / MWh",
        }

        with patch("core.forecasters.requests.get", return_value=response):
            purchase, injection, estimated, method, warnings, available = TariffAdapter(
                EMSConfig()
            ).fetch_energy_knights_prices_with_estimates(
                [target, target + timedelta(minutes=15)]
            )

        self.assertAlmostEqual(purchase[0], (250.0 * 1.03 + 7.0) / 1000 * 1.06)
        self.assertAlmostEqual(purchase[1], 0.55332)
        self.assertAlmostEqual(injection[0], 0.238)
        self.assertEqual(estimated, [True, False])
        self.assertEqual(available, [True, True])
        self.assertEqual(method, "historische medianen")
        self.assertTrue(any("fundamentals niet beschikbaar" in warning.lower() for warning in warnings))

    def test_energy_knights_price_estimate_uses_solar_and_residual_load_fundamentals(self):
        brussels = ZoneInfo("Europe/Brussels")
        target = datetime(2026, 11, 28, 12, 0, tzinfo=brussels)
        price_epochs = []
        market_prices = []
        generation_rows = []
        for index in range(28):
            day = target.date() - timedelta(days=28 - index)
            stamp = datetime.combine(day, datetime.min.time(), tzinfo=brussels).replace(hour=12)
            price_epochs.append(stamp.timestamp())
            market_prices.append(100.0 + 2.0 * index)
            generation_rows.append({
                "timestamp": stamp.isoformat(),
                "values": {
                    "residual_load": 8000.0 + 100.0 * index,
                    "solar": 100.0 * index,
                    "hydro_run_of_river": 50.0,
                    "hydro_pumped_storage": 25.0,
                    "hydro_pumped_storage_consumption": -10.0,
                },
            })

        price_response = Mock()
        price_response.json.return_value = {
            "unix_seconds": price_epochs,
            "price": market_prices,
            "unit": "EUR / MWh",
        }
        generation_response = Mock()
        generation_response.json.return_value = {"data": generation_rows}
        solar_response = Mock()
        solar_response.json.return_value = {
            "data": [{
                "timestamp": target.isoformat(),
                "values": {"solar": 2500.0},
            }]
        }

        with patch(
            "core.forecasters.requests.get",
            side_effect=[price_response, generation_response, solar_response],
        ):
            purchase, _, estimated, method, warnings, available = TariffAdapter(
                EMSConfig()
            ).fetch_energy_knights_prices_with_estimates([target])

        self.assertTrue(estimated[0])
        self.assertTrue(available[0])
        self.assertEqual(
            method,
            "modelraming: historische mediaan + PV-/residuallastcorrectie",
        )
        self.assertTrue(any("geen officiële EUPHEMIA-prijs" in warning for warning in warnings))
        self.assertAlmostEqual(purchase[0], (92.0 * 1.03 + 7.0) / 1000 * 1.06)

    def test_disabling_d2_forecast_hides_missing_prices_and_uses_neutral_solver_price(self):
        brussels = ZoneInfo("Europe/Brussels")
        today = datetime(2026, 1, 1, 12, 0, tzinfo=brussels)
        d2 = today + timedelta(days=2)
        market_stamps = [today, *(d2 - timedelta(days=7 * weeks) for weeks in range(1, 5))]
        response = Mock()
        response.json.return_value = {
            "unix_seconds": [stamp.timestamp() for stamp in market_stamps],
            "price": [120.0, 100.0, 110.0, 130.0, 140.0],
            "unit": "EUR / MWh",
        }

        with patch("core.forecasters.requests.get", return_value=response) as get:
            purchase, injection, estimated, _, warnings, available = (
                TariffAdapter(EMSConfig()).fetch_energy_knights_prices_with_estimates(
                    [today, d2],
                    forecast_d2=False,
                )
            )

        self.assertEqual(estimated, [False, False])
        self.assertEqual(available, [True, False])
        self.assertEqual(purchase[0], purchase[1])
        self.assertEqual(injection[0], injection[1])
        self.assertEqual(get.call_count, 1)
        self.assertTrue(any("D+2-prijsprognose uitgeschakeld" in warning for warning in warnings))

    def test_no_solar_option_means_no_energy_knights_injection_credit(self):
        stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        response = Mock()
        response.json.return_value = {
            "unix_seconds": [stamp.timestamp()],
            "price": [100.0],
            "unit": "EUR / MWh",
        }
        config = EMSConfig(energy_knights_solar_option=False)
        with patch("core.forecasters.requests.get", return_value=response):
            _, injection = TariffAdapter(config).fetch_energy_knights_prices([stamp])
        self.assertEqual(injection, [0.0])

    def test_quarter_hour_prices_distinguish_repeated_dst_hour(self):
        brussels = ZoneInfo("Europe/Brussels")
        repeated_hour = datetime(2026, 10, 25, 2, 15, tzinfo=brussels)
        timestamps = [repeated_hour, repeated_hour.replace(fold=1)]
        response = Mock()
        response.json.return_value = {
            "unix_seconds": [stamp.timestamp() for stamp in timestamps],
            "price": [500.0, 600.0],
            "unit": "EUR / MWh",
        }
        with patch("core.forecasters.requests.get", return_value=response):
            purchase, injection = TariffAdapter(EMSConfig()).fetch_energy_knights_prices(timestamps)
        self.assertAlmostEqual(purchase[0], 0.55332)
        self.assertAlmostEqual(purchase[1], 0.6625)
        self.assertAlmostEqual(injection[0], 0.488)
        self.assertAlmostEqual(injection[1], 0.588)

    def test_quarter_hour_horizon_is_96_absolute_intervals_across_dst(self):
        start = datetime(2026, 10, 25, tzinfo=ZoneInfo("Europe/Brussels"))
        stamps = quarter_hours(start)
        self.assertEqual(len(stamps), 96)
        self.assertTrue(all(
            right.timestamp() - left.timestamp() == 900
            for left, right in zip(stamps, stamps[1:])
        ))

    def test_fluvius_xlsx_extracts_peak_and_consumption_rates(self):
        shared_strings = (
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>Gemiddelde maandpiek</t></si><si><t>EUR/kW/maand</t></si>'
            '<si><t>kWh-tarief</t></si><si><t>EUR/kWh</t></si>'
            '<si><t>Afnameklanten op laagspanningsnet met piekmeting</t></si></sst>'
        )
        worksheet = (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="14"><c r="B14" t="s"><v>4</v></c></row>'
            '<row r="15"><c r="B15" t="s"><v>0</v></c>'
            '<c r="D15"><v>EUR/kW/jaar</v></c><c r="N15"><v>54.2009816</v></c></row>'
            '<row r="16"><c r="B16"><v>of</v></c><c r="D16" t="s"><v>1</v></c>'
            '<c r="N16"><v>4.5167485</v></c></row>'
            '<row r="17"><c r="B17" t="s"><v>2</v></c><c r="D17" t="s"><v>3</v></c>'
            '<c r="N17"><v>0.0259311</v></c></row>'
            '<row r="18"><c r="B18"><v>Afnameklanten op laagspanningsnet met analoge meter</v></c></row>'
            '<row r="20"><c r="B20" t="s"><v>2</v></c><c r="D20" t="s"><v>3</v></c>'
            '<c r="O20"><v>0.0576</v></c></row></sheetData></worksheet>'
        )
        workbook = BytesIO()
        with ZipFile(workbook, "w") as archive:
            archive.writestr("xl/sharedStrings.xml", shared_strings)
            archive.writestr("xl/worksheets/sheet1.xml", worksheet)
        self.assertEqual(_xlsx_rates(workbook.getvalue()), (4.5167485, 0.0259311))

    def test_fluvius_provider_resolves_official_publication_and_workbook(self):
        shared_strings = (
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>Gemiddelde maandpiek</t></si><si><t>EUR/kW/maand</t></si>'
            '<si><t>kWh-tarief</t></si><si><t>EUR/kWh</t></si>'
            '<si><t>Afnameklanten op laagspanningsnet met piekmeting</t></si></sst>'
        )
        worksheet = (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="14"><c r="B14" t="s"><v>4</v></c></row>'
            '<row r="15"><c r="B15" t="s"><v>0</v></c>'
            '<c r="D15"><v>EUR/kW/jaar</v></c><c r="N15"><v>54.0</v></c></row>'
            '<row r="16"><c r="B16"><v>of</v></c><c r="D16" t="s"><v>1</v></c>'
            '<c r="N16"><v>4.5</v></c></row>'
            '<row r="17"><c r="B17" t="s"><v>2</v></c><c r="D17" t="s"><v>3</v></c>'
            '<c r="N17"><v>0.02</v></c></row></sheetData></worksheet>'
        )
        workbook = BytesIO()
        with ZipFile(workbook, "w") as archive:
            archive.writestr("xl/sharedStrings.xml", shared_strings)
            archive.writestr("xl/worksheets/sheet1.xml", worksheet)

        def response(text="", content=b""):
            item = Mock(text=text, content=content)
            item.raise_for_status.return_value = None
            return item

        replies = [
            response(
                '<a href="/nl/publicatie/fluvius-imewo-2026">'
                'Fluvius Imewo distributienettarief afname elektriciteit 2026</a>'
            ),
            response('<a href="/files/imewo-2026.xlsx">Tarieflijst</a>'),
            response(content=workbook.getvalue()),
        ]
        with patch("core.fluvius.requests.get", side_effect=replies):
            rates = FluviusTariffProvider().fetch("fluvius_imewo", 2026)
        self.assertEqual(rates.capacity_eur_kw_month, 4.5)
        self.assertEqual(rates.consumption_eur_kwh, 0.02)
        self.assertTrue(rates.source_url.endswith("imewo-2026.xlsx"))

    def test_known_municipality_maps_to_network_area(self):
        self.assertEqual(operator_for_municipality("Nazareth-De Pinte"), "fluvius_imewo")
        self.assertEqual(operator_for_municipality("Unknown"), "")

    def test_geocoding_filters_results_outside_the_entered_postcode(self):
        response = Mock()
        response.json.return_value = [
            {"display_name": "Brussel", "lat": "50.85", "lon": "4.35", "address": {"postcode": "1000", "city": "Brussel"}},
            {"display_name": "Antwerpen", "lat": "51.22", "lon": "4.40", "address": {"postcode": "2000", "city": "Antwerpen"}},
            {"display_name": "Nazareth", "lat": "50.96", "lon": "3.60", "address": {"postcode": "9810", "municipality": "Nazareth-De Pinte"}},
        ]
        with patch("core.location.requests.get", return_value=response):
            results = geocode_address("Steenweg 239 Nazareth-De Pinte 9810")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["postal_code"], "9810")
        self.assertEqual(results[0]["latitude"], 50.96)


if __name__ == "__main__":
    unittest.main()
