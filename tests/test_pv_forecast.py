import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from core.engine import EMSEngine
from core.forecasters import (
    OpenMeteoForecaster,
    open_meteo_azimuth,
    plane_of_array_irradiance,
    temperature_adjusted_pv_kw,
)
from core.models import EMSConfig


class PVForecastTests(unittest.TestCase):
    def test_compass_azimuth_is_converted_to_open_meteo_convention(self):
        self.assertEqual(open_meteo_azimuth(148), -32)
        self.assertEqual(open_meteo_azimuth(90), -90)
        self.assertEqual(open_meteo_azimuth(180), 0)
        self.assertEqual(open_meteo_azimuth(-90), 90)
        self.assertEqual(open_meteo_azimuth(0), -180)

    def test_pv_power_is_derated_by_estimated_cell_temperature(self):
        cool_day = temperature_adjusted_pv_kw(1.0, 800, 25, -0.35, 45)
        hot_day = temperature_adjusted_pv_kw(1.0, 800, 35, -0.35, 45)
        self.assertAlmostEqual(cool_day, 0.6278)
        self.assertLess(hot_day, cool_day)
        self.assertEqual(temperature_adjusted_pv_kw(1.0, 0, 35, -0.35, 45), 0.0)

    def test_five_day_provider_returns_hourly_pv_and_air_temperature(self):
        start = datetime(2026, 6, 1, tzinfo=timezone.utc)
        response = Mock()
        response.json.return_value = {
            "hourly": {
                "time": [start.isoformat(), (start + timedelta(hours=1)).isoformat()],
                "global_tilted_irradiance": [800, 800],
                "temperature_2m": [25, 35],
            }
        }
        config = EMSConfig(pv_strings=[{
            "name": "PV", "peak_kw": 1.0, "azimuth": 148, "tilt": 45,
        }])
        forecaster = OpenMeteoForecaster(config, Mock())

        with patch("core.forecasters.requests.get", return_value=response) as get:
            result = forecaster.fetch_pv_forecast(start, hours=2)

        self.assertEqual(len(result.timestamps), 2)
        self.assertEqual(result.temperature_c, [25.0, 35.0])
        self.assertLess(result.pv_kw[1], result.pv_kw[0])
        self.assertIn("temperature_2m", get.call_args.kwargs["params"]["hourly"])
        self.assertEqual(get.call_args.kwargs["params"]["azimuth"], -32)
        self.assertEqual(get.call_args.kwargs["params"]["timezone"], "UTC")

    def test_old_pv_cache_without_azimuth_convention_is_not_reused(self):
        with TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=False,
                tariff_provider="simulation",
                database_path=str(Path(directory) / "ems.sqlite"),
            )
            engine = EMSEngine(config)
            engine.learner.predict = Mock(return_value=[1.0] * 4)
            engine.weather.fetch_pv_and_temperature = Mock(
                side_effect=RuntimeError("weather unavailable")
            )
            engine.storage.save_forecast("latest", {"pv_kw": [0.0] * 4})
            stamps = [datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(4)]

            with self.assertRaisesRegex(RuntimeError, "geen passende cache"):
                engine._forecast(stamps, observed_load_kw=1.0)

    def test_historical_archive_models_pv_from_measured_radiation_and_temperature(self):
        start = datetime(2025, 6, 20, tzinfo=timezone.utc)
        response = Mock()
        response.json.return_value = {
            "hourly": {
                "time": [(start + timedelta(hours=index)).isoformat() for index in range(24)],
                "temperature_2m": [20.0] * 24,
                "shortwave_radiation": [500.0] * 24,
                "direct_radiation": [300.0] * 24,
                "diffuse_radiation": [200.0] * 24,
            }
        }
        config = EMSConfig(pv_strings=[{
            "name": "PV", "peak_kw": 1.0, "azimuth": 180, "tilt": 35,
        }])
        forecaster = OpenMeteoForecaster(config, Mock())

        with patch("core.forecasters.requests.get", return_value=response) as get:
            pv_kw, temperature_c = forecaster.fetch_historical_pv_and_temperature(
                [start + timedelta(hours=12)]
            )

        self.assertEqual(len(pv_kw), 1)
        self.assertGreater(pv_kw[0], 0)
        self.assertEqual(temperature_c, [20.0])
        self.assertEqual(
            get.call_args.kwargs["params"]["hourly"],
            "temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation",
        )
        south_irradiance = plane_of_array_irradiance(
            500, 300, 200, start + timedelta(hours=12), 50.958, 3.596, 35, 180,
        )
        north_irradiance = plane_of_array_irradiance(
            500, 300, 200, start + timedelta(hours=12), 50.958, 3.596, 35, 0,
        )
        self.assertGreater(south_irradiance, north_irradiance)

    def test_historical_archive_request_covers_brussels_midnight_in_utc(self):
        brussels = ZoneInfo("Europe/Brussels")
        local_midnight = datetime(2025, 6, 20, tzinfo=brussels)
        archive_start = datetime(2025, 6, 19, tzinfo=timezone.utc)
        response = Mock()
        response.json.return_value = {
            "hourly": {
                "time": [
                    (archive_start + timedelta(hours=index)).isoformat()
                    for index in range(48)
                ],
                "temperature_2m": [20.0] * 48,
                "shortwave_radiation": [500.0] * 48,
                "direct_radiation": [300.0] * 48,
                "diffuse_radiation": [200.0] * 48,
            }
        }
        forecaster = OpenMeteoForecaster(EMSConfig(), Mock())

        with patch("core.forecasters.requests.get", return_value=response) as get:
            pv_kw, _ = forecaster.fetch_historical_pv_and_temperature([
                local_midnight,
                local_midnight + timedelta(hours=12),
            ])

        params = get.call_args.kwargs["params"]
        self.assertEqual(params["timezone"], "UTC")
        self.assertEqual(params["start_date"], "2025-06-19")
        self.assertEqual(params["end_date"], "2025-06-20")
        self.assertEqual(len(pv_kw), 2)
        self.assertGreater(pv_kw[1], 0)

    def test_simulation_exposes_five_days_of_hourly_pv_and_temperature(self):
        with TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=True,
                database_path=str(Path(directory) / "ems.sqlite"),
            )
            result = EMSEngine(config).pv_five_day_forecast()

        self.assertEqual(len(result.timestamps), 120)
        self.assertEqual(len(result.pv_kw), 120)
        self.assertEqual(len(result.temperature_c), 120)
        self.assertIn("temperatuur", result.source)


if __name__ == "__main__":
    unittest.main()
