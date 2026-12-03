import math
import tempfile
import unittest
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from core.da_price_forecaster import (
    FEATURE_NAMES,
    NODES,
    DayAheadPriceForecaster,
)
from core.engine import BRUSSELS
from core.models import EMSConfig
from core.storage import EMSStorage


class DayAheadPriceForecasterTests(unittest.TestCase):
    def setUp(self):
        self.config = EMSConfig(database_path=":memory:")
        self.storage = EMSStorage(":memory:")
        self.addCleanup(self.storage.close)
        self.forecaster = DayAheadPriceForecaster(self.config, self.storage)

    def test_forecast_timestamps_are_288_brussels_quarters(self):
        stamps = self.forecaster._forecast_timestamps()

        self.assertEqual(len(stamps), 288)
        self.assertTrue(all(stamp.tzinfo == BRUSSELS for stamp in stamps))
        epochs = [int(stamp.timestamp()) for stamp in stamps]
        self.assertTrue(all(right - left == 900 for left, right in zip(epochs, epochs[1:])))
        self.assertEqual(stamps[0].hour, 0)
        self.assertEqual(stamps[0].minute, 0)

    def test_weather_parser_aligns_minutely_and_interpolates_hourly(self):
        stamps = [
            datetime(2026, 11, 26, 0, minute, tzinfo=timezone.utc)
            for minute in (0, 15, 30, 45)
        ]
        payload = {
            "minutely_15": {
                "time": ["2026-11-26T00:00", "2026-11-26T00:15", "2026-11-26T00:30", "2026-11-26T00:45"],
                "temperature_2m": [4.0, 4.5, 5.0, 5.5],
                "shortwave_radiation": [0.0, 10.0, 20.0, 30.0],
            },
            "hourly": {
                "time": ["2026-11-26T00:00", "2026-11-26T01:00"],
                "wind_speed_100m": [5.0, 9.0],
            },
        }

        result = self.forecaster._parse_weather_series(
            payload,
            NODES["be_central"],
            stamps,
        )

        self.assertEqual(result["temperature_2m"], [4.0, 4.5, 5.0, 5.5])
        self.assertEqual(result["wind_speed_100m"], [5.0, 6.0, 7.0, 8.0])

    def test_forecast_request_uses_three_calendar_days_and_meters_per_second(self):
        start = datetime(2026, 11, 26, tzinfo=BRUSSELS)
        stamps = [start + timedelta(minutes=15 * index) for index in range(288)]
        raw_times = [
            (start.astimezone(timezone.utc) + timedelta(minutes=15 * index))
            .replace(tzinfo=None).isoformat(timespec="minutes")
            for index in range(288)
        ]
        payload = {
            "minutely_15": {
                "time": raw_times,
                "temperature_2m": [5.0] * 288,
                "shortwave_radiation": [0.0] * 288,
            },
            "hourly": {
                "time": [
                    (start.astimezone(timezone.utc) + timedelta(hours=index))
                    .replace(tzinfo=None).isoformat(timespec="minutes")
                    for index in range(73)
                ],
                "temperature_2m": [5.0] * 73,
                "shortwave_radiation": [0.0] * 73,
                "wind_speed_100m": [7.0] * 73,
            },
        }
        response = Mock()
        response.json.return_value = payload
        response.raise_for_status.return_value = None

        with patch("core.da_price_forecaster.requests.get", return_value=response) as get:
            self.forecaster._forecast_node("be_central", NODES["be_central"], stamps)

        params = get.call_args.kwargs["params"]
        self.assertEqual(params["forecast_days"], 3)
        self.assertEqual(params["wind_speed_unit"], "ms")
    def test_wind_capacity_factor_uses_cut_in_and_cut_out_thresholds(self):
        self.assertEqual(self.forecaster._wind_capacity_factor(2.9), 0.0)
        self.assertEqual(self.forecaster._wind_capacity_factor(3.0), 0.0)
        self.assertAlmostEqual(self.forecaster._wind_capacity_factor(12.5), 1.0)
        self.assertEqual(self.forecaster._wind_capacity_factor(25.1), 0.0)

    def test_forecast_uses_heuristic_then_overwrites_published_prices(self):
        stamps = [
            datetime(2026, 11, 26, tzinfo=BRUSSELS) + timedelta(minutes=15 * index)
            for index in range(288)
        ]
        weather = {
            name: {
                variable: [5.0] * 288 if "temperature" in variable
                else [7.0] * 288 if "wind_speed" in variable
                else [0.0] * 288
                for variable in (*node["minutely"], *node["hourly"])
            }
            for name, node in NODES.items()
        }
        feature = {name: 0.0 for name in FEATURE_NAMES}
        feature.update({
            "marginal_gas_eur_mwh": 90.0,
            "gas_x_residual_proxy": 90.0,
        })
        with (
            patch.object(self.forecaster, "_forecast_timestamps", return_value=stamps),
            patch.object(self.forecaster, "_fetch_forecast_weather", return_value=weather),
            patch.object(self.forecaster, "_feature_rows", return_value=[feature] * 288),
            patch.object(self.forecaster, "_official_prices", return_value=(
                {
                    int(stamps[0].timestamp()): 123.0,
                    int(stamps[200].timestamp()): 180.0,
                },
                "test",
                None,
            )),
        ):
            rows = self.forecaster.get_72h_price_forecast()

        self.assertEqual(len(rows), 288)
        self.assertEqual(rows[0]["official_epex_eur_mwh"], 123.0)
        self.assertEqual(rows[0]["blended_eur_mwh"], 123.0)
        self.assertIsNone(rows[1]["official_epex_eur_mwh"])
        self.assertEqual(rows[1]["blended_eur_mwh"], rows[1]["predicted_eur_mwh"])
        self.assertEqual(rows[0]["timestamp"], stamps[0].isoformat())
        self.assertIsNotNone(rows[191]["predicted_eur_mwh"])
        self.assertIsNone(rows[192]["predicted_eur_mwh"])
        self.assertIsNone(rows[192]["blended_eur_mwh"])
        self.assertFalse(rows[192]["price_available"])
        self.assertEqual(rows[200]["official_epex_eur_mwh"], 180.0)
        self.assertEqual(rows[200]["blended_eur_mwh"], 180.0)
        self.assertTrue(rows[200]["price_available"])

    def test_calibration_persists_ridge_model_when_at_least_14_days_are_available(self):
        with tempfile.TemporaryDirectory() as directory:
            config = EMSConfig(
                database_path=":memory:",
                da_calibration_window_days=30,
            )
            forecaster = DayAheadPriceForecaster(
                config,
                self.storage,
                model_path=Path(directory) / "da_forecaster_model.json",
            )

            def prices_for_range(start, end):
                first = datetime.combine(start, time.min, BRUSSELS)
                last = datetime.combine(end, time.min, BRUSSELS)
                stamps = forecaster._quarter_hour_timestamps(first, last)
                return {int(stamp.timestamp()): 80.0 + stamp.hour for stamp in stamps}

            def weather_for_stamps(stamps):
                return {
                    name: {
                        variable: [5.0] * len(stamps) if "temperature" in variable
                        else [7.0] * len(stamps) if "wind_speed" in variable
                        else [100.0] * len(stamps)
                        for variable in (*node["minutely"], *node["hourly"])
                    }
                    for name, node in NODES.items()
                }

            with (
                patch.object(forecaster, "_fetch_historical_prices", side_effect=prices_for_range),
                patch.object(forecaster, "_fetch_historical_weather", side_effect=weather_for_stamps),
            ):
                result = forecaster.calibrate_model()

            self.assertTrue(result["calibrated"])
            self.assertGreaterEqual(result["training_days"], 14)
            self.assertTrue((Path(directory) / "da_forecaster_model.json").exists())
            self.assertEqual(len(forecaster._model["coefficients"]), len(FEATURE_NAMES))
            restored = DayAheadPriceForecaster(
                config,
                self.storage,
                model_path=Path(directory) / "da_forecaster_model.json",
            )
            self.assertTrue(restored.model_status()["calibrated"])
            prediction = restored._predict([{
                feature: 0.0 for feature in FEATURE_NAMES
            }])
            self.assertEqual(len(prediction), 1)
            self.assertTrue(math.isfinite(prediction[0]))


if __name__ == "__main__":
    unittest.main()
