import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.engine import EMSEngine
from core.models import EMSConfig, ForecastData


class EngineTradingTests(unittest.TestCase):
    def test_disabling_trading_selects_self_use_and_exposes_explanations(self):
        with tempfile.TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=True,
                trading_enabled=False,
                database_path=str(Path(directory) / "ems.sqlite"),
            )

            result = EMSEngine(config).run_cycle()

        payload = result.to_dict()
        self.assertEqual(payload["schedule"]["source"], "self-use")
        self.assertEqual(len(payload["schedule"]["timestamps"]), 288)
        self.assertTrue(payload["schedule"]["plan_explanations"])
        self.assertIn("reason", payload["schedule"]["plan_explanations"][0])
        self.assertEqual(payload["minimum_trade_soc_percent"], 15.0)
        self.assertEqual(payload["minimum_home_soc_percent"], 15.0)

    def test_max_self_consumption_profile_selects_self_use(self):
        with tempfile.TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=True,
                trading_enabled=True,
                trading_profile="max_self_consumption",
                database_path=str(Path(directory) / "ems.sqlite"),
            )

            result = EMSEngine(config).run_cycle()

        self.assertEqual(result.schedule.source, "self-use")
        self.assertEqual(result.minimum_trade_soc_percent, config.battery_min_soc)

    def test_custom_tariff_cycle_requests_full_72_hour_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=False,
                tariff_provider="custom_json",
                tariff_url="https://example.invalid/prices",
                trading_enabled=False,
                database_path=str(Path(directory) / "ems.sqlite"),
            )
            engine = EMSEngine(config)

            def forecast(stamps, observed_load_kw):
                return ForecastData(
                    timestamps=[stamp.isoformat() for stamp in stamps],
                    load_kw=[observed_load_kw] * len(stamps),
                    pv_kw=[0.0] * len(stamps),
                    import_price_eur_kwh=[0.2] * len(stamps),
                    export_price_eur_kwh=[0.04] * len(stamps),
                ), []

            engine._forecast = Mock(side_effect=forecast)
            result = engine.run_cycle()

        self.assertEqual(len(result.forecast.timestamps), 72 * 4)

    def test_month_peak_is_reported_separately_from_fluvius_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            config = EMSConfig(
                offline_simulation=True,
                capacity_peak_kw=3.0,
                database_path=str(Path(directory) / "ems.sqlite"),
            )
            result = EMSEngine(config).run_cycle().to_dict()

        self.assertEqual(result["current_monthly_peak_kw"], 0.0)
        self.assertEqual(result["capacity_peak_floor_kw"], 3.0)
        self.assertEqual(result["minimum_trade_soc_percent"], 25.0)
        self.assertEqual(result["minimum_home_soc_percent"], 15.0)


if __name__ == "__main__":
    unittest.main()
