import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from core.engine import EMSEngine, BRUSSELS
from core.models import EMSConfig
from core.p1_client import P1Reading


class EngineTariffTests(unittest.TestCase):
    def test_supplier_prices_stay_separate_from_fluvius_rates_in_forecast_cache(self):
        config = EMSConfig(
            database_path=":memory:",
            fluvius_kwh_tariff_eur_kwh=0.03,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        stamps = [datetime(2026, 1, 1, 0, 0, tzinfo=BRUSSELS)]
        _, _, supplier_prices = engine._simulation(stamps)
        forecast, _ = engine._forecast(stamps, observed_load_kw=1.0)
        self.assertAlmostEqual(forecast.import_price_eur_kwh[0], supplier_prices[0])
        self.assertAlmostEqual(
            engine.storage.load_forecast("latest")["import_price_eur_kwh"][0],
            supplier_prices[0],
        )
        self.assertAlmostEqual(config.fluvius_kwh_tariff_eur_kwh, 0.03)

    def test_p1_net_power_overrides_simulated_grid_reading(self):
        config = EMSConfig(
            database_path=":memory:",
            p1_enabled=True,
            p1_host="192.168.129.7",
            offline_simulation=True,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        with patch(
            "core.p1_client.HomeWizardP1Client.read",
            return_value=P1Reading(grid_kw=-0.5, active_power_w=-500, meter_model="P1"),
        ):
            result = engine.run_cycle()
        self.assertEqual(result.state.grid_kw, -0.5)
        self.assertAlmostEqual(result.state.load_kw, max(0.0, result.state.pv_kw - 0.5))

    def test_negative_dynamic_prices_raise_a_danger_warning(self):
        config = EMSConfig(
            database_path=":memory:",
            offline_simulation=False,
            tariff_provider="custom_json",
            tariff_url="https://example.invalid/prices",
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        engine.learner.predict = Mock(return_value=[1.0])
        engine.weather.fetch_pv_and_temperature = Mock(return_value=([0.0], [5.0]))
        engine.tariffs.fetch_import_prices = Mock(return_value=[-0.1])

        forecast, warnings = engine._forecast(
            [datetime(2026, 1, 1, 0, 0, tzinfo=BRUSSELS)],
            observed_load_kw=1.0,
        )

        self.assertEqual(forecast.import_price_eur_kwh, [-0.1])
        self.assertTrue(any("GEVAARLIJKE NEGATIEVE TARIEVEN" in warning for warning in warnings))

    def test_d2_forecast_option_is_passed_to_tariff_provider(self):
        config = EMSConfig(
            database_path=":memory:",
            offline_simulation=False,
            tariff_provider="energy_knights",
            forecast_d2_prices_enabled=False,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        engine.learner.predict = Mock(return_value=[1.0, 1.0])
        engine.weather.fetch_pv_and_temperature = Mock(
            return_value=([0.0, 0.0], [5.0, 5.0])
        )
        engine.tariffs.fetch_energy_knights_prices_with_estimates = Mock(return_value=(
            [0.2, 0.3],
            [0.05, 0.06],
            [False, False],
            "off",
            ["D+2 disabled"],
            [True, False],
        ))
        stamps = [
            datetime(2026, 1, 1, 0, 0, tzinfo=BRUSSELS),
            datetime(2026, 1, 3, 0, 0, tzinfo=BRUSSELS),
        ]

        forecast, warnings = engine._forecast(stamps, observed_load_kw=1.0)

        engine.tariffs.fetch_energy_knights_prices_with_estimates.assert_called_once_with(
            stamps,
            forecast_d2=False,
        )
        self.assertEqual(forecast.price_available, [True, False])
        self.assertIn("D+2 disabled", warnings)

    def test_dynamic_estimates_stop_after_48_hours_but_keep_official_prices(self):
        config = EMSConfig(
            database_path=":memory:",
            offline_simulation=False,
            tariff_provider="energy_knights",
            forecast_d2_prices_enabled=True,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        stamps = [
            datetime(2026, 1, 1, 0, 0, tzinfo=BRUSSELS)
            + timedelta(minutes=15 * index)
            for index in range(288)
        ]
        engine.learner.predict = Mock(return_value=[1.0] * len(stamps))
        engine.weather.fetch_pv_and_temperature = Mock(
            return_value=([0.0] * len(stamps), [5.0] * len(stamps))
        )
        import_prices = [0.2] * len(stamps)
        import_prices[0] = 0.1
        import_prices[200] = 0.8
        estimated = [True] * len(stamps)
        estimated[0] = False
        estimated[200] = False
        engine.tariffs.fetch_energy_knights_prices_with_estimates = Mock(return_value=(
            import_prices,
            [0.05] * len(stamps),
            estimated,
            "test estimates",
            [],
            [True] * len(stamps),
        ))

        forecast, warnings = engine._forecast(stamps, observed_load_kw=1.0)

        self.assertTrue(forecast.estimated_price[191])
        self.assertFalse(forecast.estimated_price[192])
        self.assertFalse(forecast.price_available[192])
        self.assertAlmostEqual(forecast.import_price_eur_kwh[192], 0.45)
        self.assertFalse(forecast.estimated_price[200])
        self.assertTrue(forecast.price_available[200])
        self.assertEqual(forecast.import_price_eur_kwh[200], 0.8)
        self.assertTrue(any("48 uur" in warning.lower() for warning in warnings))


if __name__ == "__main__":
    unittest.main()
